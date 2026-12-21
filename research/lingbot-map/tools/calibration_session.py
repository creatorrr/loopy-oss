"""Persistent calibration state and photo-based selection, independent of UI."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import threading
import uuid

import numpy as np
from PIL import Image

from calibration_geometry import apply_transform, atomic_json, camera_to_world, fit_room, independent_check, metres_per_unit, transform_cameras


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class StaleState(ValueError):
    pass


class CalibrationSession:
    def __init__(self, result: Path, output: Path | None = None):
        os.umask(0o077)
        self.result = result
        self.output = output or result / "calibration"
        self.output.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.lock = threading.RLock()
        with np.load(result / "cloud.npz", allow_pickle=False) as data:
            self.points = data["points"].astype(np.float64)
            self.colors = data["colors"].copy()
        with np.load(result / "predictions.npz", allow_pickle=False) as data:
            self.poses = camera_to_world(data["extrinsic"])
            self.intrinsics = data["intrinsic"].copy()
            self.depth = data["depth"][..., 0].copy()
            self.confidence = data["depth_conf"].copy()
            images = np.clip(data["images"].transpose(0, 2, 3, 1) * 255, 0, 255).astype(np.uint8)
        self.count, self.height, self.width = images.shape[:3]
        self.jpeg = []
        for pixels in images:
            buffer = io.BytesIO()
            Image.fromarray(pixels).save(buffer, format="JPEG", quality=95)
            self.jpeg.append(buffer.getvalue())
        self.up = -self.poses[:, :3, 1].mean(axis=0)
        self.up /= np.linalg.norm(self.up)
        self.confidence_median = float(np.median(self.confidence))
        self.source = {"scan": result.name, "predictions_sha256": sha256(result / "predictions.npz"), "cloud_sha256": sha256(result / "cloud.npz")}
        self.inputs = {"scale_points": [None, None], "distance_cm": 0.0, "reference": "", "floor_points": [],
                       "flip_up": False, "check_points": [None, None], "check_distance_cm": 0.0}
        self.undo, self.redo = [], []
        self.revision = 0
        self.saved_at = None
        self.export = None
        self.candidates = {}
        draft = self.output / "draft.json"
        if draft.exists():
            saved = json.loads(draft.read_text())
            if saved["source"] != self.source:
                raise ValueError("Saved selections belong to different reconstruction files.")
            self.inputs = saved["inputs"]
            self.undo = saved.get("undo", [])
            self.redo = saved.get("redo", [])
            self.revision = saved.get("revision", 0)
            self.saved_at = saved.get("updated_utc")
            self.export = saved.get("export")

    def role_slot(self, role):
        if role in ["A", "B"]:
            return "scale_points", ["A", "B"].index(role)
        if role in ["C", "D"]:
            return "check_points", ["C", "D"].index(role)
        if re.fullmatch(r"F(?:[1-9]|1[0-2])", role):
            return "floor_points", int(role[1:]) - 1
        raise ValueError("Unknown point label.")

    def selected(self, role):
        key, slot = self.role_slot(role)
        return self.inputs[key][slot] if len(self.inputs[key]) > slot else None

    def solution(self):
        refs = self.inputs["scale_points"]
        if not all(refs):
            raise ValueError("Set both distance endpoints, A and B.")
        floor = self.inputs["floor_points"]
        if len(floor) < 3 or not all(floor):
            raise ValueError("Set floor points F1, F2 and F3.")
        return fit_room([p["raw_xyz"] for p in refs], self.inputs["distance_cm"],
                        [p["raw_xyz"] for p in floor], self.up, self.inputs["flip_up"])

    def snapshot(self):
        with self.lock:
            scale = None
            try:
                if all(self.inputs["scale_points"]):
                    scale = metres_per_unit(*[p["raw_xyz"] for p in self.inputs["scale_points"]], self.inputs["distance_cm"])
            except ValueError:
                pass
            try:
                solution, issue = self.solution(), None
            except ValueError as error:
                solution, issue = None, str(error)
            check = independent_check([p["raw_xyz"] if p else None for p in self.inputs["check_points"]], self.inputs["check_distance_cm"], scale) if scale else {"status": "scale_pending"}
            return {"version": 2, "source": self.source, "inputs": copy.deepcopy(self.inputs), "revision": self.revision,
                    "updated_utc": self.saved_at, "solution": solution, "solution_issue": issue,
                    "scale": scale, "independent_check": check, "can_undo": bool(self.undo), "can_redo": bool(self.redo),
                    "undo_label": self.undo[-1]["label"] if self.undo else "", "redo_label": self.redo[-1]["label"] if self.redo else "",
                    "frame_count": self.count, "width": self.width, "height": self.height, "export": self.export}

    def persist(self):
        self.saved_at = datetime.now(timezone.utc).isoformat()
        payload = self.snapshot()
        payload.update(undo=self.undo, redo=self.redo)
        atomic_json(self.output / "draft.json", payload)

    def commit(self, inputs, label):
        if inputs == self.inputs:
            return
        previous = (self.inputs, self.undo, self.redo, self.revision, self.saved_at)
        self.undo = (self.undo + [{"inputs": copy.deepcopy(self.inputs), "label": label}])[-60:]
        self.redo = []
        self.inputs = inputs
        self.revision += 1
        try:
            self.persist()
        except Exception:
            self.inputs, self.undo, self.redo, self.revision, self.saved_at = previous
            raise
        self.candidates.clear()

    def preview_pixel(self, role, frame, u, v):
        self.role_slot(role)
        frame, u, v = int(frame), int(u), int(v)
        if not (0 <= frame < self.count and 0 <= u < self.width and 0 <= v < self.height):
            raise ValueError("Choose a point inside the photo.")
        depth = float(self.depth[frame, v, u])
        confidence = float(self.confidence[frame, v, u])
        if not np.isfinite(depth) or depth <= 0:
            raise ValueError("No usable reconstructed surface here. Choose a nearby point.")
        ray = np.linalg.solve(self.intrinsics[frame], [u, v, 1.0])
        raw = apply_transform(depth * ray, self.poses[frame])
        warnings = []
        if confidence < self.confidence_median:
            warnings.append("This surface is less certain in the scan. Check the 3D marker before using it.")
        patch = self.depth[frame, max(0, v-2):v+3, max(0, u-2):u+3]
        if float(np.ptp(patch)) > depth * .08:
            warnings.append("Depth changes sharply around this pixel; it may be on an object boundary.")
        pick = {"raw_xyz": raw.tolist(), "cloud_index": None, "source_frame_index": frame,
                "pixel_uv": [u, v], "selection_method": "source_photo_depth", "depth_confidence": confidence}
        key = uuid.uuid4().hex
        self.candidates[key] = {"pick": pick, "role": role, "revision": self.revision}
        if len(self.candidates) > 32:
            self.candidates.pop(next(iter(self.candidates)))
        return {"id": key, "role": role, "point": pick, "warnings": warnings, "revision": self.revision}

    def action(self, data):
        with self.lock:
            kind = data.get("action")
            if data.get("revision") != self.revision:
                raise StaleState("Selections changed in another tab. Your view has been refreshed; try again.")
            if kind == "preview":
                return {"candidate": self.preview_pixel(data["role"], data["frame"], data["u"], data["v"]), "state": self.snapshot()}
            if kind == "accept":
                candidate = self.candidates.get(data["candidate"])
                if candidate is None or candidate["revision"] != self.revision:
                    raise StaleState("That preview is out of date. Select the point again.")
                new = copy.deepcopy(self.inputs)
                key, slot = self.role_slot(candidate["role"])
                while len(new[key]) <= slot:
                    new[key].append(None)
                new[key][slot] = candidate["pick"]
                self.commit(new, f"Set {candidate['role']}")
            elif kind == "measurement":
                new = copy.deepcopy(self.inputs)
                for key in ["distance_cm", "check_distance_cm"]:
                    if key in data:
                        value = float(data[key])
                        if not np.isfinite(value) or not 0 <= value <= 100000:
                            raise ValueError("Enter a finite length between 0 and 100,000 cm.")
                        new[key] = value
                if "reference" in data:
                    new["reference"] = str(data["reference"])[:200]
                if "flip_up" in data:
                    if not isinstance(data["flip_up"], bool):
                        raise ValueError("Invalid up direction.")
                    new["flip_up"] = data["flip_up"]
                self.commit(new, "Change measurement or orientation")
            elif kind in ["undo", "redo"]:
                source = self.undo if kind == "undo" else self.redo
                destination = self.redo if kind == "undo" else self.undo
                if source:
                    previous = (copy.deepcopy(self.inputs), copy.deepcopy(self.undo), copy.deepcopy(self.redo), self.revision, self.saved_at)
                    item = source.pop()
                    destination.append({"inputs": copy.deepcopy(self.inputs), "label": item["label"]})
                    self.inputs = item["inputs"]
                    self.revision += 1
                    try:
                        self.persist()
                    except Exception:
                        self.inputs, self.undo, self.redo, self.revision, self.saved_at = previous
                        raise
                    self.candidates.clear()
            elif kind == "save":
                self.persist()
            elif kind == "export":
                self.export_room()
                self.persist()
            else:
                raise ValueError("Unknown action.")
            return {"state": self.snapshot()}

    def export_room(self):
        solution = self.solution()
        name = datetime.now(timezone.utc).strftime("room-%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:6]
        folder = self.output / name
        folder.mkdir(mode=0o700)
        scale = solution["scale_metres_per_raw_unit"]
        rotation = np.asarray(solution["rotation_room_from_raw"])
        translation = np.asarray(solution["translation_room_from_raw_m"])
        points = apply_transform(self.points, np.asarray(solution["raw_to_room_similarity"])).astype(np.float32)
        poses = transform_cameras(self.poses, scale, rotation, translation)
        np.savez_compressed(folder / "room.npz", points_m=points, colors=self.colors, camera_to_room=poses,
                            room_to_camera=np.linalg.inv(poses), intrinsics=self.intrinsics, depth_metres_per_raw_unit=np.array(scale))
        import trimesh
        trimesh.points.PointCloud(points, colors=self.colors).export(folder / "room.ply")
        record = {**self.snapshot(), **solution, "camera_convention": "OpenCV optical: x right, y down, z forward; camera_to_room is rigid in metres.",
                  "scope": "Manual global scale/floor alignment. No independent shape-accuracy or Loopy-localization claim."}
        atomic_json(folder / "calibration.json", record)
        self.export = {"directory": name, "revision": self.revision, "created_utc": datetime.now(timezone.utc).isoformat()}
        atomic_json(self.output / "latest.json", self.export)
