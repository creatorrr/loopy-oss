"""Local, manual metric calibration of a saved LingBot reconstruction."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import uuid

import numpy as np
from PIL import Image, ImageDraw
import viser
import viser.transforms as vtf

from calibration_geometry import (
    apply_transform, atomic_json, camera_to_world, fit_room, independent_check,
    metres_per_unit, pick_point, transform_cameras,
)

ROOT = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class CalibrationViewer:
    def __init__(self, name, port, output=None, initial_distance_cm=None, reference=None, measurement_note=None):
        os.umask(0o077)
        self.result = ROOT / "results" / name
        self.output = output or self.result / "calibration"
        self.output.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.undo = []
        self.mode = "navigate"
        self.annotation_handles = []
        self.last_notice = ""
        self.syncing = False
        with np.load(self.result / "cloud.npz", allow_pickle=False) as data:
            self.points = data["points"].astype(np.float64)
            self.colors = data["colors"].copy()
        with np.load(self.result / "predictions.npz", allow_pickle=False) as data:
            self.poses = camera_to_world(data["extrinsic"])
            self.intrinsics = data["intrinsic"].copy()
            self.images = np.clip(data["images"].transpose(0, 2, 3, 1) * 255, 0, 255).astype(np.uint8)
            confidence = data["depth_conf"]
            depth = data["depth"][..., 0]
            valid = np.isfinite(depth) & (confidence >= np.percentile(confidence, 50))
            self.source_pixels = np.flatnonzero(valid.ravel())[::8]
            if len(self.source_pixels) != len(self.points):
                raise ValueError("Saved cloud sampling differs from expected source pixels.")
        self.frame_count, self.height, self.width = self.images.shape[:3]
        self.up = -self.poses[:, :3, 1].mean(axis=0)
        self.up /= np.linalg.norm(self.up)
        x = self.poses[0, :3, 0].copy()
        x -= self.up * (x @ self.up)
        x /= np.linalg.norm(x)
        self.initial_rotation = np.stack([x, np.cross(self.up, x), self.up])
        self.center = np.median(self.points, axis=0)
        self.raw_extent = float(np.linalg.norm(np.quantile(self.points, .98, axis=0) - np.quantile(self.points, .02, axis=0)))
        self.source = {
            "scan": name,
            "predictions_sha256": digest(self.result / "predictions.npz"),
            "cloud_sha256": digest(self.result / "cloud.npz"),
        }
        self.state = {
            "scale_points": [None, None], "distance_cm": 0.0,
            "reference": "", "floor_points": [], "flip_up": False,
            "check_points": [None, None], "check_distance_cm": 0.0,
        }
        draft = self.output / "draft.json"
        if draft.exists():
            saved = json.loads(draft.read_text())
            if saved["source"] != self.source:
                raise ValueError("Draft belongs to different reconstruction files.")
            self.state = saved["inputs"]
            self.last_notice = "Restored your previous selections."
        if initial_distance_cm is not None and self.state["distance_cm"] == 0:
            self.state["distance_cm"] = initial_distance_cm
            self.state["reference"] = reference or ""
            self.state["measurement_note"] = measurement_note or ""
        self.matrix = np.eye(4)
        self.server = viser.ViserServer(host="127.0.0.1", port=port, label="Room calibration")
        self.server.gui.configure_theme(
            control_layout="fixed", control_width="large", dark_mode=False,
            show_logo=False, show_share_button=False, brand_color=(25, 132, 113),
        )
        self.server.scene.set_up_direction("+z")
        self.server.scene.world_axes.visible = False
        self.root_handle = self.server.scene.add_frame("/map", show_axes=False)
        self.cloud = self.server.scene.add_point_cloud(
            "/map/room", self.points.astype(np.float32), self.colors,
            point_size=self.raw_extent * .0015, point_shape="circle", precision="float32",
        )
        self.camera_handles = []
        for i, pose in enumerate(self.poses):
            self.camera_handles.append(self.server.scene.add_camera_frustum(
                f"/map/cameras/{i}",
                fov=2 * np.arctan(self.height / (2 * self.intrinsics[i, 1, 1])),
                aspect=self.width / self.height, scale=self.raw_extent * .012,
                wxyz=vtf.SO3.from_matrix(pose[:3, :3]).wxyz, position=pose[:3, 3],
                color=(110, 125, 150), visible=False,
            ))
        self.grid = self.server.scene.add_grid(
            "/metre_grid", width=30, height=30, cell_size=.25, section_size=1,
            plane="xy", cell_color=(210, 221, 218), section_color=(115, 150, 142),
            fade_distance=20, visible=False,
        )
        self.axes = self.server.scene.add_frame("/room_axes", axes_length=.5, axes_radius=.007, visible=False)
        self.build_gui()
        self.refresh(persist=False)
        self.server.on_client_connect(self.connect)
        print(f"Room calibration: http://localhost:{port} (scan {name})", flush=True)

    def build_gui(self):
        gui = self.server.gui
        gui.add_markdown("## Calibrate your room\nTurn the scan into metres, then set its floor and origin. Drag to orbit; scroll to zoom. Pick dense surfaces and avoid ragged edges.")
        self.notice = gui.add_markdown("")
        self.image_caption = gui.add_markdown("", visible=False)
        self.source_image = gui.add_image(self.images[0], label="Selected surface", format="jpeg", visible=False)
        with gui.add_folder("1 · Set a measured distance"):
            gui.add_markdown("Choose two ends of a **rigid, measurable span**. Click the button, then A and B in the map. Check the source image below each pick.")
            self.pick_scale = gui.add_button("Pick A and B", color="teal")
            self.pick_scale.on_click(lambda e: self.arm("scale_a"))
            self.reference = gui.add_text("Reference", self.state["reference"], hint="For example: inside width of the storeroom doorframe")
            self.distance = gui.add_number("Measured length (cm)", self.state["distance_cm"], min=0.0, step=.1)
            self.scale_status = gui.add_markdown("")
        with gui.add_folder("2 · Set the floor and origin"):
            gui.add_markdown("Pick **three floor points**, spread in a triangle:\n\n1. Your room origin, e.g. a floor corner.\n2. Along the direction you want to call +X.\n3. Off that line, elsewhere on the same floor.\n\nUse visible floor surfaces. Empty holes are not floor points.")
            self.pick_floor = gui.add_button("Pick three floor points")
            self.pick_floor.on_click(lambda e: self.arm("floor_new"))
            self.add_floor = gui.add_button("Add another floor point")
            self.add_floor.on_click(lambda e: self.arm("floor_extra"))
            self.flip = gui.add_checkbox("Flip up direction", self.state["flip_up"])
            self.floor_status = gui.add_markdown("")
        with gui.add_folder("3 · Check another distance", expand_by_default=False):
            gui.add_markdown("Optional but useful: measure a **different span**, preferably elsewhere in the room. This checks the result without changing the scale.")
            self.pick_check = gui.add_button("Pick check endpoints")
            self.pick_check.on_click(lambda e: self.arm("check_a"))
            self.check_distance = gui.add_number("Check length (cm)", self.state["check_distance_cm"], min=0.0, step=.1)
            self.check_status = gui.add_markdown("")
        self.save = gui.add_button("Save calibrated map", disabled=True, color="teal")
        self.save.on_click(self.save_export)
        self.save_status = gui.add_markdown("Selections save automatically. **Save calibrated map** creates a new copy; the original scan is preserved.")
        with gui.add_folder("View and selection"):
            self.cancel = gui.add_button("Stop picking")
            self.cancel.on_click(lambda e: self.arm("navigate"))
            self.undo_button = gui.add_button("Undo last point", disabled=True)
            self.undo_button.on_click(self.undo_point)
            self.view = gui.add_dropdown("View", ["Overview"] + [f"Capture {i+1:02d}" for i in range(self.frame_count)])
            self.view.on_update(lambda e: self.apply_view())
            self.reset_view = gui.add_button("Fit room in view")
            self.reset_view.on_click(lambda e: self.apply_view(overview=True))
            self.cameras_visible = gui.add_checkbox("Show recording cameras", False)
            self.cameras_visible.on_update(lambda e: self.show_cameras())
            self.point_size = gui.add_slider("Point size", min=.5, max=4.0, step=.1, initial_value=1.0)
            self.point_size.on_update(lambda e: setattr(self.cloud, "point_size", self.raw_extent * .0015 * self.point_size.value))
        for control in [self.reference, self.distance, self.flip, self.check_distance]:
            control.on_update(self.inputs_changed)

    def points_for(self, key):
        return [p["raw_xyz"] if p is not None else None for p in self.state[key]]

    def solution(self):
        points = self.points_for("scale_points")
        if any(p is None for p in points):
            raise ValueError("Pick scale endpoints A and B.")
        return fit_room(points, self.state["distance_cm"], self.points_for("floor_points"), self.up, self.state["flip_up"])

    def inputs_changed(self, event):
        if self.syncing:
            return
        with self.lock:
            self.state.update(reference=self.reference.value, distance_cm=float(self.distance.value),
                              flip_up=self.flip.value, check_distance_cm=float(self.check_distance.value))
            self.refresh()

    def show_cameras(self):
        for handle in self.camera_handles:
            handle.visible = self.cameras_visible.value

    def connect(self, client):
        self.apply_view(client=client)
        if self.mode != "navigate":
            self.register_pick(client)

    def register_pick(self, client):
        client.scene.remove_click_callback()
        client.scene.on_click()(self.clicked)

    def arm(self, mode):
        with self.lock:
            self.mode = mode
            for client in self.server.get_clients().values():
                client.scene.remove_click_callback()
                if mode != "navigate":
                    self.register_pick(client)
            self.update_notice()

    def update_notice(self):
        modes = {
            "navigate": "**Navigate:** drag to orbit, scroll to zoom.",
            "scale_a": "**Pick A:** click the first end of your measured span.",
            "scale_b": "**Pick B:** click the other end of that same span.",
            "floor_new": "**Pick floor 1:** this point sets the room origin.",
            "floor_more": f"**Pick floor {len(self.state['floor_points'])+1}:** " + ("choose the +X direction." if len(self.state['floor_points']) == 1 else "choose a floor point away from the first two's line."),
            "floor_extra": "**Pick another floor point:** use a separate part of the same flat floor.",
            "check_a": "**Pick check A:** first end of a different measured span.",
            "check_b": "**Pick check B:** other end of your independent check span.",
        }
        self.notice.content = modes[self.mode] + ("\n\n" + self.last_notice if self.last_notice else "")

    def clicked(self, event):
        with self.lock:
            if self.mode == "navigate":
                return
            inverse = np.linalg.inv(self.matrix)
            origin = apply_transform(np.asarray(event.ray_origin), inverse)
            direction = inverse[:3, :3] @ np.asarray(event.ray_direction)
            # A small screen-space tolerance; markers and source previews make the snap reviewable.
            radius = 2 * np.tan(event.client.camera.fov / 2) * 4 / max(event.client.camera.image_height, 1)
            try:
                index = pick_point(self.points, origin, direction, radius)
            except ValueError as error:
                self.last_notice = str(error)
                self.update_notice()
                return
            flat = int(self.source_pixels[index])
            frame, pixel = divmod(flat, self.height * self.width)
            v, u = divmod(pixel, self.width)
            selected = {"raw_xyz": self.points[index].tolist(), "cloud_index": index,
                        "source_frame_index": frame, "pixel_uv": [u, v]}
            self.undo.append(copy.deepcopy(self.state))
            self.undo = self.undo[-50:]
            mode = self.mode
            if mode.startswith("scale_"):
                slot = 0 if mode == "scale_a" else 1
                self.state["scale_points"][slot] = selected
                next_mode = "scale_b" if slot == 0 else "navigate"
                label = "A" if slot == 0 else "B"
            elif mode.startswith("check_"):
                slot = 0 if mode == "check_a" else 1
                self.state["check_points"][slot] = selected
                next_mode = "check_b" if slot == 0 else "navigate"
                label = "Check A" if slot == 0 else "Check B"
            else:
                if mode == "floor_new":
                    self.state["floor_points"] = []
                self.state["floor_points"].append(selected)
                count = len(self.state["floor_points"])
                next_mode = "floor_more" if count < 3 else "navigate"
                label = f"Floor {count}"
            preview = Image.fromarray(self.images[frame]).resize((self.width * 2, self.height * 2))
            draw = ImageDraw.Draw(preview)
            cx, cy = u * 2, v * 2
            draw.ellipse((cx-10, cy-10, cx+10, cy+10), outline="white", width=5)
            draw.line((cx-18, cy, cx+18, cy), fill="#ff3655", width=3)
            draw.line((cx, cy-18, cx, cy+18), fill="#ff3655", width=3)
            self.source_image.image = np.asarray(preview)
            self.source_image.visible = self.image_caption.visible = True
            self.image_caption.content = f"**{label} · source capture {frame+1}/{self.frame_count}.** The crosshair shows the selected surface. Undo if it landed on the wrong object."
            self.last_notice = f"Selected **{label}**. Check the source-image crosshair below."
            self.arm(next_mode)
            self.refresh()

    def undo_point(self, event):
        with self.lock:
            if self.undo:
                old = self.undo.pop()
                # Undo selection only; keep independently entered measurements.
                for key in ["scale_points", "floor_points", "check_points"]:
                    self.state[key] = old[key]
                self.last_notice = "Undid the last point."
                self.arm("navigate")
                self.refresh()

    def refresh(self, persist=True):
        old_matrix = self.matrix.copy()
        scale = None
        try:
            a, b = self.points_for("scale_points")
            if a is not None and b is not None:
                scale = metres_per_unit(a, b, self.state["distance_cm"])
        except ValueError:
            pass
        self.scale_status.content = (
            f"**Scale set:** A–B = {self.state['distance_cm']:.1f} cm.\n\nOne original map unit = {scale:.4f} m."
            if scale is not None else "**Scale pending:** select A and B and enter the measured length."
        )
        if self.state.get("measurement_note"):
            self.scale_status.content += "\n\n" + self.state["measurement_note"]
        try:
            solution = self.solution()
            self.matrix = np.asarray(solution["raw_to_room_similarity"])
            self.floor_status.content = (
                f"**Floor aligned · {solution['floor_point_count']} points.** Origin at F1, +X toward F2, +Z up.\n\n"
                "Grid: **25 cm** squares, **1 m** major lines. Red = X, green = Y, blue = up.\n\n"
                + ("Add extra floor points to check their consistency." if solution["floor_point_count"] == 3 else
                   f"Floor fit RMS: {solution['floor_fit_rms_m'] * 100:.1f} cm (consistency only).")
            )
            self.save.disabled = False
            self.grid.visible = self.axes.visible = True
        except ValueError as error:
            solution = None
            s = scale or 1.0
            self.matrix = np.eye(4)
            self.matrix[:3, :3] = s * self.initial_rotation
            self.matrix[:3, 3] = -s * (self.initial_rotation @ self.center)
            self.floor_status.content = f"**Floor points: {len(self.state['floor_points'])}.** {error}"
            self.save.disabled = True
            self.grid.visible = self.axes.visible = False
        s = float(np.cbrt(np.linalg.det(self.matrix[:3, :3])))
        rot = self.matrix[:3, :3] / s
        self.root_handle.wxyz = vtf.SO3.from_matrix(rot).wxyz
        self.root_handle.position = self.matrix[:3, 3]
        self.root_handle.scale = s
        if not np.allclose(self.matrix, old_matrix):
            delta = self.matrix @ np.linalg.inv(old_matrix)
            delta_scale = np.cbrt(np.linalg.det(delta[:3, :3]))
            for client in self.server.get_clients().values():
                camera = client.camera
                position = apply_transform(camera.position, delta)
                target = apply_transform(camera.look_at, delta)
                up = (delta[:3, :3] / delta_scale) @ np.asarray(camera.up_direction)
                with client.atomic():
                    camera.up_direction = up
                    camera.position = position
                    camera.look_at = target
        self.draw_annotations()
        check = independent_check(self.points_for("check_points"), self.state["check_distance_cm"], scale) if scale else {"status": "scale_pending"}
        if check["status"] == "measured_comparison":
            self.check_status.content = (f"Map: **{check['map_distance_m']*100:.1f} cm** · measured: **{check['measured_distance_m']*100:.1f} cm**\n\n"
                                         f"Difference: **{check['absolute_error_m']*100:.1f} cm ({check['relative_error_percent']:.1f}%)**. This check does not change the scale.")
        elif check["status"] == "awaiting_measurement":
            self.check_status.content = f"Map predicts **{check['map_distance_m']*100:.1f} cm**. Enter the separately measured length to compare."
        else:
            self.check_status.content = "No independent distance check yet."
        self.undo_button.disabled = not self.undo
        self.add_floor.disabled = len(self.state["floor_points"]) < 3
        self.update_notice()
        if persist:
            atomic_json(self.output / "draft.json", {
                "version": 1, "source": self.source, "inputs": self.state,
                "solution": solution, "independent_check": check,
                "updated_utc": datetime.now(timezone.utc).isoformat(),
            })

    def draw_annotations(self):
        for handle in self.annotation_handles:
            handle.remove()
        self.annotation_handles = []
        groups = [("scale_points", ["A", "B"], (240, 93, 53)),
                  ("floor_points", [f"F{i+1}" for i in range(len(self.state["floor_points"]))], (20, 157, 117)),
                  ("check_points", ["Check A", "Check B"], (113, 89, 230))]
        for key, labels, color in groups:
            for i, pick in enumerate(self.state[key]):
                if pick is None:
                    continue
                prefix = f"/map/selected/{key}/{i}"
                self.annotation_handles.append(self.server.scene.add_icosphere(
                    prefix + "/point", radius=self.raw_extent * .003, color=color, position=tuple(pick["raw_xyz"]), subdivisions=1,
                ))
                self.annotation_handles.append(self.server.scene.add_label(prefix + "/label", labels[i], position=tuple(pick["raw_xyz"]), anchor="bottom-left"))
            if key != "floor_points" and all(p is not None for p in self.state[key]):
                self.annotation_handles.append(self.server.scene.add_line_segments(
                    f"/map/selected/{key}/line", np.asarray([self.points_for(key)]), color, line_width=3,
                ))

    def apply_view(self, client=None, overview=False):
        clients = [client] if client else list(self.server.get_clients().values())
        if self.view.value == "Overview" or overview:
            display = apply_transform(self.points[::5], self.matrix)
            low, high = np.quantile(display, [.02, .98], axis=0)
            target = (low + high) / 2
            extent = np.linalg.norm(high - low)
            for c in clients:
                with c.atomic():
                    c.camera.up_direction = (0, 0, 1)
                    c.camera.position = target + extent * np.array([.8, -1.0, .8])
                    c.camera.look_at = target
                    c.camera.fov = np.deg2rad(48)
        else:
            index = int(self.view.value.split()[1]) - 1
            s = np.cbrt(np.linalg.det(self.matrix[:3, :3]))
            pose = transform_cameras(self.poses[index:index+1], s, self.matrix[:3, :3] / s, self.matrix[:3, 3])[0]
            for c in clients:
                with c.atomic():
                    c.camera.position = pose[:3, 3]
                    c.camera.up_direction = -pose[:3, 1]
                    c.camera.look_at = pose[:3, 3] + pose[:3, 2]
                    c.camera.fov = 2 * np.arctan(self.height / (2 * self.intrinsics[index, 1, 1]))
            self.source_image.image = self.images[index]
            self.source_image.visible = self.image_caption.visible = True
            self.image_caption.content = f"**Capture {index+1}/{self.frame_count}.** The 3D view uses this recorded camera pose."

    def save_export(self, event):
        with self.lock:
            try:
                solution = self.solution()
                name = datetime.now(timezone.utc).strftime("room-%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:6]
                folder = self.output / name
                folder.mkdir(mode=0o700)
                s = solution["scale_metres_per_raw_unit"]
                R = np.asarray(solution["rotation_room_from_raw"])
                t = np.asarray(solution["translation_room_from_raw_m"])
                matrix = np.asarray(solution["raw_to_room_similarity"])
                cloud_m = apply_transform(self.points, matrix).astype(np.float32)
                cameras = transform_cameras(self.poses, s, R, t)
                np.savez_compressed(folder / "room.npz", points_m=cloud_m, colors=self.colors,
                                    camera_to_room=cameras, room_to_camera=np.linalg.inv(cameras),
                                    intrinsics=self.intrinsics, depth_metres_per_raw_unit=np.array(s))
                import trimesh
                trimesh.points.PointCloud(cloud_m, colors=self.colors).export(folder / "room.ply")
                record = {
                    "version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                    "source": self.source, "inputs": copy.deepcopy(self.state), **solution,
                    "independent_check": independent_check(self.points_for("check_points"), self.state["check_distance_cm"], s),
                    "camera_convention": "OpenCV optical: x right, y down, z forward. camera_to_room is a rigid 4x4 pose in metres.",
                    "scope": "Manual global scale and floor alignment; no guarantee of local shape accuracy or Loopy localization.",
                    "files": ["room.npz", "room.ply", "calibration.json"],
                }
                atomic_json(folder / "calibration.json", record)
                atomic_json(self.output / "latest.json", {"directory": name, "created_utc": record["created_utc"]})
                self.save_status.content = f"**Saved calibrated map.**\n\n`{name}`\n\nContains a metric point cloud, camera poses, your measurements and reversible transform. Original scan preserved."
                print(f"Saved room calibration: {folder}", flush=True)
            except Exception as error:
                self.save_status.content = f"Could not save: {error}"
                raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--initial-distance-cm", type=float)
    parser.add_argument("--reference")
    parser.add_argument("--measurement-note")
    args = parser.parse_args()
    viewer = CalibrationViewer(args.name, args.port, args.output, args.initial_distance_cm, args.reference, args.measurement_note)
    while True:
        time.sleep(1)
