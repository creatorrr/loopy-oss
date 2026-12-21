"""Resumable surface guidance on saved LingBot predictions."""
import copy
from datetime import datetime, timezone
import re
import uuid

import numpy as np
from calibration_geometry import apply_transform, atomic_json, metres_per_unit
from calibration_session import CalibrationSession, StaleState
from structure_geometry import fit_patch

GROUPS = {"floor": ("floor_points", "F"), "wall1": ("wall1_points", "L"),
          "wall2": ("wall2_points", "R")}


class StructureSession(CalibrationSession):
    def __init__(self, result, output=None):
        super().__init__(result, output or result/"structures")
        for key in ["wall1_points", "wall2_points"]:
            self.inputs.setdefault(key, [])
        self.inputs.setdefault("upright_walls", True)
        self.inputs.setdefault("square_walls", False)
        self._fit_key, self._fit_value = None, None
        # Same fine cloud as the accepted detail viewer: median confidence, 1/3.
        with np.load(result/"predictions.npz") as z:
            images = (z["images"].transpose(0, 2, 3, 1)*255).clip(0, 255).astype(np.uint8)
        points, colors = [], []
        for i in range(self.count):
            ids = np.flatnonzero(self.confidence[i].ravel() > self.confidence_median)[::3]
            v, u = np.divmod(ids, self.width)
            rays = np.einsum("nj,ij->ni", np.column_stack([u, v, np.ones(len(u))]),
                             np.linalg.inv(self.intrinsics[i].astype(np.float64)))
            xyz = apply_transform(rays*self.depth[i, v, u, None], self.poses[i])
            if not np.isfinite(xyz).all():
                raise ValueError("Non-finite points while preparing the saved scan.")
            points.append(xyz.astype(np.float32)); colors.append(images[i].reshape(-1, 3)[ids])
        self.points, self.colors = np.concatenate(points), np.concatenate(colors)
        self.point_size = .75*float(np.median(self.depth)/np.median(self.intrinsics[:, 0, 0]))

    def role_slot(self, role):
        if isinstance(role, str) and re.fullmatch(r"[LR](?:[1-9]|1[0-2])", role):
            return ("wall1_points" if role[0] == "L" else "wall2_points"), int(role[1:])-1
        return super().role_slot(role)

    def surfaces(self):
        key = repr(self.inputs)
        if key == self._fit_key:
            return copy.deepcopy(self._fit_value)
        result = {}
        up = self.up
        for name, (group, _) in GROUPS.items():
            points = [p["raw_xyz"] for p in self.inputs[group] if p]
            try:
                vertical = name != "floor" and self.inputs["upright_walls"] and result["floor"]["fit"] is not None
                perpendicular = None
                if name == "wall2" and self.inputs["square_walls"]:
                    if not vertical or not result["wall1"]["fit"]:
                        raise ValueError("Fit the floor and Wall 1, with upright walls enabled, before squaring Wall 2.")
                    perpendicular = result["wall1"]["fit"]["normal_raw"]
                fit = fit_patch(points, up, vertical=vertical, perpendicular_to=perpendicular)
                result[name] = {"fit": fit, "issue": None, "count": len(points)}
                if name == "floor":
                    up = np.array(fit["normal_raw"])
            except ValueError as error:
                result[name] = {"fit": None, "issue": str(error), "count": len(points)}
        self._fit_key, self._fit_value = key, copy.deepcopy(result)
        return result

    def snapshot(self):
        state = super().snapshot()
        state.update(version=3, workflow="surface_guidance", surfaces=self.surfaces())
        return state

    def action(self, data):
        if data.get("action") in ["constraints", "remove_point"]:
            with self.lock:
                if data.get("revision") != self.revision:
                    raise StaleState("Selections changed in another tab. Review the latest state and try again.")
                new = copy.deepcopy(self.inputs)
                if data["action"] == "constraints":
                    for key in ["upright_walls", "square_walls"]:
                        if key in data:
                            if not isinstance(data[key], bool):
                                raise ValueError("Invalid constraint value.")
                            new[key] = data[key]
                    if not new["upright_walls"]:
                        new["square_walls"] = False
                    label = "Change wall constraints"
                else:
                    group, slot = self.role_slot(data["role"])
                    if slot < len(new[group]):
                        new[group][slot] = None
                    label = f"Remove {data['role']}"
                self.commit(new, label)
                return {"state": self.snapshot()}
        return super().action(data)

    def export_room(self):
        state = self.snapshot()
        fits = {name: value["fit"] for name, value in state["surfaces"].items() if value["fit"]}
        if not fits:
            raise ValueError("Fit at least one surface before exporting.")
        directory = datetime.now(timezone.utc).strftime("surfaces-%Y%m%dT%H%M%SZ-")+uuid.uuid4().hex[:6]
        folder = self.output/directory
        folder.mkdir(mode=0o700)
        matrix = np.eye(4)
        if state["solution"]:
            matrix = np.array(state["solution"]["raw_to_room_similarity"])
        elif state["scale"]:
            matrix[:3, :3] *= state["scale"]
        transformed = {}
        all_vertices, all_faces, all_colors = [], [], []
        palette = {"floor": [43, 180, 128, 140], "wall1": [61, 142, 240, 140], "wall2": [190, 109, 218, 140]}
        offset = 0
        scale = state["scale"] or 1.
        for name, fit in fits.items():
            vertices = apply_transform(fit["vertices_raw"], matrix)
            normal = matrix[:3, :3] @ np.array(fit["normal_raw"])/scale
            center = apply_transform(fit["center_raw"], matrix)
            transformed[name] = {**fit, "vertices": vertices.tolist(), "normal": normal.tolist(),
                                 "center": center.tolist(), "offset": float(-normal @ center),
                                 "rms": fit["rms_raw"]*scale}
            all_vertices.extend(vertices); all_faces.extend(np.array(fit["faces"])+offset)
            all_colors.extend([palette[name]]*len(vertices)); offset += len(vertices)
        import trimesh
        trimesh.Trimesh(vertices=np.array(all_vertices), faces=np.array(all_faces),
                        vertex_colors=np.array(all_colors), process=False).export(folder/"fitted-surfaces.ply")
        atomic_json(folder/"surfaces.json", {"source": self.source, "inputs": self.inputs,
                    "revision": self.revision, "surfaces": transformed,
                    "independent_check": state["independent_check"],
                    "raw_to_export": matrix.tolist(), "units": "metres" if state["scale"] else "reconstruction_units",
                    "frame": "floor_aligned" if state["solution"] else "original_reconstruction_axes",
                    "scope": "Inferred bounded surface proxies. Source cloud, depths and camera poses are unchanged."})
        self.export = {"directory": directory, "revision": self.revision,
                       "created_utc": datetime.now(timezone.utc).isoformat()}
        atomic_json(self.output/"latest.json", self.export)
