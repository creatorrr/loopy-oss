"""Calibrated MuJoCo desk control scene using the camera-replay fixtures."""

import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import mujoco as mj
import numpy as np

from .scene import H, W


class Desk:
    def __init__(self, scene):
        self.scene = scene
        self.K = scene.K
        self.primary = scene.primary
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "camera-replay"))
        try:
            from render import scene_xml
        finally:
            sys.path.pop(0)
        xml = ET.fromstring(scene_xml(7, desk=True))
        world = xml.find("worldbody")
        world.remove(world.find("body[@name='mug']"))
        if scene.family not in ("switch", "occlude", "demo"):
            world.remove(world.find("geom[@name='block']"))
        else:
            world.find("geom[@name='block']").set(
                "pos", f"{scene.forward - 0.15} .025 .059"
            )
        for idx, color in enumerate(("0.85 .18 .15 1", ".10 .39 .85 1")):
            body = ET.SubElement(world, "body", name=f"car{idx}", mocap="true")
            for size, pos in [
                (".028 .064 .016", "0 0 .026"),
                (".025 .034 .011", "0 -.006 .049"),
            ]:
                ET.SubElement(body, "geom", type="box", size=size, pos=pos, rgba=color)
            for y in ("-.038", ".038"):
                ET.SubElement(
                    body,
                    "geom",
                    type="box",
                    size=".03 .012 .011",
                    pos=f"0 {y} .013",
                    rgba=".08 .08 .08 1",
                )
        # Render a square-pixel virtual sensor and remap to the calibrated crop.
        focal = min(self.K[0, 0], self.K[1, 1]) * 0.90
        xml.find(".//camera").set(
            "fovy", str(np.rad2deg(2 * np.arctan(H / (2 * focal))))
        )
        self.model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
        self.data = mj.MjData(self.model)
        self.renderer = mj.Renderer(self.model, height=H, width=W)
        y, x = np.mgrid[:H, :W]
        self.mapx = ((x - self.K[0, 2]) * focal / self.K[0, 0] + (W - 1) / 2).astype(
            "float32"
        )
        self.mapy = ((y - self.K[1, 2]) * focal / self.K[1, 1] + (H - 1) / 2).astype(
            "float32"
        )

    def render(self, matrix, t):
        cam = matrix @ self.scene.mount
        self.model.cam_pos[0] = cam[:3, 3] - [0, 0, self.scene.floor]
        mj.mju_mat2Quat(
            self.model.cam_quat[0],
            np.ascontiguousarray(cam[:3, :3] @ np.diag([1, -1, -1])).ravel(),
        )
        for idx, (x, y) in enumerate(self.scene.centers(t)):
            self.data.mocap_pos[idx] = [x, y, 0]
        mj.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=0)
        rgb = cv2.remap(self.renderer.render(), self.mapx, self.mapy, cv2.INTER_LINEAR)
        self.renderer.enable_segmentation_rendering()
        geoms = self.renderer.render()[:, :, 0].copy()
        self.renderer.disable_segmentation_rendering()
        ids = np.zeros(geoms.shape, np.uint8)
        for i in range(2):
            ids[
                (geoms >= 0)
                & (
                    self.model.geom_bodyid[geoms.clip(0)]
                    == self.model.body(f"car{i}").id
                )
            ] = i + 1
        return rgb, cv2.remap(ids, self.mapx, self.mapy, cv2.INTER_NEAREST)

    def close(self):
        self.renderer.close()
