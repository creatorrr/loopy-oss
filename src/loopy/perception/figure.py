"""A little view of the measured body. One renderer, on the thread that owns its GL context."""
import os
import sys
from importlib.util import find_spec
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from loopy.perception.dashboard import _transform, antenna_rotation
from loopy.perception.loopy_model import HEAD_Z, URDF

SIZE = 320
PARTS = set("""body_foot_3dprint body_turning_3dprint body_down_3dprint body_top_3dprint
head_front_3dprint head_back_3dprint head_mic_3dprint glasses_dolder_3dprint lens_cap_d30_3dprint lens_cap_d40_3dprint
big_lens_d40 small_lens_d30 antenna_holder_l_3dprint antenna_holder_r_3dprint
m12_fisheye_lens_1_8mm neck_reference_3dprint antenna antenna_interface_3dprint antenna_body_3dprint""".split())


def parts():
    sdk = find_spec("reachy_mini")
    roots = [Path(p) / "descriptions/reachy_mini/urdf" for p in sdk.submodule_search_locations or ()] if sdk else []
    for root in [*roots, URDF]:
        if (root / "robot.urdf").is_file() and all((root / "assets" / f"{name}.stl").is_file() for name in PARTS):
            return root
    raise FileNotFoundError("Reachy Mini exterior meshes")


def quaternion(matrix):
    return np.roll(Rotation.from_matrix(matrix[:3, :3]).as_quat(), 1)


def model(root):
    tree = ElementTree.parse(root / "robot.urdf")
    def joint(name):
        return tree.find(f"joint[@name='{name}']")
    head, yaw = joint("head_frame"), joint("yaw_body")
    neutral = np.linalg.inv(_transform(head.find("origin")))
    groups = {"foot": (yaw.find("parent"), np.eye(4)), "torso": (yaw.find("child"), _transform(yaw.find("origin"))),
              "head": (head.find("parent"), neutral)}
    mounts = {}
    for side in ("right", "left"):
        ear = joint(side + "_antenna")
        groups[side] = ear.find("child"), np.eye(4)
        mounts[side] = neutral @ _transform(ear.find("origin"))
    xml = ElementTree.fromstring("""
    <mujoco>
      <visual><global fovy="24"/><quality shadowsize="1024" offsamples="4"/>
        <headlight ambient=".38 .39 .41" diffuse=".29 .29 .29" specular=".1 .1 .1"/></visual>
      <asset>
        <material name="shell" rgba=".93 .93 .92 1" specular=".35"/>
        <material name="ear" rgba="1 .5 .055 1" emission=".45"/>
        <material name="dark" rgba=".16 .16 .18 1" specular=".5"/>
        <material name="glass" rgba=".05 .05 .07 1" specular="1" shininess=".95"/>
      </asset>
      <worldbody>
        <light pos=".6 -.5 1.2" dir="-.5 .4 -1" diffuse=".38 .37 .34"/>
        <light pos=".5 .7 .6" dir="-.5 -.7 -.4" diffuse=".20 .23 .28" castshadow="false"/>
        <light pos="-.7 .35 .65" dir=".7 -.35 -.5" diffuse=".22 .225 .24" castshadow="false"/>
      </worldbody>
    </mujoco>""")
    for part in sorted(PARTS):
        ElementTree.SubElement(xml.find("asset"), "mesh", name=part, file=str(root / "assets" / f"{part}.stl"))
    for name, (link, origin) in groups.items():
        body = ElementTree.SubElement(xml.find("worldbody"), "body", name=name, mocap="true")
        for v in tree.findall(f"link[@name='{link.get('link')}']/visual"):
            part = Path(v.find("geometry/mesh").get("filename")).stem
            if part not in PARTS:
                continue
            m = origin @ _transform(v.find("origin"))
            light = min(map(float, v.find("material/color").get("rgba").split()[:3])) > .6
            paint = "ear" if part == "antenna" else "glass" if "lens" in part or "glasses" in part else "shell" if light else "dark"
            ElementTree.SubElement(body, "geom", type="mesh", mesh=part, material=paint,
                                   pos=" ".join(map(str, m[:3, 3])), quat=" ".join(map(str, quaternion(m))))
    return ElementTree.tostring(xml, encoding="unicode"), mounts


class Figure:
    def __init__(self, front=False):
        if sys.platform == "linux" and not os.getenv("DISPLAY") and os.getenv("MUJOCO_GL") not in ("egl", "osmesa"):
            raise RuntimeError("no graphics context")
        import mujoco

        xml, self.mounts = model(parts())
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = 0, 0, .2
        self.camera.distance = 1.24
        self.camera.azimuth, self.camera.elevation = (180, -12) if front else (0, -21)
        self.renderer = mujoco.Renderer(self.model, SIZE, SIZE)
        y, x = np.mgrid[:SIZE, :SIZE]
        shade = .56 * np.clip(1.22 - np.hypot((x - 160) / 131, (y - 176) / 146), 0, 1) ** 1.25
        self.shade = np.float32(shade + .52 * np.exp(-((x - 160) / 67) ** 2 - ((y - 279) / 12) ** 2))

    def put(self, name, transform):
        i = self.model.body(name).mocapid[0]
        self.data.mocap_pos[i] = transform[:3, 3]
        self.data.mocap_quat[i] = quaternion(transform)

    def draw(self, pose):
        import mujoco

        roll, pitch, yaw, body, right, left, x, y, z = pose
        head, torso = np.eye(4), np.eye(4)
        head[:3, :3] = Rotation.from_euler("xyz", (roll, pitch, yaw), degrees=True).as_matrix()
        head[:3, 3] = x, y, HEAD_Z + z
        torso[:3, :3] = Rotation.from_euler("z", body, degrees=True).as_matrix()
        self.put("torso", torso)
        self.put("head", head)
        for side, angle in (("right", right), ("left", left)):
            turn = np.eye(4)
            turn[:3, :3] = antenna_rotation(angle).as_matrix()
            self.put(side, head @ self.mounts[side] @ turn)
        mujoco.mj_forward(self.model, self.data)
        r = self.renderer
        r.update_scene(self.data, self.camera)
        pixels = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
        r.enable_segmentation_rendering()
        r.update_scene(self.data, self.camera)
        ids = r.render()[:, :, 0]
        r.disable_segmentation_rendering()
        # Widen the visible shafts without painting through the shell.
        ears = (ids >= 0) & (self.model.geom_matid[ids] == self.model.material("ear").id)
        rim = (cv2.dilate(ears.view("u1"), np.ones((5, 5), "u1")) > 0) & (ids < 0)
        pixels[ids < 0] = (37, 24, 9)
        pixels[rim], pixels[ears] = (43, 168, 255), (112, 218, 255)
        return pixels, np.where((ids >= 0) | rim, 1., self.shade)

    def close(self):
        self.renderer.close()
