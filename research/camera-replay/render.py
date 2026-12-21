"""MuJoCo foreground and calibrated RGB-D rendering."""

import math

import cv2
import mujoco as mj
import numpy as np
from camera import H, K, W

# The renderer uses centered square pixels. Resample that pinhole image onto the
# rectified SDK grid (unequal focal lengths and an off-centre principal point).
F = 0.92 * min(K[0, 0], K[1, 1])
_y, _x = np.indices((H, W), np.float32)
MAP_X = ((_x - K[0, 2]) * F / K[0, 0] + (W - 1) / 2).astype("float32")
MAP_Y = ((_y - K[1, 2]) * F / K[1, 1] + (H - 1) / 2).astype("float32")
GL_AXES = np.diag([1.0, -1.0, -1.0])


def mug_mesh():
    n = 36
    vertices, faces = [], []
    for radius, z in ((0.038, -0.05), (0.043, 0.05), (0.038, 0.05), (0.033, -0.042)):
        for i in range(n):
            t = 2 * math.pi * i / n
            vertices.extend([radius * math.cos(t), radius * math.sin(t), z])
    for band in range(3):
        for i in range(n):
            a = band * n + i
            b = band * n + (i + 1) % n
            faces.extend((a, b, a + n, b, b + n, a + n))
    for i in range(1, n - 1):
        faces.extend((3 * n, 3 * n + i, 3 * n + i + 1, 0, i + 1, i))
    return (
        '<mesh name="cup" vertex="'
        + " ".join(map(str, vertices))
        + '" face="'
        + " ".join(map(str, faces))
        + '"/>'
    )


def scene_xml(seed, desk):
    rng = np.random.default_rng(seed)
    glaze = ("0.86 0.16 0.06", "0.06 0.48 0.78", "0.66 0.12 0.46")[seed % 3]
    cup = '<geom type="mesh" mesh="cup" material="glaze"/>'
    # A curved handle attached at both ends on the side facing the camera.
    points = [
        (-0.012, 0.036 + 0.032 * math.sin(t), 0.029 * math.cos(t))
        for t in np.linspace(0, math.pi, 11)
    ]
    for a, b in zip(points[:-1], points[1:], strict=True):
        cup += (
            '<geom type="capsule" size=".0055" material="glaze" fromto="'
            + " ".join(map(str, (*a, *b)))
            + '"/>'
        )
    table = (
        """
    <geom type="box" pos=".54 0 -.036" size=".71 .72 .035" material="wood"/>
    <geom type="plane" pos="0 0 -.7" size="8 8 .02" rgba=".30 .34 .31 1"/>
    <geom type="box" pos="2.9 0 .9" size=".03 4 1.6" rgba=".71 .73 .65 1"/>
    <geom name="far" type="box" pos="2.82 -.27 .37" size=".03 .095 .13" rgba=".13 .22 .36 1"/>
    """
        if desk
        else ""
    )
    return f"""<mujoco><statistic extent="4"/><visual><global offwidth="{W}" offheight="{H}"/>
    <quality offsamples="1"/><map znear=".005" zfar="5"/><headlight ambient=".55 .55 .55"/></visual>
    <asset>{mug_mesh()}<material name="glaze" rgba="{glaze} 1" specular=".4"/>
    <texture name="grain" type="2d" builtin="checker" width="64" height="64" rgb1=".55 .34 .19" rgb2=".51 .31 .18"/>
    <material name="wood" texture="grain" texrepeat="11 11"/></asset>
    <worldbody><light pos=".4 -.6 1.8" dir="0 0 -1"/>
    <camera name="eye" fovy="{math.degrees(2 * math.atan(H / (2 * F)))}"/>
    {table}<geom type="box" pos=".52 .22 .032" size=".065 .04 .032" rgba=".26 .39 .18 1"/>
    <geom name="block" type="box" pos=".44 {rng.uniform(-0.31, -0.25)} .065" size=".027 .018 .065" rgba=".27 .21 .14 1"/>
    <body name="mug" mocap="true">{cup}</body></worldbody></mujoco>"""


class Renderer:
    def __init__(self, seed, desk):
        self.xml = scene_xml(seed, desk)
        self.model = mj.MjModel.from_xml_string(self.xml)
        self.data = mj.MjData(self.model)
        self.renderer = mj.Renderer(self.model, height=H, width=W)
        self.mug_body = self.model.body("mug").id

    def close(self):
        self.renderer.close()

    def frame(self, camera, position):
        self.model.cam_pos[0] = camera[:3, 3]
        matrix = np.ascontiguousarray(camera[:3, :3] @ GL_AXES)
        mj.mju_mat2Quat(self.model.cam_quat[0], matrix.ravel())
        self.data.mocap_pos[0] = position
        mj.mj_forward(self.model, self.data)
        render = self.renderer
        render.update_scene(self.data, camera=0)
        rgb = cv2.remap(render.render(), MAP_X, MAP_Y, cv2.INTER_LINEAR)
        render.enable_depth_rendering()
        depth = cv2.remap(render.render(), MAP_X, MAP_Y, cv2.INTER_NEAREST)
        render.disable_depth_rendering()
        render.enable_segmentation_rendering()
        ids = cv2.remap(
            render.render()[:, :, 0].astype(np.float32), MAP_X, MAP_Y, cv2.INTER_NEAREST
        ).astype(int)
        render.disable_segmentation_rendering()
        valid = ids >= 0
        mug = valid & (self.model.geom_bodyid[ids.clip(0)] == self.mug_body)
        depth[~valid] = np.inf
        return rgb, depth, mug
