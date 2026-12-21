"""Render the Kimodo SOMA desk-wave pilot into the calibrated apartment dining bake."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation

FPS = 8
WIDTH, HEIGHT = 320, 180
SCALE = 2
GESTURES = ("broad", "wrist", "finger", "hold")


@njit
def raster(image, uv, depths, triangles, colors, hand_faces):
    """Opaque two-sided mesh with a depth buffer and visible surface IDs."""
    h, w = image.shape[:2]
    depth = np.full((h, w), np.inf)
    ids = np.zeros((h, w), np.uint8)
    for index, tri in enumerate(triangles):
        a, b, c = uv[tri[0]], uv[tri[1]], uv[tri[2]]
        u, v = b - a, c - a
        det = u[0] * v[1] - v[0] * u[1]
        if abs(det) < 1e-6 or np.min(depths[tri]) <= 0:
            continue
        for y in range(
            max(0, int(np.ceil(min(a[1], b[1], c[1])))),
            min(h, int(max(a[1], b[1], c[1])) + 1),
        ):
            for x in range(
                max(0, int(np.ceil(min(a[0], b[0], c[0])))),
                min(w, int(max(a[0], b[0], c[0])) + 1),
            ):
                dx, dy = x - a[0], y - a[1]
                p = (dx * v[1] - dy * v[0]) / det
                q = (u[0] * dy - u[1] * dx) / det
                if p < 0 or q < 0 or p + q > 1:
                    continue
                z = 1 / (
                    (1 - p - q) / depths[tri[0]]
                    + p / depths[tri[1]]
                    + q / depths[tri[2]]
                )
                if z < depth[y, x]:
                    depth[y, x] = z
                    image[y, x] = colors[index]
                    ids[y, x] = 2 if hand_faces[index] else 1
    return ids


class Actor:
    def __init__(self, skin):
        self.names = skin["rig_joint_names"].tolist()
        self.bind = skin["bind_rig_transform"].astype(float)
        self.parents = skin["rig_joint_connections"]
        self.faces = skin["faces"].astype(np.int32)
        xyz = skin["bind_vertices"]
        self.indices = skin["lbs_indices"]
        weights = skin["lbs_weights"]
        rest = np.column_stack((xyz, np.ones(len(xyz))))
        self.weighted = (
            np.linalg.inv(self.bind)[self.indices] @ rest[:, None, :, None]
        ) * weights[:, :, None, None]
        dominant = np.array(self.names)[
            self.indices[np.arange(len(xyz)), weights.argmax(axis=1)]
        ]
        right_hand = np.char.startswith(dominant, "RightHand")
        self.hand_faces = right_hand[self.faces].mean(axis=1) >= 0.5
        # A simple skin, cropped dark hair and blue shirt make motion visible on the reference mesh.
        x, y, z = xyz[self.faces].mean(axis=1).T
        self.albedo = np.tile([140.0, 171.0, 200.0], (len(x), 1))  # BGR
        shirt = (y < 1.46 - 0.045 * np.exp(-60 * x * x)) & (abs(x) < 0.34) & (y > 0.85)
        self.albedo[shirt] = [135, 94, 55]
        self.albedo[y < 0.86] = [50, 50, 46]
        hair = (y > 1.68 + 0.45 * z) | ((y > 1.57) & (z < -0.055))
        self.albedo[hair] = [40, 48, 58]

    def pose(self, joints, rots, gesture, t):
        # SOMA's expanded export uses a default hand shape. Explicitly open the
        # right hand in all conditions and animate only four digits for the finger cue.
        pos, rot = joints.copy(), rots.copy()
        for parent, child in self.parents:
            name = self.names[child]
            if not name.startswith("RightHand") or name == "RightHand":
                continue
            offset = self.bind[parent, :3, :3].T @ (
                self.bind[child, :3, 3] - self.bind[parent, :3, 3]
            )
            pos[child] = pos[parent] + rot[parent] @ offset
            angle = 0.0
            if (
                gesture == "finger"
                and "Thumb" not in name
                and name.endswith(("2", "3", "4"))
            ):
                if 0.5 <= t <= 3.5:
                    angle = 48 * np.sin(np.pi * (t - 0.5)) ** 2
            rot[child] = (
                rot[parent] @ Rotation.from_euler("z", angle, degrees=True).as_matrix()
            )
        T = np.concatenate([rot, pos[:, :, None]], axis=-1)
        verts = (T[self.indices] @ self.weighted).sum(axis=1)[:, :, 0]
        tri = verts[self.faces]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1, keepdims=True))
        light = np.clip(0.76 + normals @ [-0.24, 0.18, 0.23], 0.49, 1.17)
        return verts, pos, np.uint8(np.clip(self.albedo * light[:, None], 0, 255))


def project(points, K, camera_rotation):
    # Fixed human placement, Y-up and facing the optical origin along world +Z.
    optical = points * [1.0, -1.0, -1.0] + [0.08, 1.08, 1.12]
    optical = optical @ camera_rotation
    screen = optical @ K.T
    return screen[:, :2] / screen[:, 2:3], optical[:, 2]


def render(takes, bake, skin, out):
    if bake.name != "apartment-dining":
        raise ValueError(
            "The hand-traced tabletop edge is calibrated for the apartment dining perch."
        )
    out.mkdir(parents=True, exist_ok=True)
    actor = Actor(np.load(skin))
    meta = json.loads((bake / "room.json").read_text())
    bg = cv2.imread(str(bake / "room.png"))
    cam = meta["camera"]
    K = np.diag([WIDTH / cam["width"], HEIGHT / cam["height"], 1.0]) @ cam["K"]
    hi = np.diag([SCALE, SCALE, 1.0]) @ K
    neutral = (
        np.asarray(meta["world_from_neutral_head"])
        @ cam["head_from_optical_rub"]
        @ np.diag([1.0, -1.0, -1.0, 1.0])
    )
    screen = (WIDTH * SCALE, HEIGHT * SCALE)
    # Neutral-view far tabletop edge in pixels measured on the Atlas bake.
    near_table = np.zeros(screen[::-1], np.uint8)
    edge = [
        [0, 162],
        [60, 123],
        [130, 121],
        [205, 120],
        [240, 122],
        [319, 122],
        [319, 179],
        [0, 179],
    ]
    cv2.fillPoly(near_table, [SCALE * np.asarray(edge, np.int32)], 1)
    rows = []
    for gesture in GESTURES:
        source = "hold" if gesture == "finger" else gesture
        with np.load(takes / (source + ".npz")) as data:
            joints, rots = data["posed_joints"], data["global_rot_mats"]
        if joints.shape != (120, 77, 3):
            raise ValueError(f"Expected SOMA77 at 30 Hz, got {joints.shape}")
        for moving in (False, True):
            name = gesture + ("-turning" if moving else "-steady")
            video = cv2.VideoWriter(
                str(out / (name + ".mp4")),
                cv2.VideoWriter_fourcc(*"mp4v"),
                FPS,
                (WIDTH, HEIGHT),
            )
            if not video.isOpened():
                raise RuntimeError("Video encoder unavailable")
            hand, masks, joint_pixels, poses = [], [], [], []
            for tick in range(4 * FPS):
                t = tick / FPS
                frame = round(t * 30)
                yaw = 9 * np.sin(2 * np.pi * t / 4) if moving else 0.0
                R = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
                camera = neutral.copy()
                camera[:3, :3] = neutral[:3, :3] @ R
                poses.append(camera)
                background = cv2.warpPerspective(
                    bg, hi @ R.T @ np.linalg.inv(meta["wide_K"]), screen
                )
                table = cv2.warpPerspective(
                    near_table,
                    hi @ R.T @ np.linalg.inv(hi),
                    screen,
                    flags=cv2.INTER_NEAREST,
                ).astype(bool)
                verts, pos, colors = actor.pose(joints[frame], rots[frame], gesture, t)
                uv, depth = project(verts, hi, R)
                image = background.copy()
                ids = raster(image, uv, depth, actor.faces, colors, actor.hand_faces)
                ids[table] = 0
                image[table] = background[table]
                video.write(
                    cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
                )
                joint_pixels.append(project(pos, K, R)[0])
                ids = ids[::SCALE, ::SCALE]
                masks.append(np.packbits(ids > 0, axis=1))
                hand.append(np.packbits(ids == 2, axis=1))
            video.release()
            np.savez_compressed(
                out / (name + ".npz"),
                actor_mask=masks,
                hand_mask=hand,
                joints_px=joint_pixels,
                joint_names=actor.names,
                K=K,
                world_from_optical_rdf=poses,
                exposure_time_s=np.arange(4 * FPS) / FPS,
            )
            rows.append(
                dict(
                    file=name + ".mp4",
                    room=bake.name,
                    split="pilot",
                    clip_action=gesture,
                    camera="turning" if moving else "steady",
                    source=source + ".npz",
                    fps=FPS,
                    frames=4 * FPS,
                )
            )
    (out / "clips.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("takes", "bake", "skin", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    render(a.takes, a.bake, a.skin, a.output)
