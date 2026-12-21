"""Calibrated head camera, independently animated tabletop meshes and visible instance IDs."""

import json
import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

W, H = 320, 180
ROOMS = {
    "train": ("home-office", "community-kitchen", "music-room", "coworking-lounge"),
    "validation": ("pottery-studio",),
    "test": ("library",),
}
COLORS = ((212, 48, 38), (34, 107, 221))
FLIP = np.diag([1, -1, -1, 1])


def room_splits(root):
    if root is None:
        return {split: ("desk",) for split in ROOMS}
    path = Path(root) / "room-splits.json"
    if not path.exists():
        return ROOMS
    return validate_room_splits(json.loads(path.read_text()))


def validate_room_splits(splits):
    if not isinstance(splits, dict) or set(splits) != set(ROOMS):
        raise ValueError("Expected train, validation and test room splits")
    names = []
    for rooms in splits.values():
        if not isinstance(rooms, list) or not rooms or not all(
            isinstance(name, str) and re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) for name in rooms
        ):
            raise ValueError("Each room split needs a nonempty list of room names")
        names.extend(rooms)
    if len(set(names)) != len(names):
        raise ValueError("Room split membership must be unique")
    return splits


@lru_cache(maxsize=16)
def backdrop(path):
    data = json.loads(path.with_suffix(".json").read_text())
    bg = cv2.cvtColor(cv2.imread(str(path.with_suffix(".png"))), cv2.COLOR_BGR2RGB)
    return data, bg


class Scene:
    def __init__(self, root, room, perch, rng, family):
        if root is None:
            data = json.loads(Path(__file__).with_name("desk.json").read_text())
            # Flat backdrop for the CPU example. MuJoCo uses just the calibration.
            self.bg = np.full((900, 1440, 3), (229, 236, 241), dtype=np.uint8)
            self.bg[560:] = (194, 177, 150)
        else:
            data, self.bg = backdrop(Path(root) / room / perch)
        camera = data["camera"]
        self.K = np.diag([W / camera["width"], H / camera["height"], 1]) @ camera["K"]
        self.mount = np.asarray(data["camera"]["head_from_optical_rub"]) @ FLIP
        self.inv_wide = np.linalg.inv(data["wide_K"])
        self.floor = self.mount[2, 3] - data["table_y"]
        self.separation = 1.0
        self.phase = rng.uniform(-1, 1)
        self.speed = rng.uniform(0.65, 1.25)
        self.sign = rng.choice([-1, 1])
        self.family = family
        self.forward = rng.uniform(0.59, 0.79)
        self.primary = int(rng.integers(2))
        self.second_phase = self.phase + rng.uniform(-0.6, 0.6)
        self.second_speed = self.speed * rng.uniform(0.72, 1.35)

    def centers(self, t):
        return [(x, y * self.separation) for x, y in self._paths(t)]

    def _paths(self, t):
        lateral = self.sign * 0.32 * np.sin(self.phase + t * self.speed)
        return [
            (self.forward, lateral),
            (
                self.forward + 0.12,
                -0.26 * self.sign * np.sin(self.second_phase + t * self.second_speed)
                + 0.08,
            ),
        ]

    def render(self, matrix, t):
        camera = matrix @ self.mount
        rot = camera[:3, :3].T @ self.mount[:3, :3]
        bg = cv2.warpPerspective(self.bg, self.K @ rot @ self.inv_wide, (W, H))
        mask = np.zeros((H, W), np.uint8)
        faces = []

        def box(center, dims, color, idx):
            xyz = (
                np.asarray(center)
                + np.array(
                    [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
                )
                * dims
            )
            cam = (xyz - camera[:3, 3]) @ camera[:3, :3]
            if cam[:, 2].min() < 0.02:
                return
            pixels = cam @ self.K.T
            pixels = np.round(pixels[:, :2] / pixels[:, 2:]).astype(np.int32)
            for ids, shade in [
                ([0, 1, 3, 2], 0.80),
                ([4, 6, 7, 5], 0.73),
                ([0, 4, 5, 1], 0.70),
                ([2, 3, 7, 6], 0.90),
                ([0, 2, 6, 4], 0.55),
                ([1, 5, 7, 3], 1.0),
            ]:
                faces.append(
                    (
                        cam[ids, 2].mean(),
                        pixels[ids],
                        tuple(int(c * shade) for c in color),
                        idx,
                    )
                )

        for idx, (x, y) in enumerate(self.centers(t)):
            color = COLORS[idx]
            box((x, y, self.floor + 0.026), (0.028, 0.064, 0.016), color, idx + 1)
            box(
                (x, y - 0.006, self.floor + 0.049),
                (0.025, 0.035, 0.010),
                color,
                idx + 1,
            )
            box(
                (x - 0.025, y - 0.006, self.floor + 0.050),
                (0.002, 0.025, 0.006),
                (62, 72, 81),
                idx + 1,
            )
            for wheel in (-0.039, 0.039):
                box(
                    (x - 0.028, y + wheel, self.floor + 0.013),
                    (0.006, 0.012, 0.011),
                    (39, 38, 39),
                    idx + 1,
                )
        if self.family in ("occlude", "switch", "demo"):
            box(
                (self.forward - 0.15, 0.025, self.floor + 0.059),
                (0.029, 0.054, 0.059),
                (172, 125, 75),
                3,
            )
        for _, pixels, color, idx in sorted(faces, key=lambda face: -face[0]):
            cv2.fillConvexPoly(bg, pixels, color)
            cv2.fillConvexPoly(mask, pixels, idx)
        return bg, mask
