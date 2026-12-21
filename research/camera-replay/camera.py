"""Rectified Wireless camera and bounded, timed reference poses. No robot I/O."""

import hashlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from reachy_mini.media.camera_constants import (
    CameraResolution,
    ReachyMiniWirelessCamSpecs,
)
from reachy_mini.media.camera_utils import scale_intrinsics
from reachy_mini.utils import create_head_pose
from reachy_mini.vision.look_at import default_head_to_camera_transform

from loopy.motion.body import Pose
from loopy.motion.expression import SLEW
from loopy.motion.pose_goals import PoseGoals
from loopy.motion.reach import pose_clear
from loopy.motion.view import duration, safe_pose

W, H = 640, 360
BASE_Z = 0.135  # authored neutral head origin above the tabletop, metres
MOUNT = default_head_to_camera_transform()
SPEC = ReachyMiniWirelessCamSpecs()
K = scale_intrinsics(
    SPEC.K, (3840, 2592), (W, H), CameraResolution.R1280x720at30fps.value[3]
)
ACTIONS = ("left", "return", "right")
VARIANTS = ("stationary", "shift_left", "shift_right")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, record):
    content = json.dumps(record, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(content)
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def camera_pose(pose, mount=MOUNT):
    head = create_head_pose(
        x=pose.x,
        y=pose.y,
        z=pose.z + BASE_Z,
        roll=pose.roll,
        pitch=pose.pitch,
        yaw=pose.yaw,
    )
    return head @ mount


def layout(seed):
    rng = np.random.default_rng(seed)
    yaw = rng.uniform(-30, -27)
    base = Pose(yaw=yaw, body=yaw, pitch=rng.uniform(9, 11), roll=rng.uniform(-4, 4))
    turn = rng.uniform(11, 15)
    poses = {}
    for name, bearing in (
        ("return", yaw),
        ("left", yaw + turn),
        ("right", yaw - turn),
        ("away", 43.0),
    ):
        poses[name] = replace(base, yaw=bearing, body=bearing)
    poses["away"] = replace(poses["away"], pitch=3.0, roll=-base.roll)
    # Each possible mug rests at the intersection of a candidate gaze ray and
    # the horizontal plane through its centre. This is evaluator-only truth.
    targets = {}
    for variant, action in zip(VARIANTS, ("return", "left", "right"), strict=True):
        cam = camera_pose(poses[action])
        ray = cam[:3, 2]
        targets[variant] = cam[:3, 3] + ray * ((0.05 - cam[2, 3]) / ray[2])
    return poses, targets


def trajectory(start, end):
    # Even tick count makes both endpoints land on the 12.5 Hz image clock.
    ticks = 2 * math.ceil(duration(start, end) * 25 / 2)
    fields = {
        "yaw_deg": end.yaw,
        "pitch_deg": end.pitch,
        "roll_deg": end.roll,
        "body_yaw_deg": end.body,
    }
    goals = PoseGoals.parse(
        {
            "goals": [
                {
                    "frame": "absolute",
                    "target": [{"axis": k, "value": v} for k, v in fields.items()],
                    "move_s": ticks / 25,
                }
            ]
        }
    )
    frames = []
    previous = asdict(start)
    for tick, sample in enumerate(goals.samples(asdict(start))):
        pose = Pose(**sample)
        if not safe_pose(pose, lambda axes: pose_clear(**axes)):
            raise ValueError(f"Reference pose outside the Loopy envelope: {pose}")
        if any(
            abs(sample[axis] - previous[axis]) * 25 > limit + 1e-6
            for axis, limit in SLEW.items()
        ):
            raise ValueError(f"Timed reference exceeded slew limits at tick {tick}")
        previous = sample
        if tick % 2 == 0:
            frames.append(pose)
    return frames


def angular_error(xy):
    ray = np.linalg.solve(K, [*xy, 1.0])
    return math.degrees(math.atan2(np.linalg.norm(ray[:2]), ray[2]))
