"""On-demand views of a local SPZ room, rendered at the mockup's measured head pose."""

from __future__ import annotations

import asyncio
import contextlib
import json
import struct
import time
from dataclasses import astuple
from pathlib import Path

import cv2
import numpy as np
from reachy_mini.media.camera_constants import (
    CameraResolution,
    ReachyMiniWirelessCamSpecs,
)
from reachy_mini.media.camera_utils import scale_intrinsics
from reachy_mini.vision.look_at import default_head_to_camera_transform

from loopy.contracts.observations import PoseObservation
from loopy.motion.motion import pose_from_measurement
from loopy.paths import CHECKOUT_ROOT
from loopy.perception.fusion import Calibration

VIEWER = CHECKOUT_ROOT / "research/camera-replay/atlas-view"
WIDTH, HEIGHT = 640, 360


class TabletopCars:
    """Sample world-anchored toy positions on the camera's exposure clock."""

    def __init__(self, path: Path):
        spec = json.loads(path.expanduser().read_text())
        self.period = float(spec["period_s"])
        self.table_z = float(spec["table_z_m"])
        if not (np.isfinite(self.period) and self.period > 0 and np.isfinite(self.table_z)):
            raise ValueError("invalid tabletop scenario clock or height")
        self.cars = []
        for car in spec["cars"]:
            frames = np.asarray(car["keyframes"], dtype=float)
            color = car["rgb"]
            if (frames.ndim != 2 or frames.shape[1] != 3 or len(frames) < 2
                or not np.isfinite(frames).all() or np.any(np.diff(frames[:, 0]) <= 0)
                or frames[0, 0] != 0 or frames[-1, 0] != self.period
                or not np.array_equal(frames[0, 1:], frames[-1, 1:])
                or len(color) != 3 or not all(type(c) is int and 0 <= c <= 255 for c in color)):
                raise ValueError("invalid repeating car path or RGB color")
            self.cars.append((color, frames))
        if not self.cars:
            raise ValueError("empty tabletop scenario")

    def sample(self, elapsed):
        phase = elapsed % self.period
        result = []
        for color, frames in self.cars:
            i = int(np.searchsorted(frames[:, 0], phase, side="right"))
            a, b = frames[i - 1], frames[i]
            u = (1 - np.cos(np.pi * (phase - a[0]) / (b[0] - a[0]))) / 2
            x, y = a[1:] + u * (b[1:] - a[1:])
            result.append({"xyz": [x, y, self.table_z], "rgb": color})
        return result


class SimRoomCamera:
    def __init__(self, path: Path, mini, *, toys: Path | None = None):
        path = path.expanduser().resolve()
        explicit_splat = path.suffix.lower() == ".spz"
        if explicit_splat:
            manifest = path.with_name("room.json")
        else:
            manifest = path / "room.json" if path.is_dir() else path
        self.mini = mini
        self.toys = TabletopCars(toys) if toys else None
        self.toy_start = None
        mount = default_head_to_camera_transform()
        # The SDK camera is right/down/forward; Spark uses right/up/back.
        self.head_from_camera = mount @ np.diag([1, -1, -1, 1])
        if manifest.exists():
            data = json.loads(manifest.read_text())
            self.splat = path if explicit_splat else manifest.parent / data["splat"]
            self.world_from_head_base = np.asarray(
                data["world_from_neutral_head"], dtype=float
            )
        elif explicit_splat:
            self.splat = path
            # Standalone SPZ convention: neutral optical center at world origin facing -Z.
            self.world_from_head_base = np.linalg.inv(self.head_from_camera)
        else:
            raise ValueError(f"Simulator room manifest missing: {manifest}")
        if not self.splat.is_file() or self.splat.suffix.lower() != ".spz":
            raise ValueError(f"Simulator room requires a local SPZ file: {self.splat}")
        base = self.world_from_head_base
        if (
            base.shape != (4, 4)
            or not np.isfinite(base).all()
            or not np.allclose(base[3], [0, 0, 0, 1])
            or not np.allclose(base[:3, :3].T @ base[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(base[:3, :3]), 1)
        ):
            raise ValueError(
                "world_from_neutral_head must be a rigid camera placement in metres"
            )
        k = scale_intrinsics(
            ReachyMiniWirelessCamSpecs().K,
            (3840, 2592),
            (WIDTH, HEIGHT),
            CameraResolution.R1280x720at30fps.value[3],
        )
        self.calibration = Calibration(k, None, WIDTH, HEIGHT, mount, source="sim_room")
        self.process = None

    async def start(self):
        if not (VIEWER / "node_modules/@sparkjsdev/spark").is_dir():
            raise RuntimeError(
                "Install the room renderer with scripts/loopy-sim setup-room"
            )
        self.process = await asyncio.create_subprocess_exec(
            "node",
            str(VIEWER / "render.mjs"),
            str(self.splat),
            "live",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            async with asyncio.timeout(45):
                if await self.process.stdout.readline() != b"READY\n":
                    raise RuntimeError("Simulator room renderer failed to load the SPZ")
        except BaseException:
            await self.close()
            raise

    async def close(self):
        process, self.process = self.process, None
        if process is None:
            return
        process.stdin.close()
        try:
            async with asyncio.timeout(3):
                # Drain a pending frame before waiting for the worker to exit.
                await process.communicate()
        except (TimeoutError, BrokenPipeError, ConnectionResetError):
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
            await process.wait()

    async def read(self):
        # SDK getters copy the latest local websocket telemetry. Head yaw already
        # includes the body's rotation. Applying it again would double a coordinated turn.
        if self.process is None:
            await self.start()
        head = self.mini.get_current_head_pose()
        joints, antennas = self.mini.get_current_joint_positions()
        sampled = time.monotonic()
        pose = pose_from_measurement(
            head, {"body_yaw": joints[0], "antennas_position": list(antennas)}
        )
        view = {
            "w": WIDTH,
            "h": HEIGHT,
            "k": self.calibration.K.tolist(),
            "matrix": (
                self.world_from_head_base @ head @ self.head_from_camera
            ).tolist(),
        }
        process = self.process
        if self.toys:
            if self.toy_start is None:
                self.toy_start = sampled
            view.update(
                toy_frame=self.world_from_head_base.tolist(),
                cars=self.toys.sample(sampled - self.toy_start),
            )
        try:
            async with asyncio.timeout(3):
                process.stdin.write(json.dumps(view, allow_nan=False).encode() + b"\n")
                await process.stdin.drain()
                (size,) = struct.unpack(">I", await process.stdout.readexactly(4))
                if not 0 < size <= WIDTH * HEIGHT * 5:
                    raise ValueError("Invalid simulator frame length")
                png = await process.stdout.readexactly(size)
            frame = await asyncio.to_thread(_decode_frame, png)
        except BaseException:
            await self.close()
            raise
        return frame, PoseObservation(astuple(pose), sampled, "exposure_synchronized")


def _decode_frame(png: bytes):
    rgba = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    if rgba is None or rgba.shape != (HEIGHT, WIDTH, 4):
        raise ValueError("Invalid simulator frame")
    return np.where(rgba[:, :, 3:] >= 128, rgba[:, :, :3], np.uint8(0))
