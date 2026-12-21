"""Regression checks for simulator camera pose, calibration, and frame provenance."""

import asyncio
import contextlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from reachy_mini.utils import create_head_pose

from loopy.contracts.observations import ObservationHub
from loopy.devices.devices import camera_capture
from loopy.devices.sim_room import HEIGHT, WIDTH, SimRoomCamera
from loopy.runtime.arguments import parser, validate_args


def test_sim_room_enables_moving_camera_tracking_only_in_simulator():
    argv = [
        "--sim-room",
        "room.json",
        "--er-only",
        "--er-track",
        "on",
        "--er-paid-tier",
    ]
    with pytest.raises(ValueError, match="requires --mode simulator"):
        validate_args(parser().parse_args(argv))
    args = parser().parse_args(["--mode", "simulator", *argv])
    validate_args(args)
    assert not args.no_face_tracking
    assert args.sim_room == Path("room.json")


async def test_room_frame_and_pose_share_the_measured_optical_transform(tmp_path):
    (tmp_path / "refined.spz").touch()
    base = create_head_pose(x=0.3, y=-0.5, yaw=28)
    (tmp_path / "room.json").write_text(
        json.dumps(
            {
                "splat": "refined.spz",
                "world_from_neutral_head": base.tolist(),
            }
        )
    )
    head = create_head_pose(x=0.01, roll=5, pitch=-8, yaw=18)
    mini = SimpleNamespace(
        get_current_head_pose=lambda: head,
        get_current_joint_positions=lambda: ([np.deg2rad(12)] * 7, [0, 0]),
    )
    camera = SimRoomCamera(tmp_path, mini)
    recorded = []
    output = asyncio.StreamReader()
    frame = np.full((HEIGHT, WIDTH, 4), 255, dtype=np.uint8)
    png = cv2.imencode(".png", frame)[1].tobytes()

    def render(request):
        recorded.append(json.loads(request))
        output.feed_data(len(png).to_bytes(4, "big") + png)

    camera.process = SimpleNamespace(
        stdin=SimpleNamespace(write=render, drain=lambda: asyncio.sleep(0)),
        stdout=output,
    )
    hub = ObservationHub()
    task = asyncio.create_task(
        camera_capture(None, hub, None, room_camera=camera, fps=1)
    )
    try:
        async with asyncio.timeout(3):
            while hub.latest_video is None:
                await asyncio.sleep(0.01)
        video = hub.latest_video
        assert video.source_size == (WIDTH, HEIGHT)
        assert video.captured_at == video.pose.sampled_at
        assert video.pose.provenance == "exposure_synchronized"
        assert np.allclose(video.pose.values[:4], [5, -8, 18, 12])
        assert np.allclose(
            recorded[0]["matrix"],
            base @ head @ camera.calibration.T_head_cam @ np.diag([1, -1, -1, 1]),
        )
        assert np.allclose(recorded[0]["k"], camera.calibration.K)
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


def test_standalone_splat_and_shared_placement(tmp_path):
    splat = tmp_path / "draft.spz"
    splat.touch()
    camera = SimRoomCamera(splat, None)
    assert np.allclose(camera.world_from_head_base @ camera.head_from_camera, np.eye(4))

    placement = create_head_pose(x=0.5, yaw=20)
    (tmp_path / "room.json").write_text(
        json.dumps(
            {
                "splat": "refined.spz",
                "world_from_neutral_head": placement.tolist(),
            }
        )
    )
    camera = SimRoomCamera(splat, None)
    assert camera.splat == splat
    assert np.allclose(camera.world_from_head_base, placement)


def test_tabletop_cars_repeat_on_the_exposure_clock(tmp_path):
    from loopy.devices.sim_room import TabletopCars

    config = tmp_path / "cars.json"
    car = {"rgb": [48, 92, 135], "keyframes": [[0, 0.6, 0.2], [1, 0.6, 0.4], [2, 0.6, 0.2]]}
    scenario = {"period_s": 2, "table_z_m": -0.15, "cars": [car]}
    config.write_text(json.dumps(scenario))
    toys = TabletopCars(config)
    np.testing.assert_allclose(toys.sample(0.5)[0]["xyz"], [0.6, 0.3, -0.15])
    assert toys.sample(2.5) == toys.sample(0.5)
    car["keyframes"][-1][-1] = 0.0
    config.write_text(json.dumps(scenario))
    with pytest.raises(ValueError, match="car path"):
        TabletopCars(config)
    with pytest.raises(ValueError, match="requires --sim-room"):
        validate_args(parser().parse_args(["--mode", "simulator", "--sim-room-toys", str(config)]))
