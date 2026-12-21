"""Display the local mock Reachy's joint stream in a passive MuJoCo window."""
import json
import sys
from importlib.resources import files

import mujoco
import mujoco.viewer
import numpy as np
from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

from loopy.devices.health import RobotHealth, verify_mockup

FPS = 25
STATE_URL = (
    f"ws://127.0.0.1:8000/api/state/ws/full?frequency={FPS}"
    "&with_head_joints=true&with_antenna_positions=true&with_head_pose=false&with_body_yaw=false"
)


def set_display_targets(data, state):
    # The SDK model orders its actuators as body, Stewart 1–6, right and left
    # antennas. Its MuJoCo backend negates both antenna angles at the SDK boundary.
    data.ctrl[:7] = state["head_joints"]
    data.ctrl[7:] = -np.asarray(state["antennas_position"])


def main():
    with RobotHealth("127.0.0.1") as health:
        verify_mockup(health.get("/api/daemon/status"))

    scene = files("reachy_mini").joinpath("descriptions/reachy_mini/mjcf/scenes/empty.xml")
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    steps = max(1, round(1 / (FPS * model.opt.timestep)))

    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        with viewer.lock():
            viewer.cam.distance = 0.68
            viewer.cam.azimuth = 160
            viewer.cam.elevation = -15
            viewer.cam.lookat[:] = (0, 0, 0.14)
        with connect(STATE_URL, proxy=None, open_timeout=3, close_timeout=1) as stream:
            set_display_targets(data, json.loads(stream.recv(timeout=3)))
            # Start at the daemon's current pose, including a tucked or turned head.
            data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]] = data.ctrl
            mujoco.mj_forward(model, data)
            mujoco.mj_step(model, data, nstep=100)
            print("Showing the local simulator. Close the viewer window to exit.", flush=True)
            while viewer.is_running():
                set_display_targets(data, json.loads(stream.recv(timeout=3)))
                mujoco.mj_step(model, data, nstep=steps)
                viewer.sync()


if __name__ == "__main__":
    try:
        main()
    except (OSError, TimeoutError, RuntimeError, WebSocketException) as exc:
        sys.exit(f"Simulator viewer: {exc}. Start the daemon with scripts/loopy-sim daemon.")
