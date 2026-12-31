"""Replay historical nod or current expressions with one writer and telemetry.

Default is an offline preview. --apply-approved-test requires the user beside
the robot, hands clear, and approval for this run. Never enables/disables torque
or changes gains. Loads the exact old motion module without touching the shared
checkout. --expressions instead exercises the current expression controller.
No Live, media, face tracking, or credentials.
On failure outgoing targets stop; the last bounded target remains in the robot.
"""

import argparse
import asyncio
import dataclasses
import http.client
import importlib
import json
import math
import signal
import struct
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from websockets.asyncio.client import connect

if __package__:
    from .reachy_motor_readings import read_registers
else:
    from reachy_motor_readings import read_registers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from loopy.devices.devices import robot_locks, robot_owner  # noqa: E402

BASELINE = "7e9bddd74b3950ccf09807f8e83cc6c6ec05ef17"
HOST = IDENTITY = None
HEAD_IDS = tuple(range(11, 17))


def load_baseline():
    source = subprocess.check_output(
        ["git", "show", f"{BASELINE}:reachy_motion.py"], cwd=ROOT
    )
    module = types.ModuleType("reachy_historical_motion")
    sys.modules[module.__name__] = module
    exec(compile(source, f"{BASELINE}:reachy_motion.py", "exec"), module.__dict__)
    return module


def measured_pose(module, state):
    head = state["head_pose"]
    return module.Pose(
        *(math.degrees(head[k]) for k in ("roll", "pitch", "yaw")),
        math.degrees(state["body_yaw"]),
        *(math.degrees(v) for v in state["antennas_position"]),
        *(head[k] for k in ("x", "y", "z")),
    )


def errors(target, state):
    head = state["head_pose"]
    commanded = Rotation.from_euler(
        "xyz", [target.roll, target.pitch, target.yaw], degrees=True
    )
    actual = Rotation.from_euler("xyz", [head[k] for k in ("roll", "pitch", "yaw")])
    rotation = math.degrees((commanded.inv() * actual).magnitude())
    translation = np.linalg.norm(
        [getattr(target, k) - head[k] for k in ("x", "y", "z")]
    )
    return rotation, float(translation)


def validate_state(state):
    if state["control_mode"] != "enabled":
        raise RuntimeError("Torque mode is not enabled; no automatic recovery")
    head = state["head_pose"]
    values = [*head.values(), state["body_yaw"], *state["antennas_position"]]
    if not all(math.isfinite(v) for v in values):
        raise RuntimeError("Nonfinite robot state")
    if (
        abs(math.degrees(head["roll"])) > 15
        or not -20 < math.degrees(head["pitch"]) < 30
        or abs(math.degrees(head["yaw"])) > 25
        or max(abs(head[k]) for k in ("x", "y", "z")) > 0.025
    ):
        raise RuntimeError("Actual head is outside this upright-test envelope")


async def run(module, output, *, expressions=False):
    from reachy_mini import ReachyMini

    connection = http.client.HTTPConnection(HOST, 8000, timeout=2)
    http_lock = asyncio.Lock()
    started = time.monotonic()
    records = []
    phase = "preflight"
    motion = None
    tasks = []

    def record(kind, **values):
        row = dict(t=time.monotonic() - started, phase=phase, kind=kind, **values)
        output.write(json.dumps(row) + "\n")
        output.flush()
        records.append(row)

    def get_sync(path):
        connection.request("GET", path)
        response = connection.getresponse()
        body = response.read()
        if response.status != 200:
            raise RuntimeError(f"GET {path}: HTTP {response.status}")
        return json.loads(body)

    async def get(path):
        async with http_lock:
            request = asyncio.create_task(asyncio.to_thread(get_sync, path))
            try:
                return await asyncio.shield(request)
            except asyncio.CancelledError:
                # Finish the bounded HTTP read before releasing its connection.
                await request
                raise

    async def health():
        status = await get("/api/daemon/status")
        backend = status.get("backend_status") or {}
        if (
            status.get("hardware_id") != IDENTITY
            or status.get("state") != "running"
            or not backend.get("ready")
            or backend.get("error")
        ):
            raise RuntimeError("Robot identity/readiness failed")
        if await get("/api/apps/current-app-status") is not None:
            raise RuntimeError("A managed app is active")
        if await get("/api/move/running"):
            raise RuntimeError("A daemon move is active")

    async def motor_preflight(ws):
        for motor in HEAD_IDS:
            identity = await read_registers(ws, motor, 0, 7)
            gains = struct.unpack("<HHH", await read_registers(ws, motor, 80, 6))
            mode = await read_registers(ws, motor, 10, 2)
            flags = await read_registers(ws, motor, 64, 7)
            record(
                "motor_config",
                motor=motor,
                gains=gains,
                torque=flags[0],
                hardware_error=flags[6],
                mode=list(mode),
            )
            if (
                int.from_bytes(identity[:2], "little") != 1200
                or gains != (0, 0, 300)
                or mode[1] != 3
                or flags[0] != 1
                or flags[6] & 0x34
            ):
                raise RuntimeError(f"Motor {motor} differs from test preconditions")

    async def poses():
        while True:
            before = motion.pose
            sent_at = time.monotonic() - started
            state = await get("/api/state/full")
            validate_state(state)
            rotation, translation = errors(before, state)
            record(
                "pose",
                request_t=sent_at,
                actual=state["head_pose"],
                target=dataclasses.asdict(before),
                rotation_error_deg=rotation,
                translation_error_m=translation,
                ticks=motion.ticks,
            )
            allowance = 15.0
            if expressions:
                velocity = math.sqrt(
                    sum(getattr(motion.vel, k) ** 2 for k in ("roll", "pitch", "yaw"))
                )
                allowance += 0.08 * max(velocity, motion.omega_held)
            if rotation > allowance or translation > 0.025:
                raise RuntimeError("Tracking guard exceeded")
            await asyncio.sleep(0.05)

    async def motors(ws):
        sweep = 0
        while True:
            for motor in HEAD_IDS:
                sent_at = time.monotonic() - started
                values = await read_registers(ws, motor, 116, 31)
                goal = struct.unpack_from("<i", values, 0)[0]
                present = struct.unpack_from("<i", values, 16)[0]
                record(
                    "motor",
                    motor=motor,
                    request_t=sent_at,
                    goal_raw=goal,
                    present_raw=present,
                    error_deg=(goal - present) * 360 / 4096,
                    pwm=struct.unpack_from("<h", values, 8)[0],
                    current_mA=struct.unpack_from("<h", values, 10)[0],
                    voltage=struct.unpack_from("<H", values, 28)[0] / 10,
                    temperature=values[30],
                )
                if values[30] >= 50:
                    raise RuntimeError("Motor temperature guard")
                if sweep % 2 == 0:
                    flags = await read_registers(ws, motor, 64, 7)
                    if flags[0] != 1 or flags[6] & 0x34:
                        raise RuntimeError("Motor torque/fault guard")
            sweep += 1

    async def ownership():
        while True:
            await asyncio.sleep(1)
            await health()

    async def sequence():
        nonlocal phase
        phase = "settle"
        print("SETTLE: controller moving gently toward center", flush=True)
        await asyncio.sleep(3.1)
        state = await get("/api/state/full")
        validate_state(state)
        rotation, translation = errors(module.Pose(), state)
        record(
            "settled",
            actual=state["head_pose"],
            rotation_error_deg=rotation,
            translation_error_m=translation,
        )
        # This is comparability eligibility, not a reduced runtime watchdog.
        if rotation > 6 or translation > 0.010:
            raise RuntimeError("Not near baseline center; nod withheld")
        if expressions:
            for name in ("perk", "notice", "sulk", "startle"):
                phase = name
                result = motion.express(name, 1.0)
                record("expression", name=name, result=result)
                print("EXPRESSION", name, result, flush=True)
                await asyncio.sleep(4)
        else:
            phase = "nod"
            print("NOD: one historical 12-degree-capped, 1.6-second nod", flush=True)
            motion.submit("nod", 15)
            await asyncio.sleep(3)
        phase = "park"
        motion.clear()
        motion.parking = True
        await asyncio.sleep(2.5)

    current = asyncio.current_task()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, current.cancel)
    try:
        with robot_owner(*robot_locks(ROOT, IDENTITY)):
            async with asyncio.timeout(50 if expressions else 35):
                await health()
                state = await get("/api/state/full")
                validate_state(state)
                record(
                    "initial",
                    state=state,
                    baseline=None if expressions else BASELINE,
                    controller="current expression" if expressions else "historical",
                )
                async with connect(
                    f"ws://{HOST}:8000/api/move/ws/raw/write",
                    proxy=None,
                    open_timeout=3,
                    close_timeout=2,
                ) as ws:
                    await motor_preflight(ws)
                    # Same network SDK policy and writer as the historical test.
                    with ReachyMini(
                        host=HOST,
                        connection_mode="network",
                        spawn_daemon=False,
                        media_backend="no_media",
                        log_level="WARNING",
                        timeout=3,
                    ) as mini:
                        state = await get("/api/state/full")
                        validate_state(state)
                        await health()
                        motion = module.Motion(
                            measured_pose(module, state), track=False
                        )
                        motion.settle_until = time.monotonic() + 3
                        tasks = [
                            asyncio.create_task(fn)
                            for fn in (
                                motion.run(mini),
                                poses(),
                                motors(ws),
                                ownership(),
                                sequence(),
                            )
                        ]
                        try:
                            done, _ = await asyncio.wait(
                                tasks, return_when=asyncio.FIRST_COMPLETED
                            )
                            for task in done:
                                task.result()
                            if tasks[-1] not in done:
                                raise RuntimeError("A monitor or writer stopped early")
                            print("SEQUENCE_COMPLETE", flush=True)
                        finally:
                            motion.enabled = False
                            for task in tasks:
                                task.cancel()
                            await asyncio.gather(*tasks, return_exceptions=True)
                phase = "final"
                # A canceled serial read may leave a late reply on the old WS.
                async with connect(
                    f"ws://{HOST}:8000/api/move/ws/raw/write",
                    proxy=None,
                    open_timeout=3,
                    close_timeout=2,
                ) as final_ws:
                    await motor_preflight(final_ws)
                # SDK teardown and register verification can outlast the HTTP
                # server's keep-alive timeout. Reconnect for the final reads.
                connection.close()
                await health()
                record("final", state=await get("/api/state/full"))
    except BaseException as exc:
        record("stop", error=type(exc).__name__, reason=str(exc))
        raise
    finally:
        connection.close()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(sig)
        selected = [r for r in records if r["kind"] == "pose" and r["phase"] == "nod"]
        if selected:
            pitches = [math.degrees(r["actual"]["pitch"]) for r in selected]
            print(
                "MEASURED_NOD",
                json.dumps(
                    dict(
                        min_pitch=min(pitches),
                        max_pitch=max(pitches),
                        span=max(pitches) - min(pitches),
                        max_rotation_error=max(
                            r["rotation_error_deg"] for r in selected
                        ),
                        samples=len(selected),
                    )
                ),
                flush=True,
            )


def main():
    global HOST, IDENTITY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply-approved-test", action="store_true")
    parser.add_argument("--host", help="Network address of the robot for an approved test")
    parser.add_argument("--expected-id", help="Hardware ID to verify before movement")
    parser.add_argument(
        "--expressions",
        action="store_true",
        help="Current perk/notice/sulk/startle sequence; no media",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    module = load_baseline()
    if args.expressions:
        sys.path.insert(0, str(ROOT / "src"))
        module = importlib.import_module("loopy.motion.motion")
    if not args.apply_approved_test:
        if args.expressions:
            print(
                "OFFLINE PREVIEW: current controller, perk/notice/sulk/startle, 4s each."
            )
            print(
                "3.1s center settle + 2.5s park. One writer, normal velocity-aware guard."
            )
            print(
                "Requires enabled upright robot and P300. No media or torque changes."
            )
            return
        print(f"OFFLINE PREVIEW: exact Motion from {BASELINE}")
        print("Requires enabled upright robot; verifies P300; never torque-cycles.")
        print("3.1s center settle; require <=6deg/10mm error; one capped12deg nod;")
        print("3s observation; 2.5s park. One writer, 15deg runtime tracking guard.")
        return
    if not args.host or not args.expected_id or args.expected_id == "configure-your-reachy":
        parser.error("an approved test requires --host and --expected-id")
    HOST, IDENTITY = args.host, args.expected_id
    if args.output is None:
        parser.error("--output is required to retain diagnostic evidence")
    with args.output.open("x") as output:
        asyncio.run(run(module, output, expressions=args.expressions))


if __name__ == "__main__":
    main()
