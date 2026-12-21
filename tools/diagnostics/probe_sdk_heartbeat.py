"""Reproduce robot link loss against a localhost-only fake robot.

Uses the installed SDK client (its real one-second state heartbeat), the real
app supervisor, motor writer, health watch and motion recovery. Never connects
to Reachy, loads credentials, starts media, or opens a cloud session.

Scenarios (``--scenario``):
  latch      the 2026-09-27 reproduction: a state pause latches motion off
             (``--unguarded`` reproduces the former fatal path)
  blip       a ~3 s state pause: latch, then verified recovery from the measured
             pose on the same socket; motor writes resume, never the old target
  reconnect  the server drops the SDK socket: the recovery replaces the client,
             re-verifies the same hardware id and pose, then resumes
  outage     robot unreachable past the grace (--robot-outage wait): cloud
             closed, wake paused with a reason, polling; the SDK socket dies;
             the robot returns: wake re-armed, SDK reconnected, motion resumed
  all        every scenario above except latch
"""

import argparse
import asyncio
import json
import math
import sys
import threading
import time
import urllib.error
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402
from reachy_mini.io.protocol import (  # noqa: E402
    DaemonStatus,
    HeadPoseMsg,
    JointPositionsMsg,
    SetFullTargetCmd,
)
from reachy_mini.io.ws_client import WSClient  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from websockets.sync.server import serve as websocket_server  # noqa: E402

from loopy.motion.motion import Motion  # noqa: E402
from loopy.runtime.app import (  # noqa: E402
    health_snapshot,
    health_watch,
    motor_writer,
    serve,
)
from loopy.runtime.host import LoopyHost  # noqa: E402
from loopy.runtime.link import (  # noqa: E402
    MotionRecovery,
    OutagePolicy,
    RecoveryConfig,
    SdkLink,
)

HARDWARE_ID = "fake-probe-robot"
# The fake robot rests away from the writer's initial command (the origin), so
# a replayed stale target is distinguishable from a re-seeded measured one.
MEASURED = {"roll": 0.0, "pitch": math.radians(6.0), "yaw": math.radians(-3.0),
            "x": -0.01, "y": 0.0, "z": -0.02}
ANTENNAS = [math.radians(-20.0), math.radians(20.0)]


def wait_until(predicate, seconds=5):
    end = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() >= end:
            raise TimeoutError("Offline probe condition was not reached")
        time.sleep(.01)


async def until(predicate, seconds=15):
    async with asyncio.timeout(seconds):
        while not predicate():
            await asyncio.sleep(.01)


def head_matrix(head=MEASURED):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("xyz", [head["roll"], head["pitch"], head["yaw"]]).as_matrix()
    matrix[:3, 3] = [head["x"], head["y"], head["z"]]
    return matrix


class FakeRobot:
    """Loopback daemon stand-in: 50 Hz state, 1 Hz status, recorded commands."""

    def __init__(self):
        self.paused, self.down, self.stop = threading.Event(), threading.Event(), threading.Event()
        self.commands, self.connections, self.lock = [], [], threading.Lock()
        self.accepted = 0
        self.joints = JointPositionsMsg(head_joint_positions=[0.0] * 7,
                                        antennas_joint_positions=ANTENNAS).model_dump_json()
        self.pose = HeadPoseMsg(head_pose=head_matrix().tolist()).model_dump_json()
        self.status = DaemonStatus(robot_name="reachy_mini", state="running", wireless_version=True,
                                   desktop_app_daemon=False, simulation_enabled=False,
                                   mockup_sim_enabled=False, hardware_id=HARDWARE_ID,
                                   backend_status={"ready": True, "motor_control_mode": "enabled",
                                                   "last_alive": None, "control_loop_stats": {}}
                                   ).model_dump_json()

    def handler(self, ws):
        if self.down.is_set():
            ws.close()
            return
        with self.lock:
            self.connections.append(ws)
            self.accepted += 1

        def receive():
            try:
                for raw in ws:
                    message = json.loads(raw)
                    if message.get("type") == "set_full_target":
                        self.commands.append((time.monotonic(), message))
            except Exception:
                pass

        threading.Thread(target=receive, daemon=True).start()
        ticks = 0
        try:
            while not self.stop.wait(.02):
                if self.down.is_set():
                    break
                if not self.paused.is_set():
                    ws.send(self.joints)
                    ws.send(self.pose)
                    ticks += 1
                    if ticks % 50 == 1:
                        ws.send(self.status)
        except Exception:
            pass
        finally:
            ws.close()

    def drop(self):
        """Server-side close of every SDK socket (as a keepalive timeout would)."""
        with self.lock:
            connections, self.connections = self.connections, []
        for ws in connections:
            try:
                ws.close()
            except Exception:
                pass


class FakeHealth:
    """In-memory daemon HTTP answers; ``down`` makes every read unreachable."""

    def __init__(self):
        self.down = False
        self.reads = 0

    def get(self, path):
        self.reads += 1
        if self.down:
            raise urllib.error.URLError("unreachable")
        if path == "/api/daemon/status":
            return {"hardware_id": HARDWARE_ID, "state": "running", "backend_status": {"ready": True}}
        if path == "/api/apps/current-app-status":
            return None
        return {"control_mode": "enabled", "head_pose": dict(MEASURED), "antennas_position": list(ANTENNAS),
                "body_yaw": 0.0}


class ProbeMini:
    """The two SDK calls the writer and recovery use, over a swappable client."""

    def __init__(self, client):
        self.client = client
        self.attempts = []

    def set_target(self, *, head, antennas, body_yaw):
        self.attempts.append(time.monotonic())
        # This command can only reach the fake loopback server.
        self.client.send_command(SetFullTargetCmd(head=head.flatten().tolist(), antennas=list(antennas),
                                                  body_yaw=body_yaw))

    def get_current_head_pose(self):
        return self.client.get_current_head_pose()


class ProbeAudio:
    """No devices: a microphone clock the probe advances, and flush counters."""

    def __init__(self):
        self.effect_permitted = self.capture_listener = None
        self.has_pending_speech = False
        self.clear_pending = False
        self.last_capture = time.monotonic()
        self.flushes = 0

    def request_interrupt(self):
        self.flushes += 1

    async def interrupt(self):
        self.request_interrupt()

    def revoke_invalid_effects(self):
        pass

    async def finish_flush(self):
        pass

    def stats(self):
        return {}


class SilentDetector:
    def feed(self, samples):
        return None

    def reset(self):
        pass


def pose_error_deg(message):
    """Head orientation of a recorded command against the measured fake pose."""
    matrix = np.array(message["head"]).reshape(4, 4)
    ours = Rotation.from_matrix(head_matrix()[:3, :3])
    return float(np.degrees((ours.inv() * Rotation.from_matrix(matrix[:3, :3])).magnitude()))


class Rig:
    """One fake robot, real SDK client and a real asleep LoopyHost around them."""

    def __init__(self):
        self.robot, self.health = FakeRobot(), FakeHealth()
        self.server = websocket_server(self.robot.handler, "127.0.0.1", 0)
        self.worker = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.clients = []
        self.mic_on = True

    def __enter__(self):
        self.worker.start()
        self.port = self.server.socket.getsockname()[1]
        client = WSClient("127.0.0.1", self.port)
        client.wait_for_connection()
        wait_until(client._check_alive_evt.is_set)
        self.clients.append(client)
        self.mini = ProbeMini(client)
        # The writer starts from its own last command (the origin), not the
        # robot's measured rest pose, as after any latched trajectory.
        self.motion = Motion(track=False)

        def no_cloud(_host):
            raise RuntimeError("The probe never opens a cloud session")

        self.audio = ProbeAudio()
        self.host = LoopyHost(self.audio, self.motion, no_cloud, detector=SilentDetector())
        self.link = SdkLink(self.mini, host="127.0.0.1", port=self.port, expected_id=HARDWARE_ID)
        self.recovery = MotionRecovery(self.host, self.link, lambda: health_snapshot(self.health, HARDWARE_ID),
                                       config=RecoveryConfig(interval_s=.25, settle_s=2.5))
        self.host.motion_recovery = self.recovery
        return self

    def __exit__(self, *_):
        self.robot.stop.set()
        for client in {*self.clients, self.mini.client}:
            client.disconnect()
        self.server.shutdown()
        self.worker.join(timeout=3)

    async def microphone(self):
        """Stands in for the robot microphone: fresh while the robot is present."""
        sequence = 0
        while True:
            await asyncio.sleep(.02)
            if self.mic_on:
                self.audio.last_capture = time.monotonic()
                sequence += 1
                self.host.ingest_audio(np.zeros(320, dtype="<i2").tobytes(),
                                       captured_at=self.audio.last_capture, sequence=sequence)

    def services(self, outage=None):
        return {"microphone": self.microphone,
                "motor-writer": lambda: motor_writer(self.host, self.mini, recovery=self.recovery),
                "robot-health": lambda: health_watch(self.host, self.health, HARDWARE_ID, interval=.5,
                                                     outage=outage),
                "motion-recovery": self.recovery.run}

    def facts(self):
        status = self.host.status()
        return {"state": status["state"], "motion_enabled": self.motion.enabled,
                "motion_fault": status["motion_fault"], "robot_link": status["robot_link"]["state"],
                "link_waiting_for": status["robot_link"]["waiting_for"],
                "wake_listening": status["wake"]["listening"], "wake_paused": status["wake"]["paused"],
                "recovery": status["motion_recovery"]["state"],
                "recovery_reason": status["motion_recovery"]["reason"], "body": status["body"]["state"],
                "sdk": self.link.transport()}


async def run_host(rig, scenario, *, outage=None):
    stop = asyncio.Event()

    async def nothing():
        return None

    side = SimpleNamespace(start=nothing, close=nothing)
    task = asyncio.create_task(serve(rig.host, side, rig.services(outage), stop=stop))
    result = {}
    try:
        await until(lambda: rig.host.wake.status()["listening"] and rig.mini.attempts)
        result = await scenario(rig, task)
    finally:
        stop.set()
        try:
            await task
        except RuntimeError as exc:
            result["supervisor_error"] = str(exc)
    return result


def first_command_after(rig, moment):
    return next(message for at, message in rig.robot.commands if at >= moment)


async def blip(rig, task):
    result = {"before": rig.facts(),
              "initial_command_vs_measured_deg": round(pose_error_deg(rig.robot.commands[0][1]), 3)}
    paused = time.monotonic()
    rig.robot.paused.set()
    await until(lambda: rig.host.motion_fault == "sdk_connection_lost")
    latched = time.monotonic()
    result["latched"] = rig.facts()
    await asyncio.sleep(max(0, 3.0 - (latched - paused)))
    rig.robot.paused.clear()
    resumed = time.monotonic()
    await until(lambda: rig.motion.enabled)
    recovered = rig.recovery.last_recovered_at  # Same monotonic clock as the attempts.
    await until(lambda: any(at >= recovered for at, _ in rig.robot.commands[-5:]))
    result.update(recovered=rig.facts(), pause_s=round(resumed - paused, 2),
                  pause_to_latch_s=round(latched - paused, 2),
                  stream_resumed_to_motion_s=round(recovered - resumed, 2),
                  write_attempts_while_latched=len([t for t in rig.mini.attempts if latched < t < recovered]),
                  first_command_vs_measured_deg=round(pose_error_deg(first_command_after(rig, recovered)), 3),
                  host_running=not task.done(), recovery=rig.recovery.status())
    return result


async def reconnect(rig, task):
    result = {"before": rig.facts()}
    old = rig.mini.client
    dropped = time.monotonic()
    rig.robot.drop()
    await until(lambda: rig.host.motion_fault == "sdk_connection_lost")
    result["latched"] = rig.facts()
    await until(lambda: rig.motion.enabled, seconds=20)
    recovered = rig.recovery.last_recovered_at
    await until(lambda: any(at >= recovered for at, _ in rig.robot.commands[-5:]))
    result.update(recovered=rig.facts(), drop_to_motion_s=round(recovered - dropped, 2),
                  client_replaced=rig.mini.client is not old, server_connections=rig.robot.accepted,
                  first_command_vs_measured_deg=round(pose_error_deg(first_command_after(rig, recovered)), 3),
                  host_running=not task.done(), recovery=rig.recovery.status())
    return result


async def outage(rig, task):
    timeline = [("start", rig.facts())]
    rig.health.down, rig.mic_on = True, False
    rig.robot.paused.set()
    began = time.monotonic()
    await until(lambda: rig.host.robot_unavailable is not None)
    timeline.append((f"unavailable +{time.monotonic() - began:.1f}s", rig.facts()))
    refused = rig.host.command({"id": "wake-while-out", "command": "wake",
                                "expected_epoch": rig.host.runtime.snapshot.scope.epoch})
    rig.robot.down.set()
    rig.robot.drop()  # A minutes-long outage outlives the SDK socket's keepalive.
    await until(lambda: rig.link.dead())
    await asyncio.sleep(2)
    timeline.append((f"socket gone +{time.monotonic() - began:.1f}s", rig.facts()))
    rig.robot.down.clear()
    rig.robot.paused.clear()
    rig.health.down, rig.mic_on = False, True
    returned = time.monotonic()
    await until(lambda: rig.host.robot_unavailable is None)
    timeline.append((f"wake re-armed +{time.monotonic() - returned:.1f}s after return", rig.facts()))
    await until(lambda: rig.motion.enabled, seconds=25)
    recovered = rig.recovery.last_recovered_at
    timeline.append((f"motion resumed +{recovered - returned:.1f}s after return", rig.facts()))
    await until(lambda: any(at >= recovered for at, _ in rig.robot.commands[-5:]))
    return {"timeline": timeline, "wake_refused_while_unavailable": refused,
            "first_command_vs_measured_deg": round(pose_error_deg(first_command_after(rig, recovered)), 3),
            "host_running": not task.done(), "recovery": rig.recovery.status(),
            "server_connections": rig.robot.accepted}


def latch(unguarded):
    """The original reproduction, unchanged in substance (guarded by default)."""
    pause, stop = threading.Event(), threading.Event()
    joints = JointPositionsMsg(head_joint_positions=[0.0] * 7,
                               antennas_joint_positions=[0.0] * 2).model_dump_json()
    pose = HeadPoseMsg(head_pose=np.eye(4).tolist()).model_dump_json()

    def fake_robot(ws):
        while not stop.wait(.02):
            if not pause.is_set():
                ws.send(joints)
                ws.send(pose)

    events = []
    with websocket_server(fake_robot, "127.0.0.1", 0) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        client = WSClient("127.0.0.1", server.socket.getsockname()[1])
        try:
            client.wait_for_connection()
            wait_until(client._check_alive_evt.is_set)
            pause.set()
            wait_until(lambda: not client._is_alive)
            result = {"sdk_alive_after_pause": client._is_alive,
                      "socket_state_after_pause": client._ws.state.name}

            async def record(name):
                events.append(name)

            motion = Motion(track=False)
            host = SimpleNamespace(motion=motion, maintenance_task=None, motion_recovery=None,
                                   audio=SimpleNamespace(stats=lambda: {}),
                                   runtime=SimpleNamespace(snapshot=SimpleNamespace(state="asleep")),
                                   motion_fault=None,
                                   start=lambda: record("host_started"),
                                   close=lambda: record("host_closed"),
                                   fail_local=lambda reason: events.append(reason))
            host.withdraw_motion = lambda diagnostics: LoopyHost.withdraw_motion(host, diagnostics)
            side = SimpleNamespace(start=lambda: record("socket_started"),
                                   close=lambda: record("socket_closed"))
            attempts = []

            def set_target(**kw):
                attempts.append(time.monotonic())
                client.send_command(SetFullTargetCmd(body_yaw=kw["body_yaw"]))
            mini = SimpleNamespace(client=client, set_target=set_target)

            async def exercise():
                operator_stop = asyncio.Event()
                factory = (lambda: motion.run(mini)) if unguarded else (lambda: motor_writer(host, mini))
                task = asyncio.create_task(serve(host, side, {"motor-writer": factory}, stop=operator_stop))
                try:
                    await asyncio.sleep(.1)
                    result["host_running_after_loss"] = not task.done()
                    pause.clear()
                    await asyncio.to_thread(wait_until, lambda: client._is_alive)
                    result["host_running_after_transport_recovery"] = not task.done()
                    result["events_before_operator_stop"] = list(events)
                    result["motor_write_attempts"] = len(attempts)
                finally:
                    operator_stop.set()
                    try:
                        await task
                    except RuntimeError as exc:
                        result["supervisor_error"] = str(exc)
            asyncio.run(exercise())
            result["cleanup_events"] = events
            pause.clear()
            wait_until(lambda: client._is_alive)
            result["same_socket_recovers"] = client._ws.state.name == "OPEN"
            result["sdk_alive_after_resume"] = client._is_alive
            result["app_motion_disabled_after_failure"] = not motion.enabled
            return result
        finally:
            stop.set()
            client.disconnect()
            server.shutdown()
            worker.join(timeout=3)


async def scenario(name):
    """One scenario on a fresh rig; importable by the offline tests."""
    with Rig() as rig:
        if name == "blip":
            return await run_host(rig, blip)
        if name == "reconnect":
            return await run_host(rig, reconnect)
        if name == "outage":
            return await run_host(rig, outage, outage=OutagePolicy(grace_s=2, poll_s=.5, mic_return_s=10))
        raise ValueError(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", choices=("latch", "blip", "reconnect", "outage", "all"), default="latch")
    parser.add_argument("--unguarded", action="store_true", help="latch: reproduce the former fatal path")
    args = parser.parse_args()
    if args.scenario == "latch":
        print(json.dumps(latch(args.unguarded), indent=2))
        return
    names = ("blip", "reconnect", "outage") if args.scenario == "all" else (args.scenario,)
    print(json.dumps({name: asyncio.run(scenario(name)) for name in names}, indent=2, default=str))


if __name__ == "__main__":
    main()
