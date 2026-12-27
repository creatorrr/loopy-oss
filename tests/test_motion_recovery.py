"""Verified motion recovery and the robot-unavailable state, without devices.

Real LoopyHost, Supervisor, RuntimeOutputs, Motion and health watch; fake SDK
link, daemon reads and audio. The localhost real-SDK reproductions live in
test_motor_transport.py (tools/diagnostics/probe_sdk_heartbeat.py).
"""
import asyncio
import math
import threading
import time
import urllib.error
from collections import deque
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import loopy.runtime.app as loopy_app
from loopy.devices.audio import AudioBridge
from loopy.motion.body import BodyState, Pose
from loopy.motion.motion import Motion, pose_from_measurement
from loopy.runtime.link import (
    MotionRecovery,
    OutagePolicy,
    RecoveryConfig,
    SdkLink,
    verify_measurement,
)
from loopy.runtime.runtime import State
from tests.test_loopy_host import rig, until, wake
from tests.test_wake import Detector

HEAD = {"roll": 0.0, "pitch": math.radians(8.0), "yaw": math.radians(-5.0), "x": -0.01, "y": 0.0, "z": -0.02}
ANTENNAS = [math.radians(-20.0), math.radians(20.0)]


def matrix(head=HEAD):
    out = np.eye(4)
    out[:3, :3] = Rotation.from_euler("xyz", [head["roll"], head["pitch"], head["yaw"]]).as_matrix()
    out[:3, 3] = [head["x"], head["y"], head["z"]]
    return out


def daemon_state(**changes):
    return {"control_mode": "enabled", "head_pose": dict(HEAD), "antennas_position": list(ANTENNAS),
            "body_yaw": .1, **changes}


MEASURED = pose_from_measurement(matrix(), daemon_state())


class FakeSdk:
    """Stands in for SdkLink: transport facts, freshness, pose and reconnection."""

    def __init__(self):
        self.alive, self.fresh, self.is_dead = True, True, False
        self.matrices = [matrix()]
        self.sdk_antennas = None
        self.connects, self.connect_error = 0, None
        self.old = SimpleNamespace(disconnected=False)
        self.old.disconnect = lambda: setattr(self.old, "disconnected", True)
        self.mini = SimpleNamespace(client=self.old)
        self.fresh_checks = 0

    def transport(self):
        return {"sdk_alive": self.alive, "socket_state": "CLOSED" if self.is_dead else "OPEN",
                "close_code": None, "receiver_alive": not self.is_dead}

    def dead(self):
        return self.is_dead

    def stream_fresh(self, window_s, max_gap_s, *, still):
        self.fresh_checks += 1
        return self.fresh and still()

    def head_matrix(self):
        return self.matrices.pop(0) if len(self.matrices) > 1 else self.matrices[0]

    def antennas(self):
        return self.sdk_antennas

    def connect(self):
        self.connects += 1
        if self.connect_error is not None:
            raise self.connect_error
        return SimpleNamespace(disconnect=lambda: None, name="new")

    def install(self, client):
        old, self.mini.client = self.mini.client, client
        self.is_dead = False
        return old


class Reads:
    def __init__(self, state=None):
        self.state = state or daemon_state()
        self.error = None
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.state


FAST = RecoveryConfig(interval_s=.01, settle_s=0.0)


def latch(host):
    """What the motor writer's transport guard does on a lost SDK heartbeat."""
    host.withdraw_motion({"exception_type": "ConnectionError"})
    host.motion_recovery.note_fault()


def recovery_for(host, sdk=None, reads=None, config=FAST, clock=time.monotonic):
    recovery = MotionRecovery(host, sdk or FakeSdk(), reads or Reads(), config=config, clock=clock)
    host.motion_recovery = recovery
    return recovery


def assert_pose(actual, expected, tolerance=1e-6):
    for field in Pose.__dataclass_fields__:
        assert math.isclose(getattr(actual, field), getattr(expected, field), abs_tol=tolerance), field


class RecordingMini:
    def __init__(self, error=None):
        self.error, self.targets = error, []

    def set_target(self, *, head, antennas, body_yaw):
        if self.error is not None:
            raise self.error
        self.targets.append((head.copy(), list(antennas), body_yaw))


# -- A: transient SDK loss -----------------------------------------------------
async def test_asleep_recovery_reseeds_from_measured_pose_and_resumes_the_same_writer():
    async with rig(detector=Detector()) as (host, _audio, motion, providers):
        recovery = recovery_for(host)
        mini = RecordingMini(ConnectionError("lost heartbeat"))
        writer = asyncio.create_task(loopy_app.motor_writer(host, mini, recovery=recovery))
        try:
            await until(lambda: host.motion_fault == "sdk_connection_lost")
            stale = motion.pose  # The last commanded (latched) pose: the origin.
            assert recovery.state == "waiting" and recovery.faults == 1
            mini.error = None
            ticks = motion.ticks
            await until(lambda: motion.ticks > ticks + 3)
            assert not mini.targets  # Nothing is written while latched.
            assert await recovery.attempt()
            assert motion.enabled and host.motion_fault is None
            assert motion.body.state == BodyState.HELD  # Asleep stays held where it is.
            assert_pose(motion.pose, MEASURED)
            assert motion.intents.empty() and motion.active is None and motion._pending_head is None
            await until(lambda: len(mini.targets) > 3)
            head, antennas, body_yaw = mini.targets[0]
            np.testing.assert_allclose(head, matrix(), atol=1e-7)  # Measured, never the stale origin.
            np.testing.assert_allclose(np.rad2deg(antennas), np.rad2deg(ANTENNAS), atol=1e-7)
            assert math.isclose(body_yaw, .1)
            assert not np.allclose(head[:3, :3], np.eye(3)) and stale == Pose()
            assert host.runtime.snapshot.state == State.ASLEEP and host.wake.status()["listening"]
            assert not providers
            status = host.status()
            assert status["motion_recovery"]["state"] == "recovered"
            assert status["motion_diagnostics"]["recovered_from"] == "sdk_connection_lost"
            assert status["motion_diagnostics"]["resume"] == "hold"
            assert status["robot_link"]["state"] == "connected"
            assert host.last_notice == "motion_recovered_from_measured_pose"
        finally:
            writer.cancel()
            await asyncio.gather(writer, return_exceptions=True)


async def test_engaged_recovery_lifts_with_the_wake_trajectory_from_measured_pose():
    async with rig() as (host, _audio, motion, _providers):
        recovery = recovery_for(host)
        await wake(host)
        await until(lambda: motion.body.state == BodyState.WAKING)
        latch(host)
        assert motion.body.state == BodyState.HELD and not host.capabilities.motion
        assert await recovery.attempt()
        assert motion.body.state == BodyState.WAKING and motion.body.phase == "lift"
        assert_pose(motion.body._start, MEASURED)  # The lift starts where the head is.
        assert host.status()["motion_diagnostics"]["resume"] == "wake_lift"
        assert host.runtime.snapshot.state == State.ENGAGED


class Messages(threading.Event):
    """The SDK's event for a head pose, fed with (seconds since the last one, yaw in degrees) on a clock of its own."""

    def __init__(self, *messages):
        super().__init__()
        self.messages, self.now, self.yaw = deque(messages), 100., 0.

    def wait(self, timeout=None):
        after, yaw = self.messages[0] if self.messages else (math.inf, 0.)
        self.now += min(after, timeout)
        if after > timeout:
            if self.messages:
                self.messages[0] = after - timeout, yaw
            return False
        self.messages.popleft()
        self.yaw = yaw
        return True

    def link(self):
        opened = SimpleNamespace(state=SimpleNamespace(name="OPEN"), close_code=None)
        mini = SimpleNamespace(client=SimpleNamespace(head_pose_received=self, _ws=opened),
                               get_current_head_pose=lambda: matrix({**HEAD, "yaw": math.radians(self.yaw)}))
        sdk = SdkLink(mini, host="127.0.0.1")
        sdk.stream_fresh = partial(sdk.stream_fresh, clock=lambda: self.now)
        return sdk


@pytest.mark.parametrize("messages,reasons", [
    ([(.02, 20.)] * 200, [None]),
    # What waited on the way comes first, and shows her in the dance. The window begins again with what is true now.
    ([(.001, 5.)] * 3 + [(.02, 20.)] * 200, ["pose_moving", None]),
    ([(.02, 20.)] * 100 + [(.02, 25.)] * 10 + [(.02, 20.)] * 200, ["pose_moving", "pose_moving", None]),  # there and back was no movement before
    ([(.02, 20.)] * 100 + [(.6, 20.)] + [(.02, 20.)] * 200, ["sdk_state_stale", None]),
    ([(.02, 20.)] * 100 + [(.02, 21.)] * 200, [None]),  # that little is still, and she goes on from where it ended
])
async def test_the_window_is_three_seconds_of_fresh_and_still_messages(messages, reasons):
    """She may be dancing when the link goes. To compare her with that at the first check would cost seconds more."""
    async with rig() as (host, _audio, motion, _providers):
        events = Messages(*messages)
        turned = daemon_state(head_pose={**HEAD, "yaw": math.radians(20.)})
        recovery = recovery_for(host, events.link(), Reads(turned), config=RecoveryConfig())
        latch(host)
        motion.pose = Pose(yaw=-30.)  # what was known until now
        for reason in reasons:
            began = events.now
            assert (await recovery.attempt(), motion.enabled, recovery.reason) == (reason is None, reason is None, reason)
        assert 3. <= events.now - began < 3.2 and motion.pose.yaw == pytest.approx(events.yaw)


@pytest.mark.parametrize("bad", [None, np.zeros((4, 4)), np.full((4, 4), math.nan), np.eye(3)])
async def test_a_pose_that_cannot_be_read_ends_the_window_and_not_the_recovery(bad):
    async with rig() as (host, _audio, motion, _providers):
        sdk = FakeSdk()
        sdk.matrices = [matrix(), bad, matrix()]
        sdk.stream_fresh = lambda window_s, max_gap_s, *, still: still() and still()
        recovery = recovery_for(host, sdk)
        latch(host)
        assert not await recovery.attempt() and recovery.reason == "pose_moving" and not motion.enabled
        assert await recovery.attempt() and motion.enabled


async def test_what_is_taken_up_came_after_the_daemon_had_answered():
    async with rig() as (host, _audio, motion, _providers):
        events = Messages(*[(.02, 20.)] * 200)

        def read():
            events.messages.clear()  # the link goes again while the daemon answers
            return daemon_state(head_pose={**HEAD, "yaw": math.radians(20.)})

        recovery = recovery_for(host, events.link(), read, config=RecoveryConfig())
        latch(host)
        assert not await recovery.attempt() and recovery.reason == "sdk_state_stale" and not events.messages and not motion.enabled


async def test_a_window_that_did_not_hold_begins_again_at_once_and_a_daemon_is_asked_once_a_second():
    async with rig() as (host, _audio, _motion, _providers):
        sdk, reads = FakeSdk(), Reads()
        recovery = recovery_for(host, sdk, reads, config=RecoveryConfig(settle_s=0, look_s=.01, interval_s=.2))
        latch(host)
        task = asyncio.create_task(recovery.run())
        try:
            sdk.fresh = False
            await asyncio.sleep(.15)
            assert sdk.fresh_checks >= 5 and not reads.calls
            sdk.fresh, reads.error = True, urllib.error.URLError("unreachable")
            await asyncio.sleep(.35)
            assert 1 <= reads.calls <= 3
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("change,reason", [
    ("stale", "sdk_state_stale"),
    ("flag", "sdk_alive_flag_false"),
    ("health", "health_unverified"),
    ("moving", "pose_moving"),
    ("disagree", "pose_disagrees"),
    ("incomplete", "daemon_pose_incomplete"),
    ("range", "pose_out_of_range"),
    ("antennas", "antennas_disagree"),
    ("watch", "health_watch_unverified"),
])
async def test_unverified_link_or_pose_keeps_the_latch(change, reason):
    async with rig() as (host, _audio, motion, _providers):
        sdk, reads = FakeSdk(), Reads()
        recovery = recovery_for(host, sdk, reads)
        latch(host)
        if change == "stale":
            sdk.fresh = False
        elif change == "flag":
            sdk.alive = False
        elif change == "health":
            reads.error = urllib.error.URLError("unreachable")
        elif change == "moving":
            sdk.matrices = [matrix(), matrix({**HEAD, "yaw": HEAD["yaw"] + math.radians(4)})]
        elif change == "disagree":
            reads.state = daemon_state(head_pose={**HEAD, "pitch": HEAD["pitch"] + math.radians(10)})
        elif change == "incomplete":
            reads.state = daemon_state(antennas_position=None)
        elif change == "range":
            wild = {**HEAD, "roll": math.radians(60)}
            sdk.matrices = [matrix(wild)]
            reads.state = daemon_state(head_pose=wild)
        elif change == "antennas":
            sdk.sdk_antennas = [a + math.radians(20) for a in ANTENNAS]
        elif change == "watch":
            host.health_fault = "robot_health_unavailable"  # The periodic read failed meanwhile.
        assert not await recovery.attempt()
        assert not motion.enabled and host.motion_fault == "sdk_connection_lost"
        assert (recovery.state, recovery.reason) == ("waiting", reason)
        assert motion.body.state == BodyState.HELD and "verified_recovery_pending" in host.last_notice


@pytest.mark.parametrize("change,reason", [
    *((change, "sdk_connection_lost") for change in ("closed", "local fault", "another latch", "unreachable")),
    ("alive flag", "sdk_state_stale"), ("socket", "sdk_state_stale"), ("cloud fault", "runtime_transition")])
async def test_what_goes_wrong_while_the_daemon_answers_still_keeps_the_latch(change, reason):
    """The daemon is asked last, and whatever was true before that is looked at once more."""
    async with rig() as (host, _audio, motion, _providers):
        await wake(host)
        sdk, loop = FakeSdk(), asyncio.get_running_loop()

        def read():
            if change == "closed":
                host._closed = True
            elif change == "local fault":
                host.local_fault = "microphone_unavailable"
            elif change == "another latch":
                host.motion_fault = "motor_control_changed"
            elif change == "unreachable":
                host.robot_unavailable = "TimeoutError"
            elif change == "alive flag":
                sdk.alive = False
            elif change == "socket":
                sdk.is_dead = True
            else:
                loop.call_soon_threadsafe(host.runtime.fail, host.runtime.snapshot.scope, "cloud")
                time.sleep(.05)
            return daemon_state()

        recovery = recovery_for(host, sdk, read)
        latch(host)
        assert not await recovery.attempt() and not motion.enabled and recovery.reason == reason
        host._closed = False


async def test_disabled_motors_block_recovery_and_torque_is_never_touched():
    async with rig() as (host, _audio, motion, _providers):
        recovery = recovery_for(host, reads=Reads(daemon_state(control_mode="disabled")))
        latch(host)
        assert not await recovery.attempt()
        assert recovery.state == "blocked" and recovery.reason == "motor_control_not_enabled"
        assert not recovery.eligible() and not motion.enabled
        assert "motion_recovery_blocked" in host.last_notice


async def test_recovery_budget_is_bounded_then_the_latch_stays():
    now = [100.]
    async with rig() as (host, _audio, motion, _providers):
        recovery = recovery_for(host, config=RecoveryConfig(interval_s=.01, settle_s=0, max_recoveries=2),
                                clock=lambda: now[0])
        for _ in range(2):
            now[0] += 60  # Outside probation: each of these recoveries held.
            latch(host)
            assert await recovery.attempt()
        now[0] += 60
        latch(host)
        assert recovery.failed == 0
        assert not await recovery.attempt()
        assert recovery.state == "exhausted" and recovery.reason == "recovery_budget_exhausted"
        assert not motion.enabled and not recovery.eligible()
        assert host.last_notice == "motion_recovery_exhausted; restart_after_recovery"
        now[0] += 601  # The window slides, but giving up is final for this run.
        assert not recovery.eligible()


async def test_a_recovery_that_does_not_hold_twice_gives_up():
    now = [100.]
    async with rig() as (host, _audio, motion, _providers):
        recovery = recovery_for(host, clock=lambda: now[0])
        latch(host)
        assert await recovery.attempt()
        now[0] += 2
        latch(host)  # Faulted again inside probation.
        assert recovery.failed == 1 and recovery.state == "waiting"
        assert await recovery.attempt()
        now[0] += 2
        latch(host)
        assert recovery.state == "exhausted" and recovery.reason == "recovery_did_not_hold"
        assert not motion.enabled


@pytest.mark.parametrize("fault", ["head_tracking_fault", "motor_control_changed", "motor_telemetry_unavailable"])
async def test_non_link_withdrawals_are_never_recovered(fault):
    async with rig() as (host, _audio, motion, _providers):
        sdk = FakeSdk()
        recovery = recovery_for(host, sdk)
        motion.enabled = False
        host.motion_fault = fault
        task = asyncio.create_task(recovery.run())
        try:
            await asyncio.sleep(.05)
            assert not motion.enabled and sdk.fresh_checks == 0 and recovery.state == "idle"
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_local_fault_and_runtime_fault_defer_recovery():
    async with rig() as (host, _audio, motion, _providers):
        recovery = recovery_for(host)
        latch(host)
        host.runtime._state = State.FAULT  # A cloud fault still closing.
        assert not await recovery.attempt() and recovery.reason == "runtime_transition"
        host.runtime._state = State.ASLEEP
        host.fail_local("test_device_failure")
        assert not recovery.eligible()


async def test_dead_socket_is_replaced_only_after_verified_health_and_within_budget():
    now = [100.]
    async with rig() as (host, _audio, motion, _providers):
        sdk, reads = FakeSdk(), Reads()
        recovery = recovery_for(host, sdk, reads, clock=lambda: now[0],
                                config=RecoveryConfig(interval_s=.01, settle_s=0, max_reconnects=2))
        latch(host)
        sdk.is_dead = True
        reads.error = urllib.error.URLError("unreachable")
        assert not await recovery.attempt()
        assert recovery.reason == "health_unverified" and sdk.connects == 0
        reads.error = None
        sdk.connect_error = ConnectionError("refused")
        assert not await recovery.attempt()
        assert recovery.reason == "sdk_reconnect_failed" and sdk.connects == 1 and sdk.mini.client is sdk.old
        sdk.connect_error = None
        assert not await recovery.attempt()  # Replacing the client is not permission to move.
        assert recovery.reason == "sdk_reconnected" and sdk.mini.client.name == "new"
        assert sdk.old.disconnected and not motion.enabled and recovery.reconnects == 1
        assert await recovery.attempt() and motion.enabled
        latch(host)
        sdk.is_dead = True
        now[0] += 60
        assert not await recovery.attempt()
        assert recovery.state == "exhausted" and recovery.reason == "sdk_reconnect_budget_exhausted"


async def test_silent_open_socket_is_replaced_after_stale_window():
    now = [100.]
    async with rig() as (host, _audio, _motion, _providers):
        sdk = FakeSdk()
        recovery = recovery_for(host, sdk, clock=lambda: now[0],
                                config=RecoveryConfig(interval_s=.01, settle_s=0, stale_reconnect_s=30))
        latch(host)
        sdk.fresh = False
        assert not await recovery.attempt()
        now[0] += 29
        assert not await recovery.attempt() and sdk.connects == 0
        now[0] += 2
        assert not await recovery.attempt()
        assert sdk.connects == 1 and recovery.reason == "sdk_reconnected"


async def test_reconnected_daemon_with_another_identity_is_fatal():
    async with rig() as (host, _audio, _motion, _providers):
        sdk = FakeSdk()
        recovery = recovery_for(host, sdk)
        latch(host)
        sdk.is_dead = True
        sdk.connect_error = RuntimeError("Robot hardware identity mismatch")
        with pytest.raises(RuntimeError, match="identity"):
            await recovery.attempt()


def test_reseed_only_while_disabled_and_forgets_queued_motion():
    motion = Motion(track=False)
    motion.body.state = BodyState.AWAKE
    motion.submit("nod")
    with pytest.raises(RuntimeError):
        motion.reseed(MEASURED)
    motion.enabled = False
    with pytest.raises(ValueError):
        motion.reseed(Pose(roll=math.nan))
    motion.vel = Pose(yaw=40.)
    motion.reseed(MEASURED)
    assert motion.intents.empty() and motion.vel == Pose() and motion.omega_held == 0
    assert motion.body.state == BodyState.HELD and motion.body.baseline == MEASURED
    motion.enabled = True
    assert_pose(motion.step(time.monotonic(), .02), MEASURED)  # First command is the measurement.


def test_measurement_checks_are_independent_of_the_writer():
    config = RecoveryConfig()
    assert verify_measurement(matrix(), matrix(), daemon_state(), ANTENNAS, config) is None
    assert verify_measurement(None, matrix(), daemon_state(), None, config) == "pose_unavailable"
    nan = matrix()
    nan[0, 0] = math.nan
    assert verify_measurement(nan, matrix(), daemon_state(), None, config) == "pose_not_finite"
    moved = matrix({**HEAD, "x": HEAD["x"] + .01})
    assert verify_measurement(matrix(), moved, daemon_state(), None, config) == "pose_moving"
    assert verify_measurement(matrix(), matrix(), daemon_state(body_yaw=None), None, config) == "daemon_pose_incomplete"


# -- health watch classification -------------------------------------------------
class DaemonReads:
    """Daemon HTTP answers for health_watch; ``down`` is an unreachable robot."""

    def __init__(self, hardware_id="expected", app=None, state="running", ready=True, error=None):
        self.down = False
        self.status = {"hardware_id": hardware_id, "state": state, "backend_status": {"ready": ready, "error": error}}
        self.app, self.full = app, daemon_state()
        self.calls = 0

    def get(self, path):
        self.calls += 1
        if self.down:
            raise urllib.error.URLError("unreachable")
        return {"/api/daemon/status": self.status, "/api/apps/current-app-status": self.app,
                "/api/state/full": self.full}[path]


async def test_health_withdrawals_are_labelled_recoverable_or_permanent():
    failures = []
    host = SimpleNamespace(audio=SimpleNamespace(last_capture=10), motion=Motion(), health_fault=None,
                           motion_fault=None, fail_local=failures.append, motion_recovery=object())
    reads = DaemonReads()
    reads.down = True
    task = asyncio.create_task(loopy_app.health_watch(host, reads, "expected", interval=.001, clock=lambda: 10))
    try:
        await until(lambda: host.motion_fault is not None)
        assert host.motion_fault == "robot_health_unavailable"
        assert "verified_recovery_pending" in host.last_notice
        reads.down = False
        await until(lambda: host.health_fault is None)
        # A recovered link does not re-enable motion here; MotionRecovery owns that.
        assert not host.motion.enabled and host.motion_fault == "robot_health_unavailable"
        host.motion_fault, host.motion.enabled = None, True
        reads.full = daemon_state(control_mode="disabled")
        await until(lambda: host.motion_fault is not None)
        assert host.motion_fault == "motor_control_changed" and not host.motion.enabled and not failures
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


# -- B: robot unavailable instead of exit -------------------------------------------
OUTAGE = OutagePolicy(grace_s=15, poll_s=.01, mic_return_s=.3)


async def watch(host, reads, outage=OUTAGE):
    return asyncio.create_task(loopy_app.health_watch(host, reads, "expected", interval=.01, outage=outage))


async def test_long_outage_enters_robot_unavailable_instead_of_stopping():
    async with rig(detector=Detector()) as (host, audio, motion, providers):
        reads = DaemonReads()
        task = await watch(host, reads)
        try:
            await until(lambda: host.health_verified_at is not None)
            reads.down = True  # Microphone stale too: no voice grace applies.
            await until(lambda: host.robot_unavailable is not None)
            assert not task.done() and host.local_fault is None and host.last_cloud_fault is None
            assert host.runtime.snapshot.state == State.ASLEEP and host.runtime.snapshot.fault is None
            assert not host.wake.status()["listening"] and not motion.enabled
            assert host.command({"id": "w", "command": "wake", "expected_epoch": host.runtime.snapshot.scope.epoch}
                                )["reason"] == "robot_unavailable"
            await host._wake_hit(None)
            assert host.runtime.snapshot.state == State.ASLEEP and not providers
            status = host.status()
            assert status["robot_link"]["state"] == "unavailable"
            assert status["health_fault"] == "robot_unavailable"
            assert status["wake"]["paused"] == "robot_unreachable"
            polls = reads.calls
            await until(lambda: reads.calls > polls + 3)  # Keeps polling for the robot.
            assert not task.done()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_outage_while_engaged_closes_cloud_as_sleep_not_as_a_cloud_fault():
    async with rig(detector=Detector()) as (host, audio, motion, providers):
        reads = DaemonReads()
        await wake(host)
        audio.last_capture = time.monotonic() - 5
        task = await watch(host, reads)
        try:
            reads.down = True
            await until(lambda: host.robot_unavailable is not None)
            await host.runtime.wait_for(lambda s: s.state == State.ASLEEP and s.resources_closed)
            assert not providers[0].active and host.last_cloud_fault is None and host.local_fault is None
            assert host.health_fault == "robot_unavailable" and audio.flushes >= 1
            assert host.last_notice == "robot_unavailable; cloud_closed; motion_off; wake_paused"
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_return_rearms_asleep_only_with_fresh_robot_microphone():
    async with rig(detector=Detector()) as (host, audio, _motion, _providers):
        reads = DaemonReads()
        task = await watch(host, reads, OutagePolicy(grace_s=15, poll_s=.01, mic_return_s=30))
        try:
            reads.down = True
            await until(lambda: host.robot_unavailable is not None)
            reads.down = False
            await until(lambda: host.robot_wait_reason == "robot_microphone_unavailable")
            assert host.robot_unavailable is not None and not host.wake.status()["listening"]
            assert host.status()["wake"]["paused"] == "robot_microphone_unavailable"
            audio.last_capture = time.monotonic()  # Robot microphone audio flows again.
            await until(lambda: host.robot_unavailable is None)
            assert host.wake.status()["listening"] and host.health_fault is None
            assert host.status()["robot_link"]["state"] in ("connected", "degraded")
            assert host.last_notice.startswith("robot_returned; wake_rearmed")
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_robot_that_returns_without_its_microphone_stops_after_a_bound():
    async with rig() as (host, _audio, _motion, _providers):
        reads = DaemonReads()
        task = await watch(host, reads)
        reads.down = True
        await until(lambda: host.robot_unavailable is not None)
        reads.down = False
        with pytest.raises(RuntimeError, match="microphone"):
            await asyncio.wait_for(task, 2)
        assert host.local_fault == "robot_microphone_unavailable"


@pytest.mark.parametrize("hard", ["identity", "owner", "fault", "http"])
@pytest.mark.parametrize("while_unavailable", [False, True])
async def test_identity_ownership_and_daemon_faults_stay_fatal(hard, while_unavailable):
    async with rig() as (host, _audio, _motion, _providers):
        reads = DaemonReads()
        task = await watch(host, reads)
        if while_unavailable:
            reads.down = True
            await until(lambda: host.robot_unavailable is not None)
        if hard == "identity":
            reads.status["hardware_id"] = "someone-else"
        elif hard == "owner":
            reads.app = {"name": "other"}
        elif hard == "fault":
            reads.status["backend_status"]["error"] = "motor fault"
        else:
            def refuse(path):
                raise urllib.error.HTTPError("fake", 500, "error", None, None)
            reads.get = refuse
        reads.down = False
        with pytest.raises(RuntimeError, match="health or ownership"):
            await asyncio.wait_for(task, 2)
        assert host.local_fault == "robot_health_unavailable"


@pytest.mark.parametrize("policy", [None, OUTAGE])
async def test_restarting_daemon_is_an_outage_only_with_the_policy(policy):
    async with rig() as (host, _audio, _motion, _providers):
        reads = DaemonReads(ready=False)
        task = await watch(host, reads, policy)
        if policy is None:
            with pytest.raises(RuntimeError):
                await asyncio.wait_for(task, 2)
            return
        try:
            await until(lambda: host.robot_unavailable == "RobotDaemonUnavailable")
            assert not task.done()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_motion_recovery_waits_for_the_robot_to_return():
    async with rig() as (host, audio, motion, _providers):
        recovery = recovery_for(host)
        latch(host)
        host.enter_robot_unavailable("URLError")
        assert not recovery.eligible()
        await host.runtime.wait_for(lambda s: s.state == State.ASLEEP and s.resources_closed)
        assert host.robot_returned() == "robot_microphone_unavailable" and not recovery.eligible()
        audio.last_capture = host.clock()
        assert host.robot_returned() is None and host.health_fault is None
        assert recovery.eligible() and await recovery.attempt() and motion.enabled


# -- audio policies ---------------------------------------------------------------
class Media:
    def __init__(self):
        self.audio = SimpleNamespace(clear_player=lambda: None)

    def get_input_audio_samplerate(self):
        return 16000

    def get_output_audio_samplerate(self):
        return 16000

    def get_audio_sample(self):
        return None


async def test_speaker_clear_is_deferred_only_when_policy_allows_and_retried():
    audio = AudioBridge(Media(), Motion())
    try:
        calls = []

        def unreachable():
            calls.append("clear")
            raise urllib.error.URLError("unreachable")

        audio.player_clear = unreachable
        audio.flush_policy = lambda exc: isinstance(exc, OSError)
        await audio.interrupt()
        assert audio.clear_pending and audio._reset_error is None and audio.deferred_clears == 1
        audio.player_clear = lambda: calls.append("ok")
        await audio.interrupt()
        assert not audio.clear_pending and calls == ["clear", "ok"]
        audio.player_clear = unreachable
        audio.flush_policy = None
        with pytest.raises(urllib.error.URLError):
            await audio.interrupt()
        assert audio._reset_error is not None
    finally:
        audio.close()


@pytest.mark.parametrize("verdict", ["tolerate", "wait", "fail", None])
async def test_microphone_stall_follows_the_policy(verdict):
    audio = AudioBridge(Media(), Motion())
    try:
        seen = []
        if verdict is not None:
            audio.stall_policy = lambda since, now: seen.append(now - since) or verdict
        audio.last_capture = time.monotonic() - 6
        task = asyncio.create_task(audio.capture())
        await asyncio.sleep(.2)
        if verdict in ("fail", None):
            assert task.done()
            with pytest.raises(RuntimeError, match="five seconds"):
                task.result()
        else:
            assert not task.done() and audio.mic_stalled and min(seen) > 5
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    finally:
        audio.close()


async def test_host_stall_and_clear_verdicts_separate_outage_from_local_failure():
    async with rig() as (host, _audio, _motion, _providers):
        assert host.microphone_stall(100., 106.) == "wait"
        assert host.microphone_stall(100., 111.) == "fail"
        host.health_verified_at = 102.
        assert host.microphone_stall(100., 106.) == "fail"  # Robot healthy, microphone dead.
        host.health_fault = "robot_health_unavailable"
        assert host.microphone_stall(100., 200.) == "tolerate"
        assert host.speaker_clear_deferrable(urllib.error.URLError("x"))
        assert not host.speaker_clear_deferrable(RuntimeError("Robot speaker clear was not acknowledged"))
        host.health_fault = None
        assert not host.speaker_clear_deferrable(urllib.error.URLError("x"))
