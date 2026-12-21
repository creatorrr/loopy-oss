"""Motor-link degradation with real host/wake/body and synthetic device input."""

import asyncio
import contextlib
from types import SimpleNamespace

import pytest
from websockets.exceptions import ConnectionClosedError

import loopy.runtime.app as loopy_app
from loopy.motion.body import BodyState
from loopy.motion.motion import Motion
from loopy.runtime.host import LoopyHost
from loopy.runtime.runtime import State
from tests.test_loopy_app import FakeHost, FakeSidechannel, Health
from tests.test_loopy_host import Audio, Provider, frame, rig, sleep, until, wake
from tests.test_wake import Detector


class Mini:
    def __init__(self, error):
        self.error, self.calls = error, 0
        self.client = SimpleNamespace(_is_alive=False, _recv_thread=None,
                                      _ws=SimpleNamespace(state=SimpleNamespace(name="OPEN"),
                                                          close_code=None))

    def set_target(self, **_):
        self.calls += 1
        if self.error is not None:
            raise self.error


@pytest.mark.parametrize("state", ["asleep", "engaged", "winding_down"])
async def test_transport_loss_preserves_wake_and_speech_but_never_retries_motion(state):
    async with rig(detector=Detector(.99)) as (host, audio, motion, providers):
        if state != "asleep":
            await wake(host)
            motion.body.state = BodyState.AWAKE
            if state == "winding_down":
                motion.wind_down()
        before = host.runtime.snapshot
        flushes = audio.flushes
        mini = Mini(ConnectionError("must not log sensitive transport details"))
        task = asyncio.create_task(loopy_app.motor_writer(host, mini))
        try:
            await until(lambda: host.motion_fault is not None)
            assert not task.done() and mini.calls == 1
            assert host.runtime.snapshot.scope == before.scope
            assert host.runtime.snapshot.state == before.state
            assert host.local_fault is None and audio.flushes == flushes
            assert motion.body.state == BodyState.HELD and not motion.enabled
            assert motion.intents.empty() and motion._pending_head is None
            assert not host.capabilities.motion and not host.capabilities.tracking
            assert "disabled" in motion.submit("nod")
            assert host.status()["motion_diagnostics"]["socket_state"] == "OPEN"

            # Transport recovery is not permission to resume the old trajectory.
            mini.error = None
            mini.client._is_alive = True
            ticks = motion.ticks
            await until(lambda: motion.ticks > ticks + 2)
            assert not motion.enabled and mini.calls == 1
            if state != "asleep":
                await sleep(host)
            await until(lambda: host.wake.status()["listening"])

            # Exercise the real off-loop wake worker and opening audio retention.
            host.ingest_audio(frame(), captured_at=host.clock(), sequence=1)
            await host.runtime.wait_for(lambda s: s.state == State.ENGAGED, timeout=2)
            await until(lambda: providers[-1].audio)
            assert host.wake.hits == 1 and providers[-1].active
            assert providers[-1].audio[0].pcm == frame()
            await sleep(host, "sleep-after-transport-loss")
            await until(lambda: host.wake.status()["listening"])
            assert host.runtime.snapshot.resources_closed
            assert host.motion_fault == "sdk_connection_lost"
            assert mini.calls == 1 and not task.done()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("error", [TimeoutError("PRIVATE"), ConnectionClosedError(None, None)])
async def test_other_transport_closures_are_sanitized_and_latched(error, caplog):
    async with rig() as (host, _, motion, _):
        mini = Mini(error)
        task = asyncio.create_task(loopy_app.motor_writer(host, mini))
        try:
            await until(lambda: host.motion_fault is not None)
            assert not task.done() and not motion.enabled
            assert "PRIVATE" not in caplog.text
            assert "motion disabled" in caplog.text
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_programming_failure_in_motor_writer_remains_fatal():
    events = []
    host = FakeHost(events)
    host.motion = Motion(track=False)
    with pytest.raises(RuntimeError, match="Local service failed: motor-writer"):
        await loopy_app.serve(host, FakeSidechannel(events), {
            "motor-writer": lambda: loopy_app.motor_writer(host, Mini(ValueError("bad pose")))})
    assert "local_fault" in events and "host_close" in events


@pytest.mark.parametrize("failure", ["identity", "owner"])
async def test_motor_degradation_does_not_mask_fatal_health_or_capture_failures(failure):
    host = LoopyHost(Audio(), Motion(track=False), Provider)
    events = []
    async def fatal_service():
        await until(lambda: host.motion_fault is not None)
        health = Health("wrong") if failure == "identity" else Health(app={"name": "other"})
        await loopy_app.health_watch(host, health, "expected", interval=.001)
    with pytest.raises(RuntimeError, match="Local service failed"):
        await loopy_app.serve(host, FakeSidechannel(events), {
            "motor-writer": lambda: loopy_app.motor_writer(host, Mini(ConnectionError())),
            "robot-health": fatal_service})
    assert "socket_close" in events and host.local_fault
    assert host.runtime.snapshot.resources_closed


async def test_microphone_failure_keeps_controls_after_motor_degradation():
    host = LoopyHost(Audio(), Motion(track=False), Provider)
    events = []
    stop = asyncio.Event()

    async def failed_microphone():
        await until(lambda: host.motion_fault is not None)
        raise RuntimeError("Microphone stopped")

    task = asyncio.create_task(loopy_app.serve(host, FakeSidechannel(events), {
        "motor-writer": lambda: loopy_app.motor_writer(host, Mini(ConnectionError())),
        "microphone": failed_microphone,
    }, stop=stop))
    try:
        await until(lambda: host.local_fault == 'microphone_unavailable_restart_required')
        assert not task.done() and not host.motion.enabled
        assert 'socket_close' not in events
        reply = host.command({'id': 'sleep-after-media-failure', 'command': 'sleep',
                              'expected_epoch': host.runtime.snapshot.scope.epoch})
        assert reply['accepted']
        await until(lambda: host.runtime.snapshot.state == State.ASLEEP)
    finally:
        stop.set()
        await asyncio.wait_for(task, 5)
    assert 'socket_close' in events and host.runtime.snapshot.resources_closed


async def test_motor_guard_cancellation_still_closes_without_spurious_motion_fault():
    async with rig() as (host, _, _, _):
        mini = Mini(None)
        task = asyncio.create_task(loopy_app.motor_writer(host, mini))
        await until(lambda: mini.calls > 0)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        assert host.motion_fault is None


# -- Real SDK client against the localhost fake robot (tools/diagnostics/probe_sdk_heartbeat.py).
# The SDK's own one-second heartbeat, socket and receive thread are real here.
async def test_real_sdk_blip_recovers_on_the_same_socket_from_measured_pose():
    from tools.diagnostics.probe_sdk_heartbeat import scenario

    result = await scenario("blip")
    assert "supervisor_error" not in result and result["host_running"]
    latched, recovered = result["latched"], result["recovered"]
    assert latched["sdk"]["sdk_alive"] is False and latched["sdk"]["socket_state"] == "OPEN"
    assert not latched["motion_enabled"] and latched["wake_listening"] and latched["state"] == "asleep"
    assert result["write_attempts_while_latched"] == 0
    assert recovered["motion_enabled"] and recovered["motion_fault"] is None and recovered["body"] == "held"
    assert recovered["sdk"]["socket_state"] == "OPEN" and recovered["wake_listening"]
    # The writer's stale origin is 6.7 degrees away; the first resumed command is the measurement.
    assert result["initial_command_vs_measured_deg"] > 5 and result["first_command_vs_measured_deg"] < .01
    assert result["recovery"]["recoveries"] == 1 and result["recovery"]["reconnects"] == 0
    assert result["stream_resumed_to_motion_s"] >= 2.5  # A full settle window of fresh state.


async def test_real_sdk_dropped_socket_is_replaced_then_verified():
    from tools.diagnostics.probe_sdk_heartbeat import scenario

    result = await scenario("reconnect")
    assert "supervisor_error" not in result and result["host_running"]
    assert result["latched"]["sdk"]["socket_state"] == "CLOSED" and not result["latched"]["motion_enabled"]
    assert result["client_replaced"] and result["server_connections"] == 2
    assert result["recovered"]["motion_enabled"] and result["recovered"]["sdk"]["socket_state"] == "OPEN"
    assert result["first_command_vs_measured_deg"] < .01
    assert result["recovery"]["reconnects"] == 1 and result["recovery"]["recoveries"] == 1


async def test_real_sdk_outage_waits_then_rearms_and_recovers():
    from tools.diagnostics.probe_sdk_heartbeat import scenario

    result = await scenario("outage")
    assert "supervisor_error" not in result and result["host_running"]
    states = dict(result["timeline"])
    unavailable = next(v for k, v in states.items() if k.startswith("unavailable"))
    assert unavailable["robot_link"] == "unavailable" and unavailable["wake_paused"] == "robot_unreachable"
    assert not unavailable["wake_listening"] and not unavailable["motion_enabled"]
    assert unavailable["state"] == "asleep"
    gone = next(v for k, v in states.items() if k.startswith("socket gone"))
    assert gone["sdk"]["socket_state"] == "CLOSED" and gone["robot_link"] == "unavailable"
    rearmed = next(v for k, v in states.items() if k.startswith("wake re-armed"))
    assert rearmed["wake_listening"] and not rearmed["motion_enabled"]  # Voice first; motion verifies separately.
    resumed = next(v for k, v in states.items() if k.startswith("motion resumed"))
    assert resumed["motion_enabled"] and resumed["robot_link"] == "connected" and resumed["body"] == "held"
    assert result["wake_refused_while_unavailable"]["reason"] == "robot_unavailable"
    assert result["first_command_vs_measured_deg"] < .01
    assert result["recovery"]["reconnects"] == 1 and result["recovery"]["recoveries"] == 1
