"""Adversarial host orchestration with real gates and no hardware/cloud I/O."""
from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.motion.body import BodyState, Pose
from loopy.motion.motion import Motion
from loopy.runtime.host import LoopyHost
from loopy.runtime.runtime import State
from tests.test_runtime import FakeProvider


class Audio:
    """Synchronous fake consumer barrier; no executor or audio device."""
    def __init__(self):
        self.effect_permitted = None
        self.capture_listener = None
        self.has_pending_speech = False
        self.flushes = 0
        self.joined_flushes = 0

    def request_interrupt(self):
        self.flushes += 1
        self.has_pending_speech = False

    def revoke_invalid_effects(self):
        pass

    async def finish_flush(self):
        self.joined_flushes = self.flushes

    def stats(self):
        return {"speaker_dropped_frames": 0}


async def test_diarization_receives_existing_ingress_only_when_engaged():
    from loopy.perception.diarization import Diarization
    async with rig() as (host, _audio, _motion, _):
        host.diarization = Diarization.for_host(host)
        pcm = b'\1\0' * 320
        host.ingest_audio(pcm)
        assert not host.diarization.queue
        await wake(host)
        host.ingest_audio(pcm)
        assert host.diarization.queue[-1][0].pcm == pcm
        assert host.status()['diarization']['mode'] == 'preview'


class Provider(FakeProvider):
    def __init__(self, host, **kwargs):
        super().__init__(**kwargs)
        self.host = host
        self.rollover_requested = False
        self.interaction_status = "IDLE"
        self.accept_audio = True
        self.audio = []
        self.context = []
        self.audio_error = None
        self.greetings = 0

    def request_greeting(self, pending_audio=()):
        self.greetings += 1

    @property
    def capabilities(self):
        return self.host.capabilities

    def interrupt(self):
        return self.host.runtime.interrupt()

    def try_offer_audio(self, observation):
        if self.audio_error is not None:
            raise self.audio_error
        if not self.accept_audio:
            return False
        self.audio.append(observation)
        return True

    def enqueue_context(self, text, **metadata):
        self.context.append((text, metadata))
        return True


async def until(predicate, *, timeout=1):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(.001)


async def test_sound_request_has_time_to_wait_for_buffered_speech():
    from loopy.sound import SoundPlayer

    now = [100.]
    player = SoundPlayer()
    async with rig(clock=lambda: now[0], sound_player=player) as (host, audio, _motion, _):
        await wake(host)
        host.provider.interaction_status = 'IN_PROGRESS'
        assert audio.sound_idle()  # Model thinking is not queued/audible speech.
        host.provider.queued_audio_seconds = .3
        assert not audio.sound_idle()
        host.provider.queued_audio_seconds = 0
        assert host.on_tool('sound_emoji', {'sound': 'tada', 'about': 'situation'}, 'tada-test') == {'result': 'Sound queued.'}
        effect = player.mixer.effect
        assert effect.start_before == 108 and effect.expires_at == 116
        now[0] += 2.1
        assert host.runtime.permits(effect) and now[0] < effect.start_before
        status = host.status()['sounds']
        assert status['requests'][-1]['sound'] == 'tada'
        assert status['mixer'] == ('wait', 'tada')
        host.runtime.interrupt()
        assert not audio.sound_permitted(effect)


@asynccontextmanager
async def rig(*, clock=None, provider_options=None, live=True, **host_options):
    audio, motion, created = Audio(), Motion(track=False), []

    def factory(host):
        provider = Provider(host, **(provider_options or {}))
        created.append(provider)
        return provider

    options = {"clock": clock} if clock else {}
    host_options["supervisor_options"] = {
        "initial_epoch": 0, **host_options.get("supervisor_options", {}),
    }
    host = LoopyHost(audio, motion, factory if live else None, **options, **host_options)
    await host.start()
    observer = asyncio.create_task(host.outputs.watch())
    try:
        yield host, audio, motion, created
    finally:
        for provider in created:
            provider.open_gate.set()
            provider.close_gate.set()
        # A test may deliberately fail the maintenance task. Always clean up its
        # retained runtime/wake resources even when testing Host.close itself.
        try:
            await host.close()
        finally:
            await host.runtime.aclose()
            await host.wake.close()
            await audio.finish_flush()
            observer.cancel()
            await asyncio.gather(observer, return_exceptions=True)


def command(host, name, ident=None, **fields):
    return host.command({"id": ident or name, "command": name,
                         "expected_epoch": host.runtime.snapshot.scope.epoch, **fields})


async def wake(host, ident="wake"):
    reply = command(host, "wake", ident)
    assert reply["accepted"], reply
    await host.runtime.wait_for(lambda s: s.state == State.ENGAGED)
    await until(lambda: host._opening_epoch is None)
    return reply


async def sleep(host, ident="sleep"):
    assert command(host, "sleep", ident)["accepted"]
    await host.runtime.wait_for(lambda s: s.state == State.ASLEEP)


def frame(value=1000):
    return np.full(320, value, dtype="<i2").tobytes()


async def test_status_does_not_wake_and_explicit_sleep_has_no_idle_timer():
    now = [100.0]
    async with rig(clock=lambda: now[0]) as (host, _audio, _motion, created):
        for i in range(20):
            assert command(host, "status", str(i))["state"] == State.ASLEEP
        assert not created and not host._commands
        await wake(host)
        now[0] += 86400
        await asyncio.sleep(.03)
        assert host.runtime.snapshot.state == State.ENGAGED
        assert host.status()["wake"]["sleep_policy"] == "explicit_only"
        await sleep(host)
        assert not created[0].active


async def test_wrong_folded_antenna_rejects_wake_before_opening_provider():
    async with rig() as (host, _audio, motion, created):
        motion.pose = Pose(right=-170, left=-174)
        motion.hold_body()
        reply = command(host, "wake")
        assert not reply["accepted"] and reply["reason"] == "antenna_start_wrong_side"
        assert reply["antennas"] == ("left",)
        assert host.runtime.snapshot.state == State.ASLEEP
        assert not created
        assert motion.body.state == BodyState.HELD


async def test_greeting_is_requested_only_for_manual_wake_not_wake_word():
    async with rig() as (host, _, _, created):
        await wake(host)
        assert created[0].greetings == 1
        assert command(host, 'wake', 'repeat')['accepted']
        assert created[0].greetings == 1
        await sleep(host)
        await host._wake_hit(None)
        await host.runtime.wait_for(lambda s: s.state == State.ENGAGED)
        await until(lambda: host._opening_epoch is None)
        assert created[1].greetings == 0


@pytest.mark.parametrize("why", [None, "Motor fault remains latched"])
async def test_a_wake_word_switches_on_the_motors_of_a_loopy_that_was_started_in_bed(why):
    """Without them she would talk and lie there."""
    async with rig() as (host, _, motion, _created):
        asked, listens = [], []

        async def motors_on():
            asked.append(host.runtime.snapshot.state)
            motion.enabled = why is None
            return why

        motion.enabled, host.wake.set_listening = False, listens.append
        host.hardware = SimpleNamespace(on_wake=True, wake_blocked=False, motors_on=motors_on, status=dict)
        await host._wake_hit(None)
        assert asked == [State.ASLEEP]
        if why:
            assert host.runtime.snapshot.state == State.ASLEEP and host.last_notice == "motors_stay_off" and listens == [True]
            return
        await host.runtime.wait_for(lambda s: s.state == State.ENGAGED)
        await sleep(host)
        await host._wake_hit(None)  # after a nap they are on
        await host.runtime.wait_for(lambda s: s.state == State.ENGAGED)
        assert len(asked) == 1
        await sleep(host, "sleep again")
        motion.enabled, host.hardware.wake_blocked = False, True  # the End has let go of her. Nobody wakes her by voice then
        await host._wake_hit(None)
        assert len(asked) == 1 and host.runtime.snapshot.state == State.ASLEEP
        host.hardware = SimpleNamespace(on_wake=False, wake_blocked=False, motors_on=motors_on, status=dict)
        await host._wake_hit(None)  # and unless she was started for it no word touches a motor
        assert len(asked) == 1 and not motion.enabled


async def test_tracking_capability_requires_awake_body_and_available_detector():
    attention = SimpleNamespace(available=True, frames=10, detections=8, fault=None)
    async with rig(attention=attention) as (host, _audio, motion, _created):
        host.hub.publish_video(b"fresh-camera")
        assert host.capabilities.camera
        assert not host.capabilities.tracking  # Startup hold is not an awake body.
        await wake(host)
        # Simulate completion of the existing body trajectory, not a hardware arrival.
        start = motion.now
        for tick in range(1, 501):
            motion.step(start + tick * 0.02, 0.02)
        assert motion.body.state == BodyState.AWAKE
        assert host.capabilities.tracking
        attention.available = False
        attention.fault = "face_detector_failed"
        assert not host.capabilities.tracking
        assert host.capabilities.camera and host.capabilities.motion
        assert host.status()["attention"]["fault"] == "face_detector_failed"


async def test_command_replay_conflict_stale_epoch_and_capacity_do_not_actuate():
    async with rig(max_commands=4) as (host, _audio, _motion, created):
        request = {"id": "first", "command": "wake", "expected_epoch": 0}
        original = host.command(request)
        assert original["accepted"]
        assert host.command(request) == original
        assert host.command({**request, "command": "sleep"})["reason"] == "request_id_conflict"
        await host.runtime.wait_for(lambda s: s.state == State.ENGAGED)
        assert len(created) == 1
        stale = host.command({"id": "stale", "command": "sleep", "expected_epoch": 0})
        assert stale["reason"] == "stale_epoch"
        assert host.runtime.snapshot.state == State.ENGAGED
        await sleep(host)
        assert host.command(request) == original
        assert host.runtime.snapshot.state == State.ASLEEP
        assert not command(host, "context", "invalid", text="")["accepted"]
        assert command(host, "wake", "full")["reason"] == "command_history_full"
        assert host.runtime.snapshot.state == State.ASLEEP


async def test_sleep_during_open_retains_handle_and_closes_without_greeting():
    async with rig(provider_options={"blocked_open": True}) as (host, _audio, _motion, created):
        assert command(host, "wake")["accepted"]
        await created[0].open_started.wait()
        host.ingest_audio(frame())
        assert command(host, "sleep")["accepted"]
        await host.runtime.wait_for(lambda s: s.state == State.ASLEEP)
        assert not created[0].run_started.is_set()
        assert created[0].greetings == 0
        assert created[0].close_count >= 1 and not created[0].active
        assert not created[0].audio
        assert host._pending_bytes == 0


async def test_manual_wake_retains_first_request_and_delivers_it_once():
    now = [100.0]
    async with rig(clock=lambda: now[0], provider_options={"blocked_open": True}) as (host, _audio, _motion, created):
        host.ingest_audio(frame(100))  # Idle audio is not uploaded by manual wake.
        assert command(host, "wake")["accepted"]
        await created[0].open_started.wait()
        for i in range(3):
            now[0] += .02
            host.ingest_audio(frame(1000 + i), captured_at=now[0])
        assert not created[0].audio
        created[0].open_gate.set()
        await host.runtime.wait_for(lambda s: s.state == State.ENGAGED)
        await until(lambda: len(created[0].audio) == 3)
        assert [o.sequence for o in created[0].audio] == [2, 3, 4]
        now[0] += .02
        host.ingest_audio(frame(2000), captured_at=now[0])
        await until(lambda: len(created[0].audio) == 4)
        assert [o.sequence for o in created[0].audio] == [2, 3, 4, 5]
        assert host._pending_bytes == 0


async def test_opening_retention_overflow_requests_repeat_without_uploading_partial_audio():
    now = [100.0]
    async with rig(clock=lambda: now[0], opening_seconds=1,
                   provider_options={"blocked_open": True}) as (host, _audio, _motion, created):
        assert command(host, "wake")["accepted"]
        await created[0].open_started.wait()
        for _ in range(51):
            now[0] += .02
            host.ingest_audio(frame(), captured_at=now[0])
        assert host.wake.retention_overflow
        # Force a capture callback between ENGAGED and the first host tick.
        # That fragment also belongs to the incomplete opening request.
        host._maintenance.cancel()
        await asyncio.gather(host._maintenance, return_exceptions=True)
        created[0].open_gate.set()
        await host.runtime.wait_for(lambda s: s.state == State.ENGAGED)
        now[0] += .02
        host.ingest_audio(frame(5000), captured_at=now[0])
        assert host._pending_bytes > 0
        host._maintenance = asyncio.create_task(host._maintain())
        await until(lambda: host.last_notice == "opening_audio_incomplete_please_repeat")
        assert not created[0].audio
        assert any("repeat" in text for text, _ in created[0].context)


async def test_task_commands_need_the_chord_coordinator():
    async with rig() as (host, _audio, _motion, _created):
        await wake(host)
        for name, fields in (("task", {"prompt": "Research"}), ("cancel", {}),
                             ("revise", {"prompt": "Again", "expected_revision": 0})):
            reply = command(host, name, f"{name}-1", task_id="parcel", **fields)
            assert not reply["accepted"] and reply["reason"] == "background_unavailable"


async def test_slow_close_blocks_rollover_until_old_provider_is_closed():
    async with rig(provider_options={"blocked_close": True},
                   supervisor_options={"close_timeout": .03}) as (host, _audio, _motion, created):
        await wake(host)
        first = created[0]
        first.rollover_requested = True
        first.remote_end.set()
        await first.close_started.wait()
        assert host.lifecycle_status()['provider_reconnecting']
        await asyncio.sleep(.05)
        assert len(created) == 1 and first.active
        first.close_gate.set()
        await until(lambda: len(created) == 2)
        assert not first.active
        await host.runtime.wait_for(lambda s: s.state == State.ENGAGED)
        assert host.runtime.snapshot.scope.epoch == 2
        assert not host.lifecycle_status()['provider_reconnecting']
        assert sum(p.active for p in created) == 1
        await until(lambda: bool(created[1].context))
        assert "not replayed" in created[1].context[0][0]
        assert not created[1].audio


async def test_explicit_sleep_suppresses_pending_rollover():
    async with rig(provider_options={"blocked_close": True}) as (host, _audio, _motion, created):
        await wake(host)
        created[0].rollover_requested = True
        created[0].remote_end.set()
        await created[0].close_started.wait()
        assert command(host, "sleep")["accepted"]
        created[0].close_gate.set()
        await until(lambda: host.runtime.snapshot.resources_closed)
        await asyncio.sleep(.03)
        assert len(created) == 1
        assert not host._allow_rollover


async def test_host_transfers_continuation_only_for_automatic_rollover():
    async with rig() as (host, _audio, _motion, created):
        await wake(host)
        supplied = []
        factory = host._factory
        def capture(current):
            supplied.append(current.provider_continuation)
            result = factory(current)
            result._situation = current.situation  # Already hydrated; no legacy warning.
            return result
        host._factory = capture
        continuation = object()
        created[0].take_continuation = lambda: continuation
        created[0].rollover_requested = True
        created[0].remote_end.set()
        await until(lambda: len(created) == 2)
        await until(lambda: host._opening_epoch is None)
        assert supplied == [continuation]
        assert host.provider_continuation is None
        assert not any('not replayed' in text for text, _ in created[1].context)
        await sleep(host)
        await wake(host, 'manual-next-wake')
        assert supplied == [continuation, None]


@pytest.mark.parametrize("mode", ["native", "reconstruct"])
async def test_a_connection_made_again_belongs_to_the_same_wake_and_the_next_wake_is_another(mode, tmp_path):
    async with rig(live_history_mode=mode, history_media_root=tmp_path) as (host, _audio, _motion, created):
        told, since, factory = [], [], host._factory
        def build(current):
            told.append(current.wakes)
            since.append(current.runtime.woke_at)
            return factory(current)
        host._factory = build
        await wake(host)
        created[0].rollover_requested = True
        created[0].remote_end.set()
        await until(lambda: len(created) == 2 and host._opening_epoch is None)
        await sleep(host)
        await wake(host, 'next-wake')
        assert told == [1, 1, 2] and since[0] == since[1] < since[2]


async def test_local_fault_holds_body_and_blocks_all_automatic_or_manual_wakes():
    async with rig() as (host, _audio, motion, created):
        await wake(host)
        created[0].rollover_requested = True
        host.fail_local("test_device_failure")
        await host.runtime.wait_for(lambda s: s.resources_closed)
        assert motion.body.state == BodyState.HELD
        assert command(host, "wake", "retry")["reason"] == "local_device_fault"
        await asyncio.sleep(.03)
        assert len(created) == 1
        assert host.status()["local_fault"] == "test_device_failure"


@pytest.mark.parametrize('motion_failed', [False, True])
async def test_classified_closed_cloud_fault_rearms_wake_without_reopening_or_restoring_motion(motion_failed):
    from tests.test_wake import Detector

    async with rig(detector=Detector(.99), provider_options={'blocked_close': True}) as (host, _audio, motion, created):
        await wake(host)
        await until(lambda: motion.body.state == BodyState.WAKING)
        if motion_failed:
            host.withdraw_motion(None)
        old = host.runtime.snapshot.scope
        created[0].recoverable_fault = 'interrupted_generation_did_not_end'
        host.runtime.fail(old, created[0].recoverable_fault)
        await created[0].close_started.wait()
        await until(lambda: motion.body.state == BodyState.HELD)
        assert not host.wake.status()['listening']
        assert not host.runtime.snapshot.resources_closed
        created[0].close_gate.set()
        await until(lambda: host.runtime.snapshot.state == State.ASLEEP and host.wake.status()['listening'])
        assert len(created) == 1 and not created[0].active
        assert host.status()['last_cloud_fault'] == 'interrupted_generation_did_not_end'
        assert not host.runtime.is_current(old)
        if motion_failed:
            assert not motion.enabled and motion.body.state == BodyState.HELD
        else:
            await until(lambda: motion.body.state == BodyState.WINDING_DOWN)
            start = motion.now
            for tick in range(1, 1001):
                motion.step(start + tick * .02, .02)
            assert motion.body.state == BodyState.ASLEEP
        # A new wake is required; the old session/tools/input are not replayed.
        await host._wake_hit(None)
        await host.runtime.wait_for(lambda s: s.state == State.ENGAGED)
        assert len(created) == 2 and host.runtime.snapshot.scope.epoch != old.epoch
        assert not created[1].audio
        if motion_failed:
            assert not motion.enabled


@pytest.mark.parametrize('reason', ['ownership_lost', 'output_binding_failed', 'close_timeout', 'provider_failed:ValueError'])
async def test_cloud_recovery_marker_does_not_clear_other_faults(reason):
    async with rig() as (host, _audio, motion, created):
        await wake(host)
        created[0].recoverable_fault = 'gemini_transport_lost'
        if reason == 'ownership_lost':
            host.fail_local(reason)
        else:
            host.runtime.fail(host.runtime.snapshot.scope, reason)
        await until(lambda: host.runtime.snapshot.resources_closed)
        await asyncio.sleep(.03)
        assert host.runtime.snapshot.state == State.FAULT
        assert motion.body.state == BodyState.HELD
        assert host.last_cloud_fault is None
        assert len(created) == 1


async def test_cleanup_failure_after_cloud_fault_requires_explicit_recovery():
    async with rig(provider_options={'blocked_close': True},
                   supervisor_options={'close_timeout': .01}) as (host, _audio, motion, created):
        await wake(host)
        created[0].recoverable_fault = 'gemini_transport_lost'
        host.runtime.fail(host.runtime.snapshot.scope, 'gemini_transport_lost')
        await until(lambda: host.runtime.snapshot.fault == 'close_timeout')
        created[0].close_gate.set()
        await until(lambda: host.runtime.snapshot.resources_closed)
        await asyncio.sleep(.03)
        assert host.runtime.snapshot.state == State.FAULT
        assert motion.body.state == BodyState.HELD
        assert not host.wake.status()['listening']


async def test_microphone_backpressure_is_bounded_and_faults_without_silent_audio_eviction():
    async with rig(opening_seconds=1) as (host, _audio, _motion, created):
        await wake(host)
        created[0].accept_audio = False
        for _ in range(151):
            host.ingest_audio(frame())
        assert host.local_fault == "microphone_delivery_overflow"
        assert host.runtime.snapshot.state == State.FAULT
        assert host._pending_bytes == 0
        await host.runtime.wait_for(lambda s: s.resources_closed)
        assert not created[0].audio


async def test_failed_maintenance_still_joins_all_resources_on_host_close():
    async with rig(provider_options={"blocked_close": True}) as (host, audio, _motion, created):
        await wake(host)
        created[0].audio_error = OSError("synthetic")
        host.ingest_audio(frame())
        await until(lambda: host._maintenance.done())
        assert host.local_fault == "host_failed:OSError"
        created[0].close_gate.set()
        await host.close()
        assert host.runtime.snapshot.resources_closed
        assert not host.wake.status()["listening"]
        assert not host.wake.status()["worker_pending"]
        assert audio.capture_listener is None
        assert audio.joined_flushes == audio.flushes


async def test_host_close_reports_unconfirmed_cleanup_and_allows_explicit_join_retry():
    async with rig(provider_options={"blocked_close": True},
                   supervisor_options={"close_timeout": .01}) as (host, audio, _motion, created):
        await wake(host)
        with pytest.raises(RuntimeError, match="closure remains unconfirmed"):
            await host.close()
        assert not host.runtime.snapshot.resources_closed
        assert audio.capture_listener is None
        assert command(host, "wake", "cannot-reopen")["reason"] == "host_not_running"
        created[0].close_gate.set()
        await host.runtime.wait_for(lambda s: s.resources_closed)
        await host.close()
        assert not created[0].active
        assert host.runtime.snapshot.resources_closed


async def test_user_sleep_tool_defers_only_to_next_host_tick_and_never_claims_body_arrival():
    async with rig() as (host, _audio, _motion, created):
        await wake(host)
        reply = host.on_tool("runtime_sleep", {}, "sleep-call")
        assert reply["accepted"] and reply["reason"] == "sleep_requested"
        assert host.runtime.snapshot.state == State.ENGAGED
        await host.runtime.wait_for(lambda s: s.state == State.ASLEEP)
        assert not created[0].active
        assert host.runtime.snapshot.resources_closed


@pytest.mark.parametrize("how", ["speech_audible", "speech_pending"])  # it is on its way to the loudspeaker for up to a second before anybody hears it
@pytest.mark.parametrize("goes_on", [.4, 9.])
async def test_a_good_night_that_is_being_heard_may_end_but_a_long_story_may_not(monkeypatch, goes_on, how):
    from loopy.runtime import host as module
    monkeypatch.setattr(module, "GOOD_NIGHT_S", 1.)
    async with rig() as (host, _audio, _motion, _created):
        await wake(host)
        began = time.monotonic()
        monkeypatch.setattr(type(host.outputs), how, property(lambda _: time.monotonic() - began < goes_on))
        assert host.on_tool("runtime_sleep", {}, "sleep-call")["accepted"]
        await host.runtime.wait_for(lambda s: s.state == State.ASLEEP)
        assert min(goes_on, 1.) <= time.monotonic() - began < min(goes_on, 1.) + .5


async def test_she_waits_for_her_own_good_night_and_whoever_holds_her_meanwhile_keeps_her_awake(monkeypatch):
    async with rig() as (host, _audio, _motion, _created):
        await wake(host)
        began, up = time.monotonic(), []
        monkeypatch.setattr(type(host.provider), "good_night", lambda self: time.monotonic() - began < .5, raising=False)
        monkeypatch.setattr(type(host.provider), "wanted_up", lambda self: bool(up), raising=False)
        assert host.on_tool("runtime_sleep", {}, "sleep-call")["accepted"]
        await asyncio.sleep(.1)
        assert host.runtime.snapshot.state == State.ENGAGED and host._deferred_sleep
        up.append("No, wait, don't budge.")
        await asyncio.sleep(.6)
        assert host.runtime.snapshot.state == State.ENGAGED and not host._deferred_sleep
        up.clear()
        assert host.on_tool("runtime_sleep", {}, "sleep-again")["accepted"]
        await host.runtime.wait_for(lambda s: s.state == State.ASLEEP)


async def test_many_goaway_rollovers_stop_at_the_configured_hourly_limit():
    now = [100.0]
    async with rig(clock=lambda: now[0]) as (host, _audio, _motion, created):
        await wake(host)
        for rollover in range(3):
            current = created[-1]
            current.rollover_requested = True
            current.remote_end.set()
            await until(lambda count=rollover + 2: len(created) == count)
            await host.runtime.wait_for(lambda s: s.state == State.ENGAGED)
            assert not current.active
        created[-1].rollover_requested = True
        created[-1].remote_end.set()
        await until(lambda: host.last_notice == "rollover_limit_manual_wake_required")
        assert len(created) == 4
        assert host.runtime.snapshot.resources_closed
        assert host.runtime.snapshot.state == State.FAULT


async def test_queued_wake_callback_cannot_open_provider_during_host_close():
    cancelled, release = asyncio.Event(), asyncio.Event()

    async def slow_maintenance_cleanup():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            await release.wait()

    async with rig() as (host, _audio, _motion, created):
        host._maintenance.cancel()
        await asyncio.gather(host._maintenance, return_exceptions=True)
        host._maintenance = asyncio.create_task(slow_maintenance_cleanup())
        await asyncio.sleep(0)
        closing = asyncio.create_task(host.close())
        try:
            await cancelled.wait()
            assert host._closed and host.runtime.snapshot.state == State.ASLEEP
            await host._wake_hit(None)  # Already queued detector callback.
            assert not created
        finally:
            release.set()
            await closing


async def test_unversioned_wake_and_command_from_an_older_host_boot_are_rejected():
    async with rig(supervisor_options={"initial_epoch": 1000}) as (host, _audio, _motion, created):
        assert host.command({"id": "no-epoch", "command": "wake"})["reason"] == "stale_epoch"
        assert not created
        assert host.command({"id": "old-boot-wake", "command": "wake", "expected_epoch": 0})["reason"] == "stale_epoch"
        assert not created
        await wake(host)
        assert host.runtime.snapshot.scope.epoch == 1001
        old_sleep = {"id": "old-boot-sleep", "command": "sleep", "expected_epoch": 1}
        assert host.command(old_sleep)["reason"] == "stale_epoch"
        assert host.runtime.snapshot.state == State.ENGAGED
        assert len(created) == 1


async def test_hud_preview_chunks_fit_private_socket_packet_and_refuse_changed_frame():
    import base64
    import json
    async with rig() as (host, *_):
        raw = host.hub.publish_video(b'raw')
        host.hub.publish_hud(raw, b'x'*24000, '[PERCEPTION] frame 1')
        metadata = await host.handle({'id':'preview-meta','command':'hud_preview'})
        assert metadata['bytes'] == 24000 and metadata['frame'] == raw.sequence
        chunk = await host.handle({'id':'preview-chunk','command':'hud_preview','frame':raw.sequence,'offset':0})
        assert base64.b64decode(chunk['jpeg_base64']) == b'x'*6000
        assert len(json.dumps(chunk)) < 16384
        new = host.hub.publish_video(b'new')
        host.hub.publish_hud(new, b'y', 'new')
        changed = await host.handle({'id':'preview-stale','command':'hud_preview','frame':raw.sequence,'offset':6000})
        assert changed['reason'] == 'preview_changed'


async def test_perception_binds_to_real_runtime_and_fences_sleep_wake():
    from loopy.perception.perception import Perception
    async with rig() as (host, *_):
        perception = Perception.for_host(host)
        assert not perception.active() and not perception.echo()
        first = perception.lifecycle()
        await wake(host)
        assert perception.active() and perception.lifecycle() != first
        awake = perception.lifecycle()
        host.runtime.sleep()
        assert not perception.active() and perception.lifecycle() != awake


async def test_media_failure_blocks_wake_but_keeps_sleep_and_motion_available():
    async with rig() as (host, _audio, motion, _providers):
        await wake(host)
        host.fail_media('speaker')
        await host.runtime.wait_for(lambda s: s.state == State.FAULT and s.resources_closed)
        assert motion.enabled
        assert command(host, 'wake', 'retry-wake')['reason'] == 'local_device_fault'
        assert command(host, 'sleep', 'fault-sleep')['accepted']
        await until(lambda: host.runtime.snapshot.state == State.ASLEEP)
        assert motion.enabled
        assert host.status()['local_fault'] == 'speaker_unavailable_restart_required'
