"""Fake provider/device, real HQ audio and motion consumers. No robot I/O."""

import asyncio
import threading
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.devices.audio import AudioBridge
from loopy.devices.media import PlaybackRevoked
from loopy.motion.body import SLEEP, BodyState
from loopy.motion.motion import Motion
from loopy.motion.outputs import RuntimeOutputs
from loopy.runtime.runtime import Channel, Effect, Source, State, Supervisor
from tests.test_runtime import Factory, engaged

PCM = np.full(480 * 8, 5000, dtype="<i2").tobytes()


class Media:
    def __init__(self):
        self.samples = []
        self.cleared = 0
        self.audio = SimpleNamespace(clear_player=self.clear)

    def clear(self):
        self.cleared += 1
        self.samples.clear()

    def get_input_audio_samplerate(self):
        return 16000

    def get_output_audio_samplerate(self):
        return 16000

    def push_audio_sample(self, sample):
        self.samples.append(sample)


class BlockedBuffer:
    def __init__(self):
        self.waiting = asyncio.Event()
        self.release = asyncio.Event()
        self.admitted = []
        self.next_pts = self.previous_peak = self.silence_ns = 0

    def ahead(self, reserve_s):
        return reserve_s

    async def push_when_ready(self, sample, *, valid, reserve_s=None):
        self.waiting.set()
        await self.release.wait()
        if not valid():
            raise PlaybackRevoked
        self.admitted.append(sample)
        return 1.6


@asynccontextmanager
async def rig(*, playback=True):
    runtime = Supervisor(Factory())
    motion, media = Motion(track=False), Media()
    audio = AudioBridge(media, motion, playback_lead_ms=1600)
    outputs = RuntimeOutputs(runtime, audio, motion)
    tasks = [asyncio.create_task(outputs.watch())]
    if playback:
        tasks.append(asyncio.create_task(audio.playback()))
    try:
        await engaged(runtime)
        await audio.finish_flush()
        await until(lambda: motion.body.state == BodyState.WAKING)
        for _ in range(250):
            motion.step(motion.now + .02, .02)
        assert motion.body.state == BodyState.AWAKE
        yield runtime, outputs, audio, motion, media
    finally:
        await runtime.aclose()
        await audio.finish_flush()
        for task in tasks:
            task.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        audio.close()
        assert all(isinstance(r, asyncio.CancelledError) for r in results), results


def proposal(runtime, ident="speech", channel=Channel.SPEECH, value="speech", **kwargs):
    return Effect(ident, runtime.snapshot.scope, kwargs.get("source", Source.PRIMARY),
                  channel, value, kwargs.get("expires", time.monotonic() + 30))


async def until(predicate):
    async with asyncio.timeout(1):
        while not predicate():
            await asyncio.sleep(.001)


async def test_audible_state_excludes_future_playback_reserve(monkeypatch):
    import loopy.motion.outputs as reachy_outputs

    async with rig() as (_, outputs, _, motion, _):
        now = time.monotonic()
        motion.expression.env.note_voiced(now + 5, 1)
        assert outputs.speech_pending and not outputs.speech_audible
        monkeypatch.setattr(reachy_outputs, 'time', SimpleNamespace(monotonic=lambda: now + 5.5))
        assert outputs.speech_audible
        motion.expression.clear_playback()
        assert not outputs.speech_audible


async def test_audio_status_survives_sdk_teardown_and_speaker_flag_ages(monkeypatch):
    import loopy.devices.audio as reachy_audio
    async with rig() as (_, _, audio, _, _):
        now = [100.]
        monkeypatch.setattr(reachy_audio, 'time', SimpleNamespace(monotonic=lambda: now[0]))
        audio._speaker_voiced_until = 101.
        assert audio.speaker_voiced
        now[0] = 102.
        assert not audio.speaker_voiced
        def broken(_):
            raise RuntimeError('DO_NOT_LOG')
        audio.sdk_send_queue = SimpleNamespace(get_property=broken)
        stats = audio.stats()
        assert stats['sdk_stats_error'] == 'RuntimeError'
        assert stats['sound_peak'] == 0
        assert 'DO_NOT_LOG' not in str(stats)


async def test_interrupt_revokes_capacity_wait_envelopes_and_late_pcm():
    async with rig() as (runtime, outputs, audio, motion, media):
        blocked = BlockedBuffer()
        audio.playback_buffer = blocked
        old = proposal(runtime)
        assert await outputs.speech(old, PCM)
        await asyncio.wait_for(blocked.waiting.wait(), 1)
        motion.expression.env.note_voiced(time.monotonic() + 1.6, 1)
        runtime.interrupt()
        await audio.finish_flush()
        blocked.release.set()
        assert not blocked.admitted
        assert not audio.outgoing.qsize() and not audio.pending and not audio._play_pending
        assert audio.pending_speech_frames == 0
        assert not motion.expression.env.speech_pending(time.monotonic())
        assert not await outputs.speech(old, PCM)
        fresh = proposal(runtime, "fresh")
        assert await outputs.speech(fresh, PCM)
        await until(lambda: bool(blocked.admitted))
        assert media.cleared >= 2


async def test_full_queue_producer_cannot_reinsert_old_audio_after_flush():
    async with rig(playback=False) as (runtime, outputs, audio, _motion, _media):
        old = proposal(runtime)
        producer = asyncio.create_task(outputs.speech(old, PCM * 8))
        await until(audio.outgoing.full)
        runtime.interrupt()
        # New output starts immediately, before observer/flush gets a tick.
        new = proposal(runtime, "fresh")
        fresh = asyncio.create_task(outputs.speech(new, PCM))
        assert not await asyncio.wait_for(producer, 1)
        assert await asyncio.wait_for(fresh, 1)
        assert audio.outgoing.qsize() == 8
        frames = [audio.outgoing.get_nowait() for _ in range(8)]
        assert all(f.effect == new for f in frames)


async def test_consumer_rechecks_motion_without_waiting_for_observer():
    async with rig() as (runtime, outputs, _audio, motion, _media):
        queued = proposal(runtime, "look", Channel.MOTION, "look_left")
        assert outputs.motion(queued).startswith("Queued")
        runtime.interrupt()
        motion.step(motion.now + .02, .02)
        assert motion.active is None and not motion.expression.look_override
        live = proposal(runtime, "look-again", Channel.MOTION, "look_left")
        outputs.motion(live)
        motion.step(motion.now + .02, .02)
        assert motion.expression.look_override
        runtime.interrupt()
        assert not motion.expression.look_override and motion.take is None
        assert "nothing queued" in outputs.motion(live)


@pytest.mark.parametrize("end", ["expiry", "release", "sleep", "cancel_tool"])
async def test_explicit_stillness_across_speech_interruptions(end):
    from loopy.motion.body_policy import ATTEND, BodyPolicy

    async with rig(playback=False) as (runtime, outputs, _audio, motion, _media):
        now = [time.monotonic()]
        host = SimpleNamespace(clock=lambda: now[0], outputs=outputs, motion=motion, runtime=runtime)
        policy = BodyPolicy(host, SimpleNamespace(uses_conversation=True), lambda: motion.pose)
        motion.body_policy = policy
        effect = proposal(runtime, "hold", Channel.MOTION, "direct_body", expires=now[0]+20)
        args = dict(instruction="Keep your head still.", affect="calm", hold_across_interruptions=True)
        assert outputs.body_tool(effect, args)["status"] == "accepted"
        if end == "cancel_tool":
            runtime.revoke_effect(effect.id)
        policy.samples = (motion.pose,)
        policy.frames.append((now[0], None, ()))
        runtime.interrupt()
        assert not runtime.permits(effect) and not policy.samples and not policy.frames
        if end == "cancel_tool":
            assert not policy.hold_until
            return
        assert policy.effect is None and policy.hold_until == effect.expires_at
        await policy.decide()
        runtime.interrupt()
        await policy.decide()
        assert policy.active() and policy.decisions == 0 and policy.hold_until == effect.expires_at
        if end == "expiry":
            now[0] = effect.expires_at
            await policy.decide()
            assert policy.instruction == ATTEND and not policy.hold_until
        elif end == "release":
            release = proposal(runtime, "release", Channel.MOTION, "direct_body")
            assert outputs.body_tool(release, dict(instruction="Look around.", affect="curious"))["status"] == "accepted"
            assert policy.effect == release and not policy.hold_until
            runtime.interrupt()
            assert policy.scope is None
        else:
            runtime.sleep()
            assert not policy.hold_until and policy.scope is None


async def test_expired_motion_and_expression_pose_cannot_continue():
    async with rig() as (runtime, outputs, _audio, motion, _media):
        now = [1.0]
        runtime._clock = lambda: now[0]
        effect = proposal(runtime, "pose", Channel.MOTION, "watch", expires=2)
        outputs.motion(effect)
        now[0] = 3
        motion.step(motion.now + .02, .02)
        assert not motion._effects
        assert motion.expression.player.name == "rest"
        assert not motion.expression.look_override


async def test_ordinary_actions_preserve_current_speech_and_compatible_held_channels():
    async with rig() as (runtime, outputs, _audio, motion, _media):
        expr = motion.expression
        expr.hear_playback(np.full(12000, .2), motion.now + .5)
        samples = tuple(expr.prosody.samples)
        voiced = tuple(expr.env._voiced)
        assert samples and voiced
        assert outputs.motion(proposal(runtime, "pose", Channel.MOTION, "watch")) == "Pose watch."
        assert outputs.motion(proposal(runtime, "ears", Channel.MOTION, "antennas")) == "Queued antennas."
        assert outputs.motion(proposal(runtime, "nod", Channel.MOTION, "nod")) == "Queued nod."
        motion.step(motion.now + .02, .02)
        assert expr.player.name == "watch" and (expr.antenna_hold is not None)
        assert expr.beats.beat.gesture.name == "nod"
        assert tuple(expr.prosody.samples) == samples
        assert tuple(expr.env._voiced) == voiced
        runtime.interrupt()
        assert not expr.prosody.samples and not expr.env._voiced
        assert expr.antenna_hold is None and expr.beats.beat is None


async def test_expiring_one_channel_preserves_current_beat_and_prosody():
    async with rig() as (runtime, outputs, _audio, motion, _media):
        now = [10.0]
        runtime._clock = lambda: now[0]
        expr = motion.expression
        expr.hear_playback(np.full(12000, .2), motion.now + .5)
        samples = tuple(expr.prosody.samples)
        outputs.motion(proposal(runtime, "ears", Channel.MOTION, "antennas", expires=11))
        outputs.motion(proposal(runtime, "nod", Channel.MOTION, "nod", expires=15))
        motion.step(motion.now + .02, .02)
        beat = expr.beats.beat
        assert (expr.antenna_hold is not None) and beat is not None
        now[0] = 12
        motion.step(motion.now + .02, .02)
        assert expr.antenna_hold is None
        assert expr.beats.beat is beat
        assert tuple(expr.prosody.samples) == samples


async def test_expired_semantic_beat_does_not_clear_newer_local_speech_beat():
    async with rig() as (runtime, outputs, _audio, motion, _media):
        now = [10.0]
        runtime._clock = lambda: now[0]
        outputs.motion(proposal(runtime, "nod", Channel.MOTION, "nod", expires=11))
        motion.step(motion.now + .02, .02)
        expr = motion.expression
        expr.beats.clear()  # The authored beat finishes; local prosody adds one.
        expr.beats.trigger("beat_nod", motion.now, 2, "auto")
        automatic = expr.beats.beat
        now[0] = 12
        motion.step(motion.now + .02, .02)
        assert expr.beats.beat is automatic


async def test_revoking_old_base_does_not_brake_or_restart_newer_nod():
    async with rig() as (runtime, outputs, _audio, motion, _media):
        base = proposal(runtime, "old-pose", Channel.MOTION, "watch")
        outputs.motion(base)
        for _ in range(60):
            motion.step(motion.now + .02, .02)
        outputs.motion(proposal(runtime, "new-nod", Channel.MOTION, "nod"))
        for _ in range(25):
            motion.step(motion.now + .02, .02)
        beat = motion.expression.beats.beat
        assert beat is not None
        assert runtime.revoke_effect(base.id).accepted
        motion.step(motion.now + .02, .02)
        assert not motion._braking
        assert motion.expression.beats.beat is beat
        for _ in range(100):
            motion.step(motion.now + .02, .02)
        held = motion.pose
        for _ in range(100):
            pose = motion.step(motion.now + .02, .02)
            assert (pose.roll, pose.pitch, pose.yaw, pose.body) == (
                held.roll, held.pitch, held.yaw, held.body)


@pytest.mark.parametrize("event", ["revoke", "expire", "interrupt", "sleep", "fault"])
async def test_pending_head_action_cannot_start_after_revocation(event):
    async with rig() as (runtime, outputs, _audio, motion, _media):
        now = [motion.now]
        runtime._clock = lambda: now[0]
        outputs.motion(proposal(runtime, "nod", Channel.MOTION, "nod", expires=now[0] + 20))
        for _ in range(15):  # mid-nod (at this turned idle pose the envelope ends the dip early)
            now[0] += .02
            motion.step(now[0], .02)
        assert motion.vel.pitch > 10
        waiting = proposal(runtime, "waiting-look", Channel.MOTION, "look_left",
                           expires=now[0] + .1 if event == "expire" else now[0] + 20)
        assert outputs.motion(waiting).startswith("Queued")
        now[0] += .02
        motion.step(now[0], .02)
        assert motion._braking and motion._pending_head is not None
        if event == "revoke":
            assert runtime.revoke_effect(waiting.id).accepted
        elif event == "interrupt":
            runtime.interrupt()
        elif event == "sleep":
            runtime.sleep()
            await until(lambda: motion.body.state == BodyState.WINDING_DOWN)
        elif event == "fault":
            runtime.fail(runtime.snapshot.scope, "test_fault")
            assert motion.body.state == BodyState.HELD
        for _ in range(200):
            now[0] += .02
            motion.step(now[0], .02)
            assert motion.expression._look is None
            assert motion.expression.beats.beat is None
        assert motion._pending_head is None


async def test_binding_holds_supplied_sleep_pose_until_first_explicit_wake():
    runtime = Supervisor(Factory())
    motion, media = Motion(SLEEP), Media()
    audio = AudioBridge(media, motion)
    outputs = RuntimeOutputs(runtime, audio, motion)
    assert motion.body.state == BodyState.HELD
    assert motion.step(motion.now + .02, .02) == SLEEP
    observer = asyncio.create_task(outputs.watch())
    try:
        await engaged(runtime)
        await until(lambda: motion.body.state == BodyState.WAKING)
        for _ in range(50):
            motion.step(motion.now + .02, .02)
        assert motion.body.phase == "lift"
        assert SLEEP.z < motion.pose.z < 0
        # The accepted wake sequence unfolds during the lift, after its short
        # head start, and uses mirrored fold directions.
        assert SLEEP.right < motion.pose.right < 0
        assert 0 < motion.pose.left < SLEEP.left
    finally:
        await runtime.aclose()
        await audio.finish_flush()
        observer.cancel()
        await asyncio.gather(observer, return_exceptions=True)
        audio.close()


async def test_sleep_closes_cloud_and_winds_body_down_without_writing_hardware():
    async with rig() as (runtime, outputs, audio, motion, _media):
        runtime.sleep()
        await runtime.wait_for(lambda s: s.state == State.ASLEEP)
        await until(lambda: motion.body.state == BodyState.WINDING_DOWN)
        for _ in range(400):
            motion.step(motion.now + .02, .02)
        assert motion.body.state == BodyState.ASLEEP
        assert runtime.snapshot.resources_closed
        runtime.wake()
        await until(lambda: motion.body.state == BodyState.WAKING)
        await audio.finish_flush()
        assert motion.ticks == 0  # Step computes; only run writes SDK targets.


async def test_provider_fault_holds_body_and_revokes_rights_synchronously():
    async with rig() as (runtime, outputs, audio, motion, _media):
        old = proposal(runtime)
        runtime.fail(old.scope, "test_fault")
        assert motion.body.state == BodyState.HELD
        held = motion.pose
        assert not await outputs.speech(old, PCM)
        for _ in range(20):
            assert motion.step(motion.now + .02, .02) == held
        await audio.finish_flush()


async def test_bound_consumers_reject_unscoped_and_background_outputs():
    async with rig() as (runtime, outputs, audio, motion, _media):
        assert not await audio.output(PCM)
        assert "unavailable" in motion.submit("nod")
        assert "unavailable" in motion.express("startle")
        assert not await outputs.speech(proposal(runtime, source=Source.BACKGROUND), PCM)
        with pytest.raises(RuntimeError, match="owner"):
            RuntimeOutputs(runtime, audio, motion)


async def test_cancelling_flush_waiter_does_not_release_barrier_early():
    media, motion = Media(), Motion()
    audio = AudioBridge(media, motion)
    started, release = threading.Event(), threading.Event()

    def slow_clear():
        started.set()
        assert release.wait(2)
        media.clear()

    media.audio.clear_player = slow_clear
    waiter = asyncio.create_task(audio.interrupt())
    try:
        await until(started.is_set)
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)
        producer = asyncio.create_task(audio.output(PCM))
        await asyncio.sleep(0)
        assert not producer.done()
        release.set()
        assert await asyncio.wait_for(producer, 1)
        await audio.finish_flush()
        assert media.cleared == 1
    finally:
        release.set()
        await audio.finish_flush()
        audio.close()


async def test_flush_failure_is_not_a_successful_new_generation():
    media, motion = Media(), Motion()
    audio = AudioBridge(media, motion)

    def fail():
        raise OSError("synthetic")

    media.audio.clear_player = fail
    with pytest.raises(OSError):
        await audio.interrupt()
    with pytest.raises(RuntimeError, match="flush failed"):
        await audio.output(PCM)
    with pytest.raises(RuntimeError, match="flush failed"):
        await audio.playback()
    media.audio.clear_player = media.clear
    await audio.interrupt()
    assert await audio.output(PCM)
    audio.close()


async def test_cancel_accepted_nod_before_tick_never_starts_it():
    async with rig() as (runtime, outputs, _audio, motion, _media):
        nod = proposal(runtime, "nod-cancel", Channel.MOTION, "nod")
        assert outputs.motion(nod) == "Queued nod."
        assert runtime.revoke_effect(nod.id, scope=nod.scope).accepted
        motion.step(motion.now + .02, .02)
        assert motion.expression.beats.beat is None
        assert motion.intents.empty()
        assert "nothing queued" in outputs.motion(nod)


async def test_cancel_active_motion_preserves_unrelated_speech_and_motion():
    async with rig() as (runtime, outputs, _audio, motion, media):
        expr = motion.expression
        expr.hear_playback(np.full(12000, .2), motion.now + .5)
        samples, voiced = tuple(expr.prosody.samples), tuple(expr.env._voiced)
        outputs.motion(proposal(runtime, "ears", Channel.MOTION, "antennas"))
        nod = proposal(runtime, "nod-cancel", Channel.MOTION, "nod")
        outputs.motion(nod)
        motion.step(motion.now + .02, .02)
        assert expr.beats.beat is not None and (expr.antenna_hold is not None)
        before = media.cleared
        assert runtime.revoke_effect(nod.id).accepted
        assert expr.beats.beat is None
        assert (expr.antenna_hold is not None)
        assert tuple(expr.prosody.samples) == samples
        assert tuple(expr.env._voiced) == voiced
        assert media.cleared == before


async def test_cancel_current_speech_flushes_blocked_admission_without_barge_in():
    async with rig() as (runtime, outputs, audio, _motion, _media):
        blocked = BlockedBuffer()
        audio.playback_buffer = blocked
        old = proposal(runtime)
        assert await outputs.speech(old, PCM)
        await asyncio.wait_for(blocked.waiting.wait(), 1)
        original = runtime.snapshot.scope
        assert runtime.revoke_effect(old.id).accepted
        await audio.finish_flush()
        blocked.release.set()
        assert not blocked.admitted
        assert runtime.snapshot.scope == original
        assert not await outputs.speech(old, PCM)
        assert await outputs.speech(proposal(runtime, "new"), PCM)


async def test_direct_motion_dispatch_is_deduplicated_even_after_completion():
    async with rig() as (runtime, outputs, _audio, motion, _media):
        nod = proposal(runtime, "once", Channel.MOTION, "nod")
        assert outputs.motion(nod) == "Queued nod."
        assert "nothing queued" in outputs.motion(nod)
        assert motion.intents.qsize() == 1
        for _ in range(100):
            motion.step(motion.now + .02, .02)
        assert "nothing queued" in outputs.motion(nod)
        assert motion.intents.empty()


async def test_motion_readiness_is_independent_of_cloud_and_is_read_only():
    async with rig() as (runtime, outputs, _audio, motion, _media):
        assert outputs.motion_ready
        assert outputs.body_snapshot.state == BodyState.AWAKE
        motion.hold_body()
        assert runtime.snapshot.state == State.ENGAGED
        assert not outputs.motion_ready
        assert outputs.body_snapshot.state == BodyState.HELD
        assert "unavailable" in outputs.motion(proposal(runtime, "nod", Channel.MOTION, "nod"))


async def test_streaming_speech_reuses_one_admission_and_can_cancel_at_capacity():
    async with rig(playback=False) as (runtime, outputs, audio, _motion, _media):
        runtime._max_request_ids = 1
        speech = proposal(runtime)
        assert await outputs.speech(speech, PCM)
        assert await outputs.speech(speech, PCM)
        assert len(runtime._seen) == 1
        assert not runtime.claim_effect(proposal(runtime, "extra", Channel.MOTION, "nod")).accepted
        assert runtime.revoke_effect(speech.id).accepted
        await audio.finish_flush()
        assert not await outputs.speech(speech, PCM)
        assert audio.outgoing.empty()


async def test_explicit_sleep_after_closed_provider_fault_requests_wind_down():
    async with rig() as (runtime, outputs, _audio, motion, _media):
        runtime.fail(runtime.snapshot.scope, "provider_unavailable")
        await runtime.wait_for(lambda s: s.state == State.FAULT and s.resources_closed)
        await asyncio.sleep(.01)
        held = motion.pose
        for _ in range(450):
            assert motion.step(motion.now + .02, .02) == held
        assert motion.body.state == BodyState.HELD  # No automatic fault tuck.
        assert runtime.sleep().accepted
        await until(lambda: motion.body.state == BodyState.WINDING_DOWN)
        for _ in range(450):
            motion.step(motion.now + .02, .02)
        assert motion.body.state == BodyState.ASLEEP
        assert runtime.snapshot.resources_closed


async def test_explicit_cloud_sleep_does_not_reenable_or_move_disabled_faulted_body():
    async with rig() as (runtime, outputs, _audio, motion, _media):
        motion.enabled = False
        runtime.fail(runtime.snapshot.scope, "motor_tracking_failed")
        await runtime.wait_for(lambda s: s.state == State.FAULT and s.resources_closed)
        await asyncio.sleep(.01)
        held = motion.pose
        assert runtime.sleep().accepted
        await until(lambda: runtime.snapshot.state == State.ASLEEP)
        await asyncio.sleep(.01)
        assert not motion.enabled
        assert motion.body.state == BodyState.HELD
        assert not outputs.motion_ready
        for _ in range(10):
            assert motion.step(motion.now + .02, .02) == held


async def test_coalesced_explicit_sleep_still_winds_down_without_initial_auto_tuck():
    runtime = Supervisor(Factory())
    motion, media = Motion(), Media()
    audio = AudioBridge(media, motion)
    outputs = RuntimeOutputs(runtime, audio, motion)
    assert motion.body.state == BodyState.HELD
    observer = None
    try:
        # No observer runs until all cloud transitions have completed.
        await engaged(runtime)
        runtime.fail(runtime.snapshot.scope, "provider_unavailable")
        await runtime.wait_for(lambda s: s.state == State.FAULT and s.resources_closed)
        runtime.sleep()
        await runtime.wait_for(lambda s: s.state == State.ASLEEP)
        observer = asyncio.create_task(outputs.watch())
        await until(lambda: motion.body.state == BodyState.WINDING_DOWN)
    finally:
        await runtime.aclose()
        await audio.finish_flush()
        if observer is not None:
            observer.cancel()
            await asyncio.gather(observer, return_exceptions=True)
        audio.close()


async def embodied_look(runtime, outputs, motion):
    """An ER look admitted at the output boundary, applied and holding."""
    er = proposal(runtime, "er-look", Channel.MOTION, "look_at", source=Source.EMBODIED)
    assert outputs.look_at(er, -25, -6, ttl=3) == "Queued look_at."
    for _ in range(40):
        motion.step(motion.now + .02, .02)
    assert motion.embodied_gaze() and motion.expression._look.pinned
    assert motion.pose.yaw == pytest.approx(-25)
    return er


async def test_primary_motion_preempts_an_embodied_look_and_ends_its_lease():
    async with rig() as (runtime, outputs, _audio, motion, _media):
        er = await embodied_look(runtime, outputs, motion)
        live = proposal(runtime, "live-look", Channel.MOTION, "look_right", source=Source.PRIMARY)
        assert outputs.motion(live) == "Queued look_right."
        assert not runtime.permits(er) and not motion.embodied_gaze()
        yaws = [motion.step(motion.now + .02, .02).yaw for _ in range(40)]
        assert max(yaws) == pytest.approx(-15, abs=.5)  # Live's own target, not ER's
        assert not motion.expression._look.pinned


@pytest.mark.parametrize("event", ["cancel", "interrupt", "sleep", "fault"])
async def test_cancel_interrupt_sleep_and_fault_end_an_embodied_look_lease(event):
    async with rig() as (runtime, outputs, _audio, motion, _media):
        er = await embodied_look(runtime, outputs, motion)
        if event == "cancel":
            assert runtime.revoke_effect(er.id).accepted
        elif event == "interrupt":
            runtime.interrupt()
        elif event == "sleep":
            runtime.sleep()
            await until(lambda: motion.body.state == BodyState.WINDING_DOWN)
        else:
            runtime.fail(runtime.snapshot.scope, "test_fault")
            assert motion.body.state == BodyState.HELD
        assert not runtime.permits(er)
        assert not motion.embodied_gaze() and motion._embodied_gaze is None
        for _ in range(100):
            motion.step(motion.now + .02, .02)
            look = motion.expression._look
            assert look is None or not look.pinned
