"""Policy and real runtime boundary regressions; no robot/model I/O."""
import asyncio
import time
from dataclasses import replace
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from loopy.behavior.behavior import (
    Act,
    BehaviorController,
    Interpretation,
    Manner,
    ReadBroker,
    ReadsClient,
    catalog,
)
from loopy.motion.expression import Cue, Expression, Offsets
from loopy.runtime.runtime import Channel, Effect, Source, Supervisor
from loopy.sound.mix import SidecarMixer
from tests.test_outputs import PCM, BlockedBuffer, proposal, rig, until
from tests.test_runtime import Factory, engaged


@pytest.fixture
async def policy():
    now = [time.monotonic()]
    runtime = Supervisor(Factory(), clock=lambda: now[0])
    await engaged(runtime)
    calls = []
    outputs = SimpleNamespace(motion_ready=True, speech_pending=False,
                              motion=lambda e, **kw: calls.append(e) or "Queued")
    controller = BehaviorController(runtime, outputs, Expression(), mode="on", clock=lambda: now[0],
                                    disposition=True)
    yield controller, runtime, now, calls
    await controller.close()
    await runtime.aclose()


def read(controller, *, role="user", text="Loopy, what is this?", ident="u", act=Act.QUESTION,
         provisional=False, holding=False, concentration=.95):
    evidence = controller.observe(role, text, utterance=ident, provisional=provisional, holding=holding)
    result = Interpretation(evidence, act, True, concentration, controller.clock())
    controller._read_done(evidence, result)
    return evidence, result


async def test_prefix_append_survives_but_correction_and_interrupt_invalidate(policy):
    c, runtime, now, calls = policy
    old, result = read(c, text="Loopy, what")
    c.observe("user", "Loopy, what is that?", utterance="u")
    c._read_done(old, result)
    assert c.interpretations["u"].evidence == old
    c.opportunity("end", "u")
    c.tick()
    assert len(calls) == 1
    corrected = c.observe("user", "Never mind. Don't react.", utterance="u")
    assert corrected.version > old.version
    c._read_done(old, result)
    assert not c._current(old)
    runtime.interrupt()
    c.tick()
    c._read_done(old, result)
    assert not c.interpretations


async def test_cognitive_expression_uses_existing_owner_and_yields_to_speech_view_and_interrupt(policy):
    c, runtime, now, calls = policy
    c.autonomy_enabled = True
    now[0] += 61
    c.outputs.speech_pending = True
    assert c.cognitive_cue('thought', 'reflect') is None
    c.outputs.speech_pending = False
    c.expression.view_held = True
    assert c.cognitive_cue('thought', 'reflect') is None
    c.expression.view_held = False
    effect = c.cognitive_cue('thought', 'reflect')
    assert effect and len(calls) == 1 and calls[0].source == Source.LOCAL_BEHAVIOR
    assert c.cognitive_cue('other-thought', 'perk') is None
    runtime.interrupt()
    assert not runtime.permits(calls[0])


async def test_held_view_consumes_head_reaction_without_policy_retries(policy):
    c, _, now, calls = policy
    c.expression.view_held = True
    read(c, role='assistant', text='Happy to!', act=Act.APPRECIATION)
    c.opportunity('onset', 'u')
    for _ in range(5):
        c.tick()
        now[0] += .1
    assert not calls
    c.expression.view_held = False
    c.tick()
    assert not calls  # Do not replay the obsolete nod when the view releases.
    c.expression.view_held = True
    read(c, ident='attention', act=Act.ADDRESS)
    c.opportunity('onset', 'attention')
    c.tick()
    assert [call.value for call in calls] == ['antennas']


@pytest.mark.parametrize("provisional,holding", [(True, False), (False, True), (True, True)])
async def test_unconfirmed_assistant_never_changes_manner_or_executes(policy, provisional, holding):
    c, _, _, calls = policy
    read(c, role="assistant", text="Let me look at that.", act=Act.JOKE,
         provisional=provisional, holding=holding)
    c.opportunity("onset", "u")
    c.tick()
    assert not calls and c.manner == Manner.NEUTRAL


async def test_repeated_reads_do_not_rearm_or_self_reinforce(policy):
    c, _, now, calls = policy
    _, result = read(c, act=Act.PLAY)
    original = c.disposition.play
    c._read_done(result.evidence, result)
    assert c.disposition.play == original
    read(c, role="assistant", text="Let's play.", ident="reply", act=Act.PLAY)
    assert c.disposition.play == original
    read(c, ident="q")
    for _ in range(8):
        c.opportunity("pause", "q")
        c.tick()
        now[0] += .1
    assert len(calls) == 1


async def test_appended_evidence_does_not_duplicate_pending_performance(policy):
    c, _, _, calls = policy
    read(c, text="Loopy, what is this?")
    c.opportunity("listening", "u")
    c.tick()
    read(c, text="Loopy, what is this? I'm curious.")
    c.opportunity("end", "u")
    c.tick()
    assert len(calls) == 1 and "u" not in c.last_performed


async def test_host_behavior_rehearsal():
    from tools.evaluation.simulate_robust_runtime import simulate
    result = await simulate(report=False, behavior=True)
    assert result["behavior_exercised"] and result["cloud_closed"]
    assert result["motor_writers"] == ["motor-writer"]
    assert not result["hardware_tested"]


async def test_correction_revokes_queued_performance(policy):
    c, runtime, _, calls = policy
    read(c)
    c.opportunity("listening", "u")
    c.tick()
    assert runtime.permits(calls[0])
    c.observe("user", "Never mind, that wasn't a question.", utterance="u")
    assert not runtime.permits(calls[0])
    assert "u" not in c.interpretations


async def test_manner_four_second_hold_with_distress_override(policy):
    c, _, now, _ = policy
    read(c)
    assert c.manner == Manner.CURIOUS
    now[0] += 1
    read(c, text="That was funny", ident="j", act=Act.JOKE)
    assert c.manner == Manner.CURIOUS
    read(c, text="I'm scared", ident="d", act=Act.DISTRESS)
    assert c.manner == Manner.SUPPORTIVE


async def test_expired_low_confidence_and_no_opportunity_are_not_actions(policy):
    c, _, now, calls = policy
    read(c, concentration=.3)
    c.opportunity("onset", "u")
    c.tick()
    assert not calls
    read(c, ident="v")
    c.tick()
    assert not calls
    c.opportunity("onset", "v", ttl=.1)
    now[0] += .2
    c.tick()
    assert not calls


async def test_local_cannot_speak_and_background_cannot_move(policy):
    _, runtime, now, _ = policy
    for channel in Channel:
        local = Effect(f"local-{channel}", runtime.snapshot.scope, Source.LOCAL_BEHAVIOR, channel, "x", now[0]+10)
        assert runtime.permits(local) == (channel in (Channel.MOTION, Channel.SOUND))
        assert not runtime.permits(replace(local, source=Source.BACKGROUND))
    assert not runtime.permits(replace(local, start_before=float("nan")))


async def test_shadow_does_not_gate_legacy_or_emit(policy):
    c, runtime, now, _ = policy
    shadow_calls = []
    expression = Expression()
    c = BehaviorController(runtime, SimpleNamespace(motion_ready=True, speech_pending=False,
                           motion=lambda *a, **k: shadow_calls.append(a)), expression,
                           mode="shadow", clock=lambda: now[0])
    read(c)
    c.opportunity("end", "u")
    c.tick()
    assert not shadow_calls and not expression.behavior_controlled
    assert any(e["kind"] == "performance" for e in c.trace.events)


def test_catalog_and_legacy_gates():
    entries = catalog()
    assert len({e.name for e in entries}) == len(entries)
    assert any(e.name == "sound:giggle" for e in entries)
    expr = Expression(clips_under_speech=True)
    expr.behavior_controlled = True
    expr._on_user_sentence(10, "Do it now.")
    expr.note_output_text(11, "That was hilarious!")
    expr.fire_cue(Cue("beat", "nod"), 12)
    assert not expr.command.holding(10) and expr._armed is None and expr.beats.beat is None


async def test_broker_coalesces_and_closes_without_leaking():
    block = asyncio.Event()
    started, completed = [], []
    async def fetch(item):
        started.append(item)
        await block.wait()
        return item
    broker = ReadBroker(fetch, lambda item, result: completed.append(result))
    broker.submit("first")
    await asyncio.sleep(0)
    broker.submit("second")
    broker.submit("last")
    block.set()
    await until(lambda: len(completed) == 2)
    assert started == ["first", "last"] and broker.coalesced == 1
    await broker.close()
    broker.submit("closed")
    assert broker.pending is None


async def test_reads_missing_or_malformed_fails_closed(policy):
    c, _, _, _ = policy
    evidence, _ = read(c)
    for payload in ({}, {"answers": {"act": {"choice": "joke", "_read": {"confidence": float("nan")}}}}):
        client = ReadsClient(transport=httpx.MockTransport(lambda req, payload=payload: httpx.Response(200, json=payload) if payload == {} else httpx.Response(200, text='{}')))
        assert await client.interpret(evidence) is None
        await client.close()
    def fail(_):
        raise httpx.ConnectError("offline")
    client = ReadsClient(transport=httpx.MockTransport(fail))
    assert await client.interpret(evidence) is None
    await client.close()


async def test_deliberate_priority_and_local_provenance():
    async with rig(playback=False) as (runtime, outputs, _, motion, _):
        deliberate = proposal(runtime, "nod", Channel.MOTION, "nod")
        outputs.motion(deliberate)
        motion.step(motion.now+.02, .02)
        local = Effect("local", runtime.snapshot.scope, Source.LOCAL_BEHAVIOR, Channel.MOTION,
                       "check_in", time.monotonic()+30, start_before=motion.now+2)
        assert "unavailable" in outputs.motion(local).lower()
        assert motion.expression.beats.source == "tool"
        runtime.revoke_effect("nod")
        # Allow the existing writer to brake and settle before a new request.
        for _ in range(100):
            motion.step(motion.now+.02, .02)
        local = replace(local, id="local2", start_before=motion.now+2)
        outputs.motion(local)
        for _ in range(30):
            motion.step(motion.now+.02, .02)
        assert motion.expression.beats.source == "local"
        motion.expression.interrupt(motion.now)
        assert motion.expression.beats.beat is None


async def test_opportunity_expires_while_braking_without_late_start():
    async with rig(playback=False) as (runtime, outputs, _, motion, _):
        emitted = []
        motion.performance_listener = lambda effect, now: emitted.append(effect.id)
        motion.expression.current_velocity = Offsets(yaw=20)
        motion.vel = replace(motion.vel, yaw=20)
        effect = Effect("late", runtime.snapshot.scope, Source.LOCAL_BEHAVIOR, Channel.MOTION,
                        "deadpan", time.monotonic()+30, start_before=motion.now+.01)
        assert outputs.motion(effect).startswith("Queued")
        assert motion._pending_head is not None
        for _ in range(150):
            motion.step(motion.now+.02, .02)
        assert "late" not in emitted and motion._pending_head is None


async def test_idle_sound_needs_no_speech_lease_and_wakes_consumer():
    async with rig() as (runtime, outputs, audio, _, media):
        audio.sidecar = SidecarMixer()
        audio.sidecar.notify = audio.wake_playback
        audio.sidecar.eligible_fn = audio.sound_idle
        # Restart only the empty test consumer so it sees the just-attached mixer.
        await audio.interrupt()
        effect = proposal(runtime, "sound", Channel.SOUND, "huh")
        assert runtime.claim_effect(effect).accepted
        assert audio._speech_effect is None
        audio.sidecar.offer(np.ones(4800, dtype=np.float32)*.1, name="huh", delay_s=0, effect=effect)
        await until(lambda: bool(media.samples))
        assert audio._speech_effect is None
        assert max(float(np.max(x)) for x in media.samples) > .05


async def test_real_sound_waits_for_idle_then_admits_nonzero_pcm():
    from loopy.sound import SoundPlayer

    async with rig() as (runtime, outputs, audio, _motion, media):
        player = SoundPlayer()
        player.attach(audio)
        await audio.interrupt()
        idle = [False]
        player.mixer.eligible_fn = audio.sound_idle = lambda: idle[0]
        effect = replace(proposal(runtime, 'delayed-tada', Channel.SOUND, 'tada'),
                         start_before=time.monotonic()+8, expires_at=time.monotonic()+16)
        assert outputs.sound(effect, player, {'sound': 'tada', 'about': 'situation'}) == 'Sound queued.'
        await asyncio.sleep(2.1)  # The old host deadline expired before this gap.
        assert not media.samples
        assert player.gate.played == [] and audio.stats()['sound_admitted_seconds'] == 0
        idle[0] = True
        await until(lambda: audio.stats()['sound_peak'] > .01)
        assert audio.stats()['sound_admitted_seconds'] > 0
        assert any(float(np.max(np.abs(x))) > .01 for x in media.samples)
        assert len(player.gate.played) == 1


async def test_brief_loss_of_idle_preserves_waiting_sound(monkeypatch):
    from loopy.sound import SoundPlayer

    async with rig() as (runtime, outputs, audio, _motion, _media):
        player = SoundPlayer()
        player.attach(audio)
        await audio.interrupt()
        idle = [True]
        player.mixer.eligible_fn = audio.sound_idle = lambda: idle[0]
        original = audio._next_play_item
        raced = asyncio.Event()
        async def racing_frame():
            frame = await original()
            if frame.sound_serial is not None and not raced.is_set():
                idle[0] = False
                raced.set()
            return frame
        monkeypatch.setattr(audio, '_next_play_item', racing_frame)
        effect = proposal(runtime, 'racing-sound', Channel.SOUND, 'tada')
        assert outputs.sound(effect, player, {'sound': 'tada', 'about': 'situation'}) == 'Sound queued.'
        await asyncio.wait_for(raced.wait(), 1)
        await asyncio.sleep(.05)
        assert player.mixer.snapshot() == ('wait', 'tada') and not player.gate.played
        idle[0] = True
        await until(lambda: audio.stats()['sound_peak'] > .01)


async def test_cancel_sound_during_blocked_admission_preserves_speech():
    async with rig() as (runtime, outputs, audio, _, media):
        audio.sidecar = SidecarMixer()
        audio.sidecar.notify = audio.wake_playback
        audio.sidecar.eligible_fn = audio.sound_idle
        await audio.interrupt()
        blocked = BlockedBuffer()
        audio.playback_buffer = blocked
        sound = proposal(runtime, "sound", Channel.SOUND, "huh")
        runtime.claim_effect(sound)
        audio.sidecar.offer(np.ones(9600, dtype=np.float32)*.4, name="huh", delay_s=0, effect=sound)
        await asyncio.wait_for(blocked.waiting.wait(), 1)
        speech = proposal(runtime)
        assert await outputs.speech(speech, PCM)
        runtime.revoke_effect("sound")
        blocked.release.set()
        await until(lambda: bool(blocked.admitted))
        samples = np.concatenate(blocked.admitted)
        # Sound amplitude .4 must never leak into admitted speech (.1526).
        assert np.max(samples) < .25 and np.max(samples) > .1
        assert runtime.permits(speech)
        assert not audio._reset_error


async def test_onset_delay_is_once_per_utterance_not_packet(monkeypatch):
    import loopy.devices.audio as reachy_audio
    real_sleep, delays = asyncio.sleep, []
    async def sleep(delay):
        if delay == .123:
            delays.append(delay)
            return
        await real_sleep(delay)
    monkeypatch.setattr(reachy_audio.asyncio, "sleep", sleep)
    async with rig() as (runtime, outputs, audio, _, media):
        audio.onset_delay = .123
        speech = proposal(runtime)
        outputs.begin_utterance("one")
        for _ in range(3):
            assert await outputs.speech(speech, PCM)
            await real_sleep(.01)
        outputs.begin_utterance("two")
        assert await outputs.speech(speech, PCM)
        await until(lambda: audio.outgoing.empty())
        assert len(delays) == 2


async def test_latest_context_is_idle_scoped_and_separate_from_job_fifo():
    import json

    from tests.test_gemini_runtime import rig as provider_rig
    async with provider_rig() as (runtime, provider, socket, outputs, _):
        outputs.speech_pending = True
        scope = runtime.snapshot.scope
        assert provider.enqueue_behavior("old", scope=scope, expires_at=time.monotonic()+5)
        assert provider.enqueue_behavior("latest", scope=scope, expires_at=time.monotonic()+5)
        assert provider.enqueue_context("job evidence", provenance="background")
        await asyncio.sleep(.06)
        assert not any('latest' in json.dumps(x.get('clientContent', {})) for x in socket.sent)
        outputs.speech_pending = False
        await until(lambda: any('latest' in str(x.get('clientContent', {})) for x in socket.sent))
        updates = [x['clientContent'] for x in socket.sent
                   if 'local_behavior' in json.dumps(x.get('clientContent', {}))]
        assert len(updates) == 1 and updates[0]['turnComplete'] is False
        assert all(x['clientContent']['turnComplete'] is False for x in socket.sent if 'clientContent' in x)
        assert not any('old' in json.dumps(x.get('clientContent', {})) for x in socket.sent)
        assert any('job evidence' in str(x.get('realtimeInput', {})) for x in socket.sent)
        outputs.speech_pending = True
        provider.enqueue_behavior("revoked", scope=scope, expires_at=time.monotonic()+5)
        runtime.interrupt()
        outputs.speech_pending = False
        await asyncio.sleep(.06)
        assert not any('revoked' in json.dumps(x.get('clientContent', {})) for x in socket.sent)


async def test_provider_early_text_is_provisional_and_holding_is_explicit():
    from tests.test_gemini_runtime import rig as provider_rig
    observations = []
    async with provider_rig(on_observation=lambda kind, **values: observations.append((kind, values))) as (_, _, socket, _, _):
        socket.push({"serverContent": {"outputTranscription": {"text": "Let me think."},
                                       "interactionStatus": "IN_PROGRESS"}})
        socket.push({"serverContent": {"turnComplete": True, "interactionStatus": "IN_PROGRESS"}})
        await until(lambda: any(kind == "turn_end" for kind, _ in observations))
        texts = [value for kind, value in observations if kind == "assistant_text"]
        assert texts[0]["provisional"] and not texts[0]["holding"]
        assert not texts[1]["provisional"] and texts[1]["holding"]
        assert texts[0]["utterance"] == texts[1]["utterance"]


async def test_sound_start_deadline_is_rechecked_after_capacity_wait():
    async with rig() as (runtime, _, audio, _, _):
        audio.sidecar = SidecarMixer()
        audio.sidecar.notify = audio.wake_playback
        audio.sidecar.eligible_fn = audio.sound_idle
        await audio.interrupt()
        blocked = BlockedBuffer()
        audio.playback_buffer = blocked
        effect = replace(proposal(runtime, "late-sound", Channel.SOUND, "huh"), start_before=time.monotonic()+.08)
        runtime.claim_effect(effect)
        audio.sidecar.offer(np.ones(4800, dtype=np.float32)*.1, name="huh", delay_s=0, effect=effect)
        await asyncio.wait_for(blocked.waiting.wait(), 1)
        await asyncio.sleep(.09)
        blocked.release.set()
        await asyncio.sleep(.03)
        assert not blocked.admitted
        assert audio.sidecar.snapshot()[0] == 'idle'


async def test_busy_window_retries_without_consuming_opportunity(policy):
    c, _, now, calls = policy
    read(c)
    c.opportunity('listening', 'u', ttl=2)
    c.expression.env.note_input_transcript(now[0])
    c.tick()
    assert not calls
    now[0] += .8
    c.tick()
    assert len(calls) == 1
    assert 'u' not in c.last_performed  # queued is not started
    c.started(calls[0], now[0])
    assert 'u' in c.last_performed


async def test_fragmented_input_has_one_utterance_and_final_event():
    from tests.test_gemini_runtime import rig as provider_rig
    events = []
    async with provider_rig(on_observation=lambda kind, **data: events.append((kind, data))) as (_, _, socket, _, _):
        for text in ('Loopy, ', 'why does ', 'rain fall?'):
            socket.push({'serverContent': {'inputTranscription': {'text': text}}})
        socket.push({'serverContent': {'outputTranscription': {'text': 'Water droplets grow heavy.'}}})
        await until(lambda: any(kind == 'assistant_text' for kind, _ in events))
        user = [event for kind, event in events if kind == 'user_text']
        assert len({event['user_utterance'] for event in user}) == 1
        assert user[-1]['text'] == 'Loopy, why does rain fall?'
        assert [event['provisional'] for event in user] == [True, True, True, False]


async def test_provider_reply_cannot_displace_pending_final_user_read(policy):
    from tests.test_gemini_runtime import rig as provider_rig

    c, _, _, calls = policy
    release = asyncio.Event()
    started = []

    async def fetch(item):
        started.append(item)
        await release.wait()
        return Interpretation(item, Act.QUESTION, True, .99, c.clock())

    c.broker = ReadBroker(fetch, c._read_done)

    def observe(kind, **data):
        if kind not in ('user_text', 'assistant_text'):
            return
        user = kind == 'user_text'
        ident = data['user_utterance'] if user else data['utterance']
        c.observe('user' if user else 'assistant', data['text'], utterance=ident,
                  provisional=data['provisional'], holding=data.get('holding', False))
        if user and not data['provisional']:
            c.opportunity('listening', ident, ttl=2)

    async with provider_rig(on_observation=observe) as (_, _, socket, _, _):
        socket.push({'serverContent': {'inputTranscription': {'text': 'Loopy, why?'}}})
        await until(lambda: len(started) == 1)
        socket.push({'serverContent': {'outputTranscription': {'text': 'Because '}}})
        socket.push({'serverContent': {'outputTranscription': {'text': 'of gravity.'},
                                      'turnComplete': True, 'interactionStatus': 'IDLE'}})
        await until(lambda: any(e.role == 'assistant' and not e.provisional
                                for e in c.evidence.values()))
        assert c.broker.pending.role == 'user' and not c.broker.pending.provisional
        release.set()
        await until(lambda: len(started) == 2)
        await until(lambda: bool(c.semantic_seen))
        c.tick()
        assert len(calls) == 1
        assert [e.provisional for e in started] == [True, False]


async def test_overflow_does_not_turn_tail_into_new_semantics(policy):
    c, _, _, calls = policy
    old, result = read(c)
    assert c.observe('user', 'x'*8193, utterance='u') is None
    c._read_done(old, result)
    c.opportunity('end', 'u')
    c.tick()
    assert not calls


async def test_active_scoped_sound_does_not_resume_after_speech():
    async with rig() as (runtime, outputs, audio, _, _):
        audio.sidecar = SidecarMixer()
        audio.sidecar.notify = audio.wake_playback
        audio.sidecar.eligible_fn = audio.sound_idle
        await audio.interrupt()
        sound = proposal(runtime, 'tail', Channel.SOUND, 'huh')
        runtime.claim_effect(sound)
        audio.sidecar.offer(np.ones(24000, dtype=np.float32)*.1, name='huh', delay_s=0, effect=sound)
        await until(lambda: audio.sidecar.snapshot()[0] == 'play')
        await outputs.speech(proposal(runtime), PCM)
        await until(lambda: audio.sidecar.snapshot()[0] == 'idle')
        assert audio.sidecar._cursor == 0


def test_active_sound_is_cancelled_when_user_listening_returns():
    eligible = [True]
    mixer = SidecarMixer()
    mixer.eligible_fn = lambda: eligible[0]
    mixer.offer(np.ones(24000, dtype=np.float32)*.1, name="huh", delay_s=0)
    mixer.mix(np.zeros(480, dtype=np.float32))
    assert mixer.snapshot()[0] == "play"
    eligible[0] = False
    assert mixer.wants_idle()  # for one frame more, in which it fades
    last = mixer.mix(np.zeros(480, dtype=np.float32))
    assert abs(last[-1]) < .001 < .09 < last[0] and mixer.last_outcome == "yielded"
    assert not mixer.wants_idle() and mixer.snapshot()[0] == "idle"
    eligible[0] = True
    assert not mixer.wants_idle()


async def test_sleep_cancels_active_read_and_coalesced_pending(policy):
    c, runtime, _, _ = policy
    entered, cancelled = asyncio.Event(), asyncio.Event()
    seen = []
    async def fetch(item):
        seen.append(item)
        entered.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()
    c.broker = ReadBroker(fetch, c._read_done)
    c.observe('user', 'Loopy, what is that?', utterance='a')
    await entered.wait()
    c.observe('user', 'Loopy, look here.', utterance='b')
    runtime.sleep()
    c.tick()
    await asyncio.wait_for(cancelled.wait(), 1)
    assert len(seen) == 1 and c.broker.pending is None


async def test_stillness_releases_for_deliberate_nod_without_disabling_tracking():
    async with rig(playback=False) as (runtime, outputs, _, motion, _):
        motion.tracking = motion.expression.tracking = motion._local_tracking = True
        effect = Effect('still', runtime.snapshot.scope, Source.LOCAL_BEHAVIOR, Channel.MOTION,
                        'behavior_still', time.monotonic()+30, start_before=motion.now+1)
        outputs.motion(effect)
        for _ in range(25):
            motion.step(motion.now+.02, .02)
        assert motion.paused and not motion.tracking
        deliberate = proposal(runtime, 'deliberate', Channel.MOTION, 'nod')
        outputs.motion(deliberate)
        for _ in range(30):
            motion.step(motion.now+.02, .02)
        assert not motion.paused and motion.tracking
        assert not runtime.permits(effect)
        assert motion.expression.beats.source == 'tool'


@pytest.mark.parametrize('act,name', [(Act.ADDRESS,'perk'),(Act.QUESTION,'curious'),(Act.REFLECT,'reflect'),
                                     (Act.JOKE,'amused'),(Act.DISTRESS,'support'),(Act.CORRECTION,'still'),
                                     (Act.APPRECIATION,'acknowledge'), (Act.SURPRISE,'surprised')])
@pytest.mark.parametrize('familiarity', [0., 1.])
async def test_real_composer_executes_catalog_and_starts_before_deadline(act, name, familiarity):
    from loopy.devices.audio import AudioBridge
    from loopy.motion.body import BodyState
    from loopy.motion.motion import Motion
    from loopy.motion.outputs import RuntimeOutputs
    from tests.test_outputs import Media
    now = [100.]
    runtime = Supervisor(Factory(), clock=lambda: now[0])
    motion = Motion(track=False)
    motion.now = now[0]
    audio = AudioBridge(Media(), motion)
    outputs = RuntimeOutputs(runtime, audio, motion)
    await engaged(runtime)
    await audio.finish_flush()
    motion.body.state = BodyState.AWAKE
    motion.expression.ease.value = familiarity
    for _ in range(120):
        now[0] += .02
        motion.step(now[0], .02)
    controller = BehaviorController(runtime, outputs, motion.expression, mode='on', clock=lambda: now[0])
    motion.performance_listener = controller.started
    try:
        read(controller, act=act)
        opportunity = controller.opportunity('end', 'u')
        origin = motion.pose
        path = []
        for _ in range(180):
            controller.tick()
            now[0] += .02
            path.append(motion.step(now[0], .02))
        starts = [e for e in controller.trace.events if e['kind']=='performance' and e['state']=='started']
        assert len(starts) == 1 and starts[0]['at'] < opportunity.expires_at
        if name != 'still':
            assert any(sum(abs(getattr(p, field)-getattr(origin, field)) for field in ('roll','pitch','yaw','left','right')) > 1 for p in path)
        if name == 'curious':
            # The authored tilt, or as much of it as the shell envelope allows at this pose.
            from loopy.motion.reach import pose_clear
            room = max(r for r in np.arange(0, 12.01, .02) if pose_clear(
                origin.roll + r, origin.pitch, origin.yaw, origin.body, origin.x, origin.y, origin.z))
            assert room > 3
            assert max(p.roll-origin.roll for p in path) == pytest.approx(min(12*(.4+.6*familiarity), room), abs=.15)
            assert path[-1].roll == pytest.approx(origin.roll, abs=.15)
            assert max(abs(p.yaw-origin.yaw) for p in path) < .15
            assert max(abs(p.pitch-origin.pitch) for p in path) < .15
        assert any(e.get('state') == 'release_started' for e in controller.trace.events)
    finally:
        await controller.close()
        await runtime.aclose()
        await audio.finish_flush()
        audio.close()
