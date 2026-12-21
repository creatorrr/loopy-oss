"""Real provider/supervisor protocol with synthetic transport and bounded outputs."""
import asyncio
import base64
import json
import time
from contextlib import asynccontextmanager

import cv2
import numpy as np
import pytest

from loopy.contracts.observations import ObservationHub
from loopy.providers.gemini_runtime import GeminiConfig, GeminiProvider, ProviderFault
from loopy.runtime.runtime import State, Supervisor


def video_fixture():
    return cv2.imencode('.jpg', np.zeros((8, 8, 3), np.uint8))[1].tobytes()


class Socket:
    def __init__(self):
        self.events = asyncio.Queue()
        self.sent = []
        self.closed = 0
        self.close_failures = 0
        self.send_gate = asyncio.Event()
        self.send_gate.set()
        self.push({'setupComplete': {}})

    def push(self, event):
        self.events.put_nowait(json.dumps(event))

    async def recv(self):
        return await self.events.get()

    async def send(self, text):
        await self.send_gate.wait()
        self.sent.append(json.loads(text))

    async def close(self):
        self.closed += 1
        if self.close_failures:
            self.close_failures -= 1
            raise RuntimeError('simulated close failure')


class Outputs:
    motion_ready = True
    speech_pending = False

    def __init__(self, runtime, *, blocked=False):
        self.runtime = runtime
        self.started = asyncio.Event()
        self.gate = asyncio.Event()
        if not blocked:
            self.gate.set()
        self.spoken = []
        self.effects = []
        self.revoked = 0
        runtime.bind_output_revoker(self.revoke)

    def revoke(self):
        self.revoked += 1
        self.spoken.clear()

    async def speech(self, effect, data):
        self.started.set()
        await self.gate.wait()
        if self.runtime.permits(effect):
            self.spoken.append((effect, data))
            return True
        return False

    def body_tool(self, effect, args, **kwargs):
        result = self.motion(effect)
        return {'result': result, 'status': 'queued' if result.startswith('Queued') else 'rejected', 'physical_completion':'unconfirmed'}

    def motion(self, effect, **kwargs):
        receipt = self.runtime.claim_effect(effect)
        if receipt.accepted:
            self.effects.append(effect)
            return 'Queued. Physical completion is not confirmed.'
        return 'Rejected. Nothing queued.'


async def until(predicate, timeout=1):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(.001)


@asynccontextmanager
async def rig(*, blocked=False, config=None, clock=time.monotonic, **kwargs):
    socket = Socket()
    hub = ObservationHub(clock=clock)
    async def opener():
        return socket
    runtime = Supervisor(lambda: provider, clock=clock)
    outputs = Outputs(runtime, blocked=blocked)
    provider = GeminiProvider(runtime, outputs, hub, opener, config=config, clock=clock, **kwargs)
    try:
        runtime.wake()
        await runtime.wait_for(lambda s: s.state == State.ENGAGED)
        yield runtime, provider, socket, outputs, hub
    finally:
        await runtime.aclose()


def audio(data=bytes(960)):
    return {'serverContent': {'modelTurn': {'parts': [{'inlineData': {
        'mimeType': 'audio/pcm;rate=24000', 'data': base64.b64encode(data).decode()}}]}}}


def nod(ident='nod-1'):
    return {'toolCall': {'functionCalls': [{'id': ident, 'name': 'move_view',
                                           'args': {'horizontal': 15, 'vertical': 0}}]}}


def capability_notices(socket):
    return [m for m in socket.sent if 'clientContent' in m and 'Runtime capability update:' in json.dumps(m)]


def operator_stops(socket):
    return [m for m in socket.sent if 'clientContent' in m and 'The operator interrupted' in json.dumps(m)]


async def test_open_is_deferred_setup_confirmed_and_close_idempotent():
    async with rig() as (runtime, provider, socket, outputs, hub):
        setup = socket.sent[0]['setup']
        assert setup['model'] == 'models/gemini-3.8-live-extended-thinking'
        generation = setup['generationConfig']
        assert generation['thinkingConfig'] == {'thinkingLevel': 'LOW', 'includeThoughts': True}
        assert generation['mediaResolution'] == 'MEDIA_RESOLUTION_MEDIUM'
        assert generation['speechConfig']['voiceConfig']['prebuiltVoiceConfig']['voiceName'] == 'Laomedeia'
        assert {'googleSearch': {}} in setup['tools']
        assert all(f['behavior'] == 'NON_BLOCKING' for tool in setup['tools']
                   for f in tool.get('functionDeclarations', []))
        assert 'Camera currently unavailable' not in setup['systemInstruction']['parts'][0]['text']
        from loopy.prompts.texts import LIVE_VOICE_RULES
        assert setup['systemInstruction']['parts'][0]['text'].startswith(LIVE_VOICE_RULES)
        assert provider.ready
    assert socket.closed == 1
    await provider.close()
    assert socket.closed == 1


async def test_setup_sends_user_selected_end_of_speech_silence():
    async with rig() as (runtime, provider, socket, outputs, hub):
        vad = socket.sent[0]['setup']['realtimeInputConfig']['automaticActivityDetection']
        assert vad == {'disabled': False, 'silenceDurationMs': 600}
    async with rig(config=GeminiConfig(vad_silence_ms=None)) as (runtime, provider, socket, outputs, hub):
        assert 'realtimeInputConfig' not in socket.sent[0]['setup']
    for bad in (50, 5000, 500.0):
        with pytest.raises(ValueError):
            GeminiConfig(vad_silence_ms=bad)


async def test_setup_hints_english_transcription_with_the_names():
    from loopy.prompts.texts import LIVE_VOICE_RULES

    async with rig() as (runtime, provider, socket, outputs, hub):
        setup = socket.sent[0]['setup']
        assert setup['inputAudioTranscription'] == {
            'languageCodes': ['en-US'], 'customVocabulary': ['Loopy', 'Hey Loopy', 'Diwank']}
        assert setup['outputAudioTranscription'] == {}
        # The hint shapes only the transcript; the model's spoken language stays a prompt rule.
        assert 'English is your only fluent spoken language' in LIVE_VOICE_RULES
        assert setup['systemInstruction']['parts'][0]['text'].startswith(LIVE_VOICE_RULES)


@pytest.mark.parametrize('events,error', [
    ([{'usageMetadata': {'totalTokenCount': 0}}, {'setupComplete': {}}], None),
    ([{'usageMetadata': {}}, {'error': {'message': 'denied'}}], 'gemini_setup_rejected'),
    ([{'toolCall': {'functionCalls': []}}], 'unexpected_event_before_setup'),
])
async def test_setup_tolerates_only_accounting_metadata_before_ready(events, error):
    socket = Socket()
    socket.events.get_nowait()
    for event in events:
        socket.push(event)
    async def opener():
        return socket
    runtime = Supervisor(lambda: provider)
    provider = GeminiProvider(runtime, Outputs(runtime), ObservationHub(), opener)
    try:
        if error:
            with pytest.raises(ProviderFault, match=error):
                await provider.open()
            assert not provider.ready
        else:
            await provider.open()
            assert provider.ready
    finally:
        await provider.close()
        await runtime.aclose()


async def test_metadata_stream_does_not_extend_setup_deadline():
    class Accounting(Socket):
        async def recv(self):
            return json.dumps({'usageMetadata': {}})
    socket = Accounting()
    async def opener():
        return socket
    runtime = Supervisor(lambda: provider)
    provider = GeminiProvider(runtime, Outputs(runtime), ObservationHub(), opener,
                              config=GeminiConfig(setup_timeout=.02))
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(provider.open(), .5)
        assert not provider.ready
    finally:
        await provider.close()
        await runtime.aclose()


async def test_capability_notices_wait_for_idle_and_playback_and_keep_latest_state():
    async with rig() as (_, provider, socket, outputs, hub):
        provider.interaction_status = 'IN_PROGRESS'
        outputs.speech_pending = True
        hub.publish_video(video_fixture())
        await until(lambda: provider._cap_notice is not None)
        hub.withdraw_camera('test_loss')
        await until(lambda: not provider._last_caps.camera)
        def notices():
            return [m['clientContent']['turns'][0]['parts'][0]['text'] for m in socket.sent
                    if 'clientContent' in m and 'Runtime capability update:' in json.dumps(m)]
        assert not notices()
        assert not provider.capabilities.camera
        provider.interaction_status = 'IDLE'
        provider._send_ready.set()
        await asyncio.sleep(.02)
        assert not notices()
        outputs.speech_pending = False
        provider._send_ready.set()
        await until(lambda: len(notices()) == 1)
        assert 'no fresh visual evidence' in notices()[0]
        assert all(m['clientContent']['turnComplete'] is False for m in socket.sent if 'clientContent' in m)


async def test_waking_snapshot_is_not_frozen_in_system_prompt_and_backend_still_checks_readiness():
    from loopy.prompts import SessionCaps

    current = [SessionCaps(motion=False, tracking=False)]
    async with rig(capabilities=lambda: current[0], config=GeminiConfig(tracking=True)) as (_, provider, socket, outputs, hub):
        setup = socket.sent[0]['setup']
        text = setup['systemInstruction']['parts'][0]['text']
        assert 'Motion currently unavailable' not in text
        assert 'Local face tracking unavailable' not in text
        assert 'latest runtime capability notice and tool result are authoritative' in text
        assert 'do not infer that a declared tool is disabled' in text
        assert any(f['name'] == 'move_view' for tool in setup['tools'] for f in tool.get('functionDeclarations', []))
        await until(lambda: len(capability_notices(socket)) == 1)
        assert 'Motion currently unavailable' in json.dumps(capability_notices(socket)[0])
        socket.push(nod('while-waking'))
        await until(lambda: any('Body unavailable' in json.dumps(m) for m in socket.sent))
        assert not outputs.effects
        current[0] = SessionCaps(motion=True, tracking=True)
        provider._send_ready.set()
        await until(lambda: len(capability_notices(socket)) == 2)
        assert 'Motion currently available' in json.dumps(capability_notices(socket)[-1])
        socket.push(nod('awake'))
        await until(lambda: len(outputs.effects) == 1)


async def test_unchanged_capabilities_are_not_repeated_after_idle_interactions():
    async with rig() as (_, provider, socket, outputs, hub):
        await until(lambda: len(capability_notices(socket)) == 1)
        for _ in range(2):
            socket.push({'serverContent': {'turnComplete': True, 'interactionStatus': 'IN_PROGRESS'}})
            await until(lambda: provider.interaction_status == 'IN_PROGRESS')
            assert len(capability_notices(socket)) == 1
            socket.push({'serverContent': {'turnComplete': True, 'interactionStatus': 'IDLE'}})
            await until(lambda: provider.interaction_status == 'IDLE')
        await asyncio.sleep(.06)
        assert provider.metrics['capability_notices'] == 1
        assert all(m['clientContent']['turnComplete'] is False for m in capability_notices(socket))


async def test_capability_transitions_that_revert_before_delivery_need_no_notice():
    from loopy.prompts import SessionCaps

    current = [SessionCaps(motion=True)]
    async with rig(capabilities=lambda: current[0]) as (_, provider, socket, outputs, _):
        await until(lambda: len(capability_notices(socket)) == 1)
        outputs.speech_pending = True
        current[0] = SessionCaps(motion=False)
        provider._send_ready.set()
        await until(lambda: not provider._last_caps.motion)
        assert provider._cap_notice is not None
        current[0] = SessionCaps(motion=True)
        provider._send_ready.set()
        await until(lambda: provider._last_caps.motion and provider._cap_notice is None)
        outputs.speech_pending = False
        provider._send_ready.set()
        await asyncio.sleep(.06)
        assert len(capability_notices(socket)) == 1


async def test_token_drop_refresh_coalesces_and_waits_for_idle_playback_using_latest_caps():
    from loopy.prompts import SessionCaps

    current = [SessionCaps(motion=True)]
    async with rig(capabilities=lambda: current[0]) as (_, provider, socket, outputs, hub):
        await until(lambda: len(capability_notices(socket)) == 1)
        provider.interaction_status = 'IN_PROGRESS'
        outputs.speech_pending = True
        for count in (41767, 42684, 18434, 18434, 18000):
            socket.push({'usageMetadata': {'promptTokenCount': count}})
        await until(lambda: provider.metrics['prompt_token_drops'] == 2)
        current[0] = SessionCaps(motion=False)
        provider._send_ready.set()
        await until(lambda: not provider._last_caps.motion)
        assert len(capability_notices(socket)) == 1
        socket.push({'serverContent': {'turnComplete': True, 'interactionStatus': 'IDLE'}})
        await until(lambda: provider.interaction_status == 'IDLE')
        assert len(capability_notices(socket)) == 1
        outputs.speech_pending = False
        provider._send_ready.set()
        await until(lambda: len(capability_notices(socket)) == 2)
        assert 'Motion currently unavailable' in json.dumps(capability_notices(socket)[-1])
        # Invalid/absent/repeated accounting must not cause a notice feedback loop.
        for count in (None, True, -1, '17000', 18000):
            socket.push({'usageMetadata': {'promptTokenCount': count}})
        await asyncio.sleep(.06)
        assert len(capability_notices(socket)) == 2
        assert provider.metrics['prompt_token_drops'] == 2


async def test_video_slows_only_during_audible_speech():
    now = [10.]
    async with rig(clock=lambda: now[0]) as (_, provider, _, outputs, hub):
        hub.publish_video(video_fixture())
        await until(lambda: provider.metrics['video_frames'] == 1)
        outputs.speech_audible = True
        now[0] = 11.1
        hub.publish_video(video_fixture())
        await asyncio.sleep(.06)
        assert provider.metrics['video_frames'] == 1
        now[0] = 12.1
        await until(lambda: provider.metrics['video_frames'] == 2)
        outputs.speech_audible = False
        outputs.speech_pending = True  # Future reserve is not audible speech.
        now[0] = 13.2
        hub.publish_video(video_fixture())
        await until(lambda: provider.metrics['video_frames'] == 3)


async def test_quiet_manual_greeting_waits_once_and_is_interruptible_before_reply():
    from loopy.prompts import GREETING

    now = [10.]
    async with rig(clock=lambda: now[0]) as (_, provider, socket, _, _):
        provider.request_greeting()
        assert provider.try_offer_audio(bytes(640))  # Quiet microphone still flows.
        await until(lambda: not provider._input)
        assert not any(m.get('realtimeInput', {}).get('text') == GREETING for m in socket.sent)
        now[0] = 11.1
        provider._send_ready.set()
        await until(lambda: provider._greeting is None)
        assert sum(m.get('realtimeInput', {}).get('text') == GREETING for m in socket.sent) == 1
        assert provider.interaction_status == 'IN_PROGRESS'
        assert provider.interrupt().accepted
        assert provider._quarantine_until is not None


@pytest.mark.parametrize('cause', ['audio', 'transcript', 'interrupt', 'retained', 'expired'])
async def test_first_request_or_cancellation_suppresses_greeting(cause):
    from loopy.prompts import GREETING

    now = [10.]
    async with rig(clock=lambda: now[0]) as (_, provider, socket, _, hub):
        voiced = (1000).to_bytes(2, 'little', signed=True) * 320
        retained = [hub.publish_audio(voiced)] if cause == 'retained' else []
        provider.request_greeting(retained)
        if cause == 'audio':
            assert provider.try_offer_audio(voiced)
        elif cause == 'transcript':
            socket.push({'serverContent': {'inputTranscription': {'text': 'A question.'}}})
            await until(lambda: provider._input_voiced)
        elif cause == 'interrupt':
            provider.interrupt()
        now[0] = 15. if cause == 'expired' else 11.1
        provider._send_ready.set()
        await until(lambda: provider._greeting is None)
        assert not any(m.get('realtimeInput', {}).get('text') == GREETING for m in socket.sent)


async def test_blocked_audio_admission_cannot_delay_interruption_or_later_audio():
    async with rig(blocked=True) as (runtime, provider, socket, outputs, hub):
        prior = runtime.snapshot.scope
        socket.push(audio())
        await outputs.started.wait()
        socket.push(audio())
        socket.push({'serverContent': {'interrupted': True}})
        await until(lambda: provider.metrics['interruptions'] == 1)
        assert runtime.snapshot.scope.revision == prior.revision + 1
        assert provider.queued_audio_seconds == 0
        outputs.gate.set()
        socket.push(audio(b'\x01\x00' * 480))
        await until(lambda: len(outputs.spoken) == 1)
        assert outputs.spoken[0][0].scope == runtime.snapshot.scope
        assert outputs.spoken[0][1] == b'\x01\x00' * 480


async def test_fragmented_holdings_do_not_reach_expression_cues_and_are_counted_per_turn():
    heard = []
    async with rig(on_text=lambda role, text: heard.append((role, text))) as (_, provider, socket, _, _):
        socket.push({'serverContent': {'inputTranscription': {'text': 'A riddle, please.'},
                                      'outputTranscription': {'text': 'Let me '},
                                      'interactionStatus': 'IN_PROGRESS'}})
        socket.push({'serverContent': {'outputTranscription': {'text': 'think of a riddle.'},
                                      'turnComplete': True, 'interactionStatus': 'IN_PROGRESS'}})
        await until(lambda: provider.metrics['holding_utterances'] == 1)
        assert heard == [('user', 'A riddle, please.')]
        assert provider.metrics['turn_holdings'] == 1
        socket.push({'serverContent': {'outputTranscription': {'text': 'Still thinking.'},
                                      'turnComplete': True, 'interactionStatus': 'IN_PROGRESS'}})
        await until(lambda: provider.metrics['turn_holdings'] == 2)
        socket.push({'serverContent': {'outputTranscription': {'text': 'What has keys '}}})
        socket.push({'serverContent': {'outputTranscription': {'text': 'but no locks?'},
                                      'turnComplete': True, 'interactionStatus': 'IDLE'}})
        await until(lambda: len(heard) == 2)
        assert heard[-1] == ('assistant', 'What has keys but no locks?')
        assert provider.metrics['utterances'] == 3
        assert provider.metrics['holding_utterances'] == 2
        assert provider.metrics['turn_holdings'] == 0


@pytest.mark.parametrize('operator', [True, False])
async def test_interruption_discards_partial_cue_text_and_does_not_restart_it(operator):
    heard = []
    async with rig(on_text=lambda role, text: heard.append((role, text))) as (_, provider, socket, _, _):
        socket.push({'serverContent': {'outputTranscription': {'text': 'Here is a riddle'},
                                      'interactionStatus': 'IN_PROGRESS'}})
        await until(lambda: bool(provider._utterance_text))
        if operator:
            assert provider.interrupt().accepted
        socket.push({'serverContent': {'outputTranscription': {'text': 'that you did not ask for.'},
                                      'interrupted': not operator, 'turnComplete': True,
                                      'interactionStatus': 'IDLE'}})
        await until(lambda: provider.interaction_status == 'IDLE')
        assert not heard and not provider._utterance_text
        socket.push({'serverContent': {'outputTranscription': {'text': 'The new answer.'},
                                      'turnComplete': True, 'interactionStatus': 'IDLE'}})
        await until(lambda: bool(heard))
        assert heard == [('assistant', 'The new answer.')]


async def test_cue_text_is_bounded_without_discarding_audio():
    heard = []
    async with rig(on_text=lambda role, text: heard.append((role, text))) as (_, provider, socket, outputs, _):
        event = audio()
        event['serverContent']['outputTranscription'] = {'text': 'x' * 9000}
        socket.push(event)
        await until(lambda: bool(outputs.spoken))
        assert not provider._utterance_text and provider._text_overflow
        socket.push({'serverContent': {'turnComplete': True, 'interactionStatus': 'IDLE'}})
        await until(lambda: provider.metrics['utterances'] == 1)
        assert not heard and not provider._text_overflow


async def test_packets_share_one_speech_lease_until_interrupted():
    async with rig() as (runtime, provider, socket, outputs, hub):
        socket.push(audio())
        socket.push(audio())
        await until(lambda: len(outputs.spoken) == 2)
        assert outputs.spoken[0][0] is outputs.spoken[1][0]
        old = outputs.spoken[0][0]
        socket.push({'serverContent': {'interrupted': True}})
        socket.push(audio())
        await until(lambda: len(outputs.spoken) == 1 and outputs.spoken[0][0] != old)


async def test_native_cancellation_revokes_an_already_accepted_motion_and_replay():
    async with rig() as (runtime, provider, socket, outputs, hub):
        socket.push(nod())
        await until(lambda: len(outputs.effects) == 1)
        accepted = outputs.effects[0]
        assert runtime.permits(accepted)
        socket.push({'toolCallCancellation': {'ids': ['nod-1']}})
        await until(lambda: provider.metrics['tool_cancellations'] == 1)
        assert not runtime.permits(accepted)
        socket.push(nod())
        await asyncio.sleep(.02)
        assert len(outputs.effects) == 1


async def test_duration_overload_faults_explicitly_instead_of_dropping_speech():
    config = GeminiConfig(audio_queue_seconds=.05)
    async with rig(blocked=True, config=config) as (runtime, provider, socket, outputs, hub):
        socket.push(audio())
        await outputs.started.wait()
        socket.push(audio(bytes(2402)))
        await runtime.wait_for(lambda s: s.state == State.FAULT)
        assert provider.fault == 'speaker_admission_overload'
        assert not outputs.spoken
        assert provider.queued_audio_seconds == 0


async def test_camera_loss_withdraws_capability_without_ending_voice():
    now = [10.]
    async with rig(clock=lambda: now[0]) as (runtime, provider, socket, outputs, hub):
        hub.publish_video(video_fixture())
        await until(lambda: provider.metrics['video_frames'] == 1)
        assert provider.capabilities.camera
        now[0] += 4
        await until(lambda: any('no fresh visual evidence' in json.dumps(m)
                               for m in socket.sent[1:]))
        assert not provider.capabilities.camera
        assert runtime.snapshot.state == State.ENGAGED
        socket.push(audio())
        await until(lambda: len(outputs.spoken) == 1)
        hub.publish_video(video_fixture())
        await until(lambda: provider.metrics['video_frames'] == 2)


async def test_turn_complete_filler_is_not_idle():
    async with rig() as (runtime, provider, socket, outputs, hub):
        socket.push({'serverContent': {'turnComplete': True, 'interactionStatus': 'IN_PROGRESS'}})
        await until(lambda: provider.interaction_status == 'IN_PROGRESS')
        assert provider.enqueue_context('fresh evidence', provenance='test')
        await asyncio.sleep(.05)
        assert not any('fresh evidence' in json.dumps(m) for m in socket.sent)
        socket.push({'serverContent': {'turnComplete': True, 'interactionStatus': 'IDLE'}})
        await until(lambda: any('fresh evidence' in json.dumps(m) for m in socket.sent))


async def test_microphone_ingress_bounded_and_sends_real_pcm_without_extra_capture():
    async with rig() as (runtime, provider, socket, outputs, hub):
        observed = hub.publish_audio(bytes(640))
        assert provider.offer_audio(observed)
        await until(lambda: any('audio' in m.get('realtimeInput', {}) for m in socket.sent))
        message = next(m for m in socket.sent if 'audio' in m.get('realtimeInput', {}))
        assert message['realtimeInput']['audio']['mimeType'] == 'audio/pcm;rate=16000'
        assert base64.b64decode(message['realtimeInput']['audio']['data']) == observed.pcm
        socket.send_gate.clear()
        provider.offer_audio(bytes(32000))
        await asyncio.sleep(.01)
        provider.offer_audio(bytes(32000))
        assert not provider.offer_audio(bytes(32002))
        assert provider.fault == 'microphone_admission_overload'
        socket.send_gate.set()


async def test_goaway_revokes_old_outputs_and_requires_host_rollover():
    async with rig() as (runtime, provider, socket, outputs, hub):
        socket.push(nod())
        await until(lambda: len(outputs.effects) == 1)
        old = outputs.effects[0]
        socket.push({'sessionResumptionUpdate': {'resumable': True, 'newHandle': 'private-handle'}})
        socket.push({'goAway': {'timeLeft': '30s'}})
        await runtime.wait_for(lambda s: s.state == State.FAULT)
        assert provider.rollover_requested
        assert provider.resume_handle == 'private-handle'
        assert not runtime.permits(old)
        await until(lambda: socket.closed == 1)


async def test_quiet_goaway_transfers_receipts_and_context_without_replaying_effects():
    from loopy.contracts.situation import freeze

    now = [100.]
    async with rig(clock=lambda: now[0], context_sources=lambda: {'memory:one'}) as (runtime, p, socket, outputs, _):
        socket.push(nod('completed-before-reconnect'))
        await until(lambda: any('toolResponse' in message for message in socket.sent))
        assert len(outputs.effects) == 1
        p._external_context_sent.add('activity:look:result')
        socket.push({'sessionResumptionUpdate': {'resumable': True, 'newHandle': 'private-resume'}})
        await until(lambda: p.resume_handle == 'private-resume')
        socket.push({'goAway': {'timeLeft': '30s'}})
        await runtime.wait_for(lambda s: s.state == State.FAULT)
        continuation = p.take_continuation()
        assert continuation is not None
        assert p.take_continuation() is None
        assert 'private-resume' not in repr(continuation)

    observed = []
    async with rig(clock=lambda: now[0], continuation=continuation,
                   situation=lambda: freeze('new-host-epoch', {'conversation': ['current']}),
                   on_observation=lambda kind, **values: observed.append((kind, values))) as (_, p, socket, outputs, _):
        assert socket.sent[0]['setup']['sessionResumption'] == {'handle': 'private-resume'}
        assert p.resumed
        assert any(kind == 'provider_context_restored' and values['evidenceIds'] == ['memory:one']
                   for kind, values in observed)
        # A replay gets its original receipt; the new owner never executes it.
        socket.push(nod('completed-before-reconnect'))
        await until(lambda: any('toolResponse' in message for message in socket.sent))
        assert outputs.effects == []
        socket.push(nod('new-after-reconnect'))
        await until(lambda: len(outputs.effects) == 1)
        assert outputs.effects[0].id == 'new-after-reconnect'
        # A withdrawn result retained by the resumed provider still demands
        # a fresh session, despite a fresh orientation having been supplied.
        p.invalidate_context_prefix('activity:look:')
        assert p._context_refresh_requested


async def test_input_after_resume_handle_prevents_handoff_even_when_it_is_silent():
    from loopy.providers.gemini_runtime import SessionRollover

    async with rig() as (_, p, socket, _, _):
        await until(lambda: bool(capability_notices(socket)))
        socket.push({'sessionResumptionUpdate': {'resumable': True, 'newHandle': 'private-resume'}})
        await until(lambda: p.resume_handle == 'private-resume')
        await p._send({'realtimeInput': {'audio': {'mimeType': 'audio/pcm;rate=16000', 'data': 'AAA='}}})
        with pytest.raises(SessionRollover):
            p._rollover('gemini_rollover_required')
        assert p.take_continuation() is None


async def test_invalidation_after_goaway_revokes_prepared_handoff():
    async with rig() as (runtime, p, socket, _, _):
        await until(lambda: bool(capability_notices(socket)))
        socket.push({'sessionResumptionUpdate': {'resumable': True, 'newHandle': 'private-resume'}})
        await until(lambda: p.resume_handle == 'private-resume')
        socket.push({'goAway': {'timeLeft': '30s'}})
        await runtime.wait_for(lambda s: s.state == State.FAULT)
        assert p._continuation is not None
        p.request_context_refresh()
        assert p.take_continuation() is None


async def test_conflicting_replayed_tool_call_is_rejected_without_execution():
    from loopy.providers.gemini_runtime import GeminiContinuation

    call = nod('old')['toolCall']['functionCalls'][0]
    response = {'id': 'old', 'name': 'move_view', 'response': {'result': 'Already queued'}}
    continuation = GeminiContinuation('private-resume', 100., 'gemini-3.8-live-extended-thinking',
        (('old', 'move_view', json.dumps(call['args']), json.dumps(response)),), frozenset(), frozenset())
    async with rig(clock=lambda: 100., continuation=continuation) as (runtime, p, socket, outputs, _):
        call['args']['horizontal'] = -15
        socket.push({'toolCall': {'functionCalls': [call]}})
        await runtime.wait_for(lambda s: s.state == State.FAULT)
        assert p.fault == 'conflicting_resumed_tool_call'
        assert outputs.effects == []


@pytest.mark.parametrize('condition', ['busy', 'playback', 'tool', 'recent_voice', 'stale',
                                      'revoked', 'changed_since_handle', 'invalidation', 'lease'])
async def test_resume_handoff_rejects_uncertain_or_invalidated_context(condition):
    from loopy.providers.gemini_runtime import SessionRollover

    now = [100.]
    async with rig(clock=lambda: now[0]) as (_, p, socket, outputs, _):
        socket.push({'sessionResumptionUpdate': {'resumable': True, 'newHandle': 'private-resume'}})
        await until(lambda: p.resume_handle == 'private-resume')
        reason = 'gemini_rollover_required'
        if condition == 'busy':
            p.interaction_status = 'IN_PROGRESS'
        elif condition == 'playback':
            outputs.speech_pending = True
        elif condition == 'tool':
            p._tool_inflight = True
        elif condition == 'recent_voice':
            p._last_input_voice_at = now[0]
        elif condition == 'stale':
            now[0] += 7201
        elif condition == 'revoked':
            socket.push({'sessionResumptionUpdate': {'resumable': False}})
            await until(lambda: p.resume_handle is None)
        elif condition == 'changed_since_handle':
            p._resume_serial += 1
        elif condition == 'invalidation':
            p._context_refresh_requested = True
            reason = 'memory_context_invalidated'
        elif condition == 'lease':
            reason = 'speech_lease_rollover_required'
        with pytest.raises(SessionRollover):
            p._rollover(reason)
        assert p.take_continuation() is None


@pytest.mark.parametrize('age,model', [(7201, 'gemini-3.8-live-extended-thinking'),
                                    (0, 'gemini-3.8-live')])
async def test_stale_or_different_model_handoff_starts_fresh(age, model):
    from loopy.providers.gemini_runtime import GeminiContinuation

    continuation = GeminiContinuation('private-resume', 100.-age, model, (), frozenset(), frozenset())
    async with rig(clock=lambda: 100., continuation=continuation) as (_, p, socket, _, _):
        assert socket.sent[0]['setup']['sessionResumption'] == {}
        assert not p.resumed


@pytest.mark.parametrize('rejection', ['json', 'closed'])
async def test_rejected_resumption_retries_fresh_setup_once(rejection):
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    from loopy.providers.gemini_runtime import GeminiContinuation

    class RejectedSocket(Socket):
        async def recv(self):
            if rejection == 'closed':
                raise ConnectionClosedError(Close(1008, 'Session resumption token expired'), None)
            return await super().recv()

    first, second = RejectedSocket(), Socket()
    first.events = asyncio.Queue()
    first.push({'error': {'message': 'expired session'}})
    sockets = iter((first, second))
    async def opener():
        return next(sockets)
    runtime = Supervisor(lambda: p, clock=lambda: 100.)
    outputs = Outputs(runtime)
    receipt = {'id': 'old', 'name': 'move_view', 'response': {'result': 'Already queued'}}
    continuation = GeminiContinuation('private-resume', 100., 'gemini-3.8-live-extended-thinking',
                                      (('old', 'move_view', '{}', json.dumps(receipt)),),
                                      frozenset({'memory_receipt:one'}), frozenset({'memory:one'}))
    observed = []
    p = GeminiProvider(runtime, outputs, ObservationHub(), opener, continuation=continuation, clock=lambda: 100.,
                       on_observation=lambda kind, **values: observed.append(kind))
    try:
        runtime.wake()
        await runtime.wait_for(lambda s: s.state == State.ENGAGED)
        assert first.closed == 1
        assert first.sent[0]['setup']['sessionResumption'] == {'handle': 'private-resume'}
        assert second.sent[0]['setup']['sessionResumption'] == {}
        assert not p.resumed
        assert not p._external_context_sent
        assert not p._calls and not p._tool_responses and not p._resumed_call_ids
        assert 'provider_context_restored' not in observed
    finally:
        await runtime.aclose()


@pytest.mark.parametrize('code,reason', [(1008, 'API key is invalid'),
                                        (1011, 'Session resumption temporarily unavailable'),
                                        (1008, 'Unsupported generation configuration')])
async def test_unrelated_setup_close_is_not_retried(code, reason):
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    from loopy.providers.gemini_runtime import GeminiContinuation

    error = ConnectionClosedError(Close(code, reason), None)
    class FailedSocket(Socket):
        async def recv(self):
            raise error
    socket = FailedSocket()
    opened = []
    async def opener():
        opened.append(socket)
        return socket
    runtime = Supervisor(lambda: p, clock=lambda: 100.)
    continuation = GeminiContinuation('private-resume', 100., 'gemini-3.8-live-extended-thinking',
                                      (), frozenset(), frozenset())
    p = GeminiProvider(runtime, Outputs(runtime), ObservationHub(), opener,
                       continuation=continuation, clock=lambda: 100.)
    try:
        with pytest.raises(ConnectionClosedError) as raised:
            await p.open()
        assert raised.value is error
        assert len(opened) == 1
    finally:
        await p.close()
        await runtime.aclose()


async def test_fresh_retry_rejection_stops_after_two_connections():
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    from loopy.providers.gemini_runtime import GeminiContinuation

    class RejectedSocket(Socket):
        async def recv(self):
            raise ConnectionClosedError(Close(1008, 'Session resumption token expired'), None)
    sockets = [RejectedSocket(), RejectedSocket()]
    opened = []
    async def opener():
        socket = sockets[len(opened)]
        opened.append(socket)
        return socket
    runtime = Supervisor(lambda: p, clock=lambda: 100.)
    continuation = GeminiContinuation('private-resume', 100., 'gemini-3.8-live-extended-thinking',
                                      (), frozenset(), frozenset())
    p = GeminiProvider(runtime, Outputs(runtime), ObservationHub(), opener,
                       continuation=continuation, clock=lambda: 100.)
    try:
        with pytest.raises(ConnectionClosedError):
            await p.open()
        assert len(opened) == 2
        assert sockets[0].closed == 1
        assert sockets[1].sent[0]['setup']['sessionResumption'] == {}
    finally:
        await p.close()
        await runtime.aclose()


async def test_resumption_fallback_keeps_original_setup_timeout():
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    from loopy.providers.gemini_runtime import GeminiContinuation

    class SlowlyRejected(Socket):
        async def recv(self):
            await asyncio.sleep(.08)
            raise ConnectionClosedError(Close(1008, 'Session resumption token expired'), None)
    first, second = SlowlyRejected(), Socket()
    second.events = asyncio.Queue()  # The fresh connection never completes setup.
    sockets = iter((first, second))
    async def opener():
        return next(sockets)
    runtime = Supervisor(lambda: p, clock=lambda: 100.)
    continuation = GeminiContinuation('private-resume', 100., 'gemini-3.8-live-extended-thinking',
                                      (), frozenset(), frozenset())
    p = GeminiProvider(runtime, Outputs(runtime), ObservationHub(), opener,
                       config=GeminiConfig(setup_timeout=.12), continuation=continuation, clock=lambda: 100.)
    started = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(p.open(), .5)
        # Restarting a .12s timeout on the fresh connection would take at least .20s.
        assert time.monotonic() - started < .18
        assert first.closed == 1
        assert second.sent[0]['setup']['sessionResumption'] == {}
    finally:
        await p.close()
        await runtime.aclose()


async def test_failed_transport_close_retains_handle_for_retry():
    async with rig() as (runtime, provider, socket, outputs, hub):
        socket.close_failures = 1
        with pytest.raises(RuntimeError):
            await provider.close()
        assert provider._ws is socket
        await provider.close()
        assert socket.closed == 2
        assert provider._ws is None


async def test_constructor_does_no_transport_io_and_late_open_is_closed():
    socket = Socket()
    gate = asyncio.Event()
    calls = []
    async def opener():
        calls.append(True)
        await gate.wait()
        return socket
    runtime = Supervisor(lambda: provider)
    provider = GeminiProvider(runtime, Outputs(runtime), ObservationHub(), opener)
    assert calls == []
    opening = asyncio.create_task(provider.open())
    await until(lambda: bool(calls))
    await provider.close()
    gate.set()
    await opening
    assert socket.closed == 1
    assert not socket.sent


async def test_host_tool_callback_uses_declarations_and_returns_factual_receipt():
    calls = []
    def on_tool(name, args, ident):
        calls.append((name, args, ident))
        return {'accepted': True, 'reason': 'job_started'}
    declaration = {'name': 'background_task', 'parameters': {'type': 'OBJECT'}}
    async with rig(on_tool=on_tool, extra_tools=(declaration,)) as (runtime, provider, socket, outputs, hub):
        socket.push({'toolCall': {'functionCalls': [{'id': 'jobcall', 'name': 'background_task', 'args': {}}]}})
        await until(lambda: any('toolResponse' in m for m in socket.sent))
        assert calls == [('background_task', {}, 'jobcall')]
        responses = [m['toolResponse'] for m in socket.sent if 'toolResponse' in m]
        assert responses[-1]['functionResponses'][0]['response']['reason'] == 'job_started'


async def test_startup_fifo_can_apply_backpressure_without_losing_first_request():
    async with rig(config=GeminiConfig(input_queue_seconds=.04)) as (runtime, provider, socket, outputs, hub):
        await until(lambda: len(capability_notices(socket)) == 1)
        socket.send_gate.clear()
        old = hub.publish_audio(bytes(640), captured_at=time.monotonic() - 8)
        assert provider.try_offer_audio(old)
        await until(lambda: provider._input_inflight == 640)
        assert provider.try_offer_audio(bytes(640))
        assert provider.input_capacity_seconds == 0
        assert not provider.try_offer_audio(bytes(640))
        assert runtime.snapshot.state == State.ENGAGED
        assert provider.fault is None
        socket.send_gate.set()
        await until(lambda: provider.input_capacity_seconds == .04)
        assert provider.try_offer_audio(bytes(640))
        await until(lambda: sum('audio' in m.get('realtimeInput', {}) for m in socket.sent) == 3)


async def test_idle_results_wait_for_already_admitted_playback_tail():
    async with rig() as (runtime, provider, socket, outputs, hub):
        outputs.speech_pending = True
        assert provider.enqueue_context('result after spoken tail', provenance='host')
        await asyncio.sleep(.06)
        assert not any('result after spoken tail' in json.dumps(m) for m in socket.sent)
        outputs.speech_pending = False
        await until(lambda: any('result after spoken tail' in json.dumps(m) for m in socket.sent))


async def test_actual_audio_bridge_reuses_lease_and_interrupts_blocked_queue():
    # Real AudioBridge/RuntimeOutputs with fake media: no capture or SDK writer.
    from loopy.devices.audio import AudioBridge
    from loopy.motion.motion import Motion
    from loopy.motion.outputs import RuntimeOutputs
    from tests.test_outputs import Media

    socket = Socket()
    async def opener():
        return socket
    runtime = Supervisor(lambda: provider)
    motion = Motion(track=False, libraries={})
    audio_bridge = AudioBridge(Media(), motion, playback_lead_ms=1600)
    outputs = RuntimeOutputs(runtime, audio_bridge, motion)
    provider = GeminiProvider(runtime, outputs, ObservationHub(), opener)
    try:
        runtime.wake()
        await runtime.wait_for(lambda s: s.state == State.ENGAGED)
        await audio_bridge.finish_flush()
        socket.push(audio(b'\x01\x10' * 480))
        socket.push(audio(b'\x02\x10' * 480))
        await until(lambda: audio_bridge.outgoing.qsize() == 2)
        items = list(audio_bridge.outgoing._queue)
        assert items[0].effect is items[1].effect
        # Deliberately stop consuming a bounded speaker queue.
        audio_bridge.outgoing = asyncio.Queue(maxsize=1)
        socket.push(audio(b'\x03\x10' * 1440))
        await until(lambda: bool(audio_bridge._pending_puts))
        socket.push({'serverContent': {'interrupted': True}})
        await until(lambda: provider.metrics['interruptions'] == 1)
        await audio_bridge.finish_flush()
        assert audio_bridge.outgoing.empty()
        assert not audio_bridge._pending_puts
        socket.push(audio(b'\x04\x10' * 480))
        await until(lambda: audio_bridge.outgoing.qsize() == 1)
        assert audio_bridge.outgoing._queue[0].effect.scope == runtime.snapshot.scope
    finally:
        await runtime.aclose()
        await audio_bridge.finish_flush()
        audio_bridge.close()


async def test_nod_tool_through_real_outputs_returns_receipt_and_starts_beat(caplog):
    from loopy.devices.audio import AudioBridge
    from loopy.motion.body import BodyState
    from loopy.motion.motion import Motion
    from loopy.motion.outputs import RuntimeOutputs
    from tests.test_outputs import Media

    socket = Socket()
    async def opener():
        return socket
    runtime = Supervisor(lambda: provider)
    motion = Motion(track=False, libraries={})
    bridge = AudioBridge(Media(), motion, playback_lead_ms=1600)
    outputs = RuntimeOutputs(runtime, bridge, motion)
    provider = GeminiProvider(runtime, outputs, ObservationHub(), opener)
    watch = asyncio.create_task(outputs.watch())
    try:
        runtime.wake()
        await runtime.wait_for(lambda s: s.state == State.ENGAGED)
        await until(lambda: motion.body.state == BodyState.WAKING)
        for _ in range(250):
            motion.step(motion.now + .02, .02)
        assert outputs.motion_ready
        caplog.set_level('INFO', logger='loopy.gemini')
        socket.push(nod('private-call-id'))
        await until(lambda: any('toolResponse' in m for m in socket.sent))
        responses = [m['toolResponse']['functionResponses'][0]
                     for m in socket.sent if 'toolResponse' in m]
        assert responses[0]['name'] == 'move_view'
        assert responses[0]['response']['status'] == 'queued'
        assert responses[0]['response']['physical_completion'] == 'unconfirmed'
        motion.step(motion.now + .02, .02)
        assert motion.intents.empty()
        assert motion._view_hold is not None or motion._pending_head is not None
        assert 'private-call-id' not in caplog.text
        assert runtime.snapshot.fault is None
    finally:
        await runtime.aclose()
        watch.cancel()
        await asyncio.gather(watch, return_exceptions=True)
        await bridge.finish_flush()
        bridge.close()


async def test_local_interrupt_quarantines_old_remote_audio_and_tools_until_idle():
    async with rig() as (runtime, provider, socket, outputs, hub):
        socket.push(audio())
        await until(lambda: len(outputs.spoken) == 1)
        prior = runtime.snapshot.scope
        assert provider.interrupt().accepted
        assert runtime.snapshot.scope != prior
        socket.push(audio(b'\x01\x20' * 480))
        socket.push(nod('old-remote-nod'))
        await until(lambda: any('toolResponse' in event for event in socket.sent))
        assert not outputs.spoken
        assert not outputs.effects
        # Final PCM in the terminal event is old too; do not relabel it.
        final = audio(b'\x02\x20' * 480)
        final['serverContent'].update(turnComplete=True, interactionStatus='IDLE')
        socket.push(final)
        await until(lambda: provider._quarantine_until is None)
        assert not outputs.spoken
        socket.push(audio(b'\x03\x20' * 480))
        socket.push(nod('fresh-nod'))
        await until(lambda: len(outputs.spoken) == 1 and len(outputs.effects) == 1)
        assert outputs.spoken[0][1] == b'\x03\x20' * 480
        assert outputs.effects[0].scope == runtime.snapshot.scope


async def test_native_interrupt_also_ends_local_quarantine_before_next_generation():
    async with rig() as (runtime, provider, socket, outputs, hub):
        socket.push(audio())
        await until(lambda: len(outputs.spoken) == 1)
        provider.interrupt()
        socket.push({'serverContent': {'interrupted': True}})
        socket.push(audio(b'\x05\x20' * 480))
        await until(lambda: len(outputs.spoken) == 1)
        assert outputs.spoken[0][1] == b'\x05\x20' * 480
        assert provider._quarantine_until is None


async def test_quarantine_timeout_faults_instead_of_waiting_forever():
    config = GeminiConfig(quarantine_timeout=.02)
    async with rig(config=config) as (runtime, provider, socket, outputs, hub):
        socket.push(audio())
        await until(lambda: provider.interaction_status == 'IN_PROGRESS')
        provider.interrupt()
        await runtime.wait_for(lambda s: s.state == State.FAULT)
        assert provider.fault == 'interrupted_generation_did_not_end'
        assert provider.recoverable_fault == provider.fault
        assert not outputs.spoken


async def test_operator_interrupt_stops_multistep_remote_turn_and_rejects_late_sleep():
    calls = []
    async with rig(on_tool=lambda *args: calls.append(args)) as (runtime, provider, socket, outputs, hub):
        socket.push(audio())
        socket.push({'serverContent': {'turnComplete': True, 'interactionStatus': 'IN_PROGRESS'}})
        await until(lambda: provider.holdings.holdings == 1)
        assert provider.interrupt().accepted
        deadline = provider._quarantine_until
        # Repeated operator actions cannot extend the watchdog or flood stops.
        assert provider.interrupt().accepted
        assert provider._quarantine_until == deadline
        await until(lambda: operator_stops(socket))
        stop, = [m['clientContent'] for m in operator_stops(socket)]
        assert stop['turnComplete'] is False
        for ident in ('late-sleep-1', 'late-sleep-2'):
            socket.push({'toolCall': {'functionCalls': [{'id': ident, 'name': 'runtime_sleep', 'args': {}}]}})
        socket.push(audio())
        socket.push({'serverContent': {'turnComplete': True, 'interactionStatus': 'IN_PROGRESS'}})
        await until(lambda: len([m for m in socket.sent if 'toolResponse' in m]) == 2)
        assert not calls and not outputs.spoken
        assert provider._quarantine_until == deadline  # Not a terminal boundary.
        socket.push({'serverContent': {'interrupted': True}})
        socket.push({'serverContent': {'turnComplete': True, 'interactionStatus': 'IDLE'}})
        await until(lambda: provider.interaction_status == 'IDLE')
        assert provider._quarantine_until is None
        assert runtime.snapshot.state == State.ENGAGED
        socket.push(audio(b'\x03\x20' * 480))
        await until(lambda: len(outputs.spoken) == 1)
        assert outputs.spoken[0][1] == b'\x03\x20' * 480


async def test_native_boundary_cancels_unsent_operator_stop():
    async with rig() as (runtime, provider, socket, outputs, hub):
        # Hold sender in an existing send while receiver remains independent.
        socket.send_gate.clear()
        provider._queue_control({'toolResponse': {'functionResponses': []}})
        await asyncio.sleep(.01)
        socket.push(audio())
        await until(lambda: provider.interaction_status == 'IN_PROGRESS')
        provider.interrupt()
        socket.push({'serverContent': {'turnComplete': True, 'interactionStatus': 'IDLE'}})
        await until(lambda: provider._quarantine_until is None)
        socket.send_gate.set()
        await until(lambda: any('toolResponse' in m for m in socket.sent))
        await asyncio.sleep(.02)
        assert not operator_stops(socket)


@pytest.mark.parametrize('side', ['send', 'receive'])
async def test_transport_loss_is_classified_at_transport_boundary(side):
    async with rig() as (runtime, provider, socket, outputs, hub):
        async def broken(*args):
            raise ConnectionError('private transport details')
        if side == 'send':
            socket.send = broken
            provider.offer_audio(bytes(640))
        else:
            socket.recv = broken
            socket.push({'usageMetadata': {}})  # Release the existing receive.
        await runtime.wait_for(lambda s: s.state == State.FAULT and s.resources_closed)
        assert runtime.snapshot.fault == provider.recoverable_fault == 'gemini_transport_lost'
        assert 'private' not in provider.fault


async def test_interrupt_of_already_idle_playback_does_not_need_remote_terminal():
    async with rig(config=GeminiConfig(quarantine_timeout=.01)) as (runtime, provider, socket, outputs, hub):
        outputs.speech_pending = True
        assert provider.interrupt().accepted
        assert provider._quarantine_until is None
        await asyncio.sleep(.03)
        assert runtime.snapshot.state == State.ENGAGED
        assert not operator_stops(socket)


@pytest.mark.parametrize('failure', ['interrupt_timeout', 'server_error'])
async def test_real_host_cloud_failure_tucks_then_wake_detector_opens_fresh_session(failure):
    from loopy.motion.body import BodyState
    from loopy.motion.motion import Motion
    from loopy.runtime.host import LoopyHost, runtime_tools
    from tests.test_loopy_host import Audio, command, frame, wake
    from tests.test_wake import Detector

    sockets = []
    def factory(host):
        socket = Socket()
        sockets.append(socket)
        async def opener():
            return socket
        return GeminiProvider(host.runtime, host.outputs, host.hub, opener,
                              config=GeminiConfig(quarantine_timeout=.08),
                              on_tool=host.on_tool, extra_tools=runtime_tools(False))
    motion = Motion(track=False, libraries={})
    host = LoopyHost(Audio(), motion, factory, detector=Detector(.99))
    await host.start()
    watcher = asyncio.create_task(host.outputs.watch())
    try:
        await wake(host)
        socket = sockets[0]
        await until(lambda: motion.body.state == BodyState.WAKING)
        start = motion.now
        for tick in range(1, 501):
            motion.step(start + tick * .02, .02)
        assert motion.body.state == BodyState.AWAKE
        old = host.runtime.snapshot.scope
        socket.push({'serverContent': {'turnComplete': True, 'interactionStatus': 'IN_PROGRESS'}})
        await until(lambda: host.provider.interaction_status == 'IN_PROGRESS')
        assert command(host, 'interrupt')['accepted']
        await until(lambda: operator_stops(socket))
        for ident in ('revoked-sleep-1', 'revoked-sleep-2'):
            socket.push({'toolCall': {'functionCalls': [{'id': ident, 'name': 'runtime_sleep', 'args': {}}]}})
        socket.push(audio())  # Old audio stays quarantined; fake player must never see it.
        await until(lambda: len([m for m in socket.sent if 'toolResponse' in m]) == 2)
        assert not host._deferred_sleep
        if failure == 'server_error':
            socket.push({'error': {'message': 'private provider details'}})
        await until(lambda: host.runtime.snapshot.state == State.ASLEEP and host.wake.status()['listening'])
        await until(lambda: motion.body.state == BodyState.WINDING_DOWN)
        assert socket.closed == 1 and host.runtime.snapshot.resources_closed
        assert len(sockets) == 1 and not host.runtime.is_current(old)
        reason = 'gemini_protocol_error' if failure == 'server_error' else 'interrupted_generation_did_not_end'
        assert host.status()['last_cloud_fault'] == reason
        start = motion.now
        for tick in range(1, 1001):
            motion.step(start + tick * .02, .02)
        assert motion.body.state == BodyState.ASLEEP
        host.ingest_audio(frame(), captured_at=host.clock(), sequence=1)
        await host.runtime.wait_for(lambda s: s.state == State.ENGAGED, timeout=2)
        await until(lambda: any('audio' in m.get('realtimeInput', {}) for m in sockets[1].sent))
        assert host.wake.hits == 1 and host.runtime.snapshot.scope.epoch != old.epoch
        assert socket.closed == 1
    finally:
        await host.close()
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)


def test_session_resumption_requires_a_replay_ledger_not_just_a_handle():
    with pytest.raises(ValueError, match="replay-ledger"):
        GeminiConfig(resume_handle="private-server-handle")


async def test_tool_history_is_bounded_by_payload_bytes_as_well_as_call_count():
    async with rig(config=GeminiConfig(max_tool_bytes=64)) as (runtime, provider, socket, outputs, hub):
        socket.push({"toolCall": {"functionCalls": [{"id": "oversize", "name": "background_task",
                     "args": {"prompt": "x" * 100}}]}})
        await runtime.wait_for(lambda s: s.state == State.FAULT)
        assert provider.fault == "tool_payload_overload"
        assert not provider._calls


async def test_speech_lease_near_expiry_rolls_over_even_without_provider_goaway():
    now = [100.]
    async with rig(clock=lambda: now[0]) as (runtime, provider, socket, outputs, hub):
        socket.push(audio())
        await until(lambda: len(outputs.spoken) == 1)
        old = outputs.spoken[0][0]
        now[0] = old.expires_at - .5
        socket.push(audio())
        await runtime.wait_for(lambda s: s.state == State.FAULT)
        assert provider.rollover_requested
        assert not runtime.permits(old)
        assert not outputs.spoken
        assert provider.queued_audio_seconds == 0


async def test_lease_expiration_during_blocked_admission_also_requests_rollover():
    now = [100.]
    async with rig(blocked=True, clock=lambda: now[0]) as (runtime, provider, socket, outputs, hub):
        socket.push(audio())
        await outputs.started.wait()
        now[0] = provider._speech_effect.expires_at + 1
        outputs.gate.set()
        await runtime.wait_for(lambda s: s.state == State.FAULT)
        assert provider.rollover_requested
        assert not outputs.spoken


async def test_decision_boundary_belongs_to_one_user_and_waits_for_tool_admission():
    seen = []
    async with rig(on_observation=lambda kind, **values: seen.append((kind, values))) as (_, provider, socket, outputs, _):
        assert provider.decision_complete(None)  # No ongoing primary work blocks a heartbeat.
        assert not provider.decision_complete('')
        socket.push({'serverContent': {'inputTranscription': {'text': 'Please look up'}}})
        await until(lambda: seen)
        first = provider._user_utterance
        assert not provider.decision_complete(first)
        socket.push({'serverContent': {'inputTranscription': {'finished': True},
                                      'turnComplete': True, 'interactionStatus': 'IN_PROGRESS'}})
        await until(lambda: any(k == 'turn_end' for k, _ in seen))
        assert not provider.decision_complete(first)
        event = nod()
        event['serverContent'] = {'turnComplete': True, 'interactionStatus': 'IDLE'}
        socket.push(event)
        await until(lambda: provider.decision_complete(first))
        assert len(outputs.effects) == 1  # IDLE cannot outrun the same event's queued tool.
        outputs.speech_pending = True
        assert provider.decision_complete(first)  # Decision need not wait for speaker drain.
        socket.push({'serverContent': {'inputTranscription': {'text': 'Now a different question'}}})
        await until(lambda: provider._user_utterance != first)
        assert not provider.decision_complete(first)
        assert not provider.decision_complete(provider._user_utterance)
        assert not provider.decision_complete(None)


async def test_queued_tool_cache_accounting_and_model_error_text_are_not_app_errors():
    spoken = []
    async with rig(on_text=lambda who, text: spoken.append((who, text))) as (runtime, provider, socket, outputs, _):
        socket.push({'usageMetadata': {'promptTokenCount': 28383}})
        socket.push(nod())
        await until(lambda: any('toolResponse' in m for m in socket.sent))
        socket.push(nod())  # Transport duplicate must not execute or answer again.
        socket.push({'usageMetadata': {'promptTokenCount': 61538, 'cachedContentTokenCount': 32768},
                     'serverContent': {'outputTranscription': {'text': 'A system error occurred.'},
                                       'turnComplete': True, 'interactionStatus': 'IDLE'}})
        await until(lambda: spoken)
        replies = [m['toolResponse']['functionResponses'][0] for m in socket.sent if 'toolResponse' in m]
        assert len(replies) == len(outputs.effects) == 1
        assert replies[0]['response']['status'] == 'queued'
        assert replies[0]['response']['physical_completion'] == 'unconfirmed'
        assert 'scheduling' not in json.dumps(replies)
        assert runtime.snapshot.state == State.ENGAGED and provider.fault is None
        assert spoken == [('assistant', 'A system error occurred.')]  # Do not conceal model output.


async def test_rejected_body_receipt_is_explicit_without_claiming_completion():
    async with rig(config=GeminiConfig(motion_available=False)) as (_, _provider, socket, outputs, _):
        socket.push(nod())
        await until(lambda: any('toolResponse' in m for m in socket.sent))
        reply = next(m['toolResponse']['functionResponses'][0]['response'] for m in socket.sent if 'toolResponse' in m)
        assert reply == {'result': 'Body unavailable. Nothing queued.', 'status': 'rejected',
                         'physical_completion': 'unconfirmed'}
        assert not outputs.effects


async def test_external_memory_refresh_runs_inside_provider_after_safe_idle():
    async with rig() as (runtime, provider, socket, outputs, _):
        provider.interaction_status = 'IN_PROGRESS'
        provider.enqueue_context('forgotten evidence', provenance='cognition:task:1')
        provider.request_context_refresh()
        assert not provider._contexts
        await asyncio.sleep(.06)
        assert not provider.rollover_requested
        socket.push({'serverContent': {'turnComplete': True, 'interactionStatus': 'IDLE'}})
        await until(lambda: provider.rollover_requested)
        await runtime.wait_for(lambda snap: snap.resources_closed)
        assert socket.closed
        assert not any('forgotten evidence' in json.dumps(event) for event in socket.sent)


async def test_cognition_revision_purges_queued_context_and_refreshes_sent_context():
    async with rig() as (_, provider, socket, outputs, _):
        provider.interaction_status = 'IN_PROGRESS'
        provider.enqueue_context('old result', provenance='cognition:t:1')
        provider.enqueue_context('unrelated', provenance='cognition:other:1')
        provider.invalidate_context_prefix('cognition:t:')
        assert [item.text for item in provider._contexts] == ['unrelated']
        assert not provider._context_refresh_requested
        provider._external_context_sent.add('cognition:t:1')
        provider.invalidate_context_prefix('cognition:t:')
        assert provider._context_refresh_requested


async def test_cognition_waits_for_idle_but_cannot_leak_into_a_new_user_turn():
    async with rig() as (_, provider, socket, _, _):
        provider._user_utterance = 'question-1'
        provider.interaction_status = 'IN_PROGRESS'
        assert provider.enqueue_context('scoped research evidence', provenance='cognition:job:1',
                                        user_utterance='question-1')
        await asyncio.sleep(.06)
        assert not any('scoped research evidence' in json.dumps(event) for event in socket.sent)
        provider._user_utterance = 'question-2'
        provider.interaction_status = 'IDLE'
        await until(lambda: not provider._contexts)
        assert not any('scoped research evidence' in json.dumps(event) for event in socket.sent)
        assert provider.metrics['stale_context'] > 0


async def test_hud_frame_context_waits_for_idle_and_preview_stays_raw():
    now = [10.]
    raw_bytes = video_fixture()
    hud_bytes = cv2.imencode(".jpg", np.full((8,8,3),255,np.uint8))[1].tobytes()
    async with rig(clock=lambda: now[0], config=GeminiConfig(video_mime="image/jpeg")) as (_, provider, socket, _, hub):
        hub.hud_mode = 'preview'
        raw = hub.publish_video(raw_bytes, live_jpeg=raw_bytes)
        hub.publish_hud(raw, hud_bytes, '[PERCEPTION] frame 1', live_jpeg=hud_bytes)
        await until(lambda: provider.metrics['video_frames'] == 1)
        videos = [m['realtimeInput']['video'] for m in socket.sent if 'video' in m.get('realtimeInput', {})]
        assert base64.b64decode(videos[-1]['data']) == raw_bytes
        assert not any('[PERCEPTION]' in json.dumps(m) for m in socket.sent)
        hub.hud_mode = 'on'
        now[0] = 11.1
        provider.interaction_status = 'SPEAKING'
        raw = hub.publish_video(raw_bytes, live_jpeg=raw_bytes)
        hub.publish_hud(raw, hud_bytes, '[PERCEPTION] frame 2', live_jpeg=hud_bytes)
        await until(lambda: provider.metrics['video_frames'] == 2)
        assert not any('[PERCEPTION]' in json.dumps(m) for m in socket.sent)
        provider.interaction_status = 'IDLE'
        await until(lambda: provider._hud_context_sent == 2)
        contexts = [m for m in socket.sent if '[PERCEPTION]' in json.dumps(m)]
        assert len(contexts) == 1 and contexts[0]['clientContent']['turnComplete'] is False
        assert 'frame 2' in json.dumps(contexts[0])
        videos = [m['realtimeInput']['video'] for m in socket.sent if 'video' in m.get('realtimeInput', {})]
        assert base64.b64decode(videos[-1]['data']) == hud_bytes


async def test_gemini_wire_receives_native_hud_pixels_and_matching_context():
    import cv2
    import numpy as np

    from loopy.perception.hud import HudSnapshot, render
    async with rig() as (_, provider, socket, _, hub):
        image = np.full((720,1280,3),80,np.uint8)
        jpeg = cv2.imencode('.jpg',image)[1].tobytes()
        raw = hub.publish_video(jpeg,source_sequence=23,source_size=(1280,720))
        snap = HudSnapshot(raw.sequence,23,raw.captured_at,1280,720)
        hub.hud_mode = 'on'
        assert hub.publish_hud(raw,render(jpeg,snap,source=image),snap.summary())
        await until(lambda: provider.metrics['video_frames']==1 and provider._hud_context_sent==raw.sequence)
        packet = next(m['realtimeInput']['video'] for m in socket.sent if 'video' in m.get('realtimeInput',{}))
        assert packet['mimeType'] == 'image/png'
        decoded = cv2.imdecode(np.frombuffer(base64.b64decode(packet['data']),np.uint8),1)
        assert decoded.shape==(432,768,3)
        assert socket.sent[0]['setup']['generationConfig']['mediaResolution']=='MEDIA_RESOLUTION_MEDIUM'
        assert any(part.get('text') == snap.summary() for m in socket.sent
                   for turn in m.get('clientContent',{}).get('turns',[]) for part in turn['parts'])


async def test_diarization_is_idle_only_timestamped_and_preview_is_private():
    from types import SimpleNamespace

    from loopy.perception.diarization import SpeakerActivity, SpeakerSpan
    now = [10.]
    async with rig(clock=lambda: now[0]) as (_, provider, socket, _, hub):
        activity = SpeakerActivity(1, 9.5, 9.8, 10., (SpeakerSpan('D1-S1', 9.5, 9.8, .9),))
        hub.diarization = SimpleNamespace(mode='preview', recent=lambda: activity)
        await asyncio.sleep(.1)
        assert not any('[DIARIZATION]' in json.dumps(m) for m in socket.sent)
        provider.interaction_status = 'SPEAKING'
        hub.diarization.mode = 'on'
        await asyncio.sleep(.1)
        assert not any('[DIARIZATION]' in json.dumps(m) for m in socket.sent)
        provider.interaction_status = 'IDLE'
        await until(lambda: provider._speaker_context_sent == (1, 9.8))
        messages = [m for m in socket.sent if '[DIARIZATION]' in json.dumps(m)]
        assert len(messages) == 1 and messages[0]['clientContent']['turnComplete'] is False
        assert 'D1-S1' in json.dumps(messages[0])
        now[0] += 2
        await asyncio.sleep(.1)
        assert len([m for m in socket.sent if '[DIARIZATION]' in json.dumps(m)]) == 1


async def test_model_turn_thought_is_observed():
    observations = []
    async with rig(on_observation=lambda kind, **values: observations.append((kind, values))) as (runtime, provider, socket, outputs, hub):
        socket.push({
            'serverContent': {
                'modelTurn': {
                    'parts': [
                        {'thought': True, 'text': 'Evaluating user request'},
                        {'inlineData': {'mimeType': 'audio/pcm;rate=24000', 'data': base64.b64encode(b'\x00\x00' * 240).decode()}},
                    ]
                },
                'turnComplete': True,
                'interactionStatus': 'IDLE',
            }
        })
        await until(lambda: any(o[0] == 'assistant_thought' for o in observations))
        thought = next(o[1] for o in observations if o[0] == 'assistant_thought')
        assert thought['text'] == 'Evaluating user request'
        assert thought['provisional'] is True


async def test_close_diagnostics_keep_codes_and_sizes_but_redact_secrets(caplog):
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    events=[]
    async with rig(on_observation=lambda kind, **values: events.append((kind, values))) as (_, provider, _, _, _):
        await provider._send({'realtimeInput': {'video': {'mimeType': 'image/png', 'data': 'PRIVATE_PIXELS'}}})
        error=ConnectionClosedError(Close(1009, 'Frame too large; api_key=TOPSECRET https://host/path?token=HIDDEN'), Close(1000, 'Bearer TOKENVALUE'), True)
        with caplog.at_level('WARNING', logger='loopy.gemini'):
            provider._transport_failure('receive', error)
        detail=provider.transport_diagnostics[-1]
        assert detail['rcvd_code']==1009 and detail['sent_code']==1000
        assert detail['last_packet_kind']=='video' and detail['last_video_bytes']>0
        assert 'Frame too large' in detail['rcvd_reason']
        assert events[-1][0]=='transport_fault'
        for value in ('TOPSECRET','HIDDEN','TOKENVALUE','PRIVATE_PIXELS'):
            assert value not in caplog.text
            assert value not in json.dumps(detail)
        for _ in range(12):
            provider._transport_failure('receive', ConnectionError('do not log raw exception'))
        assert len(provider.transport_diagnostics)==8
        assert 'do not log raw exception' not in caplog.text


def test_transport_reason_does_not_log_echoed_payload():
    from loopy.providers.gemini_runtime import safe_transport_reason
    reason = 'Invalid input: {"realtimeInput":{"text":"PRIVATE_USER_WORDS"}}'
    assert safe_transport_reason(reason) == 'Invalid input: [payload omitted]'


async def test_video_waits_until_microphone_backlog_is_drained():
    async with rig() as (_, provider, socket, _, hub):
        original = socket.send
        audio_sends = [0]
        async def send(value):
            await original(value)
            if 'audio' in json.loads(value).get('realtimeInput', {}):
                audio_sends[0] += 1
                if audio_sends[0] < 5:
                    provider.offer_audio(bytes(640))
        socket.send = send
        hub.publish_video(video_fixture())
        provider.offer_audio(bytes(640))
        await until(lambda: provider.metrics['video_frames'] == 1)
        packets = [message.get('realtimeInput', {}) for message in socket.sent]
        order = ['audio' if 'audio' in p else 'video' for p in packets if 'audio' in p or 'video' in p]
        assert order[:6] == ['audio'] * 5 + ['video']
        assert provider.metrics['video_deferred_audio'] == 4


async def test_video_waits_for_existing_transport_backlog():
    from types import SimpleNamespace
    async with rig() as (_, provider, socket, _, hub):
        pending = [1000]
        socket.transport = SimpleNamespace(get_write_buffer_size=lambda: pending[0])
        hub.publish_video(video_fixture())
        await until(lambda: provider.metrics['video_deferred_transport'] > 0)
        assert provider.metrics['video_frames'] == 0
        pending[0] = 0
        provider._send_ready.set()
        await until(lambda: provider.metrics['video_frames'] == 1)


async def test_live_jpeg_wire_uses_prepared_small_frame():
    from loopy.perception.video import encode_live_jpeg
    image=np.full((720,1280,3),80,np.uint8)
    encoded=encode_live_jpeg(image)
    async with rig(config=GeminiConfig(video_mime='image/jpeg')) as (_,provider,socket,_,hub):
        hub.publish_video(cv2.imencode('.jpg',image)[1].tobytes(),live_jpeg=encoded)
        await until(lambda:provider.metrics['video_frames']==1)
        packet=next(m['realtimeInput']['video'] for m in socket.sent if 'video' in m.get('realtimeInput',{}))
        assert packet['mimeType']=='image/jpeg'
        assert base64.b64decode(packet['data'])==encoded
        assert cv2.imdecode(np.frombuffer(encoded,np.uint8),1).shape==(432,768,3)


async def test_er_owns_gestures_removes_live_tools_and_rejects_stale_dispatch():
    async with rig(config=GeminiConfig(er_gestures=True)) as (_runtime, provider, socket, _outputs, _hub):
        setup = socket.sent[0]["setup"]
        assert not any(decl["name"] in ("move_view", "queue_moves", "set_emotion")
                       for group in setup["tools"] for decl in group.get("functionDeclarations", []))
        socket.push(nod("stale-body-call"))
        await until(lambda: any("toolResponse" in m for m in socket.sent))
        reply = next(m["toolResponse"]["functionResponses"][0]["response"]
                     for m in socket.sent if "toolResponse" in m)
        assert reply["status"] == "rejected"
        assert provider.metrics["motion_requests"] == 0


async def test_marked_words_follow_accepted_pcm_in_same_event():
    from loopy.contracts.playback_words import MarkedPlayback

    marked = MarkedPlayback()
    keys = []
    def observation(kind, *, utterance, **values):
        if kind == 'pcm_receipt':
            marked.receive(utterance, values['bytes'])

    def words(key, prefix):
        marked.words(key, prefix)
        keys.append(key)

    async with rig(on_observation=observation, playback_words=words) as (_, _, socket, _, _):
        message = audio()
        message['serverContent']['outputTranscription'] = {'text': 'Yes.'}
        socket.push(message)
        await until(lambda: keys)
        key = keys[0]
        marked.schedule(key, 1.0, 480)
        assert marked.observation(1.01)['playback_words'] == ''
        marked.schedule(key, 1.02, 480)
        assert marked.observation(1.03)['playback_words'] == 'Yes.'
        socket.push({'serverContent': {'interrupted': True, 'outputTranscription': {'text': 'No.'}}})
        await asyncio.sleep(.01)
        assert keys == [key]


@pytest.mark.parametrize("conversation", [True, False])
async def test_body_state_dispatch_matches_checkpoint_and_skips_activity_binding(conversation):
    config = GeminiConfig(gemma_body=True, conversational_body=conversation)
    async with rig(config=config) as (_, provider, socket, outputs, _):
        declarations = {d["name"]: d for group in socket.sent[0]["setup"]["tools"]
                        for d in group.get("functionDeclarations", [])}
        assert ("set_body_state" in declarations) == conversation
        if conversation:
            assert "activity_id" not in declarations["set_body_state"]["parameters"]["properties"]
        socket.push({"toolCall": {"functionCalls": [{"id": "calmer", "name": "set_body_state",
                                                     "args": {"arousal": .1}}]}})
        await until(lambda: any("toolResponse" in m for m in socket.sent))
        assert bool(outputs.effects) == conversation
        assert provider.metrics["motion_requests"] == 0


@pytest.mark.parametrize("words,movement,count,speed,size,endpoint", [
    ("Loopy, nod your head up and down twice. Quickly.", "nod", 2, "fast", "normal", "return"),
    ("Now nod your head three times. Very slowly.", "nod", 3, "slow", "normal", "return"),
    ("Give me two small quick nods.", "nod", 2, "fast", "small", "return"),
    ("Stop looking for it. Nod your head once.", "nod", 1, "normal", "normal", "return"),
    ("Can you tilt your head to your right and hold it there?", "tilt_right", 1, "normal", "normal", "hold"),
    ("Now turn your head all the way to your right and stay there.", "look_right", 1, "normal", "maximum", "hold"),
])
async def test_settled_request_admits_once_even_when_the_deliberate_tool_is_late(
        words, movement, count, speed, size, endpoint):
    config = GeminiConfig(gemma_body=True, conversational_body=True)
    marks, events = [], []
    async with rig(config=config, mark=lambda *args: marks.append(args),
                   on_observation=lambda kind, **data: events.append((kind, data))) as (_, provider, socket, outputs, _):
        socket.push({"serverContent": {"inputTranscription": {"text": words}}})
        await until(lambda: provider._user_text == words)
        assert not outputs.effects
        socket.push({"serverContent": {"outputTranscription": {"text": "Okay."}}})
        await until(lambda: len(outputs.effects) == 1)
        user = [v for k, v in events if k == 'user_text' and not v['provisional']]
        assert user[0]['body_claimed']
        assert bool(marks) == (movement == 'nod')
        assert provider._spoken_motion.movement == movement
        from loopy.contracts.spoken_motion import spoken_movement
        args = spoken_movement(words)
        assert tuple(args[k] for k in ('movement', 'cycles', 'speed', 'size', 'endpoint')) == (
            movement, count, speed, size, endpoint)
        socket.push({"serverContent": {"turnComplete": True}})
        socket.push({"toolCall": {"functionCalls": [{"id": "late", "name": "direct_body", "args": args}]}})
        await until(lambda: any('toolResponse' in m for m in socket.sent))
        assert len(outputs.effects) == provider.metrics["motion_requests"] == 1
        assert provider._tool_responses['late']['response']['status'] == 'queued'
        socket.push({"serverContent": {"inputTranscription": {"text": words, "finished": True}}})
        await until(lambda: len(outputs.effects) == 2)
        assert outputs.effects[0].id != outputs.effects[1].id


async def test_deliberate_tool_before_completion_owns_its_motion():
    config = GeminiConfig(gemma_body=True, conversational_body=True)
    async with rig(config=config) as (_, provider, socket, outputs, _):
        socket.push({"serverContent": {"inputTranscription": {"text": "Nod twice."}}})
        socket.push({"toolCall": {"functionCalls": [{"id": "first", "name": "direct_body",
            "args": {"instruction": "Nod twice.", "movement": "nod", "cycles": 2}}]}})
        await until(lambda: len(outputs.effects) == 1)
        socket.push({"serverContent": {"inputTranscription": {"finished": True}}})
        await until(lambda: not provider._user_text)
        assert [effect.id for effect in outputs.effects] == ['first']


@pytest.mark.parametrize("words", ["Don't nod twice.", "He said nod twice.", "Nod twice, actually don't.",
                                    "Nod nine times.", "Nod twice and shake.", "Look at the ball.", "Sam, nod twice."])
async def test_ambiguous_speech_leaves_control_with_the_provider(words):
    config = GeminiConfig(gemma_body=True, conversational_body=True)
    async with rig(config=config) as (_, provider, socket, outputs, _):
        socket.push({"serverContent": {"inputTranscription": {"text": words, "finished": True}}})
        await until(lambda: provider._user_number)
        assert not outputs.effects


async def test_interrupted_request_and_disconnected_transcript_have_no_authority():
    config = GeminiConfig(gemma_body=True, conversational_body=True)
    async with rig(config=config) as (runtime, provider, socket, outputs, _):
        socket.push({"serverContent": {"inputTranscription": {"text": "Nod twice."}}})
        await until(lambda: provider._user_text)
        runtime.interrupt()
        socket.push({"serverContent": {"inputTranscription": {"finished": True}}})
        await until(lambda: not provider._user_text)
        socket.push({"serverContent": {"inputTranscription": {"text": "Nod once."}}})
        await until(lambda: provider._user_text)
        provider._finish_user_text("disconnected")
        assert not outputs.effects
