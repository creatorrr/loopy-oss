"""Actual host/provider handoffs with synthetic transport and no hardware/API I/O."""
from __future__ import annotations

import asyncio
import base64
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

from loopy.motion.motion import Motion
from loopy.providers.gemini_runtime import GeminiConfig, GeminiProvider
from loopy.runtime.host import LoopyHost
from loopy.runtime.runtime import State
from tests.test_gemini_runtime import Socket, until, video_fixture
from tests.test_loopy_host import Audio, command, frame


@asynccontextmanager
async def live_host(tmp_path, *, mode='reconstruct', transport=Socket, adapter=GeminiProvider, config=None):
    sockets, providers, persisted = [], [], []
    next_open = {'gate': None}
    async def append(event):
        # This seam replaces only durable storage RPC, not host/provider queues.
        # Coordinator transaction/restart semantics have their own integration suite.
        persisted.append(event)
        return {'accepted': True, 'acknowledged_cursor': event['cursor']}
    def factory(host):
        socket = transport()
        sockets.append(socket)
        gate, next_open['gate'] = next_open['gate'], None
        async def connect():
            if gate is not None:
                await gate.wait()
            return socket
        if host.continuity is not None:
            host.continuity.persist = append
        provider = adapter(
            host.runtime, host.outputs, host.hub, connect,
            config=config or GeminiConfig(video_mime='image/jpeg'),
            situation=host.situation, capabilities=lambda: host.capabilities,
            on_observation=host.observe_provider, on_tool=host.on_tool,
        )
        provider.history_required = host.history_required
        providers.append(provider)
        return provider
    audio = Audio()
    host = LoopyHost(audio, Motion(track=False), factory, live_history_mode=mode,
                     history_media_root=tmp_path/'media', supervisor_options={'initial_epoch': 0})
    await host.start()
    watch = asyncio.create_task(host.outputs.watch())
    try:
        # Simulate wake-word admission; replacement must never schedule greetings.
        await host._wake_hit(None)
        await host.runtime.wait_for(lambda s: s.state == State.ENGAGED)
        await until(lambda: host._opening_epoch is None)
        yield SimpleNamespace(host=host, audio=audio, sockets=sockets, providers=providers,
                              persisted=persisted, next_open=next_open)
    finally:
        gate = next_open.get('gate')
        if gate is not None:
            gate.set()
        for provider in providers:
            provider._greeting = None
        try:
            await host.close()
        finally:
            await host.runtime.aclose()
            await host.wake.close()
            watch.cancel()
            await asyncio.gather(watch, return_exceptions=True)


async def exchange(rig, user, reply):
    socket = rig.sockets[-1]
    socket.push({'serverContent': {'inputTranscription': {'text': user, 'finished': True},
                                   'interactionStatus': 'IN_PROGRESS'}})
    socket.push({'serverContent': {'outputTranscription': {'text': reply},
                                   'turnComplete': True, 'interactionStatus': 'IDLE'}})
    await until(lambda: any(e['kind'] == 'transcript_delta' and e['payload'].get('text') == reply
                            for e in rig.host.continuity.events))
    await until(lambda: rig.host.provider.replacement_ready)
    await rig.host._prepare_history()
    await until(lambda: rig.host.history_manifest is not None and rig.host.history_manifest.ready)


def initial_history(socket):
    return next(message['clientContent'] for message in socket.sent
                if message.get('clientContent', {}).get('turnComplete') is True)


def history_text(socket):
    return '\n'.join(part['text'] for turn in initial_history(socket)['turns']
                     for part in turn['parts'] if 'text' in part)


async def test_three_consecutive_actual_app_cutovers_keep_source_history_and_latest_reply(tmp_path):
    async with live_host(tmp_path) as rig:
        host = rig.host
        conversation = host.continuity.conversation_id
        host.hub.publish_video(video_fixture())
        await until(lambda: any('video' in m.get('realtimeInput', {}) for m in rig.sockets[0].sent))
        original_image = next(m['realtimeInput']['video']['data'] for m in rig.sockets[0].sent
                              if 'video' in m.get('realtimeInput', {}))
        await exchange(rig, 'Remember THIS corrected target, not the earlier one.', 'I will retain that corrected view.')
        rig.sockets[-1].push({'serverContent': {
            'outputTranscription': {'text': 'Dry-fit first, then glue, then clamp.'},
            'interactionStatus': 'IN_PROGRESS'}})
        rig.sockets[-1].push({'serverContent': {'interrupted': True, 'interactionStatus': 'IDLE'}})
        await until(lambda: any(e['kind'] == 'delivery' and e['payload'].get('status') == 'interrupted'
                                for e in host.continuity.events))
        for index, checkpoint in enumerate(('MAPLE', 'ORBIT', 'VELVET')):
            # Every new peer sends its first camera frame asynchronously.
            # Include that source before requesting a stable cutover.
            await until(lambda: host.provider.metrics['video_frames'] == 1)
            await exchange(rig, f'The latest checkpoint is {checkpoint}.', f'Checkpoint {checkpoint} is recorded.')
            previous = rig.providers[-1]
            reply = await host.request_history_handoff(force=True)
            assert reply['accepted'], reply
            assert len(rig.providers) == index + 2
            assert previous._closed and rig.sockets[-2].closed == 1
            assert host.runtime.snapshot.state == State.ENGAGED
            assert host.continuity.conversation_id == conversation
            hydration = initial_history(rig.sockets[-1])
            assert hydration['turnComplete'] is True
            assert any(t['role'] == 'model' and t['parts'] == [{'text': f'Checkpoint {checkpoint} is recorded.'}]
                       for t in hydration['turns'])
            remembered = [part['inlineData']['data'] for t in hydration['turns'] for part in t['parts']
                          if 'inlineData' in part]
            assert original_image in remembered
            assert 'remembered_view' in history_text(rig.sockets[-1])
            assert 'corrected target' in history_text(rig.sockets[-1])
            assert 'Dry-fit first, then glue, then clamp.' in history_text(rig.sockets[-1])
            assert 'Playback coverage unknown' in history_text(rig.sockets[-1])
            assert rig.providers[-1]._greeting is None
            assert not any('toolResponse' in m for m in rig.sockets[-1].sent)
        assert host.status()['live_history']['last_handoff']['result'] == 'activated'
        assert len({e['cursor'] for e in rig.persisted}) == host.continuity.acknowledged_cursor


async def test_handoff_buffers_new_audio_and_delayed_result_once_after_history(tmp_path):
    async with live_host(tmp_path) as rig:
        rig.host.activities.start('bench', 'Complete the bench check')
        rig.host.activities.attach('bench', task='bench-task')
        await exchange(rig, 'Please finish the bench check.', 'I will report the result when it arrives.')
        host, old, old_socket = rig.host, rig.providers[-1], rig.sockets[-1]
        gate = asyncio.Event()
        rig.next_open['gate'] = gate
        handoff = asyncio.create_task(host.request_history_handoff(force=True))
        try:
            await until(lambda: len(rig.sockets) == 2 and host._history_hold)
            pcm = frame(1000)
            host.ingest_audio(pcm, sequence=1)
            host.ingest_audio(pcm, sequence=2)
            result_text = 'Bench check complete: rest the joint for thirteen minutes.'
            assert host.activities.result('bench-task', result_text)
            assert old.enqueue_context(result_text, provenance='activity:bench:outcome',
                                       activity_id='bench', response=True)
            assert not any('audio' in m.get('realtimeInput', {}) for m in old_socket.sent)
            gate.set()
            assert (await handoff)['accepted']
            new_socket = rig.sockets[-1]
            await until(lambda: len([m for m in new_socket.sent if 'audio' in m.get('realtimeInput', {})]) == 2)
            # Input voice defers the response opportunity until the quiet boundary.
            await until(lambda: any(result_text in m.get('realtimeInput', {}).get('text', '')
                                    for m in new_socket.sent), timeout=2)
            messages = new_socket.sent
            history_index = next(i for i, m in enumerate(messages) if m.get('clientContent', {}).get('turnComplete') is True)
            audio_indexes = [i for i, m in enumerate(messages) if 'audio' in m.get('realtimeInput', {})]
            assert all(history_index < i for i in audio_indexes)
            assert [base64.b64decode(messages[i]['realtimeInput']['audio']['data']) for i in audio_indexes] == [pcm, pcm]
            assert sum(result_text in m.get('realtimeInput', {}).get('text', '') for m in messages) == 1
            assert host.activities.items['bench'].outcome == result_text
            assert old._closed and rig.providers[-1]._greeting is None
            assert host.status()['live_history']['last_handoff']['last_held_sequence'] == 2
        finally:
            gate.set()
            if not handoff.done():
                handoff.cancel()
            await asyncio.gather(handoff, return_exceptions=True)


async def test_hydrated_provider_waits_for_host_activation_before_receiving_tools_or_text(tmp_path):
    async with live_host(tmp_path) as rig:
        await exchange(rig, 'Keep the previous answer.', 'The previous answer is retained.')
        host = rig.host
        replacement_ready, release = asyncio.Event(), asyncio.Event()
        replace = host.runtime.replace_provider
        async def hold_final_check(**options):
            receipt = await replace(**options)
            replacement_ready.set()
            await release.wait()
            return receipt
        host.runtime.replace_provider = hold_final_check
        handoff = asyncio.create_task(host.request_history_handoff(force=True))
        try:
            await replacement_ready.wait()
            new, socket = rig.providers[-1], rig.sockets[-1]
            assert initial_history(socket)
            socket.push({'serverContent': {'outputTranscription': {'text': 'Output arriving before authority.'},
                                           'turnComplete': True, 'interactionStatus': 'IDLE'}})
            socket.push({'toolCall': {'functionCalls': [{'id': 'new-emotion', 'name': 'set_emotion',
                                                        'args': {'emotion': 'joy', 'valence': 0.3}}]}})
            await asyncio.sleep(.01)
            assert not new._history_activation.is_set()
            assert new._calls == {}
            assert not any(e.get('payload', {}).get('text') == 'Output arriving before authority.'
                           for e in host.continuity.events)
            assert not any('toolResponse' in m for m in socket.sent)
            release.set()
            assert (await handoff)['accepted']
            await until(lambda: 'new-emotion' in new._calls)
            await until(lambda: any(e.get('payload', {}).get('text') == 'Output arriving before authority.'
                                   for e in host.continuity.events))
        finally:
            release.set()
            if not handoff.done():
                handoff.cancel()
            await asyncio.gather(handoff, return_exceptions=True)


async def test_quiet_microphone_with_provider_audio_inflight_defers_close(tmp_path):
    async with live_host(tmp_path) as rig:
        await exchange(rig, 'Keep this reply.', 'The reply is complete.')
        host, socket = rig.host, rig.sockets[-1]
        socket.send_gate.clear()
        # Silence is accepted media too. Stalling the sender leaves it in flight.
        host.ingest_audio(bytes(640), sequence=1)
        await until(lambda: host.provider._input_inflight > 0)
        try:
            reply = await host.request_history_handoff(force=True)
            assert reply == {'accepted': False, 'reason': 'boundary_not_drained'}
            assert len(rig.providers) == 1 and socket.closed == 0
        finally:
            socket.send_gate.set()


async def test_speech_during_final_persistence_defers_input_ownership_commit(tmp_path):
    async with live_host(tmp_path) as rig:
        await exchange(rig, 'The newest reply must survive.', 'Here is the newest reply.')
        host, old = rig.host, rig.providers[-1]
        entered, release = asyncio.Event(), asyncio.Event()
        persist = host.continuity.persist
        async def blocked_persist(event):
            entered.set()
            await release.wait()
            return await persist(event)
        host.continuity.persist = blocked_persist
        host.continuity.record('tool_outcome', payload={'result': 'new final source event'})
        handoff = asyncio.create_task(host.request_history_handoff(force=True))
        try:
            await entered.wait()
            host.ingest_audio(frame(1000), sequence=1)
            release.set()
            assert not (await handoff)['accepted']
            assert host.provider is old and not old._closed
            assert not host._history_hold
            await until(lambda: any('audio' in m.get('realtimeInput', {}) for m in rig.sockets[0].sent))
        finally:
            release.set()
            if not handoff.done():
                handoff.cancel()
            await asyncio.gather(handoff, return_exceptions=True)


async def test_forgetting_during_replacement_never_activates_obsolete_history(tmp_path):
    async with live_host(tmp_path) as rig:
        await exchange(rig, 'Withdraw this source after the old session closes.', 'This source was available before withdrawal.')
        host = rig.host
        source = next(e for e in host.continuity.events if e['kind'] == 'transcript_delta'
                      and e['payload']['role'] == 'user')['event_id']
        gate = asyncio.Event()
        rig.next_open['gate'] = gate
        handoff = asyncio.create_task(host.request_history_handoff(force=True))
        try:
            await until(lambda: len(rig.providers) == 2 and host._history_hold)
            host.continuity_invalidated([source], revision=1)
            gate.set()
            result = await handoff
            assert not any('Withdraw this source' in json.dumps(m)
                           for socket in rig.sockets[1:] for m in socket.sent)
            assert not any('This source was available before withdrawal.' in json.dumps(m)
                           for socket in rig.sockets[1:] for m in socket.sent)
            if result['accepted']:
                assert host.runtime.snapshot.state == State.ENGAGED
                assert initial_history(rig.sockets[-1])
                assert host.status()['live_history']['last_handoff']['result'] == 'activated'
            else:
                assert host.status()['live_history']['last_handoff']['result'] == 'failed'
        finally:
            gate.set()
            if not handoff.done():
                handoff.cancel()
            await asyncio.gather(handoff, return_exceptions=True)


async def test_sleep_during_replacement_cancels_activation_and_ends_history(tmp_path):
    async with live_host(tmp_path) as rig:
        await exchange(rig, 'Remember this until sleep.', 'I have the current context.')
        host = rig.host
        conversation = host.continuity.conversation_id
        gate = asyncio.Event()
        rig.next_open['gate'] = gate
        handoff = asyncio.create_task(host.request_history_handoff(force=True))
        try:
            await until(lambda: len(rig.providers) == 2 and host._history_hold)
            assert command(host, 'sleep', 'sleep-during-handoff')['accepted']
            gate.set()
            result = await handoff
            assert not result['accepted']
            await host.runtime.wait_for(lambda s: s.state == State.ASLEEP)
            assert host.continuity.conversation_id == conversation
            assert host.continuity.status()['ended']
            assert len(rig.providers) == 2
            await host._wake_hit(None)
            await host.runtime.wait_for(lambda s: s.state == State.ENGAGED)
            assert host.continuity.conversation_id != conversation
            assert 'Remember this until sleep.' not in json.dumps(rig.sockets[-1].sent)
        finally:
            gate.set()
            if not handoff.done():
                handoff.cancel()
            await asyncio.gather(handoff, return_exceptions=True)


async def test_native_mode_keeps_existing_provider_and_allocates_no_history(tmp_path):
    async with live_host(tmp_path, mode='native') as rig:
        assert rig.host.continuity is None
        assert rig.host._history_task is None
        assert await rig.host.request_history_handoff(force=True) == {
            'accepted': False, 'reason': 'reconstruction_disabled'}
        assert len(rig.providers) == 1 and not rig.sockets[0].closed


async def test_raw_source_capture_preserves_utterances_beyond_display_limit(tmp_path):
    async with live_host(tmp_path, mode='shadow') as rig:
        long_user = 'user-detail-' * 1000
        long_model = 'model-detail-' * 1000
        socket = rig.sockets[-1]
        for text in (long_user[:7000], long_user[7000:]):
            socket.push({'serverContent': {'inputTranscription': {'text': text}, 'interactionStatus': 'IN_PROGRESS'}})
        socket.push({'serverContent': {'inputTranscription': {'finished': True}}})
        for text in (long_model[:7000], long_model[7000:]):
            socket.push({'serverContent': {'outputTranscription': {'text': text}}})
        socket.push({'serverContent': {'turnComplete': True, 'interactionStatus': 'IDLE'}})
        await until(lambda: not rig.host.continuity.has_open_interaction and rig.host.continuity.cursor > 0)
        await rig.host._prepare_history()
        turns = rig.host.history_manifest.turns
        assert any(t['role'] == 'user' and t['parts'] == [{'text': long_user}] for t in turns)
        assert any(t['role'] == 'model' and t['parts'] == [{'text': long_model}] for t in turns)
        assert rig.host.runtime.snapshot.state == State.ENGAGED


async def test_operator_interrupt_after_turn_complete_does_not_certify_partial_playback_complete(tmp_path):
    async with live_host(tmp_path) as rig:
        host, socket = rig.host, rig.sockets[-1]
        # turnComplete closes generation while queued device playback continues.
        rig.audio.has_pending_speech = True
        socket.push({'serverContent': {'outputTranscription': {'text': 'First dry-fit, then glue, then clamp.'},
                                       'turnComplete': True, 'interactionStatus': 'IDLE'}})
        await until(lambda: any(e['kind'] == 'transcript_final' and e['payload']['role'] == 'model'
                                for e in host.continuity.events))
        utterance = next(e['utterance'] for e in host.continuity.events
                         if e['kind'] == 'transcript_final' and e['payload']['role'] == 'model')
        # This callback describes an already-played fragment, not the remainder.
        host._playback_event(utterance, host.clock() - 1, .05)
        assert command(host, 'interrupt', 'interrupt-device-tail')['accepted']
        assert not rig.audio.has_pending_speech
        await host._prepare_history()
        statuses = [e['payload']['status'] for e in host.continuity.events
                    if e['kind'] == 'delivery' and e['utterance'] == utterance]
        assert statuses and all(s in ('interrupted', 'unknown') for s in statuses)
        assert 'completed' not in statuses
        assert 'First dry-fit, then glue, then clamp.' in json.dumps(host.history_manifest.turns)


async def test_fresh_recovery_after_unguarded_goaway_restores_more_than_bounded_projection(tmp_path):
    async with live_host(tmp_path) as rig:
        host = rig.host
        conversation = host.continuity.conversation_id
        for number in range(10):
            await exchange(rig, f'Historical question number {number}.', f'Historical answer number {number}.')
        assert rig.providers[0].resume_handle is None
        rig.sockets[0].push({'goAway': {'timeLeft': '0s'}})
        await until(lambda: len(rig.providers) == 2 and host.provider.ready
                    and host.runtime.snapshot.state == State.ENGAGED, timeout=3)
        await until(lambda: host._opening_epoch is None)
        assert rig.providers[0]._closed and rig.sockets[0].closed == 1
        assert host.continuity.conversation_id == conversation
        replay = initial_history(rig.sockets[-1])
        for number in range(10):
            assert any(t['role'] == 'user' and t['parts'] == [{'text': f'Historical question number {number}.'}]
                       for t in replay['turns'])
            assert any(t['role'] == 'model' and t['parts'] == [{'text': f'Historical answer number {number}.'}]
                       for t in replay['turns'])
        assert rig.providers[-1]._greeting is None
        assert 'handle' not in rig.sockets[-1].sent[0]['setup']['sessionResumption']
        assert not any(m.get('realtimeInput', {}).get('text') for m in rig.sockets[-1].sent)


async def test_new_current_camera_frame_after_hydration_does_not_invalidate_activation(tmp_path):
    import cv2
    import numpy as np

    async with live_host(tmp_path) as rig:
        host = rig.host
        host.hub.publish_video(video_fixture())
        await until(lambda: any('video' in m.get('realtimeInput', {}) for m in rig.sockets[0].sent))
        historical = next(m['realtimeInput']['video']['data'] for m in rig.sockets[0].sent
                          if 'video' in m.get('realtimeInput', {}))
        await exchange(rig, 'This was the earlier dark view.', 'I will distinguish remembered and current views.')
        gate = asyncio.Event()
        rig.next_open['gate'] = gate
        handoff = asyncio.create_task(host.request_history_handoff(force=True))
        try:
            await until(lambda: len(rig.providers) == 2 and host._history_hold)
            new_jpeg = cv2.imencode('.jpg', np.full((8, 8, 3), 200, dtype=np.uint8))[1].tobytes()
            current = host.hub.publish_video(new_jpeg)
            gate.set()
            assert (await handoff)['accepted']
            socket = rig.sockets[-1]
            await until(lambda: any('video' in m.get('realtimeInput', {}) for m in socket.sent))
            remembered = [part['inlineData']['data'] for turn in initial_history(socket)['turns']
                          for part in turn['parts'] if 'inlineData' in part]
            assert historical in remembered
            current_video = next(m['realtimeInput']['video']['data'] for m in socket.sent
                                 if 'video' in m.get('realtimeInput', {}))
            assert current_video != historical
            await until(lambda: any(e['kind'] == 'media' and e['payload']['id'] == str(current.sequence)
                                    for e in host.continuity.events))
            assert host.runtime.snapshot.state == State.ENGAGED
            assert host.status()['live_history']['last_handoff']['result'] == 'activated'
        finally:
            gate.set()
            if not handoff.done():
                handoff.cancel()
            await asyncio.gather(handoff, return_exceptions=True)


async def test_cancelling_handoff_after_provider_ready_never_leaves_an_unactivated_owner(tmp_path):
    async with live_host(tmp_path) as rig:
        await exchange(rig, 'Keep the last complete exchange.', 'The last exchange is retained.')
        host = rig.host
        ready, release = asyncio.Event(), asyncio.Event()
        replace = host.runtime.replace_provider
        async def ready_then_wait(**options):
            receipt = await replace(**options)
            ready.set()
            await release.wait()
            return receipt
        host.runtime.replace_provider = ready_then_wait
        handoff = asyncio.create_task(host.request_history_handoff(force=True))
        try:
            await ready.wait()
            assert not rig.providers[-1]._history_activation.is_set()
            handoff.cancel()
            await asyncio.gather(handoff, return_exceptions=True)
            assert host.runtime.snapshot.state != State.ENGAGED
            assert not host._history_hold
            assert host.status()['live_history']['last_handoff']['result'] == 'cancelled'
            assert not any('toolResponse' in m for m in rig.sockets[-1].sent)
        finally:
            release.set()
            if not handoff.done():
                handoff.cancel()
            await asyncio.gather(handoff, return_exceptions=True)


async def test_the_whole_talk_is_put_together_only_for_a_new_voice(tmp_path, monkeypatch):
    """While she talks, only what is over is made ready, and what stands in the way of a new voice still shows."""
    import loopy.recording.continuity as continuity

    looked, look = [], continuity.without_words
    monkeypatch.setattr(continuity, 'without_words', lambda events, *args, **options: looked.append(len(events)) or look(events, *args, **options))
    monkeypatch.setattr(continuity, 'build_history', None)
    async with live_host(tmp_path) as rig:
        host = rig.host
        for number in range(6):
            rig.sockets[-1].push({'serverContent': {'inputTranscription': {'text': f'Question {number}.', 'finished': True}, 'interactionStatus': 'IN_PROGRESS'}})
            rig.sockets[-1].push({'serverContent': {'outputTranscription': {'text': f'Answer {number}.'}, 'turnComplete': True, 'interactionStatus': 'IDLE'}})
            await until(lambda n=number: len([t for t in host.continuity._finished.values() if t is not None]) == n + 1, timeout=3)
        await asyncio.sleep(.6)
        assert host.continuity.cursor > 15 and max(looked) < 8 and len(looked) <= 18, looked
        state = host.status()['live_history']
        assert state['ready'] and state['estimated_tokens'] > 0 and host.history_manifest is None
        monkeypatch.setattr('loopy.runtime.host.BUDGET_TOKENS', state['estimated_tokens'] - 1)
        assert not host.status()['live_history']['ready'] and host._history_wants() == 'compact_history_budget_exhausted'
        monkeypatch.undo()
        await until(lambda: host.provider.replacement_ready)
        assert (await host.request_history_handoff(force=True))['accepted']
        assert all(f'Answer {number}.' in history_text(rig.sockets[-1]) for number in range(6))
