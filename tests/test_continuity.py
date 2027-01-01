import asyncio
import json
import shutil
import threading
from pathlib import Path

import pytest

from loopy.providers.history import build_history, canonical
from loopy.providers.history_selection import SelectionResult
from loopy.recording.continuity import ContinuityRecorder, without_words


class Persistence:
    def __init__(self):
        self.events = {}
        self.fail = False

    async def __call__(self, event):
        if self.fail:
            raise ConnectionError('offline')
        self.events[event['cursor']] = event
        ack = 0
        while ack + 1 in self.events:
            ack += 1
        return {'acknowledged_cursor': ack}


def recorder(tmp_path, **options):
    persist = Persistence()
    return ContinuityRecorder('conversation', media_root=tmp_path, persist=persist, **options), persist


def exchange(rec, number=1):
    rec.record_text('user', f'question {number}', utterance=f'u{number}', final=True)
    rec.record_text('model', f'answer {number}', utterance=f'a{number}', final=True)
    rec.close_interaction()


@pytest.mark.asyncio
async def test_contiguous_durable_ack_and_snapshot_are_distinct(tmp_path):
    rec, persist = recorder(tmp_path)
    exchange(rec)
    assert not rec.prepare().ready
    await rec.flush()
    assert rec.prepare().ready
    assert rec.acknowledged_cursor == rec.cursor == len(persist.events)
    manifest = rec.prepare()
    manifest.turns[0]['parts'][0]['text'] = 'mutated'
    assert manifest.turns[0]['parts'][0]['text'] == 'question 1'


@pytest.mark.asyncio
async def test_retry_uses_same_source_identity_and_keeps_order(tmp_path):
    rec, persist = recorder(tmp_path)
    persist.fail = True
    exchange(rec)
    await rec.flush()
    assert rec.acknowledged_cursor == 0
    assert rec.status()['pending_events'] == 3
    assert not rec.prepare().ready
    persist.fail = False
    await rec.flush()
    assert list(persist.events) == [1, 2, 3]
    assert rec.prepare().ready


@pytest.mark.asyncio
async def test_no_coordinator_never_claims_durable_history(tmp_path):
    rec = ContinuityRecorder('conversation', media_root=tmp_path)
    exchange(rec)
    await rec.flush()
    assert rec.acknowledged_cursor == 0
    assert not rec.prepare().ready
    assert rec.status()['reason'] == 'coordinator_unavailable'


@pytest.mark.asyncio
async def test_event_duplicate_idempotence_and_conflicts(tmp_path):
    rec, _ = recorder(tmp_path)
    first = rec.record('delivery', event_id='d1', payload={'state': 'unknown'})
    assert rec.record('delivery', event_id='d1', payload={'state': 'unknown'}) == first
    assert rec.cursor == 1
    await rec.flush()
    rec.record('delivery', event_id='d1', payload={'state': 'completed'})
    assert not rec.prepare().ready
    assert rec.prepare().reason == 'conflicting_source_event'


@pytest.mark.asyncio
async def test_bounded_admission_keeps_a_visible_gap(tmp_path):
    rec, _ = recorder(tmp_path, max_pending_bytes=600)
    rec.record_text('user', 'x' * 1000, utterance='u')
    await rec.flush()
    assert rec.status()['gaps'] == (1,)
    assert rec.prepare().reason == 'source_gap'
    assert rec.acknowledged_cursor == 0


@pytest.mark.asyncio
async def test_large_multibyte_utterance_chunks_without_loss(tmp_path):
    rec, persist = recorder(tmp_path)
    text = '😺' * 10000
    rec.record_text('model', text, utterance='long', delta=False, final=True)
    rec.close_interaction()
    await rec.flush()
    assert len(persist.events) > 3
    assert all(len(str(event).encode()) < 48000 for event in persist.events.values())
    assert rec.prepare().turns[0]['parts'][0]['text'] == text


@pytest.mark.asyncio
async def test_late_final_stays_in_original_interaction_and_invalidates(tmp_path):
    rec, _ = recorder(tmp_path)
    exchange(rec)
    await rec.flush()
    before = rec.prepare()
    original = before.blocks[0]['interaction_id']
    rec.record_text('model', 'corrected answer', utterance='a1', delta=False, final=True)
    await rec.flush()
    after = rec.prepare()
    assert after.blocks[0]['interaction_id'] == original
    assert before.blocks[0]['source_revision'] != after.blocks[0]['source_revision']
    assert after.turns[1]['parts'][0]['text'] == 'corrected answer'


@pytest.mark.asyncio
async def test_empty_terminal_record_retains_raw_deltas(tmp_path):
    rec, _ = recorder(tmp_path)
    rec.record_text('user', 'one ', utterance='u')
    rec.record_text('user', 'two', utterance='u')
    rec.record_text('user', '', utterance='u', final=True, status='interrupted')
    await rec.flush()
    history = rec.prepare()
    assert history.turns[0]['parts'][0]['text'] == 'one two'
    assert 'interrupted' in history.turns[1]['parts'][0]['text']


@pytest.mark.asyncio
async def test_media_readiness_before_ack_and_tampering(tmp_path):
    rec, persist = recorder(tmp_path)
    rec.record_text('user', 'this one', utterance='u', final=True)
    assert rec.offer_media(b'jpeg-bytes', captured_at=123.4, frame_id='F1')
    rec.close_interaction()
    await rec.flush()
    media = next(e['media'] for e in persist.events.values() if e['kind'] == 'media')
    assert media['ready']
    path = tmp_path / media['path']
    assert path.read_bytes() == b'jpeg-bytes'
    assert path.stat().st_mode & 0o777 == 0o600
    assert rec.prepare().ready
    path.write_bytes(b'tampered')
    assert rec.prepare().reason == 'media_unavailable_or_changed'


@pytest.mark.asyncio
async def test_media_dedup_bound_and_undelivered_not_claimed_as_seen(tmp_path):
    rec, _ = recorder(tmp_path)
    rec.record_text('user', 'remember', utterance='u')
    for index in range(8):
        assert rec.offer_media(b'frame', captured_at=index, frame_id=f'F{index}', model_delivered=False)
    assert rec.offer_media(b'frame', captured_at=1, frame_id='F1')
    assert rec.offer_media(b'ninth', captured_at=9, frame_id='F9', model_delivered=False)
    await rec.flush()
    assert all('inlineData' not in part for turn in rec.prepare().turns for part in turn['parts'])


@pytest.mark.asyncio
async def test_forget_withdraws_lineage_and_selected_media(tmp_path):
    rec, _ = recorder(tmp_path)
    rec.record_text('user', 'secret', utterance='u', lineage=['memory:1'])
    rec.record_text('model', 'secret reply', utterance='a', lineage=['memory:1'])
    rec.offer_media(b'image', captured_at=1, frame_id='forgotten-frame')
    await rec.flush()
    rec.invalidate(['memory:1', 'conversation:frame:forgotten-frame'])
    rec.record_text('model', 'late reply', utterance='a', final=True)
    rec.record_text('user', 'corrected meeting time', utterance='u2', final=True)
    await rec.flush()
    rendered = str(rec.prepare().turns)
    assert 'secret' not in rendered
    assert 'inlineData' not in rendered
    assert 'late reply' not in rendered
    assert 'corrected meeting time' in rendered


@pytest.mark.asyncio
async def test_selection_revision_and_failed_selection_fallback(tmp_path):
    rec, _ = recorder(tmp_path)
    exchange(rec)
    await rec.flush()
    ident = rec.prepare().blocks[0]['interaction_id']
    source = rec.source_revision(ident)
    stale = SelectionResult(ident, 'stale', (), True, 'complete', 1)
    assert not rec.apply_selection(stale)
    result = SelectionResult(ident, source, (), False, 'timeout', 1)
    revision = rec.revision
    assert rec.apply_selection(result)
    assert rec.revision == revision + 1
    rec.record_text('user', 'correction', utterance='u1', delta=False, final=True)
    assert not rec.apply_selection(result)


@pytest.mark.asyncio
async def test_idle_without_dialogue_does_not_advance_interaction(tmp_path):
    rec, _ = recorder(tmp_path)
    rec.offer_media(b'frame', captured_at=1, frame_id='F')
    assert not rec.has_open_interaction
    ident = rec.active_interaction_id
    assert rec.close_interaction() is None
    assert rec.active_interaction_id == ident
    await rec.flush()
    assert not rec.prepare().blocks


@pytest.mark.asyncio
async def test_explicit_end_stops_rehydration_without_deleting_sources(tmp_path):
    rec, _ = recorder(tmp_path)
    exchange(rec)
    await rec.aclose('sleep')
    assert rec.status()['ended']
    assert rec.prepare().reason == 'conversation_ended'
    assert rec.record_text('user', 'later', utterance='later') is None
    assert len(rec.events) == 4
    assert ContinuityRecorder(media_root=tmp_path).conversation_id != rec.conversation_id


@pytest.mark.asyncio
async def test_async_preparation_freezes_before_worker_reads(tmp_path, monkeypatch):
    import loopy.recording.continuity as loopy_continuity

    rec, _ = recorder(tmp_path)
    exchange(rec)
    await rec.flush()
    entered, release = threading.Event(), threading.Event()
    real = loopy_continuity.build_history

    def delayed(events, **options):
        entered.set()
        assert release.wait(2)
        return real(events, **options)

    monkeypatch.setattr(loopy_continuity, 'build_history', delayed)
    task = asyncio.create_task(rec.prepare_async())
    await asyncio.to_thread(entered.wait, 2)
    rec.record_text('user', 'new input', utterance='u2')
    release.set()
    manifest = await task
    assert manifest.cursor == 3
    assert 'new input' not in str(manifest.turns)


@pytest.mark.asyncio
async def test_permanent_admission_failure_does_not_grow_failure_metadata(tmp_path):
    rec, _ = recorder(tmp_path, max_pending_bytes=500)
    rec.record_text('user', 'x' * 1000, utterance='u')
    for index in range(10000):
        rec.record('ignored', event_id=f'lost-{index}')
    assert rec.status()['discarded_events'] == 10001
    assert rec.status()['gaps'] == (1,)
    assert not rec._ids
    assert rec.cursor == 1
    await rec.flush()


@pytest.mark.asyncio
async def test_json_escaped_text_chunks_fit_wire_budget(tmp_path):
    from loopy.providers.history import canonical

    rec, persist = recorder(tmp_path)
    rec.record_text('user', '\x00' * 20000, utterance='escaped', final=True)
    await rec.flush()
    assert all(len(canonical(e).encode()) < 48000 for e in persist.events.values())
    assert rec.prepare().turns[0]['parts'][0]['text'] == '\x00' * 20000


@pytest.mark.asyncio
async def test_selector_receives_jpeg_while_history_keeps_original_png(tmp_path):
    import io

    from PIL import Image

    output = io.BytesIO()
    Image.new('RGB', (12, 12), 'blue').save(output, format='PNG')
    data = output.getvalue()
    rec, _ = recorder(tmp_path)
    rec.record_text('user', 'remember', utterance='u', final=True)
    rec.offer_media(data, captured_at=1, mime_type='image/png', frame_id='F')
    rec.close_interaction()
    await rec.flush()
    request, = await rec.selection_requests()
    assert request.candidates[0].jpeg.startswith(b'\xff\xd8')
    assert request.candidates[0].jpeg != data
    part = rec.prepare().turns[1]['parts'][1]['inlineData']
    assert part['mimeType'] == 'image/png'


@pytest.mark.asyncio
async def test_retrospective_candidates_preserve_establishing_and_latest_views(tmp_path):
    rec, _ = recorder(tmp_path)
    rec.record_text('user', 'long demonstration', utterance='u', final=True)
    for index in range(12):
        rec.offer_media(f'jpeg{index}'.encode(), captured_at=index, frame_id=f'F{index}')
    rec.close_interaction()
    await rec.flush()
    request, = await rec.selection_requests()
    assert [c.id for c in request.candidates] == [f'conversation:frame:F{i}' for i in (0, 1, 2, 3, 8, 9, 10, 11)]
    assert len([e for e in rec.events if e['kind'] == 'media']) == 12


@pytest.mark.asyncio
async def test_prepared_metadata_persists_without_bulk_imagery_and_caches_ids(tmp_path):
    rec, _ = recorder(tmp_path)
    calls = []

    async def metadata(operation, payload):
        calls.append((operation, payload))
        return {'revision': 0}

    rec.persist_artifact = metadata
    exchange(rec)
    await rec.flush()
    first = await rec.prepare_async()
    assert first.ready
    assert [operation for operation, _ in calls] == ['block', 'manifest']
    assert calls[0][1]['block']['source_ids'] == [e['event_id'] for e in rec.events]
    assert 'turns' not in calls[0][1]['block']
    assert 'turns' not in calls[1][1]['manifest']
    assert (await rec.prepare_async()).ready
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_artifact_persistence_failure_degrades_and_retries(tmp_path):
    rec, _ = recorder(tmp_path)

    async def fail(operation, payload):
        raise ConnectionError('coordinator disconnected')

    rec.persist_artifact = fail
    exchange(rec)
    await rec.flush()
    assert (await rec.prepare_async()).reason == 'history_artifact_persistence_failed'


@pytest.mark.asyncio
@pytest.mark.parametrize('response', [None, {}, {'accepted': False}, {'accepted': False, 'revision': 0}])
async def test_negative_artifact_ack_never_certifies_or_caches_preparation(tmp_path, response):
    rec, _ = recorder(tmp_path)
    async def uncertain(operation, payload):
        return response
    rec.persist_artifact = uncertain
    exchange(rec)
    await rec.flush()
    assert (await rec.prepare_async()).reason == 'history_artifact_persistence_failed'
    assert not rec._stored_artifacts
    async def acknowledged(operation, payload):
        return {'revision': 0}
    rec.persist_artifact = acknowledged
    assert (await rec.prepare_async()).ready


@pytest.mark.asyncio
async def test_end_and_invalidation_use_existing_storage_owner(tmp_path):
    rec, _ = recorder(tmp_path)
    calls = []

    async def metadata(operation, payload):
        calls.append((operation, payload))
        return {'revision': 1}

    rec.persist_artifact = metadata
    exchange(rec)
    await rec.flush()
    rec.invalidate(['memory:1'])
    await rec.flush()
    await rec.aclose('shutdown')
    assert [operation for operation, _ in calls] == ['invalidate', 'end']
    assert calls[-1][1]['reason'] == 'shutdown'


@pytest.mark.asyncio
async def test_middle_correction_retains_frames_on_both_sides_of_cue(tmp_path):
    rec, _ = recorder(tmp_path)
    rec.record_text('user', 'A long demonstration.', utterance='u')
    for index in range(20):
        rec.offer_media(f'jpeg{index}'.encode(), captured_at=index, frame_id=f'F{index}')
        if index == 9:
            rec.record_text('user', 'Actually, not that one. This is correct.', utterance='u')
    rec.close_interaction()
    await rec.flush()
    request, = await rec.selection_requests()
    selected = {candidate.id for candidate in request.candidates}
    assert len(selected) == 8
    assert {'conversation:frame:F9', 'conversation:frame:F10'} <= selected
    assert {'conversation:frame:F0', 'conversation:frame:F19'} <= selected


@pytest.mark.asyncio
async def test_source_revision_fence_is_constant_time_and_stales_on_mutation(tmp_path, monkeypatch):
    import loopy.recording.continuity as loopy_continuity

    rec, _ = recorder(tmp_path)
    exchange(rec)
    await rec.flush()
    manifest = rec.prepare()
    ident = manifest.blocks[0]['interaction_id']
    expected = rec.source_revision(ident)

    def cannot_fold(*args, **kwargs):
        raise AssertionError('source revision must not refold history on the event loop')

    monkeypatch.setattr(loopy_continuity, 'interactions', cannot_fold)
    assert rec.source_revision(ident) == expected
    rec.record_text('user', 'correction', utterance='u1')
    assert rec.source_revision(ident) != expected


@pytest.mark.asyncio
async def test_withdrawn_transcript_does_not_leave_orphan_media_or_delivery(tmp_path):
    rec, _ = recorder(tmp_path)
    rec.record_text('user', 'private demonstration', utterance='u', lineage=['memory:secret'])
    rec.offer_media(b'private image', captured_at=1, frame_id='F')
    rec.record('delivery', utterance='a', payload={'outcome': 'private result'})
    rec.close_interaction()
    await rec.flush()
    rec.invalidate(['memory:secret'])
    await rec.flush()
    assert not rec.prepare().turns


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which('node') is None or not (Path(__file__).resolve().parents[1] / 'coordinator/dist/memory/store.js').exists(),
                    reason='Build the optional coordinator for the real SQLite contract check')
async def test_python_sources_media_artifacts_and_forgetting_round_trip_real_sqlite(tmp_path):
    """Exercise the actual worker protocol, not a second Python store imitation."""
    script = tmp_path / 'continuity-store.mjs'
    store_url = (Path(__file__).resolve().parents[1] / 'coordinator/dist/memory/store.js').as_uri()
    script.write_text(f"""
import {{ Store }} from {json.dumps(store_url)};
import {{ createInterface }} from 'node:readline';
const store = new Store(process.argv[2]);
for await (const line of createInterface({{input: process.stdin}})) {{
  const request = JSON.parse(line);
  try {{
    if (request.operation === 'close') {{
      await store.close();
      process.stdout.write(JSON.stringify({{result: {{closed: true}}}}) + '\\n');
      break;
    }}
    const result = await store.call('continuity_' + request.operation, request.payload);
    process.stdout.write(JSON.stringify({{result}}) + '\\n');
  }} catch (error) {{ process.stdout.write(JSON.stringify({{error: error.message}}) + '\\n'); }}
}}
""")
    process = await asyncio.create_subprocess_exec('node', str(script), str(tmp_path / 'state.sqlite'),
                                                   stdin=asyncio.subprocess.PIPE,
                                                   stdout=asyncio.subprocess.PIPE,
                                                   stderr=asyncio.subprocess.DEVNULL)
    lock = asyncio.Lock()

    async def request(operation, payload):
        async with lock:
            process.stdin.write((json.dumps({'operation': operation, 'payload': payload}) + '\n').encode())
            await process.stdin.drain()
            async with asyncio.timeout(5):
                answer = json.loads(await process.stdout.readline())
            if 'error' in answer:
                raise RuntimeError(answer['error'])
            return answer['result']

    try:
        async def persist(event):
            return await request('append', {'event': event, 'tombstoneIfWithdrawn': True})

        first = ContinuityRecorder('first', media_root=tmp_path / 'media', persist=persist, persist_artifact=request)
        first.record_text('user', 'private', utterance='u', final=True, lineage=['memory:secret'])
        first.offer_media(b'first-image', captured_at=1, frame_id=1)
        first.close_interaction()
        await first.flush()
        manifest = await first.prepare_async()
        assert manifest.ready, manifest.reason
        state = await request('snapshot', {'conversation_id': 'first'})
        assert state['acknowledged_cursor'] == 3
        image = next(e['media'] for e in state['events'] if e['kind'] == 'media')
        assert image['id'] == 'first:frame:1'
        first.invalidate(['memory:secret'])
        await first.flush()
        assert (await first.prepare_async()).ready
        assert not first.prepare().turns
        # A queued transcript may reach SQLite after the memory it relied
        # on was withdrawn. Close its cursor without replaying any content.
        late = first.record_text('model', 'stale fragment', utterance='old', final=True,
                                 lineage=['memory:secret'])
        first.close_interaction()
        first.record_text('user', 'the corrected answer', utterance='updated', final=True,
                          lineage=['memory:replacement'])
        first.close_interaction()
        await first.flush()
        fresh = await first.prepare_async()
        assert fresh.ready, fresh.reason
        assert 'stale fragment' not in str(fresh.turns)
        assert 'the corrected answer' in str(fresh.turns)
        state = await request('snapshot', {'conversation_id': 'first'})
        assert state['acknowledged_cursor'] == first.cursor
        assert late['event_id'] in state['excluded']
        assert not any('stale fragment' in str(e) for e in state['events'])
        retry = await persist(late)
        assert retry['withdrawn'] and retry['duplicate']
        with pytest.raises(RuntimeError, match='identity conflict'):
            await persist(late | {'lineage': []})
        await first.aclose()
        assert (await request('status', {'conversation_id': 'first'}))['ended']

        # Capture sequence one can recur after a process/logical-conversation
        # restart. Global media keys must not collide across conversations.
        second = ContinuityRecorder('second', media_root=tmp_path / 'media', persist=persist, persist_artifact=request)
        second.record_text('user', 'new conversation', utterance='u', final=True)
        second.offer_media(b'different-image', captured_at=2, frame_id=1)
        second.close_interaction()
        await second.flush()
        assert (await second.prepare_async()).ready
        await second.aclose()
    finally:
        if process.returncode is None:
            try:
                await request('close', {})
                await asyncio.wait_for(process.wait(), 5)
            except (Exception, asyncio.CancelledError):
                process.kill()
                await process.wait()


@pytest.mark.asyncio
async def test_recent_image_budget_compacts_when_exchange_ages_out(tmp_path):
    rec, _ = recorder(tmp_path)
    for i in range(4):
        rec.offer_media(bytes([i]), captured_at=i, frame_id=str(i))
    exchange(rec, 1)
    await rec.flush()
    request, = await rec.selection_requests()
    assert request.max_images == 4
    ranked = tuple(c.id for c in reversed(request.candidates))
    assert rec.apply_selection(SelectionResult(request.interaction_id, request.source_revision,
                                               ranked, True, 'budget_reached'))
    assert len(rec.prepare().blocks[0]['selected_image_hashes']) == 4
    for i in range(2, 5):
        exchange(rec, i)
    await rec.flush()
    older = rec.prepare().blocks[0]
    hashes = {event['media']['id']: event['media']['sha256'] for event in rec.events if 'media' in event}
    assert set(older['selected_image_hashes']) == {hashes[ident] for ident in ranked[:2]}


@pytest.mark.asyncio
async def test_missing_candidate_cannot_disappear_from_selection_or_prepared_history(tmp_path):
    rec, _ = recorder(tmp_path)
    for i in range(2):
        rec.offer_media(bytes([i]), captured_at=i, frame_id=str(i))
    exchange(rec)
    await rec.flush()
    request, = await rec.selection_requests()
    media = [e['media'] for e in rec.events if 'media' in e]
    (tmp_path / media[1]['path']).unlink()
    assert await rec.selection_requests() == ()
    # A decision made before the file disappeared must also fail verification.
    assert rec.apply_selection(SelectionResult(request.interaction_id, request.source_revision,
                                               (media[0]['id'],), True, 'stopped'))
    assert rec.prepare().reason == 'media_unavailable_or_changed'


@pytest.mark.asyncio
async def test_an_exchange_that_is_over_is_made_ready_once_and_by_itself(tmp_path, monkeypatch):
    """To go through the whole talk again for each new word held the body up twice a second after ten minutes."""
    import loopy.recording.continuity as loopy_continuity

    rec, _ = recorder(tmp_path)
    looked, stored = [], []

    def look(events, *args, **options):
        looked.append(len(events))
        return without_words(events, *args, **options)

    async def artifact(operation, payload):
        stored.append(operation)
        return {'revision': 0}

    monkeypatch.setattr(loopy_continuity, 'without_words', look)
    monkeypatch.setattr(loopy_continuity, 'build_history', None)
    rec.persist_artifact = artifact
    for number in range(40):
        exchange(rec, number)
        rec.record_text('user', 'and', utterance=f'u{number + 1}')  # the next one has begun
        for _ in range(5):
            await rec.flush()
            await rec.prepare_finished()
    assert len(looked) == len(stored) == 40 and max(looked) == 4
    monkeypatch.setattr(loopy_continuity, 'build_history', build_history)
    talk = rec.prepare()
    assert talk.ready and rec.estimated_tokens == sum(b['estimated_tokens'] for b in talk.blocks if b['complete'])
    assert (await rec.prepare_async()).ready
    assert stored[40:] == ['block', 'manifest']  # the one that is still open, and the whole

    rec.record_text('user', 'late', utterance='u7')
    rec.invalidate([rec.events[0]['event_id']])  # what is over has changed, and all is made ready again without the first
    await rec.flush()
    for _ in range(20):
        await rec.prepare_finished()
    assert len(looked) == 40 + 39
    assert rec.estimated_tokens == sum(b['estimated_tokens'] for b in rec.prepare().blocks if b['complete'])


@pytest.mark.asyncio
async def test_an_exchange_that_cannot_be_stored_does_not_keep_the_others_waiting(tmp_path):
    rec, _ = recorder(tmp_path)

    async def artifact(operation, payload):
        if payload['block']['interaction_id'].endswith('i1'):
            raise ValueError('too large')
        return {'revision': 0}

    rec.persist_artifact = artifact
    for number in range(3):
        exchange(rec, number)
    await rec.prepare_finished()
    assert not rec._stored_artifacts  # nothing of the talk is stored yet, so nothing about it is
    await rec.flush()
    await rec.prepare_finished(most=1)
    assert rec.status()['reason'] == 'history_artifact_persistence_failed'
    await rec.prepare_finished(most=2)
    assert len(rec._stored_artifacts) == 2 and list(rec._finished.values()).count(None) == 1


@pytest.mark.asyncio
async def test_pictures_of_a_quiet_hour_do_not_all_belong_to_the_next_exchange(tmp_path):
    """To go through them all when the next one is over would hold the body up."""
    rec, _ = recorder(tmp_path)
    exchange(rec)
    for number in range(1000):
        rec.offer_media(b'picture', captured_at=number, frame_id=number)
    await rec.flush()
    exchange(rec, 2)
    await rec.flush()
    talk = rec.prepare()
    assert len(talk.blocks) == 2 and len(talk.blocks[1]['source_ids']) <= rec.QUIET_PICTURES + 3


@pytest.mark.asyncio
async def test_nobody_copies_a_long_talk_to_look_something_up_in_it(tmp_path):
    rec, _ = recorder(tmp_path)
    exchange(rec)
    assert rec.events[0] is rec.events[0]


@pytest.mark.asyncio
async def test_a_talk_of_hours_still_fits_into_the_store(tmp_path):
    """The store takes no record of more than 48,000 bytes. After 445 exchanges, or in one of eight minutes in which only the others
    talked, a lost voice would have left her in bed."""
    async def artifact(operation, payload):
        if len(canonical(payload[operation]).encode()) > 48000:
            raise ValueError('Continuity artifact too large')
        return {'revision': 0}

    rec = ContinuityRecorder('c' * 32, media_root=tmp_path, persist=Persistence(), persist_artifact=artifact)
    for number in range(500):
        exchange(rec, number)
    await rec.flush()
    talk = await rec.prepare_async(budget_tokens=10 ** 9)
    assert talk.ready and len(talk.blocks) == 500, talk.reason
    for _ in range(1500):
        rec.record_text('user', 'and', utterance='long')
    rec.close_interaction()
    await rec.flush()
    await rec.prepare_finished()
    assert rec.status()['reason'] is None
    talk = await rec.prepare_async(budget_tokens=10 ** 9)
    assert talk.ready and len(talk.blocks[-1]['source_ids']) == 1501, talk.reason
