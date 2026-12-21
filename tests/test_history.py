import pytest

from loopy.providers.history import build_history
from loopy.recording.continuity import ContinuityRecorder
from tests.test_continuity import Persistence, exchange


@pytest.mark.asyncio
async def test_chronological_roles_media_and_delivery_are_non_executable(tmp_path):
    rec = ContinuityRecorder('conversation', media_root=tmp_path, persist=Persistence())
    rec.record_text('user', 'what is this?', utterance='u', final=True)
    rec.offer_media(b'jpeg', captured_at=2, frame_id='F')
    rec.record_text('model', 'a jar', utterance='a', final=True)
    rec.record('delivery', utterance='a', payload={'state': 'unknown', 'meaning': 'estimated playback only'})
    rec.record('tool_result', payload={'name': 'move_view', 'result': 'completed', 'functionCall': {'id': 'old'}})
    rec.close_interaction()
    await rec.flush()
    history = await rec.prepare_async(orientation='CURRENT ORIENTATION', system_tokens=500)
    assert history.ready
    turns = history.turns
    assert turns[0]['role'] == 'user'
    assert turns[1]['parts'][1].get('inlineData')
    assert turns[2]['role'] == 'model'
    assert 'internal_history_evidence' in turns[3]['parts'][0]['text']
    assert 'estimated playback only' in turns[3]['parts'][0]['text']
    assert all(set(part) <= {'text', 'inlineData'} for turn in turns for part in turn['parts'])
    assert turns[-1]['parts'][0]['text'] == 'CURRENT ORIENTATION'
    assert history.estimated_tokens >= 500 + 1536


@pytest.mark.asyncio
async def test_stable_prefix_and_last_three_complete_interactions(tmp_path):
    rec = ContinuityRecorder('conversation', media_root=tmp_path, persist=Persistence())
    for index in range(1, 6):
        exchange(rec, index)
    await rec.flush()
    first = rec.prepare(orientation='now')
    exchange(rec, 6)
    await rec.flush()
    second = rec.prepare(orientation='later')
    assert first.blocks == second.blocks[:5]
    assert first.turns[:-1] == second.turns[:10]
    assert len(second.to_dict()['protected_tail']) == 3
    assert second.turns[-2]['parts'][0]['text'] == 'answer 6'


@pytest.mark.asyncio
async def test_in_progress_exchange_protected_outside_three_complete(tmp_path):
    rec = ContinuityRecorder('conversation', media_root=tmp_path, persist=Persistence())
    for index in range(1, 5):
        exchange(rec, index)
    rec.record_text('user', 'unfinished incoming', utterance='u5')
    await rec.flush()
    result = rec.prepare().to_dict()
    assert len(result['protected_tail']) == 4
    assert result['blocks'][-1]['complete'] is False


@pytest.mark.asyncio
async def test_oversized_tail_is_unready_never_silently_truncated(tmp_path):
    rec = ContinuityRecorder('conversation', media_root=tmp_path, persist=Persistence())
    text = 'important newest phrase ' * 300
    rec.record_text('user', text, utterance='u', final=True)
    rec.close_interaction()
    await rec.flush()
    result = rec.prepare(budget_tokens=100)
    assert not result.ready
    assert result.reason == 'protected_tail_too_large'
    assert result.turns[0]['parts'][0]['text'] == text


@pytest.mark.asyncio
async def test_compact_history_budget_boundary_is_explicit(tmp_path):
    rec = ContinuityRecorder('conversation', media_root=tmp_path, persist=Persistence())
    rec.record_text('user', 'old exact dialogue ' * 200, utterance='old', final=True)
    rec.close_interaction()
    for index in range(1, 5):
        exchange(rec, index)
    await rec.flush()
    result = rec.prepare(budget_tokens=1000)
    assert result.reason == 'compact_history_budget_exhausted'
    assert 'old exact dialogue' in result.turns[0]['parts'][0]['text']


@pytest.mark.asyncio
async def test_missing_media_cannot_certify_manifest(tmp_path):
    rec = ContinuityRecorder('conversation', media_root=tmp_path, persist=Persistence())
    rec.record_text('user', 'see frame', utterance='u')
    rec.offer_media(b'image', captured_at=1, frame_id='F')
    await rec.flush()
    media = next(e['media'] for e in rec.events if e['kind'] == 'media')
    (tmp_path / media['path']).unlink()
    assert rec.prepare().reason == 'media_unavailable_or_changed'


@pytest.mark.asyncio
async def test_complete_zero_selection_differs_from_failed_selection(tmp_path):
    from loopy.providers.history_selection import SelectionResult

    rec = ContinuityRecorder('conversation', media_root=tmp_path, persist=Persistence())
    rec.record_text('user', 'verbal only', utterance='u')
    for index in range(5):
        rec.offer_media(f'image{index}'.encode(), captured_at=index, frame_id=f'F{index}')
    rec.close_interaction()
    await rec.flush()
    ident = rec.prepare().blocks[0]['interaction_id']
    revision = rec.source_revision(ident)
    assert rec.prepare().reason == 'selection_incomplete'
    rec.apply_selection(SelectionResult(ident, revision, ('F1',), False, 'timeout', 1))
    assert rec.prepare().reason == 'selection_incomplete'
    assert len(rec.prepare().blocks[0]['selected_image_hashes']) == 5
    rec.apply_selection(SelectionResult(ident, revision, (), True, 'stop', 1))
    assert rec.prepare().ready
    assert rec.prepare().blocks[0]['selected_image_hashes'] == []


def test_source_gap_and_future_ack_do_not_hide_absent_event(tmp_path):
    event = {'cursor': 2, 'event_id': 'second', 'kind': 'text', 'interaction_id': 'i',
             'utterance': 'u', 'payload': {'role': 'user', 'text': 'later', 'final': True}}
    result = build_history([event], acknowledged_cursor=2, media_root=tmp_path)
    assert not result.ready
    assert result.reason == 'source_gap'
