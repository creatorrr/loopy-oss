"""Pure snapshot budgeting regressions; no media or provider imports."""
import json
from copy import deepcopy

from loopy.contracts.situation import freeze


def test_busy_snapshot_preserves_latest_conversation_in_chronological_order():
    sections = {
        'conversation': [{'kind': 'user_text' if i % 2 == 0 else 'assistant_text',
                          'text': f'turn-{i}: ' + 'x' * 1450} for i in range(8)],
        'activities': [{'id': f'a{i}', 'purpose': 'p' * 1200, 'reason': 'r' * 1200,
                        'outcome': 'o' * 1200, 'status': 'waiting'} for i in range(12)],
        'memory': {'records': [{'id': f'm{i}', 'text': 'm' * 1200, 'source': 's' * 1200}
                               for i in range(16)]},
        'occupation': [{'id': f't{i}', 'subject': 's' * 1200, 'text': 't' * 1200}
                       for i in range(16)],
    }
    before = deepcopy(sections)
    result = freeze('test', sections).data()
    assert result['projection_limits']['list_items'] == 4
    assert [entry['text'].split(':')[0] for entry in result['conversation']] == [
        'turn-4', 'turn-5', 'turn-6', 'turn-7']
    # Other owner-selected lists keep their priority ordering.
    assert [record['id'] for record in result['memory']['records']] == ['m0', 'm1', 'm2', 'm3']
    assert len(result['activities']) == 12
    assert sections == before


def test_small_snapshot_keeps_all_conversation_entries():
    conversation = [{'text': f'turn-{i}'} for i in range(8)]
    assert freeze('test', {'conversation': conversation}).data()['conversation'] == conversation


def test_conversation_projection_ignores_sensor_bookkeeping_but_preserves_event_times():
    from loopy.providers.orientation import conversation_view, project

    sections = {
        'situation': {'state': 'engaged', 'frame': {'sequence': 1, 'captured_at': 10., 'context': 'frame 1'}},
        'conversation': [{'text': 'Keep this time', 'at': 9.}],
        'background': {'state': 'resting', 'nextAt': 20.},
        'source_revisions': {'frame': 1, 'activity': 2},
        'activities': [{'id': 'a', 'revision': 2}],
    }
    first = freeze('test', sections)
    baseline = conversation_view(first)
    sections['situation']['frame'] = {'sequence': 2, 'captured_at': 12., 'context': 'frame 2'}
    sections['background']['nextAt'] = 25.
    sections['source_revisions'] = {'frame': 2, 'activity': 3}
    updated = conversation_view(freeze('test', sections))
    assert project(updated, baseline=baseline)['sections'] == {}
    assert updated.data()['conversation'][0]['at'] == 9.
    assert updated.data()['source_revisions'] == {'activity': 3}
    assert 'frame' not in updated.data()['situation']
    assert first.data()['situation']['frame']['sequence'] == 1
    assert baseline.data()['projection_limits'] == first.data()['projection_limits']


def test_live_conversation_is_replayed_only_in_full_snapshot_and_epoch_change():
    from loopy.providers.orientation import conversation_view, project

    first = conversation_view(freeze('one', {'conversation': [{'text': 'Earlier'}]}))
    newer = conversation_view(freeze('one', {'conversation': [{'text': 'New exchange', 'at': 2.}]}))
    assert project(newer, baseline=first)['sections'] == {}
    assert project(newer)['sections']['conversation'][0]['text'] == 'New exchange'
    restarted = conversation_view(freeze('two', newer.data()))
    assert project(restarted, baseline=first)['kind'] == 'snapshot'
    assert project(restarted, baseline=first)['sections']['conversation'][0]['text'] == 'New exchange'


def test_lost_target_replaces_current_sight_in_orientation_and_frame_context():
    from loopy.providers.orientation import conversation_view, hud_projection, project

    def view(state):
        return freeze('one', {'situation': {'object_tracking': {'label': 'red circle', 'state': state}}})
    first, lost = view('tracking'), view('unconfirmed')
    delta = project(conversation_view(lost), baseline=conversation_view(first))
    evidence = delta['sections']['situation']['object_tracking']
    assert evidence == {'label': 'red circle', 'state': 'unconfirmed'}
    assert json.loads(hud_projection(lost))['object_tracking'] == evidence
