"""Offline contract/recovery scenarios; no devices or paid providers."""
import asyncio
import json
from dataclasses import asdict

import pytest

from loopy.contracts.activities import Activities
from loopy.contracts.situation import freeze
from loopy.prompts import SessionCaps, compose_gemini
from loopy.prompts.capabilities import registry
from loopy.providers.orientation import project
from tests.test_gemini_runtime import rig, until


def test_activity_survives_conversation_result_redirection_and_context_refresh():
    revoked = []
    a = Activities(revoke=revoked.append)
    a.start('door', 'Check the door')
    a.attach('door', task='research', effect='look')
    # Speech and context transport have no authority to erase the purpose.
    before = a.items['door']
    view = freeze('host', {'activities': [asdict(before)], 'conversation': ['Take your time.']})
    assert project(view)['sections']['activities'][0]['id'] == 'door'
    assert a.result('research', 'A dated report; current state unknown')
    old = a.items['door']
    request = {'operation_id': 'redirect', 'activity_id': 'door', 'expected_revision': old.revision,
               'operation': 'REPLACE', 'successor_id': 'curtain', 'purpose': 'Check the curtain'}
    result = a.operation(request)
    assert result['accepted']
    assert a.operation(request) == result
    assert revoked == ['look']
    assert not a.result('research', 'Late old result')
    assert a.items['door'].answer == 'withdrawn'
    assert a.items['curtain'].status == 'active'
    refreshed = project(freeze('host', {'activities': [asdict(v) for v in a.items.values()]}))
    assert refreshed['sections']['activities'][0]['status'] == 'superseded'


async def test_sent_activity_outcome_requires_provider_refresh_when_cancelled():
    view = freeze('test', {'activities': [{'id': 'a', 'status': 'active'}]})
    async with rig(situation=lambda: view) as (_, p, _, _, _):
        assert p.enqueue_context('withdraw this answer', provenance='activity:a:task:1', activity_id='a')
        await until(lambda: p.context_deliveries.get('activity:a:task:1') == 'sent')
        p.invalidate_context_prefix('activity:a:')
        assert p._context_refresh_requested


async def test_activity_outcome_delivered_only_in_orientation_also_requires_refresh():
    view = freeze('test', {'activities': [{'id': 'a', 'status': 'waiting', 'outcome': 'old answer'}]})
    async with rig(situation=lambda: view) as (_, p, _, _, _):
        await until(lambda: p._orientation_baseline is not None)
        p.invalidate_context_prefix('activity:a:')
        assert p._context_refresh_requested


async def test_rejected_background_admissions_do_not_exhaust_activity_capacity():
    from loopy.coordination.coordination import Coordination
    from tests.test_loopy_host import rig as host_rig
    from tests.test_loopy_host import wake
    async with host_rig() as (host, _, _, _):
        await wake(host)
        coord = Coordination(host, launch=False, promoted=('cognition',))
        host.coordination = coord
        host.provider.invalidate_context_prefix = lambda _prefix: None
        try:
            for n in range(15):
                result = host.on_tool('background_task', {'task_id': f't{n}', 'prompt': 'Look into this'}, f'call{n}')
                assert result['accepted'] is False
                assert result['reason'] != 'Active activity capacity reached'
            assert all(a.status == 'cancelled' for a in host.activities.items.values())
        finally:
            host.coordination = None


def test_delayed_task_rejection_detaches_only_the_rejected_task():
    from loopy.coordination.coordination import Coordination
    from tests.test_coordination import fake_host
    host, _ = fake_host()
    host.activities = Activities()
    host.activities.start('a', 'Multiple pieces of work')
    host.activities.attach('a', task='good')
    host.activities.attach('a', task='rejected')
    coord = Coordination(host, launch=False)
    coord._live_requests['request'] = {'command': 'task', 'task_id': 'rejected', 'epoch': -1}
    coord._live_reply('request', {'accepted': False})
    assert host.activities.items['a'].task_ids == ('good',)
    assert host.activities.items['a'].status == 'waiting'


def test_authoritative_forget_keeps_independent_settled_activity_unchanged():
    from loopy.coordination.coordination import Coordination
    from tests.test_coordination import fake_host
    host, _ = fake_host()
    host.activities = Activities()
    host.activities.start('a', 'unrelated')
    host.activities.attach('a', task='t')
    host.activities.result('t', 'independent outcome')
    coord = Coordination(host, launch=False)
    before = host.activities.items['a']
    coord._command({'id': 'forget', 'command': 'memory_invalidated', 'revision': 1,
                    'memory_ids': ['unseen-record'], 'complete_lineage': True})
    assert host.activities.items['a'] == before


@pytest.mark.parametrize('interruption', [None, 'speech', 'reconnect'])
async def test_private_offer_reaches_idle_conversation_once_unless_superseded(interruption):
    from types import SimpleNamespace

    from loopy.coordination.coordination import Coordination

    thread = {'id': 't', 'revision': 3}
    def situation():
        return freeze('test', {'occupation': [thread], 'activities': []})
    async with rig(situation=situation) as (runtime, provider, socket, outputs, _):
        host = SimpleNamespace(runtime=runtime, provider=provider, outputs=outputs, activities=Activities(),
                               situation=situation)
        coord = Coordination(host, launch=False, promoted=('autonomy',))
        def ready():
            coord.policy.connect()
            coord.policy.grant(coord.policy.generation, 1, ['primary'])
            coord.policy.since -= 4
        ready()
        coord._cognition = {'autonomy_enabled': True, 'threads': [thread]}
        proposal = {'id': 'd', 'command': 'cognitive_offer', 'thread_id': 't', 'thread_revision': 3,
                    'text': 'An imaginary expedition on a paper boat.', 'kind': 'imagination'}
        assert coord._command(proposal)['accepted']
        assert coord._command(proposal)['accepted']
        if interruption == 'speech':
            coord.observe('user_text', utterance='u:2', at=10., provisional=True, text='Wait')
        if interruption == 'reconnect':
            ready()
        await until(lambda: provider.context_deliveries.get('development:d') in ('sent', 'discarded'))
        messages = [m['realtimeInput']['text'] for m in socket.sent
                    if 'development:d' in m.get('realtimeInput', {}).get('text', '')]
        if interruption:
            assert not messages and provider.context_deliveries['development:d'] == 'discarded'
        else:
            assert len(messages) == 1 and 'paper boat' in messages[0]


def test_cognitive_expression_waits_for_matching_orientation_and_rechecks_applicability():
    from types import SimpleNamespace

    from loopy.coordination.coordination import Coordination
    from tests.test_coordination import fake_host
    host, _ = fake_host()
    calls = []
    host.behavior = SimpleNamespace(requests={}, cognitive_cue=lambda *args: calls.append(args) or 'effect')
    host.provider = SimpleNamespace(_orientation_baseline=freeze('test', {'occupation': []}),
                                    interaction_status='IDLE', _context_refresh_requested=False)
    coord = Coordination(host, launch=False)
    request = {'thread_id': 't', 'thread_revision': 2, 'expression': 'curious'}
    coord._cognitive_proposals['d'] = (request, coord.clock()+30, lambda: True)
    coord._drain_cognitive_cues()
    assert not calls
    host.provider._orientation_baseline = freeze('test', {'occupation': [{'id': 't', 'revision': 2}]})
    coord._drain_cognitive_cues()
    assert calls == [('d', 'curious')]
    coord._cognitive_proposals['withdrawn'] = (request, coord.clock()+30, lambda: False)
    coord._drain_cognitive_cues()
    assert len(calls) == 1
    def withdrawing():
        coord._cognitive_proposals.clear()  # A lease check may synchronously withdraw it.
        return False
    coord._cognitive_proposals['lease-loss'] = (request, coord.clock()+30, withdrawing)
    coord._drain_cognitive_cues()


async def test_selected_camera_frame_is_staged_off_loop_and_only_metadata_is_sent(tmp_path):
    from types import SimpleNamespace

    from loopy.coordination.coordination import Coordination
    from tests.test_coordination import fake_host
    host, _ = fake_host()
    coord = Coordination(host, database=tmp_path/'state.sqlite', launch=False, promoted=('memory',))
    coord.policy.connect()
    coord.policy.grant(coord.policy.generation, 1, ['primary'])
    coord.policy.since -= 4
    requests = []
    coord.submit = lambda r: requests.append(r) or {'accepted': True}
    frame = SimpleNamespace(jpeg=b'selected private image', captured_at=coord.clock(), sequence=7)
    result = coord.submit_with_view({'id': 'save', 'command': 'memory_add'}, frame)
    assert result['reason'] == 'pending_consideration' and requests == []
    await until(lambda: bool(requests))
    part = requests[0]['media'][0]
    assert part['frameSequence'] == 7
    assert (tmp_path/'media-inbox'/part['file']).read_bytes() == frame.jpeg
    assert 'selected private image' not in json.dumps(requests)


def test_append_waits_and_cancel_withdraws_dependent_future_work():
    a = Activities()
    a.start('a', 'Look')
    a.operation({'operation_id': 'append', 'operation': 'APPEND', 'activity_id': 'a',
                 'expected_revision': 1, 'successor_id': 'b', 'purpose': 'Assess'})
    with pytest.raises(ValueError, match='not executable'):
        a.attach('b', effect='premature')
    a.operation({'operation_id': 'cancel', 'operation': 'CANCEL', 'activity_id': 'a', 'expected_revision': 2})
    assert a.items['b'].status == 'cancelled'
    assert a.items['b'].answer == 'withdrawn'


def test_conflicting_operations_and_stale_revision_do_not_change_state():
    a = Activities()
    a.start('a', 'Look')
    op = {'operation_id': 'merge', 'operation': 'MERGE', 'activity_id': 'a', 'expected_revision': 1, 'note': 'left door'}
    a.operation(op)
    with pytest.raises(ValueError, match='conflict'):
        a.operation({**op, 'note': 'different'})
    assert not a.operation({**op, 'operation_id': 'stale'})['accepted']
    assert a.items['a'].purpose == 'Look'


def test_host_recovery_pauses_work_and_does_not_restore_effects_or_replay_offers():
    a = Activities()
    a.start('a', 'Look')
    a.attach('a', task='t', effect='e')
    a.delivery('a', 'offered')
    restored = Activities()
    restored.restore([asdict(a.items['a'])])
    assert restored.items['a'].status == 'paused'
    assert restored.items['a'].effect_ids == ()
    assert restored.items['a'].answer == 'delivery_unknown'


def test_complete_snapshot_delta_and_new_epoch_are_distinct():
    first = freeze('one', {'memory': ['m1'], 'occupation': ['imagined scene']})
    second = freeze('one', {'memory': ['m2'], 'occupation': ['imagined scene']})
    delta = project(second, baseline=first)
    assert delta['base_revision'] == first.revision
    assert delta['sections'] == {'memory': ['m2']}
    assert project(freeze('two', second.data()), baseline=first)['kind'] == 'snapshot'


@pytest.mark.parametrize('enabled,healthy,stale,expected', [(False, True, False, 'unavailable'),
                         (True, False, False, 'unavailable'), (True, True, True, 'blocked'),
                         (True, True, False, 'ready')])
def test_capability_contract_matches_actual_route(enabled, healthy, stale, expected):
    features = registry(SessionCaps(), memory=enabled, healthy=healthy, stale=stale,
                        declared=['recall_memory', 'remember'] if enabled else [])
    assert features['memory_recall']['availability'] == expected
    assert features['memory_recall']['declared_tool_names'] == (('recall_memory',) if enabled else ())
    assert features['room_map_localization']['supported'] is False
    prompt = compose_gemini().system_instruction
    assert 'Within one waking I remember everything' not in prompt
    assert 'nothing carries over' not in prompt
    assert 'accepted or pending is not committed' in prompt


async def test_orientation_is_silent_and_refreshes_after_pruning():
    view = freeze('test', {'capabilities': {'memory': 'unavailable'}, 'occupation': ['imagination']})
    async with rig(situation=lambda: view) as (_, provider, socket, _, _):
        def orientations():
            return [m for m in socket.sent if 'snapshot_revision' in json.dumps(m)]
        await until(lambda: len(orientations()) == 1)
        assert socket.sent[0]['setup']['historyConfig']['initialHistoryInClientContent'] is True
        assert orientations()[0]['clientContent']['turnComplete'] is True
        socket.push({'usageMetadata': {'promptTokenCount': 100}})
        socket.push({'usageMetadata': {'promptTokenCount': 50}})
        await until(lambda: len(orientations()) == 2)
        assert all(m['clientContent']['turnComplete'] is False for m in orientations()[1:])
        assert not any('realtimeInput' in m and 'text' in m['realtimeInput'] for m in socket.sent)


async def test_frames_time_and_unchanged_turns_do_not_repeat_orientation():
    from tests.test_gemini_runtime import capability_notices

    now = [10.]
    state = {'situation': {'state': 'engaged', 'frame': {'sequence': 1, 'captured_at': 10., 'context': 'frame 1'}},
             'source_revisions': {'frame': 1}, 'conversation': [],
             'background': {'state': 'resting', 'nextAt': 20.}}
    async with rig(situation=lambda: freeze('test', state), clock=lambda: now[0]) as (_, p, socket, _, _):
        def orientations():
            return [m for m in socket.sent if 'snapshot_revision' in json.dumps(m)]

        await until(lambda: len(orientations()) == 1 and len(capability_notices(socket)) == 1)
        for number in range(1, 4):
            now[0] += 31
            state['situation']['frame'] = {'sequence': number+1, 'captured_at': now[0], 'context': f'frame {number+1}'}
            state['source_revisions']['frame'] = number+1
            state['background']['nextAt'] = now[0]+10
            state['conversation'].append({'kind': 'assistant_text', 'text': f'Exchange {number}', 'at': now[0]})
            socket.push({'serverContent': {'turnComplete': True, 'interactionStatus': 'IDLE'}})
            await until(lambda number=number: p._utterance_number == number)
            await asyncio.sleep(.06)
            assert len(orientations()) == 1
            assert len(capability_notices(socket)) == 1


async def test_orientation_coalesces_state_changes_and_recovery_includes_latest_conversation():
    now = [10.]
    state = {'activities': [{'id': 'a', 'status': 'active', 'revision': 1}],
             'memory': {'records': [{'id': 'm', 'text': 'Unchanged'}]},
             'conversation': [{'kind': 'user_text', 'text': 'Earlier', 'at': 9.}]}
    async with rig(situation=lambda: freeze('test', state), clock=lambda: now[0]) as (_, p, socket, outputs, _):
        def orientations():
            return [json.loads(m['clientContent']['turns'][0]['parts'][0]['text'])
                    for m in socket.sent if 'snapshot_revision' in json.dumps(m)]

        await until(lambda: len(orientations()) == 1)
        outputs.speech_pending = True
        now[0] += 3
        state['activities'][0].update(status='waiting', revision=2)
        p._send_ready.set()
        await asyncio.sleep(.06)
        state['activities'][0].update(status='settled', revision=3, outcome='Done')
        state['conversation'].append({'kind': 'assistant_text', 'text': 'Latest exchange', 'at': now[0]})
        p._send_ready.set()
        await asyncio.sleep(.06)
        assert len(orientations()) == 1
        outputs.speech_pending = False
        p._send_ready.set()
        await until(lambda: len(orientations()) == 2)
        delta = orientations()[-1]
        assert delta['kind'] == 'delta'
        assert set(delta['sections']) == {'activities'}
        assert delta['sections']['activities'][0]['status'] == 'settled'
        socket.push({'usageMetadata': {'promptTokenCount': 100}})
        socket.push({'usageMetadata': {'promptTokenCount': 50}})
        await until(lambda: len(orientations()) == 3)
        snapshot = orientations()[-1]
        assert snapshot['kind'] == 'snapshot'
        assert snapshot['sections']['conversation'][-1]['text'] == 'Latest exchange'
        assert snapshot['sections']['memory'] == state['memory']


async def test_precompression_checkpoint_waits_for_quiet_tools_and_playback_once_per_cycle():
    from loopy.providers.gemini_runtime import GeminiConfig

    now = [10.]
    view = freeze('test', {'conversation': [{'text': 'A correction worth retaining'}]})
    config = GeminiConfig(compression_target_tokens=500, compression_checkpoint_tokens=800,
                          compression_trigger_tokens=1000)
    async with rig(situation=lambda: view, config=config, clock=lambda: now[0]) as (_, p, socket, outputs, _):
        def orientations():
            return [m for m in socket.sent if 'snapshot_revision' in json.dumps(m)]

        await until(lambda: len(orientations()) == 1)
        compression = socket.sent[0]['setup']['contextWindowCompression']
        assert compression == {'triggerTokens': 1000, 'slidingWindow': {'targetTokens': 500}}
        p.interaction_status = 'IN_PROGRESS'
        outputs.speech_pending = True
        p._tool_inflight = True
        for count in (799, 800, 850):
            socket.push({'usageMetadata': {'promptTokenCount': count}})
        await until(lambda: p._compression_checkpoint_pending)
        assert len(orientations()) == 1
        p.interaction_status = 'IDLE'
        outputs.speech_pending = False
        p._send_ready.set()
        await asyncio.sleep(.06)
        assert len(orientations()) == 1  # Tool admission still owns the boundary.
        p._tool_inflight = False
        p._last_input_voice_at = now[0]
        p._send_ready.set()
        await asyncio.sleep(.06)
        assert len(orientations()) == 1  # A recently voiced input is not quiet yet.
        now[0] += .5
        p._send_ready.set()
        await until(lambda: len(orientations()) == 2)
        assert p.metrics['compression_checkpoints'] == 1
        assert orientations()[-1]['clientContent']['turnComplete'] is False
        assert json.loads(orientations()[-1]['clientContent']['turns'][0]['parts'][0]['text'])['kind'] == 'snapshot'
        for count in (900, 900, 899, 950):
            socket.push({'usageMetadata': {'promptTokenCount': count}})
        await until(lambda: p._last_prompt_tokens == 950)
        assert p.metrics['compression_checkpoints'] == 1
        # The drop still repairs context, but does not rearm the early checkpoint
        # until the count has fallen back to the configured retained window.
        socket.push({'usageMetadata': {'promptTokenCount': 450}})
        await until(lambda: p._last_prompt_tokens == 450)
        socket.push({'usageMetadata': {'promptTokenCount': 800}})
        await until(lambda: p.metrics['compression_checkpoints'] == 2)


def test_resumed_provider_restores_provenance_for_later_forgetting():
    from loopy.coordination.coordination import Coordination
    from tests.test_coordination import fake_host

    host, _ = fake_host()
    host.activities = Activities()
    coord = Coordination(host, launch=False)
    coord._provider_sources.add('old-session')
    coord.observe('provider_disconnected', utterance='old', at=1.)
    assert not coord._provider_sources
    coord.observe('provider_context_restored', utterance='new', at=2., evidenceIds=['memory:one'])
    assert coord._provider_sources == {'memory:one'}


async def test_activity_result_is_rechecked_before_sending_and_user_speech_defers_it():
    activity = {'id': 'a', 'status': 'active'}
    async with rig(situation=lambda: freeze('host', {'activities': [activity]})) as (_, p, socket, outputs, _):
        outputs.speech_pending = True
        assert p.enqueue_context('old result', activity_id='a')
        activity['status'] = 'superseded'
        outputs.speech_pending = False
        p._send_ready.set()
        await until(lambda: p.metrics['stale_context'] == 1)
        assert 'old result' not in json.dumps(socket.sent)


async def test_body_metadata_uses_existing_admission_and_cancel_revokes_same_effect():
    a = Activities()
    a.start('a', 'Look left')
    def bind(ident, effect):
        a.attach(ident, effect=effect.id)
        return True
    async with rig(activity_effect=bind) as (_, _, socket, outputs, _):
        socket.push({'toolCall': {'functionCalls': [{'id': 'look', 'name': 'move_view',
                     'args': {'horizontal': -10, 'vertical': 0, 'activity_id': 'a'}}]}})
        await until(lambda: len(outputs.effects) == 1)
        assert a.items['a'].effect_ids == ('look',)


def test_completion_releases_append_without_replaying_prior_effect():
    a = Activities()
    a.start('a', 'Look')
    a.operation({'operation_id': 'next', 'operation': 'APPEND', 'activity_id': 'a',
                 'expected_revision': 1, 'successor_id': 'b', 'purpose': 'Assess'})
    a.operation({'operation_id': 'done', 'operation': 'MERGE', 'activity_id': 'a',
                 'expected_revision': 2, 'state': 'settled'})
    assert a.items['b'].status == 'active'
    assert a.items['b'].effect_ids == ()


def test_hud_uses_common_activity_referents_and_the_current_capture_frame():
    from loopy.providers.orientation import hud_projection
    view = freeze('host', {'activities': [{'id': 'a', 'purpose': 'Look', 'revision': 2, 'status': 'waiting'}],
                           'source_revisions': {'activity': 4, 'frame': 7}})
    projection = json.loads(hud_projection(view, frame_id=8))
    assert projection['source_revisions'] == {'activity': 4, 'frame': 8}
    assert projection['activities'][0]['id'] == 'a'


def test_long_memory_context_is_bounded_without_losing_capability_categories():
    view = freeze('host', {'capabilities': {'recall': 'ready', 'map': 'unavailable'},
                           'memory': [{'id': f'm{n}', 'text': 'x'*8000} for n in range(100)]})
    assert len(json.dumps(project(view))) < 32000
    assert view.data()['capabilities']['map'] == 'unavailable'
    assert view.data()['projection_limits']['coverage'].startswith('bounded selection')


def test_forgetting_purges_activity_notes_and_cached_operation_results():
    from loopy.coordination.coordination import Coordination
    from tests.test_coordination import fake_host
    host, _ = fake_host()
    host.activities = Activities()
    host.activities.start('a', 'The secret detail', evidence_ids=('raw',))
    host.activities.operation({'operation_id': 'm', 'operation': 'MERGE', 'activity_id': 'a',
                               'expected_revision': 1, 'note': 'The secret detail'})
    coord = Coordination(host, launch=False)
    coord._cognition = {'memories': [{'id': 'memory', 'evidenceIds': ['raw']}]}
    assert coord._command({'id': 'forget', 'command': 'memory_invalidated', 'revision': 1,
                           'memory_ids': ['memory']})['accepted']
    assert 'secret' not in json.dumps([asdict(a) for a in host.activities.items.values()])
    assert not host.activities.operations
    assert host.activities.items['a'].status == 'cancelled'


async def test_memory_admission_is_pending_and_late_lookup_after_correction_is_not_supplied():
    from loopy.coordination.coordination import Coordination
    from tests.test_loopy_host import rig as host_rig
    from tests.test_loopy_host import wake
    async with host_rig() as (host, _, _, _):
        await wake(host)
        coord = Coordination(host, launch=False, promoted=('memory',))
        host.coordination = coord
        # Admission stays synchronous; the actual coordinator outcome arrives separately.
        requests = []
        coord.submit = lambda request: requests.append(request) or {'accepted': True, 'reason': 'pending_consideration'}
        reply = host.on_tool('remember', {'content': 'A selected report'}, 'save')
        assert reply['reason'] == 'pending_consideration'
        request = requests[0]
        activity = host.activities.items[request['activity_id']]
        assert activity.answer == 'pending' and activity.outcome is None
        coord._memory_reply(request['id'], {'command': 'memory_add', 'activity_id': activity.id},
                            {'accepted': False, 'status': 'failed'})
        outcome = coord._memory_outcomes[request['id']]
        assert outcome['committed'] is False and outcome['status'] == 'failed'
        coord._memory_revision = 2
        coord._memory_reply('lookup', {'command': 'memory_recall', 'memory_revision': 1},
                            {'accepted': True, 'status': 'completed_with_matches', 'matches': [{'text': 'withdrawn'}]})
        assert 'withdrawn' not in json.dumps(coord._memory_outcomes['lookup'])
        assert coord._memory_outcomes['lookup']['status'] == 'cancelled'
        host.coordination = None


@pytest.mark.parametrize('state', ['cancelled', 'superseded', 'settled', 'paused'])
def test_late_result_cannot_use_utterance_fallback_for_a_known_inactive_activity(state):
    from dataclasses import replace
    from types import SimpleNamespace

    from loopy.coordination.coordination import Coordination
    queued = []
    host = SimpleNamespace(runtime=SimpleNamespace(snapshot=SimpleNamespace(
        scope=SimpleNamespace(epoch=1), state='engaged')), activities=Activities(),
        provider=SimpleNamespace(enqueue_context=lambda text, **kw: queued.append(text) or True))
    host.activities.start('a', 'Question')
    host.activities.attach('a', task='t')
    host.activities._commit(replace(host.activities.items['a'], status=state))
    coord = Coordination(host, launch=False)
    coord._utterance = 'u'
    result = coord._command({'id': 'late', 'command': 'cognition_result', 'task_id': 't',
        'activity_id': 'a', 'revision': 1, 'text': 'obsolete', 'conversation_epoch': 1, 'user_utterance': 'u'})
    assert result['accepted'] is False
    assert queued == []


async def test_recovery_loads_all_pages_before_opening_activity_admission():
    from types import SimpleNamespace

    from loopy.coordination.coordination import Coordination
    activities = Activities()
    activities.ready = False
    host = SimpleNamespace(activities=activities)
    coord = Coordination(host, launch=False)
    offsets = []
    async def page(request):
        offsets.append(request['offset'])
        with pytest.raises(ValueError, match='history is loading'):
            activities.start('cancelled', 'Old purpose')
        if request['offset'] == 0:
            return {'items': [{'id': 'cancelled', 'revision': 3, 'status': 'cancelled',
                              'answer': 'withdrawn', 'purpose': ''}], 'next': 1, 'done': False}
        return {'items': [{'id': 'unfinished', 'revision': 2, 'status': 'waiting', 'purpose': 'Question',
                            'task_ids': ['t'], 'effect_ids': ['old']}], 'next': 2, 'done': True}
    coord.request = page
    await coord._hydrate_activities()
    assert offsets == [0, 1] and coord._hydrated and activities.ready
    with pytest.raises(ValueError, match='terminal'):
        activities.start('cancelled', 'Old purpose')
    assert activities.items['unfinished'].status == 'paused'
    assert activities.items['unfinished'].effect_ids == ()
    activities.start('new', 'Fresh purpose')


def test_generated_text_keeps_sources_from_earlier_orientation_and_recall():
    from types import SimpleNamespace

    from loopy.coordination.coordination import Coordination
    host = SimpleNamespace(runtime=SimpleNamespace(snapshot=SimpleNamespace(scope=SimpleNamespace(epoch=1))),
                           activities=Activities(), provider=None)
    coord = Coordination(host, launch=False)
    coord.note_context_sources(['memory-old', 'thread-old'])
    coord._memory_reply('lookup', {'command': 'memory_recall'}, {'accepted': True,
        'status': 'completed_with_matches', 'matches': [{'id': 'memory-recalled', 'text': 'a detail'}]})
    coord.observe('assistant_text', utterance='a', at=1, text='A supported reply', provisional=False)
    sources = coord._spool[-1]['evidenceIds']
    assert set(sources) == {'memory-old', 'thread-old', 'memory-recalled'}
    coord.observe('provider_disconnected', utterance='a', at=2)
    assert coord._provider_sources == set()


@pytest.mark.parametrize('status', ['failed', 'cancelled', 'interrupted'])
def test_failure_outcome_leaves_waiting_and_remains_an_explicit_answer_obligation(status):
    from types import SimpleNamespace

    from loopy.coordination.coordination import Coordination
    queued = []
    host = SimpleNamespace(runtime=SimpleNamespace(snapshot=SimpleNamespace(
        scope=SimpleNamespace(epoch=1), state='engaged')), activities=Activities(),
        provider=SimpleNamespace(enqueue_context=lambda text, **kw: queued.append((text, kw)) or True))
    host.activities.start('a', 'Answer question')
    host.activities.attach('a', task='t')
    coord = Coordination(host, launch=False)
    result = coord._command({'id': 'failure', 'command': 'cognition_result', 'task_id': 't',
        'activity_id': 'a', 'revision': 1, 'task_status': status, 'text': f'Background work {status}; no answer was obtained.'})
    assert result['accepted'] and queued[0][1]['activity_id'] == 'a'
    activity = host.activities.items['a']
    assert activity.status == 'active' and activity.answer == 'pending'
    assert json.loads(activity.outcome)['status'] == status
    coord.observe('context_delivery', utterance='a', at=1, activity_id='a', status='sent')
    assert host.activities.items['a'].answer == 'offered'


def test_retiring_provider_cannot_repopulate_local_conversation_after_forget():
    from types import SimpleNamespace

    from loopy.coordination.coordination import Coordination
    host = SimpleNamespace(runtime=SimpleNamespace(snapshot=SimpleNamespace(scope=SimpleNamespace(epoch=1))),
                           activities=Activities(), provider=None)
    coord = Coordination(host, launch=False)
    coord._memory_stale = True
    coord.observe('assistant_text', utterance='old', at=1, text='withdrawn detail', provisional=False)
    assert not coord._conversation and not coord._spool


def test_oversize_observation_preserves_identity_without_recording_its_content():
    from types import SimpleNamespace

    from loopy.coordination.coordination import Coordination
    coord = Coordination(SimpleNamespace(), launch=False)
    ident = coord.event('observation', text='x'*25000)
    assert ident == coord._spool[-1]['id']
    assert coord._spool[-1]['event'] == 'observation_oversize'
    assert 'text' not in coord._spool[-1]
