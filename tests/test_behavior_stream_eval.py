"""Ordered-stream calibration: timing, scope, freshness, and denominator checks."""
import json

import pytest

from loopy.behavior.behavior import CelerisReadGate
from loopy.behavior.behavior_calibration import schema_sha256
from tools.evaluation.loopy_behavior_stream_eval import (
    Replay,
    capture,
    digest,
    extract,
    replay,
    summarize,
)


def text(ident, at, value, *, final=False, utterance='u', role='user', scope='1:0'):
    return {'kind': 'text', 'id': ident, 'at': at, 'scope': scope, 'utterance': utterance,
            'role': role, 'text': value, 'provisional': not final, 'holding': False}


def response(act, confidence=.9):
    return {'answers': {'act': {'choice': act, '_read': {'confidence': confidence}},
                        'addressed': {'noul': .99, '_read': {'confidence': .9}}}}


def saved(fixture, answers):
    from loopy.behavior.behavior import read_state
    run = Replay(CelerisReadGate(), fixture['events'])
    rows = {}
    for event in fixture['events']:
        run.feed(event)
        if event['id'] in answers:
            latency, value = answers[event['id']]
            rows[event['id']] = {'status': 'complete', 'completed_at': event['at']+latency,
                                  'response': value,
                                  'state_sha256': digest(read_state(run.evidence[event['id']], conversational=True))}
    return {'schema_sha256': schema_sha256(provider='celeris_decisions'),
            'fixture_sha256': digest(fixture['events']), 'rows': rows}


def test_counts_one_premature_reaction_per_utterance_and_keeps_cooldown():
    events = [text('a', 0, 'It'), text('b', 1, 'It is wonderful', final=True),
              text('c', 2, 'Thanks', final=True, utterance='v')]
    fixture = {'events': events, 'labels': {
        'u': {'role': 'user', 'windows': [{'from': 1., 'allowed': ['acknowledge']}]},
        'v': {'role': 'user', 'windows': [{'from': 2., 'allowed': ['acknowledge']}]}}}
    result = saved(fixture, {e['id']: (.1, response('appreciation')) for e in events})
    rows = replay(fixture, result, CelerisReadGate())
    assert len(rows[0]['reactions']) == 1
    assert rows[0]['premature'] and rows[0]['wrong']
    assert not rows[1]['fired']  # Repeat cooldown survives across utterances.
    assert summarize(rows)['premature'] == 1


def test_gate_replay_rechecks_recorded_input_and_rejects_wrong_fixture():
    fixture = {'events': [text('a', 0, 'Wow!', final=True)],
               'labels': {'u': {'role': 'user', 'windows': [{'from': 0., 'allowed': ['surprised']}]}}}
    result = saved(fixture, {'a': (.2, response('surprise', .55))})
    assert replay(fixture, result, CelerisReadGate(act_floor=.5))[0]['covered']
    assert not replay(fixture, result, CelerisReadGate(act_floor=.6))[0]['covered']
    result['rows']['a']['state_sha256'] = 'wrong'
    with pytest.raises(ValueError, match='context'):
        replay(fixture, result, CelerisReadGate())
    fixture['events'][0]['text'] = 'Different'
    with pytest.raises(ValueError, match='frozen'):
        replay(fixture, result, CelerisReadGate())


def test_archival_replay_requires_explicit_schema_identity():
    fixture = {'events': [text('a', 0, 'Wow!', final=True)],
               'labels': {'u': {'role': 'user', 'windows': [{'from': 0., 'allowed': ['surprised']}]}}}
    result = saved(fixture, {'a': (.2, response('surprise'))})
    result['schema_sha256'] = 'frozen-previous-contract'
    with pytest.raises(ValueError, match='schema'):
        replay(fixture, result, CelerisReadGate())
    assert replay(fixture, result, CelerisReadGate(),
                  expected_schema='frozen-previous-contract')[0]['covered']


def test_scope_change_cancels_pending_old_response():
    fixture = {'events': [text('a', 0, 'Wow'), text('b', .1, 'Hi', scope='1:1', utterance='v')],
               'labels': {'u': {'role': 'user', 'windows': [{'from': 0., 'allowed': ['surprised']}]},
                          'v': {'role': 'user', 'windows': []}}}
    result = saved(fixture, {'a': (.2, response('surprise'))})
    assert not replay(fixture, result, CelerisReadGate())[0]['fired']


def test_final_audio_tail_does_not_hide_end_opportunity():
    utterance = '1:0:a:0'
    fixture = {'events': [text('a', 0, 'Thanks', final=True, role='assistant', utterance=utterance),
                          {'kind': 'audio', 'id': 'audio', 'at': .2, 'end': 2.,
                           'onset': False, 'utterance': utterance}],
               'labels': {utterance: {'role': 'assistant', 'windows': [{'from': 0., 'allowed': ['acknowledge']}]}}}
    result = saved(fixture, {'a': (.1, response('appreciation'))})
    row = replay(fixture, result, CelerisReadGate())[0]
    assert row['covered']
    assert row['latency_s'] == pytest.approx(2., abs=.021)


def test_interruption_drops_predicted_audio_that_was_flushed():
    run = Replay(CelerisReadGate())
    run.feed(text('a', 0, 'Hello', role='assistant', utterance='1:0:a:0'))
    run.feed({'kind': 'interrupt', 'at': .1, 'scope': '1:0'})
    run.feed({'kind': 'audio', 'at': .2, 'end': 2., 'onset': True, 'utterance': '1:0:a:0'})
    assert not run.output.speech_pending


def test_extractor_keeps_production_finals_and_audio_timestamps(tmp_path):
    rows = []
    for at, value, final in [(10., 'Wow', False), (10.1, 'Wow, okay', True), (11., 'Thanks', False)]:
        rows.append({'event_type': 'receipt', 'clock_id': 'host_monotonic', 't_ms': at*1000,
                     'episode_id': '8:0:a:0', 'payload': {'kind': 'user_text', 'text': value,
                                                        'provisional': not final}})
    rows.append({'event_type': 'sdk_enqueue', 'clock_id': 'host_monotonic', 't_ms': 11500,
                 'episode_id': '8:0:a:0', 'payload': {'utterance': '8:0:a:0',
                 'predicted_audible_ms': 12000., 'duration_ms': 20.}})
    path = tmp_path/'events.jsonl'
    path.write_text('\n'.join(json.dumps(r) for r in rows))
    events = extract(path)['events']
    assert events[0]['utterance'] == events[1]['utterance'] != events[2]['utterance']
    assert events[1]['provisional'] is False
    assert events[3]['at'] == 2. and events[3]['end'] == pytest.approx(2.02)


async def test_capture_submits_each_delta_and_keeps_exact_context():
    fixture = {'events': [text('a', 0, 'Wow'), text('b', .01, 'Wow!', final=True)],
               'labels': {'u': {'role': 'user', 'windows': [{'from': 0., 'allowed': ['surprised']}]}}}

    class Client:
        async def ask(self, state, questions, **kwargs):
            return response('surprise')

    result = await capture(fixture, Client())
    assert result['submitted'] == result['sent'] == 2
    assert result['dropped'] == 0
    assert replay(fixture, result, CelerisReadGate())[0]['covered']
