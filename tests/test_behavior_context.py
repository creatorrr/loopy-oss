"""Frozen conversational evidence and social-reaction boundaries; no model I/O."""
import asyncio
import hashlib
import json
from types import SimpleNamespace

import httpx
import pytest

from loopy.behavior.behavior import (
    CELERIS_CONTEXT,
    CELERIS_OUTGOING_CONTEXT,
    CELERIS_OUTGOING_QUESTIONS,
    CELERIS_QUESTIONS,
    CONVERSATION_LIMIT,
    CONVERSATION_SECONDS,
    CONVERSATION_TEXT_LIMIT,
    QUESTIONS,
    Act,
    BehaviorController,
    CelerisReadGate,
    Interpretation,
    celeris_read_prompt,
    read_state,
)
from loopy.behavior.behavior_calibration import schema_sha256
from loopy.motion.expression import Expression
from loopy.providers.decisions import CelerisDecisionsClient
from tools.evaluation.loopy_behavior_eval import Authority


@pytest.fixture
def controller():
    now = [100.]
    c = BehaviorController(Authority(), SimpleNamespace(motion_ready=True, speech_pending=False),
                           Expression(), clock=lambda: now[0], disposition=True)
    return c, now


def test_history_is_frozen_bounded_and_current_utterance_is_not_its_own_context(controller):
    c, now = controller
    c.observe('user', 'Hello Loopy', utterance='greet')
    item = c.observe('assistant', 'Hello!', utterance='reply')
    assert [turn.text for turn in item.conversation] == ['Hello Loopy']
    for index in range(10):
        now[0] += 1
        c.observe('user', 'x' * 1000, utterance=f'new{index}')
    assert [turn.text for turn in item.conversation] == ['Hello Loopy']
    latest = c.observe('user', 'What is that?', utterance='last')
    assert len(latest.conversation) == CONVERSATION_LIMIT
    assert all(len(t.text) == CONVERSATION_TEXT_LIMIT for t in latest.conversation)
    assert read_state(latest, conversational=True)['conversation']['active']
    assert 'conversation' not in read_state(latest)  # Local/OpenAI contract unchanged.


def test_corrections_expiry_and_provisional_text_do_not_leave_stale_history(controller):
    c, now = controller
    c.observe('user', 'Old version', utterance='u')
    c.observe('user', 'Corrected version', utterance='u')
    c.observe('assistant', 'Unfinished', utterance='a', provisional=True)
    item = c.observe('user', 'Next', utterance='next')
    assert [t.text for t in item.conversation] == ['Corrected version']
    c.observe('user', '', utterance='u', holding=True)
    assert all(t.utterance != 'u' for t in c.conversation)
    now[0] += CONVERSATION_SECONDS
    item = c.observe('user', 'After a pause', utterance='later')
    assert item.conversation == ()
    c.observe('user', 'x' * 8193, utterance='later')
    assert all(t.utterance != 'later' for t in c.conversation)


def test_context_clears_on_scope_change(controller):
    from loopy.runtime.runtime import Scope
    c, _ = controller
    c.observe('user', 'Old session', utterance='u')
    # Give this fixture its own authority snapshot; do not mutate the class.
    c.runtime.snapshot = SimpleNamespace(scope=Scope(2, 0), state=c.runtime.snapshot.state)
    item = c.observe('user', 'New session', utterance='v')
    assert item.conversation == ()


def test_outgoing_has_its_own_prompt_without_changing_incoming_choices():
    assert celeris_read_prompt('user') == (CELERIS_CONTEXT, CELERIS_QUESTIONS)
    assert celeris_read_prompt('assistant') == (CELERIS_OUTGOING_CONTEXT, CELERIS_OUTGOING_QUESTIONS)
    assert list(CELERIS_OUTGOING_QUESTIONS) == list(CELERIS_QUESTIONS)
    assert list(CELERIS_OUTGOING_QUESTIONS['act']['criteria']) == list(CELERIS_QUESTIONS['act']['criteria'])
    incoming = json.dumps({'context': CELERIS_CONTEXT, 'questions': CELERIS_QUESTIONS}, separators=(',', ':'))
    assert hashlib.sha256(incoming.encode()).hexdigest() == '52c1765ff99467fcb87970b07a84b0e8ca9c0ded06ad4922c23cc4062c6294b0'


async def test_outgoing_runtime_and_evaluator_use_identical_role_prompt(controller):
    from tools.evaluation.loopy_behavior_eval import evaluate
    c, _ = controller
    item = c.observe('assistant', 'I suppose so.', utterance='a', provisional=True)
    calls = []
    client = CelerisDecisionsClient('test')
    assert client.behavior_contract_sha256 == schema_sha256(provider='celeris_decisions')

    async def capture(state, questions, *, context, **kwargs):
        calls.append((state['role'], questions, context))
        return None

    client.ask = capture
    try:
        await client.interpret(item)
        await evaluate([{'id': 'a', 'role': 'assistant', 'text': 'I suppose so.',
                         'provisional': True, 'holding': False, 'allowed': ['acknowledge'],
                         'eligible': True, 'act': 'agreement', 'addressed': True, 'deadline_s': 1.5}],
                       client=client, gate=CelerisReadGate(), cadence=0)
    finally:
        await client.close()
    assert len(calls) == 2
    assert all((questions, context) == (CELERIS_OUTGOING_QUESTIONS, CELERIS_OUTGOING_CONTEXT)
               for _, questions, context in calls)


def test_appreciation_updates_warmth_once_without_self_reinforcement(controller):
    c, _ = controller
    item = c.observe('user', 'You are adorable.', utterance='u')
    result = Interpretation(item, Act.APPRECIATION, True, .99, c.clock())
    c._read_done(item, result)
    c._read_done(item, result)
    assert c.disposition.warmth == .2
    reply = c.observe('assistant', 'Thank you.', utterance='a')
    c._read_done(reply, Interpretation(reply, Act.APPRECIATION, True, .99, c.clock()))
    assert c.disposition.warmth == .2
    assert Act.APPRECIATION not in QUESTIONS['act']['criteria']
    assert Act.APPRECIATION in CELERIS_QUESTIONS['act']['criteria']


async def test_celeris_wire_contains_history_and_social_choice_without_persisting_text(controller):
    c, _ = controller
    c.observe('assistant', 'PRIVATE EARLIER REPLY', utterance='a')
    item = c.observe('user', 'PRIVATE CURRENT TEXT', utterance='u')

    def respond(request):
        payload = json.loads(request.content)
        text = payload['input'][0]['content'][0]['text']
        assert 'PRIVATE EARLIER REPLY' in text and 'PRIVATE CURRENT TEXT' in text
        assert any(choice['value'] == 'appreciation' for choice in payload['questions'][1]['choices'])
        return httpx.Response(200, json={'answers': [
            {'name': 'addressed', 'type': 'predicate', 'probability': .99},
            {'name': 'act', 'type': 'choice', 'choice': 'appreciation', 'probabilities': [
                {'value': label, 'probability': 1. if label == 'appreciation' else 0.}
                for label in CELERIS_QUESTIONS['act']['criteria']]}]})

    client = CelerisDecisionsClient('test', transport=httpx.MockTransport(respond))
    try:
        result = await client.interpret(item)
        assert result.act == Act.APPRECIATION
        c._read_done(item, result)
        assert 'PRIVATE' not in json.dumps(list(c.trace.events))
    finally:
        await client.close()
    assert schema_sha256() == '29a13a11daed92b15518d995c5ddc3e68c73a98d73efaf11aed621c141b32fa8'
    assert schema_sha256(provider='celeris_decisions') != schema_sha256()


def test_confirmed_outgoing_uses_known_origin_but_user_still_needs_addressed_evidence(controller):
    c, _ = controller
    gate = CelerisReadGate()
    metrics = (("act.confidence", .5), ("addressed.probability.yes", .2))
    user = c.observe('user', 'Wow!', utterance='u')
    assert gate.blockers(Interpretation(user, Act.SURPRISE, False, .1, c.clock(), metrics))
    reply = c.observe('assistant', 'Wow!', utterance='a')
    assert not gate.blockers(Interpretation(reply, Act.SURPRISE, False, .1, c.clock(), metrics))
    unfinished = c.observe('assistant', 'Wow!', utterance='b', provisional=True)
    assert not gate.blockers(Interpretation(unfinished, Act.SURPRISE, False, .1, c.clock(), metrics))
    holding = c.observe('assistant', 'Wow!', utterance='h', holding=True)
    assert gate.blockers(Interpretation(holding, Act.SURPRISE, False, .1, c.clock(), metrics))
    low = (("act.confidence", .44), ("addressed.probability.yes", .9))
    assert gate.blockers(Interpretation(reply, Act.SURPRISE, True, .44, c.clock(), low))


@pytest.mark.parametrize('role,probability', [('user', .7), ('assistant', .2)])
def test_both_speech_directions_propose_surprise_under_expressive_gate(controller, role, probability):
    c, _ = controller
    c.gate = CelerisReadGate()
    item = c.observe(role, 'Oh! What a surprise!', utterance='surprise')
    metrics = (("act.confidence", .6), ("addressed.probability.yes", probability))
    c._read_done(item, Interpretation(item, Act.SURPRISE, probability >= .5, .1, c.clock(), metrics))
    c.opportunity('onset', 'surprise')
    c.tick()
    assert any(e.get('name') == 'surprised' and e.get('state') == 'proposed' for e in c.trace.events)


async def test_live_evaluation_uses_context_and_the_same_overall_read_deadline():
    from tools.evaluation.loopy_behavior_eval import evaluate
    case = {'id': 'context', 'role': 'user', 'text': 'What is that?', 'provisional': False,
            'holding': False, 'act': 'question', 'addressed': True, 'eligible': True,
            'deadline_s': 2., 'allowed': ['curious'],
            'history': [{'role': 'assistant', 'text': 'Look at the clouds.'}]}
    seen = []

    async def slow(state, _questions, **_kwargs):
        seen.append(state)
        await asyncio.sleep(.1)
        raise AssertionError('The read should have timed out first')

    rows = await evaluate([case], client=SimpleNamespace(provider='celeris_decisions', ask=slow),
                          timeout=.02, cadence=0)
    assert seen[0]['conversation']['recent_turns'] == [{'role': 'assistant', 'text': 'Look at the clouds.'}]
    assert not rows[0]['fired'] and rows[0]['prediction'] is None
