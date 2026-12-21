"""History selection uses fake typed providers; no credentials or robot access."""
import asyncio
import json
import threading

import httpx
import pytest

import loopy.providers.history_selection as selection
from loopy.providers.decisions import DecisionsClient
from loopy.providers.history_selection import (
    CONTEXT,
    QUESTIONS,
    VALIDATION_QUESTIONS,
    FrameCandidate,
    HistorySelector,
    SelectionRequest,
)


def frame(ident='scene', at=1.0, *, data=None, **kwargs):
    return FrameCandidate(ident, at, data or ('jpeg-' + ident).encode(), **kwargs)


def request(*frames, text='Remember the corrected target.', revision='r1', maximum=2):
    return SelectionRequest('interaction', revision, text, tuple(frames), maximum)


def choice(value, confidence=.99):
    return {'answers': {'next_frame': {'choice': value, '_read': {'confidence': confidence}}}}


def valid(value=.99, confidence=.99):
    return {'answers': {'still_valid': {'noul': value, '_read': {'confidence': confidence}}}}


class Scripted:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []

    async def ask(self, state, questions, **kwargs):
        self.calls.append((state.copy(), questions, kwargs))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


async def test_complementary_selection_maps_stable_slots_to_source_ids():
    client = Scripted(choice('F1'), valid(), choice('F2'), valid())
    worker = HistorySelector(client)
    result = await worker.select(request(frame('after', 3), frame('before', 1)))
    assert result.complete and result.selected_ids == ('before', 'after')
    assert result.attempts == 4 and result.reason == 'budget_reached'
    assert client.calls[2][0]['already_selected'] == ['F1']
    assert client.calls[2][0]['available_ids'] == ['F2']
    assert client.calls[1][0]['proposed_frame'] == 'F1'
    assert client.calls[0][2]['context'] == CONTEXT
    assert [i['id'] for i in client.calls[0][2]['images']] == ['F1', 'F2']
    await worker.close()


async def test_auth_failure_pauses_selection_and_keeps_original_candidates():
    error = httpx.HTTPStatusError('denied', request=httpx.Request('POST', 'https://example.org'),
                                  response=httpx.Response(401))
    client = Scripted(error)
    worker = HistorySelector(client)
    for revision in ('r1', 'r2'):
        result = await worker.select(request(frame(), revision=revision))
        assert not result.complete and result.reason == 'authentication_failed'
    assert worker.auth_failed and worker.metrics['submitted'] == len(client.calls) == 1
    await worker.close()


async def test_verbal_only_stop_is_an_explicit_complete_zero_selection():
    client = Scripted(choice('STOP'))
    worker = HistorySelector(client)
    result = await worker.select(request(frame(), text='The camera is irrelevant. Breakfast at nine.'))
    assert result.complete and result.selected_ids == () and result.reason == 'stopped'
    assert result.attempts == 1
    await worker.close()


async def test_empty_candidates_need_no_provider_but_zero_budget_is_not_a_zero_image_decision():
    worker = HistorySelector(None)
    assert (await worker.select(request())).complete
    result = await worker.select(request(frame(), maximum=0))
    assert not result.complete and result.reason == 'image_budget'
    await worker.close()


async def test_corrected_target_then_stop_retains_no_wrong_referent():
    client = Scripted(choice('F2'), valid(), choice('STOP'))
    worker = HistorySelector(client)
    result = await worker.select(request(frame('wrong', 1, superseded=True), frame('correct', 2)))
    assert result.complete and result.selected_ids == ('correct',)
    assert client.calls[0][0]['available_ids'] == ['F2']
    await worker.close()


async def test_known_superseded_frame_is_rejected_without_validity_read():
    client = Scripted(choice('F1'))
    worker = HistorySelector(client)
    result = await worker.select(request(frame('wrong', superseded=True)))
    assert not result.complete and result.reason == 'invalid_or_superseded_choice'
    assert len(client.calls) == 1
    await worker.close()


async def test_model_supersession_check_rejects_wrong_addition_and_preserves_incomplete_status():
    client = Scripted(choice('F2'), valid(), choice('F1'), valid(.01))
    worker = HistorySelector(client)
    result = await worker.select(request(frame('old-target', 1), frame('corrected-target', 2)))
    assert not result.complete and result.selected_ids == ('corrected-target',)
    assert result.reason == 'superseded_or_redundant'
    await worker.close()


@pytest.mark.parametrize('second', ['F1', 'F2'])
async def test_duplicate_id_and_duplicate_pixels_cannot_fill_the_budget(second):
    client = Scripted(choice('F1'), valid(), choice(second))
    worker = HistorySelector(client)
    result = await worker.select(request(frame('one', 1, data=b'same'), frame('two', 2, data=b'same')))
    assert not result.complete and result.selected_ids == ('one',)
    assert result.reason == 'invalid_or_superseded_choice'
    await worker.close()


async def test_undelivered_image_cannot_be_promoted_as_remembered_history():
    client = Scripted(choice('F1'))
    worker = HistorySelector(client)
    result = await worker.select(request(frame(delivered=False)))
    assert not result.complete and result.reason == 'invalid_or_superseded_choice'
    await worker.close()


@pytest.mark.parametrize('answer,reason', [
    (None, 'uncertain_choice'),
    ({'answers': {}}, 'uncertain_choice'),
    (choice('F1', .69), 'uncertain_choice'),
    (choice('F1', float('nan')), 'uncertain_choice'),
    (choice('missing'), 'invalid_or_superseded_choice'),
    (choice('F8'), 'invalid_or_superseded_choice'),
])
async def test_bad_or_uncertain_choices_never_become_successful_zero_image_reductions(answer, reason):
    worker = HistorySelector(Scripted(answer))
    result = await worker.select(request(frame()))
    assert not result.complete and result.selected_ids == () and result.reason == reason
    assert worker.metrics[reason] == 1
    await worker.close()


@pytest.mark.parametrize('answer,reason', [
    (None, 'uncertain_validity'),
    (valid(.99, .4), 'uncertain_validity'),
    (valid(float('nan')), 'invalid_validity'),
    (valid(2), 'invalid_validity'),
    (valid(.4), 'superseded_or_redundant'),
])
async def test_uncertain_validation_does_not_certify_a_reduction(answer, reason):
    worker = HistorySelector(Scripted(choice('F1'), answer))
    result = await worker.select(request(frame()))
    assert not result.complete and result.reason == reason
    await worker.close()


async def test_provider_failure_is_fixed_reason_without_exception_contents():
    worker = HistorySelector(Scripted(RuntimeError('key=private&token=hidden')))
    result = await worker.select(request(frame()))
    assert not result.complete and result.reason == 'provider_error'
    assert 'private' not in repr(result)
    await worker.close()


async def test_missing_provider_keeps_richer_candidates_incomplete():
    worker = HistorySelector(None)
    result = await worker.select(request(frame()))
    assert not result.complete and result.reason == 'provider_unavailable'
    await worker.close()


async def test_stale_revision_before_submission_makes_no_request():
    client = Scripted()
    worker = HistorySelector(client)
    result = await worker.select(request(frame()), current_revision=lambda: 'r2')
    assert not result.complete and result.reason == 'stale_revision' and not client.calls
    await worker.close()


async def test_late_source_correction_rejects_even_a_valid_completed_provider_answer():
    entered, finish = asyncio.Event(), asyncio.Event()
    revision = 'r1'

    class Client:
        async def ask(self, *_args, **_kwargs):
            entered.set()
            await finish.wait()
            return choice('STOP')

    worker = HistorySelector(Client())
    task = worker.submit(request(frame()), current_revision=lambda: revision)
    await entered.wait()
    revision = 'corrected'
    finish.set()
    result = await task
    assert not result.complete and result.reason == 'stale_revision'
    await worker.close()


async def test_bounded_admission_and_deadline_include_waiting_for_global_slots():
    entered, finish = asyncio.Event(), asyncio.Event()
    active = 0

    class Client:
        async def ask(self, *_args, **_kwargs):
            nonlocal active
            active += 1
            if active == 2:
                entered.set()
            try:
                await finish.wait()
                return choice('STOP')
            finally:
                active -= 1

    first, second = HistorySelector(Client(), max_pending=2), HistorySelector(Client(), timeout=.03)
    tasks = [first.submit(request(frame(), revision=str(i))) for i in range(2)]
    await entered.wait()
    assert first.submit(request(frame(), revision='third')) is None
    result = await second.select(request(frame()))
    assert not result.complete and result.reason == 'deadline'
    assert second.metrics['requests'] == 0
    assert active == 2
    finish.set()
    assert all(r.complete for r in await asyncio.gather(*tasks))
    await first.close()
    await second.close()


async def test_close_cancels_owned_work_and_rejects_future_work():
    entered = asyncio.Event()

    class Client:
        async def ask(self, *_args, **_kwargs):
            entered.set()
            await asyncio.Event().wait()

    worker = HistorySelector(Client())
    task = worker.submit(request(frame()))
    await entered.wait()
    await worker.close()
    assert task.cancelled() and worker.pending == 0
    result = await worker.select(request(frame()))
    assert not result.complete and result.reason == 'closed'


async def test_same_source_revision_is_coalesced_before_pending_budget_admission():
    entered, finish = asyncio.Event(), asyncio.Event()
    calls = 0

    class Client:
        async def ask(self, *_args, **_kwargs):
            nonlocal calls
            calls += 1
            entered.set()
            await finish.wait()
            return choice('STOP')

    worker = HistorySelector(Client(), max_pending=1)
    source = request(frame())
    first = worker.submit(source)
    await entered.wait()
    assert worker.submit(source) is first
    assert worker.pending == 1 and worker.metrics['coalesced'] == 1
    finish.set()
    assert (await first).complete and calls == 1
    await worker.close()


async def test_provider_suppressing_timeout_cancellation_cannot_certify_late_result():
    class Client:
        async def ask(self, *_args, **_kwargs):
            try:
                await asyncio.sleep(1)
            except asyncio.CancelledError:
                # Some SDKs finish their own cancellation handshake first.
                await asyncio.sleep(.01)
                return choice('STOP')

    worker = HistorySelector(Client(), timeout=.01)
    result = await worker.select(request(frame()))
    assert not result.complete and result.reason == 'deadline'
    await worker.close()


@pytest.mark.parametrize('kwargs,source,reason', [
    ({}, request(*(frame(str(i), i) for i in range(9))), 'candidate_budget'),
    ({'max_image_bytes': 3}, request(frame()), 'image_byte_budget'),
    ({'max_transcript_chars': 3}, request(frame()), 'transcript_budget'),
])
async def test_work_and_payload_budgets_fail_without_provider_calls(kwargs, source, reason):
    client = Scripted()
    worker = HistorySelector(client, **kwargs)
    result = await worker.select(source)
    assert not result.complete and result.reason == reason and not client.calls
    await worker.close()


async def test_stable_schemas_do_not_embed_changing_interaction_state():
    client = Scripted(choice('F1'), valid(), choice('STOP'), choice('STOP'))
    worker = HistorySelector(client)
    await worker.select(request(frame(), text='First transcript', revision='first'))
    await worker.select(request(frame('different'), text='Different transcript', revision='later'))
    assert client.calls[0][1] is QUESTIONS and client.calls[1][1] is VALIDATION_QUESTIONS
    assert client.calls[2][1] is QUESTIONS and client.calls[3][1] is QUESTIONS
    assert client.calls[0][0]['transcript'] != client.calls[3][0]['transcript']
    assert client.calls[0][2]['context'] == client.calls[3][2]['context']
    await worker.close()


@pytest.mark.parametrize('kwargs', [
    {'max_pending': 0}, {'max_pending': 1000}, {'timeout': 0}, {'timeout': float('nan')},
    {'confidence_floor': 2}, {'confidence_floor': float('nan')}, {'max_image_bytes': 0},
])
def test_invalid_worker_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        HistorySelector(None, **kwargs)


def test_candidate_and_request_immutability_and_identity_checks():
    with pytest.raises(ValueError):
        FrameCandidate('bad', float('nan'), b'jpeg')
    with pytest.raises(ValueError):
        FrameCandidate('bad', 1, bytearray(b'jpeg'))
    with pytest.raises(ValueError):
        request(frame('same'), frame('same'))
    with pytest.raises(ValueError):
        request(frame(), maximum=5)


async def test_existing_decisions_wire_adapter_runs_selection_and_validation_end_to_end():
    calls = []

    def respond(req):
        payload = json.loads(req.content)
        calls.append(payload)
        assert req.url.path == '/v1/decisions' and payload['model'] == 'gpt-6-luna'
        question = payload['questions'][0]
        if question['type'] == 'predicate':
            answer = {'name': 'still_valid', 'type': 'predicate', 'probability': .999}
        else:
            name = 'F1' if len(calls) == 1 else 'STOP'
            criteria = [c['value'] for c in question['choices']]
            assert criteria == [*[f'F{i}' for i in range(1, 9)], 'STOP']
            answer = {'name': 'next_frame', 'type': 'choice', 'choice': name,
                      'probabilities': [{'value': c, 'probability': .999 if c == name else .001 / 8}
                                        for c in criteria]}
        return httpx.Response(200, json={'answers': [answer]})

    client = DecisionsClient('synthetic', transport=httpx.MockTransport(respond))
    worker = HistorySelector(client)
    try:
        result = await worker.select(request(frame()))
        assert result.complete and result.selected_ids == ('scene',)
        content = calls[0]['input'][0]['content']
        assert content[-2] == {'type': 'input_text', 'text': 'Image ID: F1'}
        assert content[-1]['image_url'].startswith('data:image/jpeg;base64,')
    finally:
        await worker.close()
        await client.close()


async def test_image_preparation_runs_off_the_control_loop(monkeypatch):
    main_thread, observed = threading.get_ident(), []
    original = selection._image_inputs

    def capture_thread(mapping):
        observed.append(threading.get_ident())
        return original(mapping)

    monkeypatch.setattr(selection, '_image_inputs', capture_thread)
    worker = HistorySelector(Scripted(choice('STOP')))
    try:
        assert (await worker.select(request(frame()))).complete
        assert len(observed) == 1 and observed[0] != main_thread
    finally:
        await worker.close()
