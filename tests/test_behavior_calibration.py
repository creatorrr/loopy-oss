"""Development gate and replay boundaries; no inference, media or motor I/O."""
import json
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from loopy.behavior.behavior import (
    Act,
    BehaviorController,
    Evidence,
    Manner,
    ReadGate,
    ReadsClient,
    parse_interpretation,
)
from loopy.behavior.behavior_calibration import Calibration, capture_response
from loopy.motion.expression import Expression
from loopy.runtime.runtime import Scope
from tests.test_behavior_diagnostics import response
from tools.calibration.loopy_behavior_calibrate import build, validate_capture
from tools.evaluation.loopy_behavior_eval import Authority, evaluate

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT/'research/behavior/calibration/distill6-text-v1'


def parsed(payload=None):
    evidence = Evidence('e', Scope(1, 0), 'u', 'user', 'Loopy, why?', 100., 103.)
    return parse_interpretation(evidence, payload or response(), completed_at=100.9)


def test_probability_gate_admits_grounded_read_without_claiming_correctness_confidence():
    result = parsed()
    assert result.confidence == .598  # never replace this with addressed probability
    assert ReadGate().blockers(result) == ('addressed',)
    candidate = ReadGate(addressed_probability=.85)
    assert not candidate.blockers(result)
    low_act = response()
    low_act['answers']['act']['_read']['confidence'] = .69
    assert candidate.blockers(parsed(low_act)) == ('act.confidence',)
    for probability in (.01, .84):
        payload = response()
        payload['answers']['addressed']['noul'] = probability
        payload['answers']['addressed']['_read']['confidence'] = .99
        assert 'addressed.probability.yes' in candidate.blockers(parsed(payload))


@pytest.mark.parametrize('change', ['missing', 'nan', 'floor'])
def test_candidate_rejects_unmeasured_or_invalid_input(change):
    result = parsed()
    diagnostics = dict(result.diagnostics)
    if change == 'missing':
        diagnostics.pop('addressed.probability.yes')
    elif change == 'nan':
        diagnostics['act.confidence'] = float('nan')
    else:
        diagnostics['act.floored'] = 1
    assert ReadGate(addressed_probability=.85).blockers(replace(result, diagnostics=tuple(diagnostics.items())))


@pytest.mark.parametrize('kw', [{'act_floor': None}, {'act_floor': float('nan')},
                               {'addressed_probability': .5}, {'addressed_probability': True}])
def test_gate_rejects_invalid_thresholds(kw):
    with pytest.raises(ValueError):
        ReadGate(**kw)


def test_both_semantic_and_performance_paths_use_candidate_without_driving_outputs():
    calls = []
    output = SimpleNamespace(motion_ready=True, speech_pending=False, motion=lambda *a, **kw: calls.append(a))
    candidate = ReadGate(addressed_probability=.85)
    now = [100.]
    controller = BehaviorController(Authority(), output, Expression(), gate=candidate, clock=lambda: now[0])
    evidence = controller.observe('user', 'Loopy, why?', utterance='u')
    controller.opportunity('end', 'u', ttl=1.5)
    payload = response()
    payload['answers']['act']['_read']['confidence'] = .6
    controller._read_done(evidence, parse_interpretation(evidence, payload, completed_at=100.5))
    controller.tick()
    assert controller.manner == Manner.NEUTRAL and not calls
    assert not any(e['kind'] == 'performance' for e in controller.trace.events)
    now[0] = 100.9
    controller._read_done(evidence, parse_interpretation(evidence, response(), completed_at=now[0]))
    controller.tick()
    assert controller.manner == Manner.CURIOUS and not calls
    proposals = [e for e in controller.trace.events if e['kind'] == 'performance']
    assert len(proposals) == 1 and proposals[0]['name'] == 'curious' and proposals[0]['shadow']
    # A second opportunity after the same read does not restart the cue.
    controller.opportunity('pause', 'u')
    controller.tick()
    assert len([e for e in controller.trace.events if e['kind'] == 'performance']) == 1


def test_calibrated_live_gate_can_be_selected_and_rolled_back():
    from loopy.runtime.app import parser, validate_args

    for name, should_emit in (('distill', True), ('legacy', False)):
        args = parser().parse_args(['--behavior', 'on', '--behavior-gate', name])
        validate_args(args)
        gate = ReadGate(addressed_probability=.85) if args.behavior_gate == 'distill' else ReadGate()
        calls = []
        output = SimpleNamespace(motion_ready=True, speech_pending=False,
                                 motion=lambda effect, calls=calls, **kw: calls.append(effect) or 'Queued')
        now = [time.monotonic()]
        controller = BehaviorController(Authority(), output, Expression(), mode='on', gate=gate,
                                        clock=lambda now=now: now[0])
        evidence = controller.observe('user', 'Loopy, why?', utterance='u')
        controller.opportunity('end', 'u')
        now[0] += .9
        controller._read_done(evidence, parse_interpretation(evidence, response(), completed_at=now[0]))
        controller.tick()
        assert bool(calls) is should_emit
        assert bool(controller.requests) is should_emit  # same scoped output path


@pytest.mark.parametrize('latency,deadline,fired', [(.9, 1.2, True), (1.3, 1.2, False), (1.6, 2., False)])
async def test_recorded_replay_keeps_real_opportunity_and_reader_deadlines(latency, deadline, fired):
    cases = [{'id': 'fresh', 'role': 'user', 'text': 'Loopy, why?', 'provisional': False,
              'holding': False, 'act': Act.QUESTION, 'addressed': True, 'eligible': True,
              'deadline_s': deadline, 'allowed': ['curious']}]
    rows = await evaluate(cases, gate=ReadGate(addressed_probability=.85),
                          recorded={'fresh': {'response': response(), 'latency_s': latency}})
    assert bool(rows[0]['fired']) is fired
    assert not rows[0]['expired_execution']
    assert rows[0]['latency_s'] == latency


def test_profile_binds_schema_backend_and_fresh_ids(tmp_path):
    profile_path = ARTIFACTS/'profile.json'
    calibration = Calibration.load(profile_path)
    calibration.validate_backend({'backend': calibration.backend, 'n_probs': 64})
    for health in ({'backend': 'dense', 'n_probs': 64}, {'backend': calibration.backend, 'n_probs': 512}):
        with pytest.raises(ValueError, match='model/n_probs'):
            calibration.validate_backend(health)
    for ident in ('d003', 'h001', 'h016'):
        with pytest.raises(ValueError, match='fresh held-out'):
            calibration.validate_fresh_cases([{'id': ident}])
    calibration.validate_fresh_cases([{'id': 'fresh001'}])
    data = json.loads(profile_path.read_text())
    data['schema_sha256'] = 'wrong'
    path = tmp_path/'bad.json'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='contract'):
        Calibration.load(path)


def test_optimizer_capture_parser_matches_service_without_fabricating_a_thought():
    capture = json.loads((ARTIFACTS/'captures/cap_distill_n64_g04.json').read_text())
    raw = capture['reads'][0]['response']
    result = parsed(capture_response(raw))
    assert result.act == Act.ADDRESS and result.addressed
    metrics = dict(result.diagnostics)
    assert metrics['addressed.probability.yes'] == raw['answers']['addressed']['noul']
    assert metrics['act.confidence'] == raw['answers']['act']['confidence']
    assert metrics['timing.question_ms.0'] == raw['log']['forward_ms'][0]


@pytest.mark.parametrize('change', ['heldout', 'label', 'duplicate', 'thought'])
def test_candidate_selection_rejects_nondev_or_mismatched_captures(change):
    capture = json.loads((ARTIFACTS/'captures/cap_distill_n64_g04.json').read_text())
    cases = [json.loads(line) for line in (ROOT/'research/behavior/dev.jsonl').read_text().splitlines()]
    if change == 'heldout':
        capture['settings']['cases'] = 'representatives'
    elif change == 'label':
        capture['reads'][0]['want_act'] = 'none'
    elif change == 'thought':
        capture['reads'][0]['response']['think'] = {'ms': 1000}
    else:
        capture['reads'][0] = deepcopy(capture['reads'][1])
    with pytest.raises(ValueError):
        validate_capture(capture, cases)


async def test_saved_dev_candidate_is_reproducible_through_controller():
    paths = [ARTIFACTS/'captures'/name for name in
             ('cap_distill_n64_g04.json', 'cap_distill_n512_g04.json',
              'cap_distill_n64_g04_noprime.json', 'cap_distill_n64_g20.json')]
    profile, report = await build(paths)
    assert profile == json.loads((ARTIFACTS/'profile.json').read_text())
    assert report == json.loads((ARTIFACTS/'report.json').read_text())
    for cell in report['cells']:
        selected = cell['gates'][report['selected']]
        assert selected['fired'] >= 14 and selected['inappropriate_count'] == 0
        assert not selected['gate_passed']  # 24 dev cases cannot pass acceptance


@pytest.mark.parametrize('n_probs,timeout', [(64, 1.5), (512, 1.5), (64, 5.)])
async def test_eval_cli_checks_profile_before_inference_and_records_shadow_result(tmp_path, monkeypatch, n_probs, timeout):
    from tools.diagnostics.loopy_behavior_diagnostics import summarize as diagnose
    from tools.evaluation import loopy_behavior_eval as runner
    calibration = Calibration.load(ARTIFACTS/'profile.json')
    posted = []

    def serve(request):
        if request.url.path == '/healthz':
            return httpx.Response(200, json={'backend': calibration.backend, 'n_probs': n_probs})
        posted.append(json.loads(request.content))
        return httpx.Response(200, json=response())

    client = ReadsClient(transport=httpx.MockTransport(serve))
    monkeypatch.setattr(runner, 'ReadsClient', lambda *a, **kw: client)
    cases = tmp_path/'fresh.jsonl'
    cases.write_text(json.dumps({'id': 'fresh001', 'role': 'user', 'text': 'Loopy, why?',
                                'provisional': False, 'holding': False, 'act': 'question',
                                'addressed': True, 'eligible': True, 'deadline_s': 1.5,
                                'allowed': ['curious']})+'\n')
    args = SimpleNamespace(cases=cases, calibration=ARTIFACTS/'profile.json', oracle=False,
                           fresh_only=False,
                           url='http://127.0.0.1:8080', model='distill6', timeout=timeout,
                           cadence=0., output=tmp_path/'report.json')
    if timeout != 1.5:
        with pytest.raises(ValueError, match='1.5 s read timeout'):
            await runner.main(args)
        assert not posted and not args.output.exists()
        # Validation fails before the runner creates a client.
        await client.close()
    elif n_probs != 64:
        with pytest.raises(ValueError, match='model/n_probs'):
            await runner.main(args)
        assert not posted and not args.output.exists()
    else:
        await runner.main(args)
        report = json.loads(args.output.read_text())
        assert report['calibration']['sha256'] == calibration.digest
        assert not report['production_promoted'] and not report['hardware_acceptance']
        assert report['rows'][0]['fired'] == ['curious']
        assert posted[0]['think'] == 'never' and posted[0]['state']['frame_sequence'] is None
        # Combined legacy confidence stays below .7. After a missed opportunity,
        # diagnostics must use the selected gate instead of blaming that value.
        report['rows'][0]['correct_on_time'] = False
        assert diagnose(report, cases.read_bytes())['uncovered_eligible'] == {'other_policy_or_deadline': 1}
    assert client.http.is_closed
