#!/usr/bin/env python3
"""Offline policy replay / actual local-read evaluation. Never opens robot media.

Run each installed model sequentially against the same heldout file. --oracle
checks only the deterministic policy; its report is NOT model accuracy evidence.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from loopy.behavior.behavior import (  # noqa: E402
    CONTEXT,
    QUESTIONS,
    Act,
    BehaviorController,
    CelerisReadGate,
    Interpretation,
    ReadGate,
    ReadsClient,
    celeris_read_prompt,
    confidence_blockers,
    parse_interpretation,
    read_state,
)
from loopy.behavior.behavior_calibration import Calibration  # noqa: E402
from loopy.motion.expression import Expression  # noqa: E402
from loopy.runtime.runtime import Scope, State  # noqa: E402

MODELS = {"q6": "Qwen3.8-27B-GGUF", "distill6": "Qwen3.8-35B-A3B-Distill-GGUF"}


class Authority:
    snapshot = SimpleNamespace(scope=Scope(1, 0), state=State.ENGAGED)

    def is_current(self, scope):
        return scope == self.snapshot.scope

    def permits(self, effect):
        return self.is_current(effect.scope) and effect.expires_at > time.monotonic()


def summarize(rows):
    fired = [r for r in rows if r['fired']]
    appropriate = sum(r['appropriate'] for r in fired)
    eligible = [r for r in rows if r['eligible']]
    covered = sum(r['correct_on_time'] for r in eligible)
    latencies = sorted(r['latency_s'] for r in rows)
    precision = appropriate/len(fired) if fired else 0.
    coverage = covered/len(eligible) if eligible else 0.
    return {'n': len(rows), 'fired': len(fired), 'eligible': len(eligible),
            'appropriate_fired': precision, 'timely_coverage': coverage,
            'abstained': sum(not r['fired'] for r in rows),
            'confident_wrong': sum(r['confident_wrong'] for r in rows),
            'expired_execution': sum(r['expired_execution'] for r in rows),
            'p50_s': statistics.median(latencies) if latencies else None,
            'p95_s': latencies[min(len(latencies)-1, int(.95*len(latencies)))] if latencies else None,
            'gate_passed': (len(rows) >= 100 and precision >= .95 and coverage >= .7
                            and not any(r['expired_execution'] for r in rows))}


async def evaluate(cases, client=None, *, oracle=False, cadence=.2, gate=None, recorded=None, timeout=1.5,
                   capture=None):
    gate = gate or ReadGate()
    if oracle and gate.candidate:
        raise ValueError('Oracle has no measured probabilities for a candidate gate')
    rows = []
    for case in cases:
        authority = Authority()
        now = [time.monotonic()]
        proposed = []
        output = SimpleNamespace(motion_ready=True, speech_pending=False,
                                 motion=lambda e, proposed=proposed, **kw: proposed.append(e) or 'Queued')
        controller = BehaviorController(authority, output, Expression(),
                                        mode='shadow' if gate.candidate else 'on',
                                        clock=lambda now=now: now[0], gate=gate,
                                        stream_deltas=isinstance(gate, CelerisReadGate))
        for index, turn in enumerate(case.get('history', [])):
            controller.observe(turn['role'], turn['text'], utterance=f"history:{index}",
                               provisional=turn.get('provisional', False), holding=turn.get('holding', False))
        evidence = controller.observe(case['role'], case['text'], utterance=case['id'],
                                      provisional=case['provisional'], holding=case['holding'])
        controller.opportunity('replay', case['id'], ttl=case['deadline_s'])
        start = time.monotonic()
        if oracle:
            result = Interpretation(evidence, Act(case['act']), case['addressed'], .95, start)
            now[0] += .02
        elif recorded is not None:
            saved = recorded[case['id']]
            now[0] += saved['latency_s']
            result = (parse_interpretation(evidence, saved['response'], completed_at=now[0])
                      if saved['latency_s'] < timeout else None)
        else:
            try:
                contextual = getattr(client, 'provider', None) == 'celeris_decisions'
                context, questions = celeris_read_prompt(evidence.role) if contextual else (CONTEXT, QUESTIONS)
                async with asyncio.timeout(timeout):
                    raw = await client.ask(read_state(evidence, conversational=contextual),
                                           questions, context=context)
            except Exception:  # A failed read is no decision, matching runtime behaviour.
                raw = None
            now[0] = time.monotonic()
            result = parse_interpretation(evidence, raw, completed_at=now[0])
        latency = (recorded[case['id']]['latency_s'] if recorded is not None
                   else now[0]-evidence.received_at)
        if capture is not None and recorded is None and not oracle:
            capture[case['id']] = {'latency_s': latency, 'response': raw}
        controller._read_done(evidence, result)
        controller.tick()
        events = [e for e in controller.trace.events if e['kind'] == 'performance' and e['state'] == 'proposed']
        names = [e['name'] for e in events]
        appropriate = bool(names) and all(n in case['allowed'] for n in names)
        timely = latency < case['deadline_s']
        rows.append({'id': case['id'], 'eligible': case['eligible'], 'prediction': result.act if result else None,
                     'addressed': result.addressed if result else None,
                     'confidence': result.confidence if result else None, 'latency_s': latency,
                     'diagnostics': dict(result.diagnostics) if result else {},
                     'confidence_blocked_by': confidence_blockers(result),
                     'gate_blocked_by': gate.blockers(result),
                     'fired': names, 'appropriate': appropriate,
                     'correct_on_time': appropriate and timely,
                     'confident_wrong': bool(result and result.confidence >= .7 and (result.act != case['act'] or result.addressed != case['addressed'])),
                     'gate_admitted_wrong': bool(result and not gate.blockers(result) and (result.act != case['act'] or result.addressed != case['addressed'])),
                     'expired_execution': bool(names) and not timely})
        if not oracle and recorded is None:
            await asyncio.sleep(cadence)
    return rows


async def probes(client, example):
    state = {'role': example['role'], 'text': example['text'], 'provisional': False, 'holding': False}
    async def one():
        start = time.monotonic()
        result = await client.ask(state)
        return {'wall_s': time.monotonic()-start, 'available': result is not None,
                'timing': result.get('timing') if result else None, 'cache': result.get('cache') if result else None}
    first = await one()
    await asyncio.sleep(.4)
    warm = await one()
    bursts = {}
    for n in (2, 4):
        bursts[str(n)] = await asyncio.gather(*(one() for _ in range(n)))
        await asyncio.sleep(.4)
    return {'first_probe_after_steady': first, 'repeat_probe': warm, 'bursts': bursts}


async def main(args):
    raw = args.cases.read_bytes()
    cases = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len({x['id'] for x in cases}) != len(cases):
        raise ValueError('Duplicate case ID')
    calibration = Calibration.load(args.calibration) if args.calibration else None
    if calibration:
        if args.oracle:
            raise ValueError('Calibration validation needs measured model responses, not an oracle')
        if args.timeout != 1.5:
            raise ValueError('Calibration validation must preserve the runtime 1.5 s read timeout')
        if args.fresh_only:
            calibration.validate_fresh_cases(cases)
    provider = getattr(args, 'provider', 'local')
    if args.oracle:
        client = None
    elif provider == 'celeris':
        if calibration and calibration.backend != 'celeris-1-decision':
            raise ValueError('Calibration model does not match celeris-1-decision')
        import os

        from dotenv import dotenv_values

        from loopy.providers.decisions import CelerisDecisionsClient
        key = os.environ.get('CELERIS_API_KEY') or dotenv_values(ROOT / '.env').get('CELERIS_API_KEY')
        if not key:
            raise RuntimeError('CELERIS_API_KEY is required for --provider celeris')
        client = CelerisDecisionsClient(key, timeout=args.timeout)
    else:
        client = ReadsClient(args.url, timeout=args.timeout)
    capture = {}
    try:
        metadata = {}
        if client and provider == 'celeris':
            metadata = {'provider': 'celeris_decisions', 'model': 'celeris-1-decision',
                        'timeout_s': args.timeout, 'cadence_s': args.cadence}
        elif client:
            health = await client.http.get('/healthz')
            health.raise_for_status()
            backend = health.json().get('backend', '')
            if MODELS[args.model] not in backend:
                raise ValueError('Loaded model does not match --model; stop the previous model before switching')
            if calibration:
                calibration.validate_backend(health.json())
            metadata = {'backend': backend, 'n_probs': health.json().get('n_probs'),
                        'timeout_s': args.timeout, 'cadence_s': args.cadence}
        rows = await evaluate(cases, client, oracle=args.oracle, cadence=args.cadence,
                              gate=calibration.gate if calibration else None, timeout=args.timeout,
                              capture=capture)
        if calibration and provider != 'celeris':
            health = await client.http.get('/healthz')
            health.raise_for_status()
            calibration.validate_backend(health.json())
        if client:
            metadata['initial_steady_request_s'] = rows[0]['latency_s'] if rows else None
            if provider != 'celeris':
                metadata['probes'] = await probes(client, cases[0])
        report = {'evidence': 'oracle_policy_replay' if args.oracle else
                  'celeris_model_policy_proposals' if provider == 'celeris' else 'local_model_policy_proposals',
                  'hardware_acceptance': False,
                  'model': None if args.oracle else 'celeris-1-decision' if provider == 'celeris' else args.model,
                  'cases_sha256': hashlib.sha256(raw).hexdigest(), 'cases_path': str(args.cases),
                  'schema_version': 1, 'diagnostics_version': 3, 'think': 'never', 'metadata': metadata,
                  'read_gate': asdict(calibration.gate if calibration else ReadGate()),
                  'calibration': {'id': calibration.ident, 'sha256': calibration.digest} if calibration else None,
                  'production_promoted': False,
                  'summary': summarize(rows), 'rows': rows, 'capture': capture}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report['summary'], indent=2))
    finally:
        if client:
            await client.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, default=ROOT/'research/behavior/heldout.jsonl')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--url', default='http://127.0.0.1:8080')
    parser.add_argument('--provider', choices=('local', 'celeris'), default='local')
    parser.add_argument('--model', choices=MODELS, default='distill6')
    parser.add_argument('--oracle', action='store_true')
    parser.add_argument('--calibration', type=Path, help='Saved calibration; verifies model/n_probs and question schema')
    parser.add_argument('--fresh-only', action='store_true', help='Optional formal evaluation: reject development/historical IDs')
    parser.add_argument('--timeout', type=float, default=1.5)
    parser.add_argument('--cadence', type=float, default=.2)
    asyncio.run(main(parser.parse_args()))
