#!/usr/bin/env python3
"""Replay frozen Celeris captures over a declared gate grid; no model I/O.

Selection is an explicit development decision, never automatic promotion.
The selected gate admits zero wrong reads on the selection sets; among floors
with zero admitted errors it takes the highest coverage, ties favouring the
lower floor. Fresh validation and an attended shadow trial remain required.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from loopy.behavior.behavior import ReadGate  # noqa: E402
from loopy.behavior.behavior_calibration import schema_sha256  # noqa: E402
from tools.evaluation.loopy_behavior_eval import evaluate, summarize  # noqa: E402

GRID = {'legacy': ReadGate(), 'v1_p0.85_act0.70': ReadGate(act_floor=.7, addressed_probability=.85),
        'p0.85_act0.65': ReadGate(act_floor=.65, addressed_probability=.85),
        'p0.80_act0.65': ReadGate(act_floor=.65, addressed_probability=.8),
        'p0.80_act0.60': ReadGate(act_floor=.6, addressed_probability=.8)}
# User decision 2026-10-18 after the v1 shadow trial admitted nothing live:
# start visibly looser, then dial down from live behaviour if needed.
SELECTED = 'p0.80_act0.65'
SETS = ('dev', 'heldout', 'no_evidence')


def load_cases(name):
    raw = (ROOT / f'research/behavior/{name}.jsonl').read_bytes()
    return [json.loads(line) for line in raw.splitlines() if line.strip()], hashlib.sha256(raw).hexdigest()


async def build(reports, capture_sources=()):
    cases, hashes, recorded = {}, {}, {}
    for name in SETS:
        cases[name], hashes[name] = load_cases(name)
        report = reports[name]
        if report['model'] != 'celeris-1-decision' or report['cases_sha256'] != hashes[name]:
            raise ValueError(f'{name} capture does not match its case file')
        capture = report['capture']
        if set(capture) != {case['id'] for case in cases[name]}:
            raise ValueError(f'{name} capture must contain each case ID exactly once')
        recorded.update(capture)
    fresh_path = ROOT / 'research/behavior/calibration/celeris-decision-v1/fresh.jsonl'
    fresh_raw = fresh_path.read_bytes()
    cases['fresh'] = [json.loads(line) for line in fresh_raw.splitlines() if line.strip()]
    hashes['fresh'] = hashlib.sha256(fresh_raw).hexdigest()
    fresh_report = reports['fresh']
    if set(fresh_report['capture']) != {case['id'] for case in cases['fresh']}:
        raise ValueError('fresh capture must contain each fresh case ID exactly once')
    recorded.update(fresh_report['capture'])
    selection = cases['dev'] + cases['heldout'] + cases['fresh']
    results = {}
    for name, gate in GRID.items():
        rows = await evaluate(selection, gate=gate, recorded=recorded)
        result = summarize(rows)
        result.update({'appropriate_count': sum(bool(r['appropriate']) for r in rows),
                       'inappropriate_count': sum(bool(r['fired']) and not r['appropriate'] for r in rows),
                       'gate_admitted_wrong': sum(r['gate_admitted_wrong'] for r in rows),
                       'blocked_by': dict(Counter(x for r in rows for x in r['gate_blocked_by']))})
        results[name] = result
    selected, gate = SELECTED, GRID[SELECTED]
    if results[selected]['appropriate_fired'] < .95:
        raise ValueError('Selected live-trial gate fell below the declared precision floor on captures')
    no_evidence = await evaluate(cases['no_evidence'], gate=gate, recorded=recorded)
    profile = {'version': 1, 'id': 'celeris-decision-text-v2', 'status': 'development_candidate',
               'allowed_modes': ['offline', 'shadow', 'on'], 'provider': 'celeris_decisions',
               'model': 'celeris-1-decision', 'think': 'never', 'modality': 'text', 'timeout_s': 1.5,
               'schema_sha256': schema_sha256(), 'gate': asdict(gate), 'supersedes': 'celeris-decision-text-v1',
               'selection_cases_sha256': hashes, 'captures': list(capture_sources),
               'excluded_case_ids': sorted(case['id'] for name in (*SETS, 'fresh') for case in cases[name]),
               'selection': f'Selected {selected} ({asdict(gate)}) by user decision after the v1 shadow '
                            'trial admitted nothing live: prefer some behaviour, then dial down from live '
                            'evidence. All 179 labelled cases are now selection data; none validates v2.',
               'fresh_validation_required': True}
    report = {'evidence': 'celeris_live_capture_gate_replay', 'profile_id': profile['id'],
              'schema_sha256': schema_sha256(), 'production_promoted': False, 'hardware_acceptance': False,
              'selected': selected, 'grid': {name: asdict(g) for name, g in GRID.items()},
              'selection_results': results,
              'no_evidence_under_selected': {'n': len(no_evidence),
                                             'fired': sum(bool(r['fired']) for r in no_evidence),
                                             'gate_admitted_wrong': sum(r['gate_admitted_wrong'] for r in no_evidence)},
              'limits': ['All 179 labelled cases (24 dev + 115 heldout + 40 fresh) selected v2; a new '
                         'labelled set is required before validation claims.',
                         'Responses are one live capture per case; provider nondeterminism across '
                         'repeats is unmeasured.', 'Text only; identity/image reads are not covered.',
                         'Active use is an attended live trial under the user dial-down decision; '
                         'routine promotion remains a separate decision.']}
    return profile, report


async def main(args):
    reports = {name: json.loads((args.captures / f'{name}.json').read_text()) for name in SETS}
    fresh_report = ROOT / 'research/behavior/calibration/celeris-decision-v1/fresh-report.json'
    reports['fresh'] = json.loads(fresh_report.read_text())
    sources = [{'file': f'{name}.json',
                'sha256': hashlib.sha256((args.captures / f'{name}.json').read_bytes()).hexdigest()}
               for name in SETS]
    sources.append({'file': 'fresh-report.json (celeris-decision-v1)',
                    'sha256': hashlib.sha256(fresh_report.read_bytes()).hexdigest()})
    profile, report = await build(reports, sources)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in (('profile.json', profile), ('report.json', report)):
        (args.output / name).write_text(json.dumps(data, indent=2) + '\n')
    print(json.dumps({name: {'fired': r['fired'], 'precision': r['appropriate_fired'],
                             'coverage': r['timely_coverage'], 'admitted_wrong': r['gate_admitted_wrong']}
                      for name, r in report['selection_results'].items()}, indent=2))
    print('selected:', report['selected'], profile['gate'], report['no_evidence_under_selected'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--captures', type=Path, required=True, help='Directory with dev/heldout/no_evidence reports')
    parser.add_argument('--output', type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
