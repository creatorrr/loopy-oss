#!/usr/bin/env python3
"""Replay frozen optimizer development captures; no model or hardware I/O.

Compares a small declared gate grid through the actual behavior controller.
Selection is an explicit development decision, never automatic promotion.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from loopy.behavior.behavior import ReadGate  # noqa: E402
from loopy.behavior.behavior_calibration import (  # noqa: E402
    capture_response,
    schema_sha256,
)
from tools.evaluation.loopy_behavior_eval import evaluate, summarize  # noqa: E402

BACKEND = 'models/Qwen3.8-35B-A3B-Distill-GGUF/Qwen3.8-35B-A3B-Q6_K.gguf'
DEV_SHA256 = '35d77344693c093b4ca9dda823d7ed1a2b65d58e34ce57f2e8833bbefed2bbac'
GRID = {'legacy': ReadGate(), **{f'addressed_p{p:.2f}': ReadGate(addressed_probability=p) for p in (.8, .85, .9)}}
SELECTED = 'addressed_p0.85'


def validate_capture(capture, cases):
    settings = capture['settings']
    if settings['cases'] != 'dev' or settings['model'] != BACKEND:
        raise ValueError('Only Distill development captures may select this candidate')
    if settings['n_probs'] not in (64, 512):
        raise ValueError('Unknown n_probs comparison cell')
    expected = {case['id']: case for case in cases}
    ids = [row['id'] for row in capture['reads']]
    if len(set(ids)) != len(ids) or set(ids) != set(expected):
        raise ValueError('Capture must contain each development ID exactly once')
    recorded = {}
    for row in capture['reads']:
        case = expected[row['id']]
        if row['want_act'] != case['act'] or row['want_addressed'] != case['addressed']:
            raise ValueError('Capture labels differ from development fixtures')
        elapsed = row['wall_client_ms']
        if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError('Invalid recorded duration')
        if row['response'].get('think'):
            raise ValueError('Thought-bearing capture cannot calibrate thinking-off policy')
        recorded[row['id']] = {'latency_s': elapsed / 1000., 'response': capture_response(row['response'])}
    return recorded


async def build(capture_paths):
    # No arbitrary --cases argument: selection uses the original dev set only.
    cases_path = ROOT/'research/behavior/dev.jsonl'
    cases_bytes = cases_path.read_bytes()
    if hashlib.sha256(cases_bytes).hexdigest() != DEV_SHA256:
        raise ValueError('Frozen development fixtures changed; version the experiment before selecting again')
    cases = [json.loads(line) for line in cases_bytes.splitlines() if line.strip()]
    cells, sources = [], []
    for path in capture_paths:
        raw = path.read_bytes()
        capture = json.loads(raw)
        recorded = validate_capture(capture, cases)
        sources.append({'file': path.name, 'sha256': hashlib.sha256(raw).hexdigest()})
        results = {}
        for name, gate in GRID.items():
            rows = await evaluate(cases, gate=gate, recorded=recorded)
            result = summarize(rows)
            result['appropriate_count'] = sum(bool(row['appropriate']) for row in rows)
            result['inappropriate_count'] = sum(bool(row['fired']) and not row['appropriate'] for row in rows)
            result['negative_cases'] = sum(not row['eligible'] for row in rows)
            result['gate_admitted_wrong'] = sum(row['gate_admitted_wrong'] for row in rows)
            result['blocked_by'] = dict(Counter(reason for row in rows for reason in row['gate_blocked_by']))
            results[name] = result
        cells.append({'capture': path.name, 'settings': capture['settings'], 'gates': results})
    if not any(cell['settings']['n_probs'] == 64 and cell['settings']['gap'] == .4
               and cell['settings']['prime'] is True for cell in cells):
        raise ValueError('The reference Distill n64/.4s/prime-on development cell is required')
    # Read only historical IDs for exclusion, never use held-out labels/results
    # in gate selection. The old report has already informed diagnosis.
    old_ids = [json.loads(line)['id'] for line in (ROOT/'research/behavior/heldout.jsonl').read_bytes().splitlines() if line.strip()]
    profile = {'version': 1, 'id': 'distill6-text-p085-v1', 'status': 'development_candidate',
               'allowed_modes': ['offline', 'shadow'], 'backend': BACKEND, 'n_probs': 64,
               'think': 'never', 'modality': 'text', 'timeout_s': 1.5, 'schema_sha256': schema_sha256(),
               'model_identity': 'service-reported path; weight contents not hashed',
               'dev_cases_sha256': hashlib.sha256(cases_bytes).hexdigest(),
               'captures': sources, 'gate': asdict(GRID[SELECTED]),
               'excluded_case_ids': sorted(old_ids + [case['id'] for case in cases]),
               'selection': 'Act concentration fixed at .7; choose addressed p>=.85 within the declared .80/.85/.90 dev grid. '
                            'Interior candidate retains .70-.75 coverage across recorded cells without maximizing dev recall. '
                            'Only four negative cases: no general false-positive guarantee.',
               'fresh_validation_required': True}
    report = {'evidence': 'saved_direct_reader_dev_policy_replay', 'profile_id': profile['id'],
              'schema_sha256': schema_sha256(), 'dev_cases_sha256': profile['dev_cases_sha256'],
              'production_promoted': False, 'hardware_acceptance': False, 'selected': SELECTED,
              'grid': {name: asdict(gate) for name, gate in GRID.items()}, 'cells': cells,
              'limits': ['24 dev cases repeated across cells, not independent new examples; four negatives.',
                         'Source captures omit request text/schema hash. IDs and expected labels match; '
                         'schema identity relies on optimizer handoff, not cryptographic request attestation.',
                         'Durations are saved direct-reader wall times. Replay enforces a 1.5 s read timeout '
                         'and fixture opportunity deadlines; this is not fresh HTTP timing or physical acceptance.',
                         'n512 is a sensitivity check, not an alternative calibrated deployment setting.',
                         'No model session or held-out prediction was used to select this candidate.']}
    return profile, report


async def main(args):
    profile, report = await build(args.captures)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in (('profile.json', profile), ('report.json', report)):
        (args.output/name).write_text(json.dumps(data, indent=2)+'\n')
    print(json.dumps({cell['capture']: {name: {'cues': result['fired'], 'appropriate': result['appropriate_count']}
                                     for name, result in cell['gates'].items()} for cell in report['cells']}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--captures', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
