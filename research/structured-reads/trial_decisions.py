"""Matched, bounded local/OpenAI trial. Output contains no face pixels or transcripts."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "services/structured_reads"))

import argparse
import asyncio
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import dotenv_values  # noqa: E402

from loopy.behavior.behavior import CONTEXT, QUESTIONS, ReadsClient  # noqa: E402
from loopy.providers.decisions import DecisionsClient  # noqa: E402
from loopy.perception.identity import Gallery  # noqa: E402


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(rows, budget):
    answered = [r for r in rows if r.get('available')]
    times = [r['seconds'] for r in rows]
    labeled = [r for r in answered if r.get('correct') is not None]
    return {'requests': len(rows), 'answered': len(answered),
            'correct': sum(r['correct'] for r in labeled), 'labeled_answers': len(labeled),
            'within_budget': sum(r['available'] and r['seconds'] <= budget for r in rows),
            'median_seconds': statistics.median(times) if times else None,
            'max_seconds': max(times) if times else None}


async def main(args):
    key = dotenv_values(ROOT/'.env').get('OPENAI_API_KEY')
    if not key:
        raise ValueError('Configured OpenAI key missing')
    clients = {'local': ReadsClient(timeout=15, lane='behavior'),
               'openai': DecisionsClient(key, timeout=15)}
    local_faces = ReadsClient(timeout=15, lane='identity')
    gallery = Gallery.load(args.gallery, repo=ROOT)
    if len(gallery.refs) < 2:
        raise ValueError('Face trial needs at least two enrolled references')
    all_cases = [json.loads(line) for line in (ROOT/'research/behavior/heldout.jsonl').read_text().splitlines()]
    # Freeze one example per act plus independent negatives; no result-driven selection.
    cases, seen = [], set()
    for row in all_cases:
        group = (row['role'], row['act'], row['addressed'])
        if group not in seen and not row['provisional'] and not row['holding']:
            cases.append(row)
            seen.add(group)
        if len(cases) == 12:
            break
    # Recorded turns are agreement/latency examples, not hand-labeled ground truth.
    recorded = []
    if args.trace:
        for path in sorted((args.trace/'ws').glob('*.jsonl')):
            partial = ''
            for line in path.read_text().splitlines():
                message = json.loads(line).get('msg') or {}
                value = (message.get('serverContent') or {}).get('inputTranscription') or {}
                partial += value.get('text', '')
                if (value.get('finished') or (message.get('serverContent') or {}).get('turnComplete')) and partial.strip():
                    recorded.append({'id': f'recorded-{len(recorded)}', 'role': 'user',
                                     'text': partial, 'provisional': False, 'holding': False})
                    partial = ''
        cases.extend(recorded[:4])
    if args.recorded_only:
        cases = recorded[:4]
    rows = {'behavior': [], 'faces': [], 'contention': []}

    async def behavior_call(provider, case):
        state = {k: case[k] for k in ('role', 'text', 'provisional', 'holding')}
        state['frame_sequence'] = None
        started = time.monotonic()
        try:
            response = await clients[provider].ask(state, QUESTIONS, context=CONTEXT)
            answers = response['answers'] if response else {}
            act = answers.get('act', {}).get('choice')
            probability = answers.get('addressed', {}).get('noul')
            return {'provider': provider, 'id': case['id'], 'available': response is not None,
                    'seconds': round(time.monotonic()-started, 3), 'act': act,
                    'usage': (response or {}).get('usage'),
                    'addressed_probability': probability,
                    'correct': (act == case['act'] and (probability >= .5) == case['addressed'])
                               if 'act' in case and probability is not None else None}
        except Exception as exc:
            return {'provider': provider, 'id': case['id'], 'available': False,
                    'seconds': round(time.monotonic()-started, 3), 'error': type(exc).__name__}

    async def face_call(provider, index):
        query = gallery.refs[index]
        refs = Gallery(tuple(r for i, r in enumerate(gallery.refs) if i != index))
        client = local_faces if provider == 'local' else clients['openai']
        state = {'references': [{'id': r.ident, 'person': r.person} for r in refs.refs],
                 'query_image': 'QUERY', 'gallery_version': refs.version}
        started = time.monotonic()
        try:
            response = await client.ask(state, refs.questions,
                context='Observe face identity only. Do not infer who is speaking.',
                images=refs.images(query.jpeg))
            answer = (response or {}).get('answers', {}).get('identity', {})
            label = answer.get('choice')
            return {'provider': provider, 'id': f'enrollment-holdout-{index}',
                    'available': response is not None, 'seconds': round(time.monotonic()-started, 3),
                    'correct': label == query.person, 'matched': label == query.person,
                    'unclear': label == 'unclear', 'unknown': label == 'unknown',
                    'concentration': answer.get('_read', {}).get('confidence'),
                    'usage': (response or {}).get('usage'),
                    'provider_confidence': answer.get('_read', {}).get('provider_confidence')}
        except Exception as exc:
            return {'provider': provider, 'id': f'enrollment-holdout-{index}', 'available': False,
                    'seconds': round(time.monotonic()-started, 3), 'error': type(exc).__name__}

    try:
        for index, case in enumerate(cases):
            for provider in (('local', 'openai') if index % 2 == 0 else ('openai', 'local')):
                rows['behavior'].append(await behavior_call(provider, case))
                await asyncio.sleep(.4)
            print(json.dumps({'phase': 'behavior', 'completed': index+1, 'total': len(cases)}), flush=True)
        for index in range(0 if args.recorded_only else min(3, len(gallery.refs))):
            for provider in (('openai', 'local') if index % 2 == 0 else ('local', 'openai')):
                rows['faces'].append(await face_call(provider, index))
                await asyncio.sleep(.5)
            print(json.dumps({'phase': 'faces', 'completed': index+1}), flush=True)
        for pair in ([] if args.recorded_only else [('local', 'local'), ('local', 'openai'), ('openai', 'local')]):
            a, b = await asyncio.gather(behavior_call(pair[0], cases[0]), face_call(pair[1], 0))
            rows['contention'].append({'behavior': a, 'face': b})
        report = {'scope': 'small matched trial; enrollment holdouts are not independent face accuracy tests',
                  'fixture_sha256': fingerprint(ROOT/'research/behavior/heldout.jsonl'),
                  'gallery_version': gallery.version, 'recorded_cases': min(4, len(recorded)),
                  'rows': rows, 'summary': {}}
        for workload, budget in [('behavior', 1.5), ('faces', 5.)]:
            report['summary'][workload] = {p: summarize([r for r in rows[workload] if r['provider']==p], budget)
                                            for p in clients}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps(report['summary'], indent=2))
        print('Mixed requests:', json.dumps(rows['contention']))
    finally:
        await local_faces.close()
        for client in clients.values():
            await client.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gallery', type=Path, required=True)
    parser.add_argument('--trace', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--recorded-only', action='store_true')
    asyncio.run(main(parser.parse_args()))
