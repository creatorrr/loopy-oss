#!/usr/bin/env python3
"""Attended face calibration using the existing recorder, never another camera owner.

Capture labelled selection/validation crops privately; score frozen crops with
Celeris and choose a concentration cutoff on selection examples only.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from loopy.operator.sidechannel import private_directory  # noqa: E402
from loopy.perception.identity import Gallery, crop  # noqa: E402
from loopy.runtime.session import Paths, load_config  # noqa: E402


def private_output(path):
    path = path.expanduser().resolve()
    if path == ROOT or ROOT in path.parents:
        raise ValueError('Calibration images and reports must stay outside the repository')
    private_directory(path)
    return path


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')
    path.chmod(0o600)


def tail_rows(path):
    with path.open('rb') as stream:
        size = path.stat().st_size
        stream.seek(max(0, size - 65536))
        raw = stream.read()
    lines = raw.splitlines()
    if size > 65536:
        lines = lines[1:]
    rows = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


async def capture(args):
    import cv2

    from loopy.motion.motion import FrameSnapshot
    from loopy.operator.cli import manager_request
    from loopy.perception.attention import Candidate, FaceDetector, Observation

    output = private_output(args.output)
    state = (await manager_request(Paths(), {'id': str(uuid.uuid4()), 'command': 'status'}))['result']
    if not state.get('recording'):
        raise ValueError('Start Loopy with recording enabled first')
    if (state.get('runtime') or {}).get('state') != 'engaged':
        raise ValueError('Wake Loopy and wait for its camera to face the subject before capture')
    recording = Path(state['recording']).resolve()
    start = time.monotonic()
    deadline = start + 45
    detector = FaceDetector()
    rows = []
    last = start
    await detector.start()
    try:
        while len(rows) < args.count and time.monotonic() < deadline:
            await asyncio.sleep(.25)
            try:
                candidates = tail_rows(recording / 'camera.jsonl')
            except FileNotFoundError:
                continue
            candidates = [r for r in candidates if r['received_at'] > last + args.interval]
            if not candidates:
                continue
            row = candidates[-1]
            if time.monotonic() - row['received_at'] > 4:
                continue
            path = (recording / row['file']).resolve()
            if recording not in path.parents:
                raise ValueError('Invalid recording frame path')
            frame = cv2.imread(str(path))
            if frame is None:
                continue
            boxes = await detector.detect(frame, row['received_at'])
            last = row['received_at']
            if len(boxes) != 1:
                print(f'Waiting for exactly one visible face (detected {len(boxes)})', flush=True)
                continue
            x, y, width, height, confidence = boxes[0]
            box = Candidate(x/320, y/240, width/320, height/240, confidence, 0., 0.)
            pixels = crop(FrameSnapshot(row['sequence'], row['received_at'], frame),
                          Observation(row['sequence'], row['received_at'], (box,)), 0)
            if pixels is None:
                continue
            ident = uuid.uuid4().hex
            target = output / f'{ident}.jpg'
            target.write_bytes(pixels)
            target.chmod(0o600)
            item = {'id': ident, 'truth': args.label, 'split': args.split,
                    'condition': args.condition, 'file': target.name,
                    'sha256': hashlib.sha256(pixels).hexdigest(),
                    'recording': str(recording), 'sequence': row['sequence'],
                    'received_at': row['received_at']}
            with (output / 'cases.jsonl').open('a') as stream:
                stream.write(json.dumps(item)+'\n')
            (output / 'cases.jsonl').chmod(0o600)
            rows.append(item)
            print(f'Captured {len(rows)}/{args.count}: {args.split}, {args.condition}', flush=True)
    finally:
        await detector.close()
    if len(rows) != args.count:
        raise RuntimeError(f'Captured only {len(rows)}/{args.count}; inspect existing cases before continuing')


def metrics(rows, floor):
    known = [r for r in rows if r['truth'] not in ('unknown', 'unclear')]
    strangers = [r for r in rows if r['truth'] == 'unknown']
    def label(r):
        return r['choice'] if r['confidence'] >= floor and r['latency_s'] <= 5 else 'unclear'
    return {'n': len(rows), 'known_n': len(known), 'stranger_n': len(strangers),
            'correct_known': sum(label(r) == r['truth'] for r in known),
            'false_known': sum(label(r) not in ('unknown', 'unclear') and label(r) != r['truth'] for r in rows),
            'false_known_on_strangers': sum(label(r) not in ('unknown', 'unclear') for r in strangers),
            'abstained': sum(label(r) == 'unclear' for r in rows),
            'timeouts_or_errors': sum(r['latency_s'] > 5 or r.get('error') is not None for r in rows)}


def select_threshold(rows):
    selection = [r for r in rows if r['split'] == 'selection']
    if not any(r['truth'] == 'unknown' for r in selection) or not any(r['truth'] not in ('unknown', 'unclear') for r in selection):
        raise ValueError('Selection needs both an enrolled person and an unenrolled person')
    floors = [round(.5 + i*.025, 3) for i in range(20)] + [1.]
    grid = [{'threshold': f, **metrics(selection, f)} for f in floors]
    clean = [r for r in grid if r['false_known'] == 0 and r['correct_known'] > 0]
    if not clean:
        return None, grid
    selected = max(clean, key=lambda r: (r['correct_known'], -abs(r['threshold']-.7), r['threshold']))
    return selected['threshold'], grid


async def evaluate(args):
    from dotenv import dotenv_values

    from loopy.providers.decisions import CelerisDecisionsClient

    output = private_output(args.output)
    cfg = load_config(Paths())
    gallery = Gallery.load(args.gallery or Path(cfg['settings']['identity_gallery']), repo=ROOT)
    if len(gallery.refs) > 7:
        raise ValueError('Celeris supports at most seven reference images plus one query')
    raw = (output/'cases.jsonl').read_bytes()
    cases = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not cases or len(cases) > 100 or len({c['id'] for c in cases}) != len(cases):
        raise ValueError('Need 1–100 unique frozen cases')
    if any(c['truth'] not in (*gallery.people, 'unknown', 'unclear') or c['split'] not in ('selection', 'validation') for c in cases):
        raise ValueError('Unexpected truth label or split')
    validation = [c for c in cases if c['split'] == 'validation']
    if not validation or not any(c['truth'] in gallery.people for c in validation):
        raise ValueError('Freeze separate positive validation captures before inference')
    if not args.known_only and not any(c['truth'] == 'unknown' for c in validation):
        raise ValueError('Freeze separate positive and stranger validation captures before inference')
    key = os.environ.get('CELERIS_API_KEY') or dotenv_values(ROOT/'.env').get('CELERIS_API_KEY')
    if not key:
        raise ValueError('CELERIS_API_KEY is required')
    target = output/'responses.jsonl'
    if target.exists():
        raise ValueError('Responses already exist; preserve this run instead of overwriting it')
    client = CelerisDecisionsClient(key, timeout=5)
    results = []
    ref_hashes = {hashlib.sha256(r.jpeg).hexdigest() for r in gallery.refs}
    try:
        for case in cases:
            path = (output/case['file']).resolve()
            if output not in path.parents:
                raise ValueError('Invalid case path')
            pixels = path.read_bytes()
            digest = hashlib.sha256(pixels).hexdigest()
            if digest != case['sha256'] or digest in ref_hashes:
                raise ValueError('Changed case or enrollment image reused as held-out evidence')
            images = gallery.images(pixels)
            state = {'references': [{'id':r.ident,'person':r.person} for r in gallery.refs],
                     'query_image':'QUERY','gallery_version':gallery.version}
            started = time.monotonic()
            response, error = None, None
            try:
                async with asyncio.timeout(5):
                    response = await client.ask(state, gallery.questions,
                        context='Observe face identity only. Do not infer who is speaking.', images=images)
            except Exception as exc:
                error = type(exc).__name__
            latency = time.monotonic()-started
            answer = ((response or {}).get('answers') or {}).get('identity') or {}
            confidence = answer.get('_read', {}).get('confidence', 0.)
            if not isinstance(confidence, (int, float)) or not math.isfinite(confidence):
                confidence = 0.
            row = {**case, 'choice':answer.get('choice','unclear'), 'confidence':confidence,
                   'latency_s':latency,'error':error,'response':response}
            results.append(row)
            with target.open('a') as stream:
                stream.write(json.dumps(row)+'\n')
            target.chmod(0o600)
            print(f'Scored {len(results)}/{len(cases)}', flush=True)
    finally:
        await client.close()
    floor, grid = (None, []) if args.known_only else select_threshold(results)
    validation_rows = [r for r in results if r['split'] == 'validation']
    report = {'provider':'celeris_decisions','model':'celeris-1-decision','gallery_version':gallery.version,
              'cases_sha256':hashlib.sha256(raw).hexdigest(),'selected_threshold':floor,
              'selection_grid':grid,'baseline_selection':metrics([r for r in results if r['split']=='selection'],.7),
              'baseline_validation':metrics(validation_rows,.7),
              'selected_validation':metrics(validation_rows,floor) if floor is not None else None,
              'runtime_applied':False,'known_only':args.known_only,
              'limitations':['This small attended sample does not establish general population accuracy.',
                  'Nearby frames are correlated; selection and validation are separate capture rounds.',
                  *(['No stranger cases: threshold selection and unknown-person rejection are unvalidated.'] if args.known_only else [])]}
    write_json(output/'report.json', report)
    print(json.dumps({k:v for k,v in report.items() if k!='selection_grid'},indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--gallery',type=Path,help='Frozen gallery to compare against; defaults to the configured gallery')
    sub = parser.add_subparsers(dest='command',required=True)
    c = sub.add_parser('capture')
    c.add_argument('--label',required=True)
    c.add_argument('--split',choices=('selection','validation'),required=True)
    c.add_argument('--condition',required=True)
    c.add_argument('--count',type=int,default=3,choices=range(1,11))
    c.add_argument('--interval',type=float,default=1.)
    evaluation = sub.add_parser('evaluate')
    evaluation.add_argument('--known-only',action='store_true',
                            help='Check enrolled identities only; never select a threshold or claim stranger rejection')
    args = parser.parse_args()
    if args.command == 'capture' and not .5 <= args.interval <= 5:
        parser.error('Capture interval must be 0.5–5 seconds')
    asyncio.run(capture(args) if args.command=='capture' else evaluate(args))


if __name__ == '__main__':
    main()
