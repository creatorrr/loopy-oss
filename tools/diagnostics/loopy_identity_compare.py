#!/usr/bin/env python3
"""Compare local models on one RAM-only, labeled crop batch from stdin.

Each JSON line: {id, truth, condition, sequence, received_at, jpeg_base64}.
Use crops from the existing capture owner's matched FrameSnapshot/Observation.
No query images are written. Models are switched sequentially by the operator;
the script validates each service's actual model before measuring it.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from loopy.behavior.behavior import ReadsClient  # noqa: E402
from loopy.perception.identity import Gallery, IdentityReader  # noqa: E402
from tools.evaluation.loopy_behavior_eval import MODELS  # noqa: E402


def read_queries(stream, *, max_bytes=64_000_000):
    queries, size, seen = [], 0, set()
    while line := stream.readline(max_bytes-size+1):
        size += len(line)
        if size > max_bytes:
            raise ValueError('RAM query batch limit exceeded')
        row = json.loads(line)
        if row['id'] in seen or len(queries) >= 256:
            raise ValueError('Duplicate ID or too many query crops')
        seen.add(row['id'])
        pixels = base64.b64decode(row.pop('jpeg_base64'), validate=True)
        if not pixels or len(pixels) > 2_000_000:
            raise ValueError('Invalid query image size')
        # Never retain arbitrary provider-supplied fields in report metadata.
        metadata = {k: row[k] for k in ('id', 'truth', 'condition', 'sequence', 'received_at')}
        queries.append((metadata, pixels))
    return queries


def summarize(rows):
    known = [r for r in rows if r['label'] not in ('unknown', 'unclear')]
    unknown_truth = [r for r in rows if r['truth'] == 'unknown']
    return {'n': len(rows), 'known_claims': len(known),
            'false_known': sum(r['label'] != r['truth'] for r in known),
            'false_known_on_strangers': sum(r['label'] not in ('unknown', 'unclear') for r in unknown_truth),
            'known_precision': sum(r['label'] == r['truth'] for r in known)/len(known) if known else None,
            'coverage': sum(r['label'] != 'unclear' for r in rows)/len(rows) if rows else 0,
            'correct_within_5s': sum(r['label'] == r['truth'] and r['latency'] <= 5 for r in rows),
            'physically_accepted': False}


async def main(args):
    gallery = Gallery.load(args.gallery, repo=ROOT)
    queries = read_queries(sys.stdin)
    reports = {}
    for model in args.models:
        if len(args.models) > 1:
            # /dev/tty leaves piped query pixels private and out of prompt logs.
            with open('/dev/tty', 'r+') as terminal:
                terminal.write(f'Load {model} alone on the local decision service, then press Enter.\n')
                terminal.flush()
                terminal.readline()
        client = ReadsClient(args.url, timeout=5)
        try:
            health = await client.http.get('/healthz')
            health.raise_for_status()
            if MODELS[model] not in health.json().get('backend', ''):
                raise ValueError('Wrong loaded model; no comparison performed')
            reader = IdentityReader(client, gallery)
            rows = []
            for metadata, pixels in queries:
                result = await reader.identify(pixels, sequence=metadata['sequence'], received_at=metadata['received_at'])
                rows.append({**metadata, **asdict(result)})
                await asyncio.sleep(.4)
            reports[model] = {'rows': rows, 'summary': summarize(rows)}
        finally:
            await client.close()
    args.output.write_text(json.dumps({'gallery_version': gallery.version, 'models': reports}, indent=2)+'\n')
    print(json.dumps({m: r['summary'] for m, r in reports.items()}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gallery', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--url', default='http://127.0.0.1:8080')
    parser.add_argument('--models', nargs='+', choices=MODELS, default=['distill6', 'q6'])
    asyncio.run(main(parser.parse_args()))
