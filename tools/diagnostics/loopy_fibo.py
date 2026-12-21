#!/usr/bin/env python3
"""Fetch, serve and benchmark the pinned local FIBO release. No robot access."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPOSITORY = 'briaai/fibo-scene-analyzer-gguf'
REVISION = '4ad25696db1a094154521943ae411a618c03bd73'
PROJECTOR = 'mmproj-fibo-scene-analyzer-F16.gguf'
DEFAULT_ROOT = Path.home() / 'loopy-data/models/fibo'


def fetch(root, quant):
    from huggingface_hub import snapshot_download
    root.mkdir(parents=True, exist_ok=True)
    snapshot_download(REPOSITORY, revision=REVISION, local_dir=root,
                      allow_patterns=[f'fibo-scene-analyzer-{quant}.gguf', PROJECTOR,
                                      'harness/*.py', 'README.md'])
    files = {}
    for path in sorted(root.glob('harness/*.py')):
        files[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root / 'release.json').write_text(json.dumps({'repo': REPOSITORY, 'revision': REVISION,
                                                 'harness_sha256': files}, indent=2) + '\n')
    print(json.dumps({'root': str(root), 'revision': REVISION, 'quant': quant}), flush=True)


def serve(root, quant, port, server):
    model = root / f'fibo-scene-analyzer-{quant}.gguf'
    projector = root / PROJECTOR
    if not model.is_file() or not projector.is_file():
        raise ValueError('Run fetch first; model and matching projector are required')
    env = os.environ.copy()
    local = Path.home() / 'dgemma-reads'
    if server is None:
        server = str(local / 'llamacpp/rocm/llama-server')
        env['HSA_ENABLE_DXG_DETECTION'] = '1'
        env['LD_LIBRARY_PATH'] = ':'.join(map(str, [local / 'llamacpp/shimB', local / 'llamacpp/rocm',
            local / 'vendor-rocdxg/roct/opt/rocm/lib', Path('/usr/lib/wsl/lib')]))
    command = [server, '-m', str(model), '--mmproj', str(projector), '-ngl', '99',
               '-fa', 'on', '-np', '1', '-c', '32768', '--image-max-tokens', '2048',
               '--host', '127.0.0.1', '--port', str(port), '--no-webui',
               '--chat-template-kwargs', '{"enable_thinking":false}']
    return subprocess.call(command, env=env)


def benchmark(root, url, paths, output, *, repeat=3, quant="Q4_K_M"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    import cv2

    from loopy.providers.fibo import FiboClient
    client = FiboClient(root / 'harness', url, timeout=30)
    from dataclasses import asdict

    import numpy as np
    if not paths or not 1 <= repeat <= 20:
        raise ValueError('Provide images and 1-20 repeats')
    rows = []
    for run in range(repeat):
        for path in paths:
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f'Unreadable image: {path.name}')
            scale = 640 / frame.shape[1]
            frame = cv2.resize(frame, (640, round(frame.shape[0]*scale)))
            start = time.monotonic()
            row = {'image': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'run': run}
            try:
                boxes = client.detect(frame)
                row.update(boxes=[asdict(box) for box in boxes], valid=True)
            except Exception as exc:
                row.update(boxes=[], valid=False, fault=type(exc).__name__)
            row['seconds'] = time.monotonic() - start
            row['within_runtime_deadline'] = row['valid'] and row['seconds'] < 8
            rows.append(row)
            print(json.dumps({k:v for k,v in row.items() if k not in ('boxes','sha256')} |
                             {'box_count': len(row['boxes'])}), flush=True)
    report = {'revision': REVISION, 'requested_quant': quant, 'results': rows,
              'p50_seconds': float(np.percentile([r['seconds'] for r in rows], 50)),
              'p95_seconds': float(np.percentile([r['seconds'] for r in rows], 95)),
              'valid_fraction': sum(r['valid'] for r in rows)/len(rows),
              'runtime_usable_fraction': sum(r['within_runtime_deadline'] for r in rows)/len(rows),
              'quality': 'requires manual scoring; validity and latency alone are not quality'}
    if output:
        output.write_text(json.dumps(report, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['fetch', 'serve', 'benchmark'])
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--quant', choices=['Q4_K_M', 'Q8_0'], default='Q4_K_M')
    parser.add_argument('--port', type=int, default=8092)
    parser.add_argument('--server')
    parser.add_argument('--url', default='http://127.0.0.1:8092')
    parser.add_argument('--images', nargs='*', type=Path, default=[])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--repeat', type=int, default=3)
    args = parser.parse_args()
    if args.command == 'fetch':
        fetch(args.root, args.quant)
    elif args.command == 'serve':
        return serve(args.root, args.quant, args.port, args.server)
    else:
        benchmark(args.root, args.url, args.images, args.output, repeat=args.repeat, quant=args.quant)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
