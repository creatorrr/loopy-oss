#!/usr/bin/env python3
"""Fetch the pinned weights that voices are known by. ``tools/dev/voices.py`` puts people into the gallery."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from loopy.perception.voice import (  # noqa: E402
    DEFAULT_MODEL,
    MODEL_FILE,
    MODEL_ID,
    MODEL_SHA,
    REVISION,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('command', choices=('fetch',))
    args = parser.parse_args()
    args.model.mkdir(parents=True, exist_ok=True)
    target = args.model / MODEL_FILE
    if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != MODEL_SHA:
        temp = target.with_suffix('.partial')
        urllib.request.urlretrieve(f'https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{MODEL_FILE}', temp)
        if hashlib.sha256(temp.read_bytes()).hexdigest() != MODEL_SHA:
            raise ValueError('Downloaded model hash mismatch')
        os.replace(temp, target)
    (args.model / 'source.json').write_text(json.dumps({'model': MODEL_ID, 'revision': REVISION, 'sha256': MODEL_SHA})+'\n')
    print(json.dumps({'model': str(target), 'bytes': target.stat().st_size}))


if __name__ == '__main__':
    main()
