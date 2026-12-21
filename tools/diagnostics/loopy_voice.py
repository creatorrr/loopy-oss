#!/usr/bin/env python3
"""Fetch pinned local weights, enroll reviewed voice clips, and check a held-out clip."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from loopy.perception.voice import (  # noqa: E402
    DEFAULT_MODEL,
    MODEL_FILE,
    MODEL_ID,
    MODEL_SHA,
    REVISION,
    VoiceGallery,
    external,
    unit,
)


def read_clip(path):
    import soundfile as sf
    data, rate = sf.read(path, dtype='int16', always_2d=True)
    if rate != 16000 or data.shape[1] != 1 or not 3 <= len(data)/rate <= 30:
        raise ValueError('Enrollment/check clips must be 3–30 seconds, mono, 16 kHz')
    return data[:, 0].astype('<i2').tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('fetch')
    enroll = commands.add_parser('enroll')
    enroll.add_argument('--name', required=True)
    enroll.add_argument('--output', required=True, type=Path)
    enroll.add_argument('clips', nargs='+', type=Path)
    check = commands.add_parser('check')
    check.add_argument('--gallery', required=True, type=Path)
    check.add_argument('clip', type=Path)
    args = parser.parse_args()
    if args.command == 'fetch':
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
        return
    from tools.diagnostics.loopy_voice_worker import Encoder
    encoder = Encoder(args.model)
    if args.command == 'check':
        gallery = VoiceGallery.load(args.gallery)
        pcm = read_clip(args.clip)
        results = []
        for lo in range(0, len(pcm)-3*32000+1, 3*32000):
            vector = encoder.embed(pcm[lo:lo+3*32000])
            name, score = gallery.match(vector) if vector is not None else (None, 0.)
            results.append({'start': lo/32000, 'name': name, 'cosine_similarity': score})
        print(json.dumps({'windows': results, 'threshold': gallery.threshold, 'score_meaning': 'not probability'}))
        return
    output = external(args.output)
    if output.exists():
        raise ValueError('Choose a new output path; enrollment does not overwrite profiles')
    if not 3 <= len(args.clips) <= 5 or len({p.resolve() for p in args.clips}) != len(args.clips):
        raise ValueError('Use 3–5 separate, reviewed single-speaker clips')
    vectors, samples, centroids, hashes = [], [], [], set()
    for clip in args.clips:
        digest = hashlib.sha256(clip.read_bytes()).hexdigest()
        if digest in hashes:
            raise ValueError('Use independently recorded clips, not duplicate audio')
        hashes.add(digest)
        pcm = read_clip(clip)
        if len(pcm) < 9*32000:
            raise ValueError('Each enrollment clip needs at least nine seconds')
        # Three independent 3-second windows per clip, spread across the recording.
        for offset in np.linspace(0, max(0, len(pcm)-3*32000), 3).astype(int):
            offset -= offset % 2
            vector = encoder.embed(pcm[offset:offset+3*32000])
            if vector is None:
                raise ValueError(f'Quiet/clipped enrollment window in {clip.name}')
            vectors.append(vector.tolist())
        centroids.append(unit(np.mean(vectors[-3:], axis=0)))
        samples.append({'path': str(clip.resolve()), 'sha256': digest})
    agreement = np.stack(centroids) @ np.stack(centroids).T
    if np.min(agreement[np.triu_indices(len(centroids), 1)]) < .65:
        raise ValueError('Enrollment clips disagree; review for other speakers or noise and record again')
    data = {'version': 1, 'model_sha256': MODEL_SHA, 'threshold': .65, 'margin': .1,
            'profiles': [{'name': args.name, 'embeddings': vectors, 'samples': samples}],
            'acceptance': 'enrollment only; verify held-out speech and unfamiliar speakers'}
    gallery = VoiceGallery(data)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2)+'\n')
    output.chmod(0o600)
    print(json.dumps({'gallery': str(output), 'profiles': list(gallery.profiles), 'version': gallery.version}))


if __name__ == '__main__':
    main()
