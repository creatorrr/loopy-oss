"""Install pinned local weights or benchmark Nemotron without robot access."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from loopy.perception.diarization import DEFAULT_MODEL, MODEL_ID, MODEL_REVISION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    fetch = commands.add_parser('fetch')
    fetch.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    bench = commands.add_parser('benchmark')
    bench.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    bench.add_argument('--audio', type=Path, required=True, help='Local WAV/FLAC, resampled to mono 16 kHz')
    bench.add_argument('--output', type=Path, required=True)
    bench.add_argument('--streaming-mode', choices=('ultra_low_latency', 'very_low_latency', 'low_latency'),
                       default='very_low_latency')
    args = parser.parse_args()
    if args.command == 'fetch':
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_dir=args.model,
                          allow_patterns=['config.json', 'processor_config.json', 'model.safetensors'])
        (args.model / 'source.json').write_text(json.dumps({'model': MODEL_ID, 'revision': MODEL_REVISION}))
        return
    import numpy as np
    import soundfile as sf
    from loopy_diarization_worker import Stream
    from scipy.signal import resample_poly
    audio, rate = sf.read(args.audio, dtype='float32', always_2d=True)
    audio = audio.mean(axis=1)
    import math
    divisor = math.gcd(rate, 16000)
    audio = resample_poly(audio, 16000 // divisor, rate // divisor)
    pcm = (np.clip(audio, -1, 1) * 32767).astype('<i2').tobytes()
    loaded = time.monotonic()
    stream = Stream(args.model, args.streaming_mode)
    load_s = time.monotonic() - loaded
    calls, chunks = [], []
    # 20 ms canonical host ingress; measure each actual inference separately.
    for offset in range(0, len(pcm), 640):
        started = time.monotonic()
        output = stream.feed(pcm[offset:offset+640])
        elapsed = time.monotonic() - started
        if output['chunks']:
            calls.append(elapsed)
            chunks.extend(output['chunks'])
    duration = len(audio)/16000
    report = {'model': MODEL_ID, 'revision': MODEL_REVISION, 'device': 'cpu',
              'torch': stream.torch.__version__, 'threads': 4,
              'streaming_mode': args.streaming_mode, 'buffer_ms': stream.processor.streaming_latency_ms,
              'audio_sha256': hashlib.sha256(args.audio.read_bytes()).hexdigest(),
              'audio_duration_s': duration, 'load_s': load_s, 'inference_calls': len(calls),
              'compute_p50_ms': float(np.percentile(calls, 50) * 1000) if calls else None,
              'compute_p95_ms': float(np.percentile(calls, 95) * 1000) if calls else None,
              'compute_real_time_factor': sum(calls)/duration if duration else None,
              'quality': 'unassessed; no reference speaker labels',
              'unscored_tail_s': duration - chunks[-1]['end'] if chunks else duration,
              'chunks': chunks}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    args.output.chmod(0o600)
    print(json.dumps({k: v for k, v in report.items() if k != 'chunks'}))


if __name__ == '__main__':
    main()
