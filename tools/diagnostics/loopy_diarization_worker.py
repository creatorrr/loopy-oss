"""Private Nemotron streaming pipe worker; no SDK, sockets or audio recording."""
from __future__ import annotations

import argparse
import base64
import contextlib
import json
import sys
from pathlib import Path

import numpy as np


class Stream:
    """Exact publisher chunk geometry, with bounded waveform and speaker cache."""
    def __init__(self, model_path, streaming_mode='very_low_latency'):
        import torch
        from transformers import AutoModelForAudioFrameClassification, AutoProcessor
        torch.set_num_threads(4)
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.processor.set_streaming_mode(streaming_mode)
        self.model = AutoModelForAudioFrameClassification.from_pretrained(
            model_path, local_files_only=True, dtype=torch.float32).eval()
        self.reset()

    def reset(self):
        self.cache = None
        self.buffer = np.empty(0, np.float32)
        self.base = self.mel = 0

    def feed(self, pcm, reset=False):
        if reset:
            self.reset()
        if not pcm or len(pcm) % 2 or len(pcm) > 32000:
            raise ValueError('Expected up to one second of PCM16 mono')
        self.buffer = np.concatenate((self.buffer, np.frombuffer(pcm, '<i2').astype(np.float32) / 32768))
        p, chunks = self.processor, []
        while True:
            first = self.mel == 0
            start = 0 if first else p.audio_chunk_start(self.mel)
            length = p.num_samples_first_audio_chunk if first else p.num_samples_per_audio_chunk
            offset = start - self.base
            if offset < 0:
                raise ValueError('Lost processor overlap')
            if offset + length > len(self.buffer):
                break
            inputs = p(self.buffer[offset:offset+length], sampling_rate=16000,
                       is_streaming=True, is_first_audio_chunk=first, return_tensors='pt')
            with self.torch.inference_mode():
                out = self.model(**inputs, speaker_cache=self.cache)
            self.cache = out.speaker_cache
            probs = out.logits[0].sigmoid().cpu().numpy()
            if probs.shape != (p.num_mel_frames_per_step, 8) or not np.isfinite(probs).all():
                raise ValueError('Unexpected model output')
            t = self.mel * .01
            spans = []
            for speaker in range(8):
                active = probs[:, speaker] > .5
                changes = np.diff(np.r_[False, active, False].astype(int))
                for lo, hi in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1), strict=True):
                    spans.append([speaker, t+int(lo)*.01, t+int(hi)*.01,
                                  float(probs[lo:hi, speaker].mean())])
            chunks.append({'start': t, 'end': t+len(probs)*.01, 'spans': spans})
            self.mel += p.num_mel_frames_per_step
            keep = p.audio_chunk_start(self.mel)
            self.buffer = self.buffer[keep-self.base:].copy()
            self.base = keep
        return {'chunks': chunks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    args = parser.parse_args()
    # Dependency progress/logging must never corrupt the private JSON protocol.
    with contextlib.redirect_stdout(sys.stderr):
        stream = Stream(args.model)
    print(json.dumps({'ready': True}), flush=True)
    while line := sys.stdin.buffer.readline(65537):
        if len(line) > 65536:
            raise ValueError('Oversized audio request')
        request = json.loads(line)
        with contextlib.redirect_stdout(sys.stderr):
            result = stream.feed(base64.b64decode(request['pcm'], validate=True), request['reset'])
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
