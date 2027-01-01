"""CPU-only WeSpeaker embedding worker; pinned weights, no microphone or network."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from loopy.perception.voice import MODEL_FILE, MODEL_SHA, unit  # noqa: E402


class Encoder:
    def __init__(self, model):
        import kaldi_native_fbank as knf
        import onnxruntime as ort
        path = Path(model) / MODEL_FILE
        if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA:
            raise ValueError('Speaker model hash mismatch')
        self.knf = knf
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
        self.input = self.session.get_inputs()[0].name

    def embed(self, pcm):
        if len(pcm) % 2 or not .3*32000 <= len(pcm) <= 10*32000:
            raise ValueError('Use 0.3 to 10 seconds of 16 kHz mono PCM16')
        samples = np.frombuffer(pcm, '<i2').astype(np.float32)
        # These are quality gates, not a speech detector. Live speech comes from Nemotron.
        if np.sqrt(np.mean(samples**2)) < 65 or np.mean(np.abs(samples) >= 32700) > .01:
            return None
        options = self.knf.FbankOptions()
        options.frame_opts.samp_freq = 16000
        options.frame_opts.frame_length_ms = 25
        options.frame_opts.frame_shift_ms = 10
        options.frame_opts.dither = 0
        options.frame_opts.window_type = 'hamming'
        options.frame_opts.snip_edges = True
        options.mel_opts.num_bins = 80
        options.mel_opts.low_freq = 20
        bank = self.knf.OnlineFbank(options)
        bank.accept_waveform(16000, samples.tolist())
        bank.input_finished()
        features = np.stack([bank.get_frame(i) for i in range(bank.num_frames_ready)])
        features -= features.mean(axis=0, keepdims=True)
        vector = self.session.run(None, {self.input: features[None].astype(np.float32)})[0].reshape(-1)
        return unit(vector)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    args = parser.parse_args()
    encoder = Encoder(args.model)
    print(json.dumps({'ready': True, 'model_sha256': MODEL_SHA}), flush=True)
    while line := sys.stdin.buffer.readline(450001):
        if len(line) > 450000:
            raise ValueError('Oversized voice request')
        vector = encoder.embed(base64.b64decode(json.loads(line)['pcm'], validate=True))
        print(json.dumps({'embedding': vector.tolist() if vector is not None else None}, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
