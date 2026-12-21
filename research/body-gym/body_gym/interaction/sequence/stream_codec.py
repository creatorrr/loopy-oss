"""Replicate the offline Mimi grid with two staggered causal caches, evaluated on CPU."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .codec import CHUNK, HOP, TICK, align, convert, encode
from .fit_codec import factory
from .frontend import Streaming

WIDTH = 2400 * CHUNK


class RateConverter:
    """Preserve the 20-sample FIR history across 16 kHz blocks."""

    def __init__(self):
        self.past = np.zeros((20, 2), np.float32)

    def push(self, x):
        values = np.concatenate([self.past, x])
        y = convert(values)
        self.past = values[-20:].copy()
        return y[30:]


class State:
    def __init__(self):
        self.kv = self.padding = None

    def run(self, model, x):
        # The model's downsampler also consumes two full 40 ms steps.
        if x.shape[-1] % (2 * HOP):
            raise ValueError("Use multiples of 80 ms for Mimi streaming")
        y = model(
            x, past_key_values=self.kv, padding_cache=self.padding, use_streaming=True
        )
        self.kv = y.past_key_values
        self.padding = y.padding_cache


class Aligned:
    """Two concurrent streams. Each block of 8 s gets its own 8 s of left context."""

    @torch.inference_mode()
    def __init__(self, net):
        self.net = net
        self.converter = RateConverter()
        self.current = State()
        self.current.run(net, torch.zeros(2, 1, WIDTH))
        self.future = State()
        self.position = 0
        self.tick = 0

    @torch.inference_mode()
    def push(self, x):
        if len(x) % 1280:
            raise ValueError("Expected multiples of 80 ms per call")
        y = self.converter.push(x)
        begin = self.position
        end = begin + len(y)
        frames = []

        def capture(_module, _args, result):
            frames.append(result.last_hidden_state)

        def play(block):
            z = torch.from_numpy(block.T.copy()).unsqueeze(1)
            handle = self.net.encoder_transformer.register_forward_hook(capture)
            try:
                self.current.run(self.net, z)
            finally:
                handle.remove()
            self.future.run(self.net, z)

        while len(y):
            n = min(len(y), WIDTH - self.position % WIDTH)
            play(y[:n])
            self.position += n
            if self.position % WIDTH == 0:
                self.current = self.future
                self.future = State()
            y = y[n:]
        if not frames:
            return np.empty((0, 2, 512), np.float32)
        signal = torch.cat(frames, dim=1)
        idx = np.arange(self.tick + 1, end // 2400 + 1) * 2400 // HOP - 1 - begin // HOP
        self.tick = end // 2400
        if len(idx) and idx[0] < 0:
            # An odd 100 ms endpoint can share a last code with the previous call.
            signal = torch.cat((self.last, signal), dim=1)
            idx += 1
        self.last = signal[:, -1:].clone()
        return signal[:, idx, :].transpose(0, 1).cpu().numpy()


@torch.inference_mode()
def reference(net, x):
    n = len(x) // TICK
    pcm = convert(x)
    size = (len(pcm) + WIDTH - 1) // WIDTH
    pcm = np.pad(pcm, ((WIDTH, size * WIDTH - len(pcm)), (0, 0)))
    outputs = []
    for i in range(size):
        samples = pcm[i * WIDTH : (i + 2) * WIDTH].T.copy()
        z = encode(net, samples, "cpu")[:, align(CHUNK) + WIDTH // HOP, 512:]
        outputs.append(z.transpose(1, 0, 2))
    return np.vstack(outputs)[:n]


def stats(x):
    return {
        k: round(float(v), 5)
        for k, v in zip(
            ("p50", "p95", "p99", "max"),
            np.percentile(x, [50, 95, 99, 100]),
            strict=True,
        )
    }


@torch.inference_mode()
def run(args):
    from transformers import MimiModel

    torch.set_num_threads(args.threads)
    root = args.root
    net = (
        MimiModel.from_pretrained(
            str(root / "mimi"), local_files_only=True, attn_implementation="sdpa"
        )
        .eval()
        .encoder
    )
    obj = torch.load(
        root / "gpu/expanded/mimi.pt", map_location="cpu", weights_only=True
    )
    if obj["kind"] not in ("context", "mimi-adapt", "mimi-mix"):
        raise ValueError("Expected contextual model")
    model = factory("context")
    model.load_state_dict(obj["model"])
    model.eval()
    # Jointly exercise silence, independent speech, periodic noise and 8 s rollovers.
    rng = np.random.default_rng(731)
    samples = np.arange(args.blocks * 3840)
    x = rng.normal(0, 0.03, (len(samples), 2)) * np.cos(
        samples[:, None] * [0.0006, 0.001]
    )
    x += np.sin(samples[:, None] * [0.06, 0.11]) * 0.03
    x[(samples // 18000) % 3 == 1, 0] = 0
    x[(samples // 22000) % 4 == 2, 1] = 0
    x = x.astype(np.float32)
    expect = reference(net, x)
    start = perf_counter()
    codec = Aligned(net)
    init = 1000 * (perf_counter() - start)
    front = Streaming()
    history = np.empty((0, 2, 113 + 1024), np.float32)
    latencies = []
    z = []
    scores = []
    times = []
    for tick in range(args.blocks):
        piece = x[tick * 3840 : (tick + 1) * 3840]
        start = perf_counter()
        raw = front.push(piece)
        encoded = codec.push(piece)
        if len(raw) != len(encoded):
            raise ValueError("Clock mismatch")
        history = np.concatenate(
            [history, np.concatenate([raw, np.zeros_like(encoded), encoded], -1)]
        )[-80:]
        prob = model(torch.from_numpy(history)[None])[0, -1].sigmoid().numpy()
        latencies.append(1000 * (perf_counter() - start))
        z.extend(encoded)
        scores.append(prob)
        times.append(len(z))
    gap = np.abs(np.stack(z) - expect)
    reference_features = Streaming().push(x)
    # Match the fp16 archival quantization in the offline comparison.
    shadow = np.concatenate(
        [
            reference_features,
            np.zeros_like(expect),
            expect.astype(np.float16).astype(np.float32),
        ],
        -1,
    )
    gold = [
        model(torch.from_numpy(shadow[max(i - 80, 0) : i])[None])[0, -1]
        .sigmoid()
        .numpy()
        for i in times
    ]
    difference = np.abs(np.stack(scores) - np.stack(gold))
    result = dict(
        threads=args.threads,
        blocks=args.blocks,
        warmup=8,
        init_ms=init,
        timing_ms=stats(latencies[8:]),
        feature_abs=stats(gap),
        probability_abs=stats(difference),
        max_frame=int(np.argmax(gap.max(axis=(1, 2)))),
        last_frame=int(times[-1]),
        equivalent=bool(np.max(difference) < 0.001),
        measurements=latencies,
    )
    (root / f"stream-{args.threads}.json").write_text(json.dumps(result, indent=2))
    print({k: v for k, v in result.items() if k != "measurements"})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--blocks", type=int, default=112)
    run(p.parse_args())
