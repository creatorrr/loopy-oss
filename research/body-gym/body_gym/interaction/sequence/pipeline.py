"""Finite Mac benchmark. A delayed context must never stall a speech decision."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from time import perf_counter

import numpy as np
import torch

from .fit_codec import factory
from .forecast import HISTORY, Projection
from .frontend import DIM, Streaming
from .lagged import KINDS
from .stream_codec import Aligned, reference, stats


def window(raw, encoded, lag):
    """Return None if even one required row has not arrived, never use future rows."""
    if lag not in (1, 2):
        raise ValueError("Expected one or two delayed context steps")
    start = max(0, len(raw) - HISTORY)
    n = len(raw) - start
    x = np.zeros((n, 2, DIM + 1024), np.float32)
    x[:, :, :DIM] = raw[start:]
    a = max(start - lag, 0)
    b = max(len(raw) - lag, 0)
    if b > len(encoded):
        return None
    if b > a:
        x[-(b - a) :, :, -512:] = encoded[a:b]
    return x


@torch.inference_mode()
def infer(features, context, lag, forecast, fallback):
    x = window(features, context, lag)
    active = fallback if x is None else forecast
    z = features[-HISTORY:] if x is None else x
    return active(torch.from_numpy(z)[None])[0, -1].sigmoid().numpy(), x is None


def block(codec, samples):
    start = perf_counter()
    x = codec.push(samples)
    done = perf_counter()
    return x, start, done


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
    state = torch.load(
        root / "gpu/expanded/lagged/selected.pt", map_location="cpu", weights_only=True
    )
    lag = KINDS[state["kind"]][0]
    head = factory("context").eval()
    head.load_state_dict(state["model"])
    small = Projection.load(root / "gpu/expanded/distillation/selected.pt")
    rng = np.random.default_rng(731)
    t = np.arange(args.blocks * 3840)[:, None]
    x = rng.standard_normal((len(t), 2)).astype(np.float32) * 0.021
    x += np.sin(t * [0.04, 0.08]) * 0.035
    x[(t[:, 0] // 14800) % 3 == 1, 0] = 0
    x[(t[:, 0] // 21000) % 4 == 2, 1] = 0
    expected = reference(net, x).astype(np.float16).astype(np.float32)
    raw = Streaming().push(x)
    head(torch.zeros(1, 80, 2, DIM + 1024))
    small(torch.zeros(1, 80, 2, DIM))
    codec = Aligned(net)
    front = Streaming()
    features = np.empty((0, 2, DIM), np.float32)
    slow = np.empty((0, 2, 512), np.float32)
    waiting = []
    decisions = []
    jobs = []
    ticks = []
    pacing = Event()
    with ThreadPoolExecutor(max_workers=1) as worker:
        worker.submit(perf_counter).result()
        start = perf_counter()
        for i, segment in enumerate(np.split(x, args.blocks * 3), 1):
            # The caller releases precisely 80 ms of fresh samples per callback.
            nominal = start + i * 0.080
            pacing.wait(max(0.0, nominal - perf_counter()))
            released = perf_counter()
            if len(waiting) >= 4 and not waiting[0].done():
                raise RuntimeError(
                    "Encoder unable to keep pace with the bounded input queue"
                )
            waiting.append(worker.submit(block, codec, segment))
            if i % 3:
                continue
            while waiting and waiting[0].done():
                z, begin, finish = waiting.pop(0).result()
                jobs.append((finish - begin) * 1000)
                slow = np.concatenate([slow, z])
            features = np.concatenate(
                [features, front.push(x[(i - 3) * 1280 : i * 1280])]
            )
            p, missed = infer(features, slow, lag, head, small)
            end = perf_counter()
            ticks.append(
                dict(
                    block=i // 3,
                    frames=len(features),
                    ready=len(slow),
                    fallback=missed,
                    dispatch_ms=(released - nominal) * 1000,
                    infer_ms=(end - released) * 1000,
                    end_to_end_ms=(end - nominal) * 1000,
                )
            )
            decisions.append(p)
        for pending in waiting:
            z, begin, finish = pending.result()
            jobs.append((finish - begin) * 1000)
            slow = np.concatenate([slow, z])
    np.testing.assert_array_equal(raw, features)
    if slow.shape != expected.shape:
        raise ValueError("Mismatched encoder clock")
    # Compare the actual computation with an independently delayed offline row grid.
    target = np.zeros((len(raw), 2, DIM + 1024), np.float32)
    target[:, :, :DIM] = raw
    target[lag:, :, -512:] = expected[:-lag]
    for tick, value in zip(ticks, decisions, strict=True):
        n = tick["frames"]
        branch = small if tick["fallback"] else head
        matrix = raw if tick["fallback"] else target
        v = torch.from_numpy(matrix[max(0, n - HISTORY) : n])[None]
        truth = branch(v)[0, -1].sigmoid().numpy()
        tick["max_error"] = float(abs(truth - value).max())
    # Exercise exactly one deliberately missing context row.
    _, fell_back = infer(raw, slow[: len(raw) - lag - 1], lag, head, small)
    info = dict(
        model=state["kind"],
        seed=state["seed"],
        lag_ms=lag * 100,
        forced_gap_fallback=fell_back,
        thread_count=args.threads,
        decisions=len(ticks),
        misses=sum(t["fallback"] for t in ticks),
        encoder_80ms=stats(jobs),
        max_probability_error=max(t["max_error"] for t in ticks),
        timing={
            k: stats([t[k] for t in ticks])
            for k in ("dispatch_ms", "infer_ms", "end_to_end_ms")
        },
    )
    (root / f"pipeline-{args.tag}.json").write_text(
        json.dumps(dict(info, jobs=jobs, measurements=ticks), indent=2, allow_nan=False)
    )
    print(info, flush=True)
    if not fell_back or info["max_probability_error"] > 0.001:
        raise ValueError("Failed pipeline equivalence")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--blocks", type=int, default=128)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--tag", default="isolated")
    run(p.parse_args())
