"""Causal Mimi feature extraction, independent channels with 8 s of left context."""

import argparse
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import firwin, upfirdn

REVISION = "89091b3e466eb6a9d11e537bf26b144f194978f7"
TICK = 1600
CHUNK = 80
MIMI_RATE = 24000
HOP = 960


def convert(wav):
    """3:2 sample rate conversion without compensating the FIR group delay."""
    if wav.ndim != 2 or wav.shape[1] != 2 or len(wav) % 2:
        raise ValueError("Expected an even number of stereo samples")
    taps = firwin(61, 1 / 3, window=("kaiser", 5.0)) * 3.0
    x = upfirdn(taps, wav, up=3, down=2, axis=0)
    return x[: len(wav) * 3 // 2].astype(np.float32)


def align(n):
    return (np.arange(1, n + 1) * 2400) // HOP - 1


@torch.inference_mode()
def encode(net, pcm, device="cuda"):
    wave = torch.from_numpy(pcm).to(device).unsqueeze(1)
    raw = net.encoder_seanet(wave).transpose(1, 2)
    states = net.encoder_transformer(raw, use_cache=False).last_hidden_state
    out = torch.cat((raw, states), dim=-1)
    if not torch.isfinite(out).all():
        raise ValueError("Nonfinite Mimi features")
    return out.cpu().numpy()


def check(net):
    rng = np.random.default_rng(731)
    x = rng.normal(0, 0.13, (2 * CHUNK * TICK, 2)).astype(np.float32)
    rows = []
    base = convert(x)
    reference = encode(net, base.T.copy())
    for k in (1, 2, 7, 39, 80, 137, 159):
        sample = x.copy()
        sample[k * TICK :] = rng.standard_normal(sample[k * TICK :].shape)
        altered = convert(sample)
        assert np.array_equal(base[: k * 2400], altered[: k * 2400])
        before = align(k)[-1] + 1
        changed = encode(net, altered.T.copy())
        error = float(abs(changed[:, :before] - reference[:, :before]).max())
        after = float(abs(changed[:, before:] - reference[:, before:]).max())
        if error > 1e-4 or after < 0.01:
            raise ValueError(f"Future perturbation invalid at {k}: {error} / {after}")
        rows.append(dict(tick=k, error=error, future_change=after))
    return rows


def audio(row):
    if row["source"] == "ami":
        channels = [
            wavfile.read(Path("ami") / Path(p["url"]).name)[1] for p in row["files"]
        ]
        waves = np.stack([x[: round(16000 * row["seconds"])] for x in channels])
        return np.column_stack((waves[0], np.rint(waves[1:].mean(0)).astype(np.int16)))
    if __package__:
        from ..prepare_audio import detect
    else:
        from prepare_audio import detect
    return detect(row)[0]


def extract(net, x, n):
    width = CHUNK * 2400
    count = math.ceil(n / CHUNK)
    samples = convert(x[: n * TICK].astype(np.float32) / 32768)
    padded = np.pad(samples, ((width, count * width - len(samples)), (0, 0)))
    batch = np.lib.stride_tricks.sliding_window_view(padded, 2 * width, axis=0)[::width]
    frames = align(CHUNK) + width // HOP
    results = []
    for q in range(0, len(batch), 8):
        piece = batch[q : q + 8].copy().reshape(-1, 2 * width)
        y = (
            encode(net, piece)[:, frames, :]
            .reshape(-1, 2, CHUNK, 1024)
            .transpose(0, 2, 1, 3)
        )
        results.append(y.reshape(-1, 2, 1024).astype(np.float16))
    z = np.concatenate(results)[:n]
    if not np.isfinite(z).all() or len(z) != n:
        raise ValueError("Bad frame alignment")
    return z


def run(args):
    from transformers import MimiModel

    net = (
        MimiModel.from_pretrained(
            "mimi", local_files_only=True, attn_implementation="sdpa"
        )
        .eval()
        .encoder.cuda()
    )
    assert net.config.use_causal_conv and net.config.sampling_rate == MIMI_RATE
    folder = Path("coded")
    folder.mkdir(exist_ok=True)
    if args.check:
        rows = check(net)
        print(rows, flush=True)
        (args.out / "prefix.json").write_text(json.dumps(rows, indent=2))
        return
    if not (args.out / "prefix.json").is_file():
        raise ValueError("Run prefix check first")
    entries = json.loads(Path("splits.json").read_bytes()) + json.loads(
        (args.out.parent / "ami.json").read_bytes()
    )
    start = monotonic()
    for row in entries[args.rank :: args.jobs]:
        name = row["key"]
        path = folder / (name + ".npy")
        if path.exists():
            continue
        n = len(np.load(Path("matrix") / (name + ".npz"))["x"])
        x = audio(row)
        result = extract(net, x, n)
        np.save(path, result)
        print(name, n, round(monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--jobs", type=int, default=4)
    run(p.parse_args())
