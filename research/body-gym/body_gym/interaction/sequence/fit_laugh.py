"""Fit a detector to human annotations. Freeze training and evaluate continuously by meeting."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import wavfile

if __package__:
    from .laugh import HISTORY, HOP, Laugh, mel
else:
    from laugh import HISTORY, HOP, Laugh, mel


def files(path, split=None):
    rows = json.loads((path / "ami-laughter.json").read_bytes())["meetings"]
    return [r for r in rows if split is None or r["split"] == split]


def prepare(task):
    path, r = task
    sr, pcm = wavfile.read(path / Path(r["url"]).name)
    assert sr == 16000
    x = pcm.astype(np.float32) / 32768
    step = HOP * 4096
    arr = []
    for i in range(0, len(x), step):
        frames = mel(x[max(0, i - HOP) : i + step])
        arr.append(frames[int(i != 0) :])
    xx = np.concatenate(arr)
    assert len(xx) == len(pcm) // HOP
    yy = np.zeros(len(xx), np.float32)
    for a, b in r["intervals"]:
        yy[max(0, round(50 * a)) : round(50 * b)] = 1
    # The target is laughter in the last 200 ms, with at least 100 ms of evidence.
    y = (np.convolve(yy, np.ones(10), "full")[: len(yy)] >= 5).astype(np.float32)
    np.savez(path / (r["name"] + ".npz"), x=xx, y=y)
    return r["name"], len(xx), int(y.sum())


def load(path, split, device):
    x, y, where = [], [], []
    start = 0
    for row in files(path, split):
        with np.load(path / (row["name"] + ".npz")) as d:
            x.append(d["x"])
            y.append(d["y"])
        where.append((row, start, start + len(x[-1])))
        start = where[-1][-1]
    i = np.concatenate(
        [
            np.arange(a + HISTORY - 1, b, 1 if split == "train" else 5)
            for _, a, b in where
        ]
    )
    return (
        torch.from_numpy(np.concatenate(x)).to(device),
        torch.from_numpy(np.concatenate(y)).to(device),
        torch.from_numpy(i).to(device),
        where,
    )


def at(ix):
    return ix[:, None] + torch.arange(1 - HISTORY, 1, device=ix.device)


def augment(x):
    n, t, f = x.shape

    def rand():
        return torch.rand(n, 1, 1, device=x.device)

    k = torch.arange(f, device=x.device)
    gain = (rand() - 0.5) * 1.3
    color = (rand() - 0.5) * (k / f - 0.5) * 1.4
    z = x + gain + color
    shift = (rand() * 7).long() - 3
    z = z.gather(2, (k + shift).clamp(0, f - 1).expand(n, t, f))
    z = z.masked_fill(abs(k - rand() * f) < rand() * 3, 0.0)
    return z + rand() * 0.13 * torch.randn_like(z)


@torch.inference_mode()
def predict(net, table):
    x, y, ix, _ = table
    net.eval()
    pred = torch.cat([net(x[at(k)])[:, -1] for k in ix.split(512)])
    return pred.sigmoid().cpu().numpy(), y[ix].cpu().numpy()


def average_precision(p, y):
    hits = y[np.argsort(-p, kind="stable")]
    precision = hits.cumsum() / (np.arange(len(y)) + 1)
    return float((hits * precision).sum() / max(1, hits.sum()))


def run(args):
    path = args.root
    if args.mode == "prepare":
        with ProcessPoolExecutor(max_workers=6) as pool:
            for result in pool.map(prepare, [(path, r) for r in files(path)]):
                print(result, flush=True)
        return
    device = "cuda"
    train = load(path, "train", device)
    dev = load(path, "dev", device)
    x, y, ix, _ = train
    pos = ix[y[ix] > 0]
    start = time.monotonic()
    for seed in args.seeds:
        torch.manual_seed(seed)
        out = args.out / f"{args.mode}-{seed}"
        out.mkdir(exist_ok=True, parents=True)
        model = Laugh(args.mode).to(device)
        opt = torch.optim.AdamW(
            model.parameters(), lr=0.002, weight_decay=0.03, fused=True
        )
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            opt, 0.002, epochs=args.epochs, steps_per_epoch=args.steps, pct_start=0.12
        )
        best = -1
        curve = []
        for e in range(args.epochs):
            model.train()
            for _ in range(args.steps):
                i = torch.cat(
                    [
                        k[torch.randint(len(k), (n,), device=device)]
                        for k, n in [(pos, 64), (ix, 192)]
                    ]
                )
                w = at(i)
                z = augment(x[w])
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p = model(z)
                    loss = F.binary_cross_entropy_with_logits(p[:, -40:], y[w][:, -40:])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
                schedule.step()
            p, truth = predict(model, dev)
            score = average_precision(p, truth)
            if score > best:
                torch.save(
                    dict(kind=args.mode, state=model.state_dict()), out / "model.pt"
                )
                best = score
            curve.append(
                dict(epoch=e + 1, dev_ap=score, seconds=time.monotonic() - start)
            )
            print(seed, curve[-1], flush=True)
            (out / "curve.json").write_text(json.dumps(curve, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=("prepare", "conv", "dense"))
    p.add_argument("--out", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[731, 937, 1061])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--steps", type=int, default=180)
    run(p.parse_args())
