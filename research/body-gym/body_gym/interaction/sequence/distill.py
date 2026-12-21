"""Distill trailing-window evidence into the small causal laughter network.

Train the same student with and without soft supervision. No teacher, meeting
labels or elapsed clip positions are available to the student at inference.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from .audit import data
    from .fit_laugh import at, augment, average_precision
    from .laugh import HISTORY, Laugh, mel
else:
    from audit import data
    from fit_laugh import at, augment, average_precision
    from laugh import HISTORY, Laugh, mel


def corpus(ami, folder, split):
    from scipy.io import wavfile

    spectra = []
    ii = []
    true = []
    soft = []
    ambiguous = []
    offset = 0
    for r, t, z in data(folder, split):
        path = ami / (r["name"] + ".npz")
        if path.exists():
            x = np.load(path)["x"]
        else:
            fs, x = wavfile.read(ami / Path(r["url"]).name)
            assert fs == 16000
            x = x.astype(np.float32) / 32768
            step = 320 * 4096
            x = np.concatenate(
                [
                    mel(x[max(0, i - 320) : i + step])[int(i > 0) :]
                    for i in range(0, len(x), step)
                ]
            )
        x = np.pad(
            x, ((HISTORY - 1, 0), (0, 0)), constant_values=float((np.log(1e-8) + 7) / 4)
        )
        indices = offset + HISTORY - 2 + np.rint(t * 50).astype(int)
        ii.append(indices)
        spectra.append(x)
        offset += len(x)
        flag = np.zeros(len(t), bool)
        skip = flag.copy()
        for a, b in r["intervals"]:
            flag |= (t >= a + 0.12) & (t <= b + 0.14)
        for q in r["points"]:
            skip |= abs(t - q) <= 0.6
        true.append(flag.astype(np.float32))
        ambiguous.append(skip & ~flag)
        soft.append(0.5 * z[:, 6:9].mean(1) + 0.5 * z[:, 12:15].mean(1))
    return [
        torch.from_numpy(np.concatenate(views)).cuda()
        for views in (spectra, ii, true, soft, ambiguous)
    ]


@torch.inference_mode()
def predict(net, corpus):
    x, ix, *_ = corpus
    net.eval()
    return (
        torch.cat([net(x[at(k)])[:, -1] for k in ix.split(512)]).sigmoid().cpu().numpy()
    )


def train(args):
    out = args.out
    train = corpus(args.root, out / "evidence", "train")
    dev = corpus(args.root, out / "evidence", "dev")
    x, ix, true, soft, skip = train
    pos = torch.nonzero(true > 0, as_tuple=True)[0]
    all_ix = torch.nonzero(~skip, as_tuple=True)[0]
    for ratio in args.ratio:
        target = (1 - ratio) * true + ratio * soft
        for seed in args.seed:
            torch.manual_seed(seed)
            path = out / "student" / f"{args.kind}-{ratio}-{seed}"
            path.mkdir(exist_ok=True, parents=True)
            net = Laugh(args.kind).cuda()
            opt = torch.optim.AdamW(
                net.parameters(), lr=0.002, weight_decay=0.03, fused=True
            )
            cycle = torch.optim.lr_scheduler.OneCycleLR(
                opt,
                0.002,
                epochs=args.epochs,
                steps_per_epoch=args.steps,
                pct_start=0.12,
            )
            best = -1
            curve = []
            start = time.monotonic()
            for epoch in range(args.epochs):
                net.train()
                for _ in range(args.steps):
                    batch = torch.cat(
                        [
                            a[torch.randint(len(a), (n,), device="cuda")]
                            for n, a in ((40, pos), (152, all_ix))
                        ]
                    )
                    features = augment(x[at(ix[batch])])
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = net(features)[:, -1]
                        loss = F.binary_cross_entropy_with_logits(logits, target[batch])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                    cycle.step()
                p = predict(net, dev)
                ap = average_precision(p, dev[2].cpu().numpy())
                curve.append(
                    dict(epoch=epoch + 1, ap=ap, seconds=time.monotonic() - start)
                )
                if ap > best:
                    best = ap
                    torch.save(
                        dict(kind=args.kind, state=net.state_dict()), path / "model.pt"
                    )
                    np.save(path / "dev.npy", p)
                (path / "curve.json").write_text(json.dumps(curve, indent=2))
                print(
                    path.name,
                    epoch + 1,
                    round(ap, 4),
                    round(best, 4),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("kind", choices=["dense", "conv"])
    p.add_argument("--ratio", type=float, nargs="+", default=[0.0, 0.55, 1.0])
    p.add_argument("--seed", type=int, nargs="+", default=[731, 937])
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--steps", type=int, default=140)
    train(p.parse_args())
