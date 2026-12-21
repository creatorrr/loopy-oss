"""Fit on the archived training set, with model and epoch selection on development only."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce

if __package__:
    from .forecast import HISTORY, KINDS, Projection
else:
    from forecast import HISTORY, KINDS, Projection


def dataset(entries, device):
    data = {k: [] for k in ("x", "y", "energy")}
    indices = {}
    record = []
    shift = 0
    for r in entries:
        with np.load("matrix/" + r["key"] + ".npz") as file:
            n = len(file["x"])
            for key, lst in data.items():
                lst.append(file[key].astype(np.float32))
        # Identical role and time order to the original evaluation.
        start = shift + HISTORY - 1
        i = np.arange(start, shift + n)
        indices.setdefault(r["split"], []).extend([2 * i, 2 * i + 1])
        record.append(
            dict(key=r["key"], source=r["source"], begin=start, end=shift + n)
        )
        shift += n
    a = {k: torch.from_numpy(np.concatenate(v)).to(device) for k, v in data.items()}
    ix = {k: torch.from_numpy(np.concatenate(v)).to(device) for k, v in indices.items()}
    return a, ix, record


def control(data, indices, kind):
    frac = data["x"][:, :, :5].mean(-1) if kind == "webrtc" else data["energy"]
    count = (frac * 5).round().long()
    state = (count * 6 + count.flip(1)).flatten()
    examples = state[indices]
    y = data["y"].flatten(0, 1)[indices].flatten(1)
    denom = torch.bincount(examples, minlength=36)
    num = y.new_zeros(36, y.shape[-1]).index_add_(0, examples, y)
    return state, torch.logit((num + 0.5) / (denom[:, None] + 1)).reshape(36, 4, 6)


def predict(model, data, ii):
    cols = ii[:, None] // 2 + torch.arange(1 - HISTORY, 1, device=ii.device)
    x = data["x"][cols]
    out = model(x)[:, -1]
    return out[torch.arange(len(ii), device=ii.device), ii % 2]


@torch.inference_mode()
def evaluate(model, data, ix):
    model.eval()
    costs = []
    for ii in ix[::10].split(512):
        p = predict(model, data, ii)
        truth = data["y"].flatten(0, 1)[ii]
        costs.append(bce(p, truth, reduction="none"))
    score = torch.cat(costs).mean(0)
    return score[:, :2].mean().item()


def train(args, data, ix, seed, factory=Projection, sampler=None, *, auxiliary=None):
    torch.manual_seed(seed)
    path = args.out / f"{args.kind}-{seed}"
    path.mkdir(parents=True, exist_ok=True)
    net = factory(args.kind).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.02, fused=True)
    lr = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.001, epochs=args.epochs, steps_per_epoch=args.steps, pct_start=0.12
    )
    start = time.monotonic()
    history = []
    best = 1e6
    weights = torch.tensor([1.0, 1.0, 0.2, 0.1, 0.25, 0.12], device="cuda")
    # Draw one view of each timestamp, supervise both roles.
    train_ix = ix["train"][ix["train"] % 2 == 0] // 2
    for e in range(1, args.epochs + 1):
        net.train()
        values = []
        for _ in range(args.steps):
            endpoint = (
                train_ix[torch.randint(len(train_ix), (args.batch,), device="cuda")]
                if sampler is None
                else sampler(e, train_ix, args.batch)
            )
            cols = endpoint[:, None] + torch.arange(1 - HISTORY, 1, device="cuda")
            x = data["x"][cols]
            y = data["y"][cols[:, 19::3]]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if auxiliary is None:
                    outputs, penalty = net(x), 0.0
                else:
                    outputs, penalty = auxiliary(net, x, cols)
                logits = outputs[:, 19::3]
                z = (bce(logits, y, reduction="none") * weights).mean() + penalty
            z.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
            lr.step()
            values.append(z.detach())
        dev = evaluate(net, data, ix["dev"])
        history.append(dict(epoch=e, dev=dev, loss=torch.stack(values).mean().item()))
        if dev < best:
            best = dev
            torch.save(
                dict(
                    model=net.state_dict(), seed=seed, kind=args.kind, epoch=e, dev=dev
                ),
                path / "model.pt",
            )
        print(
            args.kind,
            seed,
            e,
            round(time.monotonic() - start, 1),
            round(dev, 6),
            round(best, 6),
            flush=True,
        )
        (path / "curve.json").write_text(json.dumps(history, indent=2))
    result = dict(kind=args.kind, seed=seed, dev=best)
    (path / "selection.json").write_text(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=KINDS)
    p.add_argument("out", type=Path)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--seeds", type=int, nargs="+", default=[731, 937, 1061])
    args = p.parse_args()
    torch.set_float32_matmul_precision("high")
    entries = [
        r for r in json.loads(Path("splits.json").read_text()) if r["split"] != "test"
    ]
    data, ix, _ = dataset(entries, "cuda")
    for seed in args.seeds:
        train(args, data, ix, seed)


if __name__ == "__main__":
    main()
