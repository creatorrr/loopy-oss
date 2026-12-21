"""Reproducible next-activity prediction and VAD-only calibration baseline."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as loss

if __package__:
    from .timing import Timing
else:
    from timing import Timing


def corpus(root, device):
    tiles = []
    ids = {split: [] for split in ("train", "dev", "test")}
    offset = 0
    for entry in json.loads((root / "splits.json").read_bytes()):
        both = np.load(root / "features" / (entry["key"] + ".npy"))
        for view in both:
            tiles.append(view)
            # End indices never cross conversation or role boundaries.
            ids[entry["split"]].extend(range(offset + 79, offset + len(view)))
            offset += len(view)
    return torch.as_tensor(np.vstack(tiles), device=device), {
        k: torch.tensor(v, device=device) for k, v in ids.items()
    }


def table(data, train):
    # VAD-only calibration by present fraction of 20ms subframes over threshold.
    code = (data[:, 28:30] * 5).round().long()
    state = code[:, 0] * 6 + code[:, 1]
    counts = torch.bincount(state[train], minlength=36)
    active = torch.zeros(36, 24, device=data.device).index_add_(
        0, state[train], data[train, 30:]
    )
    return state, torch.logit((active + 0.5) / (counts[:, None] + 1))


@torch.inference_mode()
def metrics(net, data, ix, base, step=5):
    net.eval()
    out = []
    ix = ix[::step]
    for i in ix.split(512):
        x = data[i[:, None] + torch.arange(-79, 1, device=i.device), :30]
        logits = net(x)[:, -1]
        truth = data[i, 30:].reshape(-1, 4, 6)
        ref = base[1][base[0][i]].reshape_as(truth)
        out.append(
            torch.stack(
                [loss(z, truth, reduction="none").sum(0) for z in (ref, logits)]
            )
        )
    scores = torch.stack(out).sum(0) / len(ix)
    return dict(
        n=len(ix),
        vad=scores[0].tolist(),
        model=scores[1].tolist(),
        primary=scores[:, :, :2].mean((1, 2)).tolist(),
        all_tasks=scores.mean((1, 2)).tolist(),
    )


def fit(args, data, ids, base, seed):
    torch.manual_seed(seed)
    start = time.monotonic()
    path = args.out / f"{args.kind}-{seed}"
    path.mkdir(parents=True, exist_ok=True)
    net = Timing(args.kind).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0007, weight_decay=0.02, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.0007, epochs=args.epochs, steps_per_epoch=args.steps, pct_start=0.12
    )
    best = float("inf")
    curve = []
    for epoch in range(args.epochs):
        net.train()
        costs = []
        for _ in range(args.steps):
            ix = ids["train"][torch.randint(len(ids["train"]), (192,), device="cuda")]
            batch = data[ix[:, None] + torch.arange(-79, 1, device="cuda")]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(batch[:, :, :30])
                cost = loss(
                    logits[:, 39::5], batch[:, 39::5, 30:].reshape(192, -1, 4, 6)
                )
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            costs.append(cost.detach())
        dev = metrics(net, data, ids["dev"], base, 10)
        score = dev["primary"][1]
        curve.append(
            dict(
                epoch=epoch + 1, train=torch.stack(costs).mean().item(), development=dev
            )
        )
        if score < best:
            best = score
            torch.save(
                dict(
                    kind=args.kind, seed=seed, model=net.state_dict(), epoch=epoch + 1
                ),
                path / "timing.pt",
            )
        print(
            args.kind,
            seed,
            epoch + 1,
            round(time.monotonic() - start, 1),
            dev["primary"],
            flush=True,
        )
    (path / "curve.json").write_text(json.dumps(curve))
    chosen = Timing.load(path / "timing.pt").cuda()
    result = dict(
        seed=seed,
        kind=args.kind,
        dev=best,
        test=metrics(chosen, data, ids["test"], base),
    )
    (path / "scores.json").write_text(json.dumps(result, indent=2))
    print("held out", seed, result["test"]["primary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["gru", "transformer"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--seeds", type=int, nargs="+", default=[731, 937, 1061])
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    data, ids = corpus(Path("."), "cuda")
    assert torch.isfinite(data).all()
    base = table(data, ids["train"])
    print(data.shape, {k: len(v) for k, v in ids.items()})
    for seed in args.seeds:
        fit(args, data, ids, base, seed)
