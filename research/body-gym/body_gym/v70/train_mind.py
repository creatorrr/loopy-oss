"""Fit the judgment network on recorded episodes and report what it gets right, per kind of evidence.

An episode file holds the arrays of ``mind.Batch`` for one situation, without the batch axis, plus
``family``. Windows are cut at random so the network meets events at every age of its memory.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import mind as M
from .contract import PHASES, SKILLS

FIELDS = ("hear", "tracks", "me", "slow", "accept", "weight", "shape", "forbid", "kind", "use")
FILL = dict(accept=-1, kind=-1)
START, REVISE, WAIT, CONTINUE = (PHASES.index(p) for p in ("start", "revise", "wait", "continue"))


def load(root, split, slow=None):
    """Every episode of a split. ``slow`` is the folder of Gemma's small vectors that ``train_context probe`` wrote."""
    from .train_context import attach

    out = []
    for path in sorted((Path(root) / split).glob("*.npz")):
        with np.load(path) as f:
            out.append({k: f[k] for k in (*FIELDS, "family")})
            if slow:  # fails loudly when an episode has no reading, because silence would look like a late one
                out[-1]["slow"] = attach(f["reads"], np.load(Path(slow) / split / f"{path.stem}.npy"), len(f["hear"]))
    if not out:
        raise ValueError(f"no {split} episodes in {root}")
    return out


def batches(data, size, window, rng):
    order = rng.permutation(len(data))
    for i in range(0, len(order) - size + 1, size):
        rows = []
        for j in order[i : i + size]:
            d = data[j]
            t = len(d["hear"])
            a = int(rng.integers(0, max(1, t - window + 1)))
            rows.append({k: d[k][a : a + window] for k in FIELDS})
        yield stack(rows, window)


def stack(rows, window):
    out = {}
    for k in FIELDS:
        first = rows[0][k]
        full = np.full((len(rows), window, *first.shape[1:]), FILL.get(k, 0), first.dtype)
        for i, r in enumerate(rows):
            full[i, : len(r[k])] = r[k]
        out[k] = full
    return out


def tensors(batch, device, *, drop_slow=0.0):
    import torch

    b = {k: torch.from_numpy(v).to(device) for k, v in batch.items()}
    for k in ("hear", "tracks", "me", "slow", "weight", "shape", "forbid", "use"):
        b[k] = b[k].float()
    b["accept"], b["kind"] = b["accept"].long(), b["kind"].long()
    if drop_slow:  # Gemma may be late, busy or gone. The fast path has to stand alone.
        gone = torch.rand(b["slow"].shape[0], 1, 1, device=device) < drop_slow
        b["slow"] = b["slow"].masked_fill(gone, 0)
    return b


def judge(out, b):
    """Counts by kind of evidence. A start is right when its skill is acceptable and its target matches."""
    phase, skill, about = out["phase"].argmax(-1), out["skill"].argmax(-1), out["about"].argmax(-1)
    keep = b["accept"][..., 0] >= 0
    a = b["accept"]
    starts = ((a[..., 0] == START) | (a[..., 0] == REVISE)) & keep
    weight = b["weight"] * keep
    due = (weight * starts).sum(-1) > 0.5
    rest = (weight * ~starts).sum(-1) > 0.8
    went = (phase == START) | (phase == REVISE)
    fits = ((a[..., 1] == skill.unsqueeze(-1)) & starts).any(-1)
    aimed = ((a[..., 1] == skill.unsqueeze(-1)) & (a[..., 2] == about.unsqueeze(-1)) & starts).any(-1)
    banned = b["forbid"].gather(-1, skill.unsqueeze(-1)).squeeze(-1) > 0
    use = b["use"] > 0
    rows = defaultdict(lambda: np.zeros(6))
    kinds = b["kind"].cpu().numpy()
    stats = [x.cpu().numpy() for x in (due & use, due & use & went, due & use & went & fits, due & use & went & aimed, went & banned & use, use)]
    for k in np.unique(kinds):
        here = kinds == k
        rows["nothing evident" if k < 0 else M.KINDS[k]] += [s[here].sum() for s in stats]
    quiet = (rest & use).sum().item()
    return rows, np.array([(rest & use & went).sum().item(), quiet])


def evaluate(net, data, device, size=64):
    import torch

    net.eval()
    total, quiet, losses = defaultdict(lambda: np.zeros(6)), np.zeros(2), []
    window = max(len(d["hear"]) for d in data)
    with torch.no_grad():
        for i in range(0, len(data), size):
            b = tensors(stack([{k: d[k] for k in FIELDS} for d in data[i : i + size]], window), device)
            out, _ = net(b["hear"], b["tracks"], b["me"], b["slow"])
            losses.append(M.loss(out, b)[1]["answer"])
            rows, q = judge(out, b)
            quiet += q
            for k, v in rows.items():
                total[k] += v
    everything = sum(total.values())
    show = lambda v: dict(due=int(v[0]), started=round(v[1] / max(v[0], 1), 3), fits=round(v[2] / max(v[0], 1), 3),  # noqa: E731
                          aimed=round(v[3] / max(v[0], 1), 3), banned=round(v[4] / max(v[5], 1), 4))
    return dict(loss=float(np.mean(losses)), all=show(everything), false_start_rate=round(quiet[0] / max(quiet[1], 1), 4),
                kinds={k: show(v) for k, v in sorted(total.items()) if v[0] >= 20})


def fit(train, dev, *, steps=6000, size=64, window=150, lr=1e-3, device="cuda", seed=0, drop_slow=0.3, log=print):
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = M.network().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    best, kept, step, began = None, None, 0, time.time()
    while step < steps:
        for raw in batches(train, min(size, len(train)), window, rng):
            net.train()
            b = tensors(raw, device, drop_slow=drop_slow)
            out, _ = net(b["hear"], b["tracks"], b["me"], b["slow"])
            value, parts = M.loss(out, b)
            opt.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            plan.step()
            step += 1
            if step % max(1, steps // 10) == 0 or step == steps:
                r = evaluate(net, dev, device)
                log(json.dumps(dict(step=step, s=round(time.time() - began), train={k: round(v, 3) for k, v in parts.items()},
                                    dev=round(r["loss"], 3), **r["all"], false_starts=r["false_start_rate"])))
                if best is None or r["loss"] < best["loss"]:
                    best, kept = dict(r, step=step), {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if step >= steps:
                break
    net.load_state_dict(kept)
    return net, best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("episodes", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--slow", type=Path, help="folder of Gemma's small vectors, from train_context probe")
    p.add_argument("--device", default="cuda")
    p.add_argument("--without", choices=("slow", "hear", "tracks"), help="blank one sense, to see what it is worth")
    a = p.parse_args()
    sets = [load(a.episodes, s, a.slow) for s in ("train", "dev")]
    for d in (x for s in sets for x in s) if a.without else ():
        d[a.without] = np.zeros_like(d[a.without])
    a.out.mkdir(parents=True, exist_ok=True)
    net, best = fit(*sets, steps=a.steps, seed=a.seed, device=a.device, log=lambda s: print(s, flush=True))
    M.export(net, a.out / "mind.npz")
    (a.out / "dev.json").write_text(json.dumps(dict(best, seed=a.seed, without=a.without, episodes=[len(s) for s in sets], skills=len(SKILLS)), indent=1))
    print(json.dumps(best["kinds"], indent=0))


if __name__ == "__main__":
    main()
