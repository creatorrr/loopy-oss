"""Counterfactual recovery after an audible pause in fully separated public stereo calls."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .expanded import prepare
    from .pauses import forecasts
else:
    from expanded import prepare
    from pauses import forecasts


def eligible(active, rows, ends):
    """Filter by history and recording length. Exclude endpoints near the last second."""
    ends = np.asarray(ends)
    index = np.searchsorted(ends, rows // 2, side="right")
    ok = rows // 2 + 10 < ends[index]
    r = rows[ok]
    ticks = r[:, None] // 2 + np.arange(-4, 1)
    if np.any(ticks < 0):
        raise ValueError("Missing history")
    was = active[ticks, (r % 2)[:, None]]
    other = active[ticks, (1 - r % 2)[:, None]]
    use = was[:, :3].all(1) & ~was[:, 3:].any(1) & ~other.any(1)
    return r[use], index[ok][use]


def outcomes(active, rows):
    """Label the first return on completed 100 ms blocks, after inference."""
    future = active[rows[:, None] // 2 + np.arange(1, 11)]
    speech = np.concatenate([future, np.ones((len(future), 1, 2), bool)], axis=1)
    hit = (speech.argmax(axis=1) + 1) * 100
    y = hit[np.arange(len(hit)), rows % 2]
    alt = hit[np.arange(len(hit)), 1 - rows % 2]
    return np.where(y < alt, y, 0)


def wait(prob, limits):
    lo, hi = limits
    if not 0 <= lo <= hi <= 1:
        raise ValueError("Expected ordered quartiles")
    return np.where(prob < lo, 240, np.where(prob > hi, 720, 480))


def effect(y, w):
    """Expected misses if the chosen waits were permuted independently of speech."""
    resumes = y > 0
    if not resumes.any() or resumes.all():
        raise ValueError("Need both a resumption and a nonreturn")
    actual = int((y > w).sum())
    baseline = sum(np.sum(y > d) * np.mean(w == d) for d in (240, 480, 720))
    n = int(resumes.sum())
    return dict(
        n=len(y),
        resumes=n,
        early=actual,
        early_fraction=actual / n,
        random_expected=float(baseline),
        avoided_fraction=float((baseline - actual) / n),
        mean_ms=float(w.mean()),
        mean_without_continuation_ms=float(w[~resumes].mean()),
        counts=[int(np.sum(w == d)) for d in (240, 480, 720)],
    )


@torch.inference_mode()
def evaluate(root, split, limits=None):
    data, ix, where = prepare(root, split, "mimi")
    active = (data["x"][..., :5].sum(-1) >= 3).cpu().numpy()
    r, record = eligible(active, ix[split].cpu().numpy(), [s["end"] for s in where])
    predictions = forecasts(
        root, data, ix, where, {"hold": (torch.tensor(r, device="cuda"), 1)}
    )["hold"]
    if split == "dev":
        limits = {
            k: np.quantile(z, [0.25, 0.75]).tolist() for k, z in predictions.items()
        }
    elif not limits:
        raise ValueError("Calibrate on development data first")
    choices = {k: wait(z, limits[k]) for k, z in predictions.items()}
    choices.update({str(ms): np.full_like(r, ms) for ms in (240, 480, 720)})
    y = outcomes(active, r)
    report = {k: effect(y, d) for k, d in choices.items()}
    groups = {
        where[i]["key"]: {
            k: effect(y[record == i], d[record == i]) for k, d in choices.items()
        }
        for i in np.unique(record)
        if len(np.unique(y[record == i] > 0)) == 2
    }
    print(
        split,
        len(r),
        len(groups),
        {
            k: (v["early"], round(v["random_expected"], 1), round(v["mean_ms"]))
            for k, v in report.items()
        },
        flush=True,
    )
    return dict(
        split=split,
        limits=limits,
        report=report,
        groups=groups,
        skipped_for_single_outcome=len(np.unique(record)) - len(groups),
    )


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    root = Path(sys.argv[1])
    local = root / "hold"
    local.mkdir(exist_ok=True)
    limits = None
    for split in ("dev", "test", "transfer", "external"):
        out = evaluate(root, split, limits)
        (local / (split + ".json")).write_text(
            json.dumps(out, indent=2, allow_nan=False)
        )
        limits = out["limits"]
