"""Estimate what an additional 240 ms hold can prevent, from the causal prefix."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax

if __package__:
    from .fit_forecast import dataset, predict
    from .forecast import Projection
    from .hold import effect, eligible, outcomes, wait
else:
    from fit_forecast import dataset, predict
    from forecast import Projection
    from hold import effect, eligible, outcomes, wait

DELAYS = np.array([240, 480, 720])


def target(y):
    """Label by the incremental benefit of the middle wait, the longest wait or neither."""
    return ((y > 240) & (y <= 480)).astype(int) + 2 * ((y > 480) & (y <= 720))


def fit(x, y):
    center = x.mean(0)
    scale = x.std(0).clip(min=0.001)
    design = np.column_stack([np.ones(len(x)), (x - center) / scale])
    classes = target(y)
    onehot = np.eye(3)[classes]

    def loss(raw):
        w = raw.reshape(-1, 3)
        z = design @ w
        cost = (logsumexp(z, axis=1) - (onehot * z).sum(1)).mean()
        g = design.T @ (softmax(z, axis=1) - onehot) / len(z)
        g[1:] += 0.02 * w[1:]
        return cost + 0.01 * np.sum(w[1:] ** 2), g.ravel()

    res = minimize(
        loss,
        np.zeros(design.shape[1] * 3),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=500),
    )
    if not res.success:
        raise RuntimeError(res.message)
    raw = res.x.reshape(-1, 3)
    weights = raw[1:] / scale[:, None]
    return dict(weights=weights, bias=raw[0] - center @ weights)


def probability(x, model):
    return softmax(x @ model["weights"] + model["bias"], axis=1)


def policy(p, price):
    return DELAYS[
        np.argmax(
            np.column_stack(
                [np.zeros(len(p)), p[:, 1] - price, p[:, 1] + p[:, 2] - 2 * price]
            ),
            axis=1,
        )
    ]


def calibrate(p):
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if policy(p, mid).mean() > 480:
            lo = mid
        else:
            hi = mid
    return min([lo, hi], key=lambda c: abs(policy(p, c).mean() - 480))


def adjacent(y, w):
    """Late-return count for the closest fixed pair of equal average duration."""
    mean = float(np.mean(w))
    if not 240 <= mean <= 720:
        raise ValueError("Wait outside action set")
    return float(np.interp(mean, DELAYS, (y[:, None] > DELAYS).sum(0)))


def evaluate(y, w, groups):
    stats = effect(y, w)
    # Pair the expected and actual counts within each complete conversation.
    calls = np.unique(groups)
    take = np.random.default_rng(731).integers(0, len(calls), (4000, len(calls)))

    def totals(x):
        return np.array([x[groups == k].sum() for k in calls])[take].sum(axis=1)

    actual = totals(y > w)
    resumes = totals(y > 0)
    means = totals(w) / totals(np.ones(len(y)))
    fixed = np.stack([totals(y > d) for d in DELAYS], axis=1)
    short = (480 - means).clip(min=0) / 240
    long = (means - 480).clip(min=0) / 240
    expected = (
        short * fixed[:, 0] + (1 - short - long) * fixed[:, 1] + long * fixed[:, 2]
    )
    diff = 100 * (expected - actual) / resumes.clip(min=1)
    stats.update(
        adjacent_expected=adjacent(y, w),
        avoided_pp=100 * (adjacent(y, w) - stats["early"]) / stats["resumes"],
        calls=len(calls),
        interval_pp=np.quantile(diff, [0.025, 0.975]).tolist(),
    )
    return stats


def inputs(occ, indices, logits):
    """Symmetric, deployment-time features for either speaker."""
    if np.any(indices // 2 < 79):
        raise ValueError("Insufficient activity history")
    bins = [(-1, 0), (-4, -2), (-9, -5), (-19, -10), (-39, -20), (-79, -40)]
    v = np.column_stack(
        [
            occ[
                indices[:, None] // 2 + np.arange(a, b + 1),
                (indices[:, None] % 2) ^ role,
            ].mean(1)
            for role in (0, 1)
            for a, b in bins
        ]
    )
    widths = np.column_stack([v, logits])
    features = dict(activity=v.astype(float), forecast=logits, both=widths)
    return features


@torch.inference_mode()
def examples(records, net, split, device):
    data, ix, where = dataset([r for r in records if r["split"] == split], device)
    vad = data["x"][..., :5]
    active = (vad.sum(-1) >= 3).cpu().numpy()
    indices, groups = eligible(
        active, ix[split].cpu().numpy(), [r["end"] for r in where]
    )
    sequence = torch.as_tensor(indices, device=device)
    logits = (
        torch.cat([predict(net, data, u) for u in sequence.split(384)])
        .cpu()
        .double()
        .numpy()
        .reshape(len(indices), -1)
    )
    occ = vad.mean(-1).cpu().numpy()
    features = inputs(occ, indices, logits)
    return features, outcomes(active, indices), groups


def main(root):
    # Reproduce the quartile control on the same GPU precision as the first test.
    torch.set_float32_matmul_precision("high")

    def read(p):
        return json.loads(p.read_bytes())

    folder = root / "patience"
    folder.mkdir(exist_ok=True)
    records = (
        read(root.parent / "audio.json")
        + read(root.parent / "ami.json")
        + read(root / "external.json")
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = Projection.load(root / "distillation/selected.pt").to(device)
    train, y, _ = examples(records, net, "train", device)
    heads = {k: fit(x, y) for k, x in train.items()}
    print("training pauses", len(y), np.bincount(target(y)), flush=True)
    thresholds = read(root / "hold/dev.json")["limits"]["student"]
    results = {}
    for split in ("dev", "test", "transfer", "external"):
        x, y, groups = examples(records, net, split, device)
        choices = {
            "fixed": np.full_like(y, 480),
            "quartile": wait(expit(x["forecast"][:, 6]), thresholds),
        }
        for key, head in heads.items():
            p = probability(x[key], head)
            if split == "dev":
                head["price"] = calibrate(p)
                np.savez(folder / (key + ".npz"), **head)
            choices[key] = policy(p, head["price"])
        summary = {key: evaluate(y, w, groups) for key, w in choices.items()}
        baseline = read(root / ("hold/" + split + ".json"))["report"]["student"]
        if not all(
            summary["quartile"][v] == baseline[v]
            for v in ("n", "resumes", "early", "counts")
        ):
            raise ValueError(
                ("Inconsistent timing or labels", baseline, summary["quartile"])
            )
        results[split] = summary
        print(
            split,
            {
                k: (
                    v["early"],
                    round(v["adjacent_expected"], 2),
                    round(v["mean_ms"], 2),
                )
                for k, v in summary.items()
            },
            flush=True,
        )
        np.savez(folder / (split + ".npz"), groups=groups, y=y, **choices)
    (folder / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
