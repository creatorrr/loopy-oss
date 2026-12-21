"""Fit hand-first wave readers using causal motion statistics and clip-level labels."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier


def summarize(series):
    """Describe visible motion within the trailing 1.5 s, ignoring long gaps."""
    times = np.flatnonzero(np.isfinite(series[:, 0]))
    dims = series.shape[1]
    if len(times) < 3 or times[-1] < len(series) - 2:
        return np.zeros(6 * dims + 1, np.float32)
    values = series[times]
    diffs = np.diff(values, axis=0)[np.diff(times) <= 2]
    if not len(diffs):
        return np.zeros(6 * dims + 1, np.float32)
    a = np.maximum(diffs, 0).sum(0)
    b = np.maximum(-diffs, 0).sum(0)
    return np.r_[
        values.mean(0),
        np.ptp(values, axis=0),
        np.abs(values[-1] - values[0]),
        np.minimum(a, b),
        np.max(abs(diffs), axis=0),
        np.abs(diffs).mean(0),
        len(values) / len(series),
    ].astype("float32")


def series_for_hand(joints, body, side):
    palm = joints[:, [5, 9, 13, 17]].mean(1) - joints[:, 0]
    palm_size = np.maximum(0.001, np.linalg.norm(palm, axis=1))
    scale = palm_size[:, None]
    tips = joints[:, [4, 8, 12, 16, 20]]
    length = np.linalg.norm(tips - joints[:, 0, None, :], axis=-1) / scale
    finger = np.linalg.norm(tips - joints[:, [2, 5, 9, 13, 17]], axis=-1) / scale
    across = (joints[:, 5] - joints[:, 17]) / scale
    normal = np.cross(palm / scale, across)
    center = joints[:, 0, :2]
    p = (palm / scale).copy()
    direction = 1 if side == 1 else -1
    p[:, 0] *= direction
    h = np.column_stack(
        [
            p,
            abs(normal[:, 2]),
            length,
            finger,
            center[:, 0] * direction,
            center[:, 1],
            palm_size,
        ]
    )
    b = body[:, :6].copy()
    b[body[:, -1] == 0] = np.nan
    return h, b


def windows(root, row):
    with (
        np.load(root / "features" / row["cache"]) as a,
        np.load(root / "hands" / row["cache"]) as b,
    ):
        body = a["body"]
        joints = b["joints"]
    vectors = []
    positions = []
    for side in range(2):
        hand, pose = series_for_hand(joints[:, side], body[:, side], side)
        for t in range(3, len(body)):
            sl = slice(max(0, t - 11), t + 1)
            hr = summarize(hand[sl])
            br = summarize(pose[sl])
            if hr[-1] or br[-1]:
                vectors.append(np.r_[hr, br])
                positions.append([t, side])
    return (
        np.array(vectors, dtype="float32"),
        np.array(positions, dtype=int).reshape(-1, 2),
        len(body),
    )


def scores(model, bag):
    features, positions, length = bag
    values = np.full((length, 2), -24.0)
    if len(features):
        values[positions[:, 0], positions[:, 1]] = model.predict_proba(features)[:, 1]
    paired = np.minimum(values[1:], values[:-1]).max(1)
    return np.r_[-24.0, paired]


def fit(root, rows, bags, arm, seed):
    from train_wave_crops import ARMS, calibrate

    rng = np.random.default_rng(seed)
    mix = ARMS[arm]
    pools = {
        (domain, label): [
            i
            for i, r in enumerate(rows)
            if r["domain"] == domain
            and r["split"] == "train"
            and r["positive"] == label
            and len(bags[i][0])
        ]
        for domain in mix
        for label in (False, True)
    }
    train_x = []
    train_y = []
    for label in (False, True):
        for domain in rng.choice(list(mix), size=480, p=list(mix.values())):
            i = rng.choice(pools[domain, label])
            xs = bags[i][0]
            choices = rng.choice(len(xs), 8, replace=True)
            train_x.extend(xs[choices])
            train_y.extend([label] * len(choices))
    # The first pass locates the acting hand and discards idle prefixes in weakly labeled waves.
    scout = ExtraTreesClassifier(
        n_estimators=64, min_samples_leaf=8, random_state=seed, n_jobs=4
    )
    scout.fit(train_x, train_y)
    choices_by_bag = {}
    for domain in mix:
        for i in pools[domain, True]:
            x = bags[i][0]
            s = scout.predict_proba(x)[:, 1]
            choices_by_bag[i] = np.where(s >= np.quantile(s, 0.5))[0]
    train_x = []
    train_y = []
    for label in (False, True):
        for domain in rng.choice(list(mix), size=480, p=list(mix.values())):
            i = rng.choice(pools[domain, label])
            x = bags[i][0]
            idx = rng.choice(choices_by_bag[i] if label else len(x), size=8)
            train_x.extend(x[idx])
            train_y.extend([label] * len(idx))
    model = ExtraTreesClassifier(
        n_estimators=128, min_samples_leaf=4, random_state=seed, n_jobs=4
    )
    model.fit(train_x, train_y)
    model.n_jobs = 1
    val = [
        i
        for i, r in enumerate(rows)
        if r["split"] == "val" and r["domain"] in ("utd", "natural")
    ]
    peaks = np.array([scores(model, bags[i]).max() for i in val])[:, None]
    rank, thr = calibrate(
        peaks,
        np.array([rows[i]["positive"] for i in val]),
        np.array([rows[i]["domain"] for i in val]),
    )
    stored = dict(
        model=model,
        threshold=float(thr),
        arm=arm,
        seed=seed,
        fps=8,
        validation_mean_recall=float(rank[0]),
        validation_false=-int(rank[1]),
    )
    joblib.dump(
        stored, root / "checkpoints" / f"hand-first-{arm}-{seed}.joblib", compress=3
    )
    return model, thr


def main(root):
    from train_wave_crops import ARMS

    rows = json.loads((root / "manifest.json").read_text())
    bags = [windows(root, r) for r in rows]
    pred = []
    for seed in (155, 255):
        for arm in ARMS:
            model, thr = fit(root, rows, bags, arm, seed)
            for i, r in enumerate(rows):
                if r["split"] == "train":
                    continue
                seq = scores(model, bags[i])
                hits = np.flatnonzero(seq >= thr)
                pred.append(
                    dict(
                        **r,
                        arm="hand-first-" + arm,
                        seed=seed,
                        threshold=thr,
                        peak=float(seq.max()),
                        first_s=float(hits[0] / 8) if len(hits) else None,
                    )
                )
            print(seed, arm, thr, flush=True)
    (root / "hand-predictions.json").write_text(json.dumps(pred, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
