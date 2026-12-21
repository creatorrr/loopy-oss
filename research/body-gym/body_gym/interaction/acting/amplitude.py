"""Estimate tilt size at the instant of an accepted mirror response."""

import argparse
import json
from pathlib import Path

import numpy as np

from loopy.perception.mirror_policy import History, MirrorPolicy

from .social_data import schedule
from .social_replay import track


class Capture(History):
    def push(self, sample):
        x = super().push(sample)
        if x is not None:
            self.latest = x
        return x


def events(path, split, n):
    policy = MirrorPolicy(path)
    policy.history = Capture()
    features = []
    data = []
    for j, take in enumerate(schedule(split, n)):

        def read(now, tilt, session, take=take):
            hit = (
                take.invite[0]
                and take.start <= now <= take.end
                and tilt.requested * take.sign > 0
            )
            raw = min(15.0, 0.75 * abs(tilt.raw_angle - tilt.neutral))
            target = min(15.0, take.magnitude * 15.0) if hit else 0.0
            baseline = abs(tilt.requested)
            features.append(
                np.r_[
                    1.0,
                    policy.history.latest,
                    session.offer.tilt_score,
                    baseline / 15.0,
                ]
            )
            data.append([target, baseline, raw])

        track(take, policy, accepted=read)
        if j % 750 == 0:
            print(split, j, flush=True)
    return np.stack(features), np.array(data)


def measure(y, pred):
    valid = y[:, 0] > 0
    miss = ~valid
    delta = pred[miss] - y[miss, 1]
    return dict(
        hits=int(valid.sum()),
        false=int(miss.sum()),
        mean_error=float(abs(y[valid, 0] - pred[valid]).mean()),
        median_roll=float(np.median(pred[valid])),
        over_by_3=int((pred[valid] - y[valid, 0] > 3).sum()),
        under_by_3=int((y[valid, 0] - pred[valid] > 3).sum()),
        extra_on_false=float(delta.mean()) if len(delta) else 0.0,
    )


def predict(x, y, model):
    if model is None:
        return y[:, 1]
    if isinstance(model, str):
        if model == "latest":
            return y[:, 2]
        if model == "stronger":
            return np.maximum(y[:, 1], y[:, 2])
        raise ValueError(model)
    # Never amplify beyond the larger of the current observations by more
    # than one degree, or beyond the travel limit.
    return np.clip(
        x @ model, y[:, 1], np.minimum(15.0, np.maximum(y[:, 1], y[:, 2]) + 1.0)
    )


def run(root, *, check=False, blend=False):
    path = root / "anchored" / "policy.npz"
    out = root / "amplitude"
    out.mkdir(exist_ok=True)

    def cache(split, n):
        file = out / f"{split}-{n}.npz"
        if not file.exists():
            x, y = events(path, split, n)
            np.savez(file, x=x, y=y)
        with np.load(file, allow_pickle=False) as table:
            return table["x"], table["y"]

    tx, ty = cache("train", 6400)
    models = {"median": None, "latest": "latest", "stronger": "stronger"}
    for penalty in (0.01, 0.1, 1.0, 10.0):
        target = ty[:, 0].copy()
        target[target == 0] = ty[target == 0, 1]
        models[str(penalty)] = np.linalg.solve(
            tx.T @ tx + np.eye(tx.shape[1]) * penalty, tx.T @ target
        )
    xdev, ydev = cache("dev", 1200)
    dev = {k: measure(ydev, predict(xdev, ydev, v)) for k, v in models.items()}
    if blend:
        ranges = (
            (0.78, 1.0),
            (0.8, 0.94),
            (0.82, 0.98),
            (0.84, 0.94),
            (0.86, 0.94),
            (0.86, 0.98),
            (0.9, 0.99),
            (0.9, 0.95),
            (0.92, 0.92001),
        )

        def calibrated(x, y, low, high):
            a = np.clip((x[:, -2] - low) / (high - low), 0.0, 1.0)
            return y[:, 1] + a * np.maximum(0.0, y[:, 2] - y[:, 1])

        report = {
            name: [
                dict(low=low, high=high, **measure(y, calibrated(x, y, low, high)))
                for low, high in ranges
            ]
            for name, (x, y) in (("train", (tx, ty)), ("dev", (xdev, ydev)))
        }
        selection = min(
            (v for v in report["dev"] if v["extra_on_false"] <= 1.0),
            key=lambda r: r["mean_error"],
        )
        report["selected"] = selection
        folder = root / "calibrated"
        folder.mkdir(exist_ok=True)
        print(selection)
        with np.load(path, allow_pickle=False) as model:
            np.savez(
                folder / "policy.npz",
                version=2,
                blend=[selection["low"], selection["high"]],
                **{k: model[k] for k in model.files if k != "version"},
            )
        (folder / "amplitude.json").write_text(json.dumps(report, indent=2))
        return
    best = min(
        (k for k in dev if dev[k]["extra_on_false"] <= 1.0),
        key=lambda k: dev[k]["mean_error"] + 0.15 * (k[0].isdigit()),
    )
    print("development", dev, "chosen", best, flush=True)
    report = dict(selected=best, dev=dev)
    if check:
        for split, count in (("confirmation", 2400), ("test", 2400), ("stress", 900)):
            x, y = cache(split, count)
            report[split] = {
                k: measure(y, predict(x, y, models[k]))
                for k in dict.fromkeys(("median", "latest", "stronger", best))
            }
            print(split, report[split], flush=True)
    if best[0].isdigit():
        np.save(out / "estimate.npy", models[best])
    (out / ("full.json" if check else "dev.json")).write_text(
        json.dumps(report, indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--blend", action="store_true")
    run(**vars(p.parse_args()))
