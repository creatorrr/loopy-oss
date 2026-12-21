"""Fit the last wave-classifier layer on original and room-composited performances."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from loopy.perception.hand_wave import WaveReader, features


def sequence(reader, points, positive, split, source, ownership=None):
    hidden = np.zeros((len(points), 25))
    valid = np.zeros(len(points), dtype=bool)
    labels = np.full(len(points), -1)
    for i in range(3, len(points)):
        f = features(points[i - 3 : i + 1])
        if f is None:
            continue
        hidden[i, :-1] = np.tanh(
            reader.w0 @ ((f - reader.mean) / reader.scale) + reader.b0
        )
        hidden[i, -1] = 1.0
        valid[i] = True
        if not positive or ownership is None:
            labels[i] = int(positive)
        elif ownership[i - 3 : i + 1].all():
            labels[i] = 1
        # A wave clip can contain another person's landmarks. Mixed windows
        # have no reliable gesture label. Keep them for end-to-end evaluation.
    return dict(
        hidden=hidden,
        labels=labels,
        valid=valid,
        wave=positive,
        split=split,
        source=source,
    )


def fit(rows, incumbent, include_rooms):
    samples, labels, weights = [], [], []
    for label in (0, 1):
        groups = {}
        for source in ("kth", "room"):
            x = np.concatenate(
                [
                    r["hidden"][r["labels"] == label]
                    for r in rows
                    if r["source"] == source and r["split"] == "train"
                ]
            )
            groups[source] = np.random.default_rng(930 + label).permutation(x, axis=0)
        half = min(len(groups["kth"]) // 2, len(groups["room"]))
        if not half:
            raise ValueError(f"No matched training examples for class {label}")
        x = (
            np.concatenate((groups["kth"][:half], groups["room"][:half]))
            if include_rooms
            else groups["kth"][: 2 * half]
        )
        samples.append(x)
        labels.extend([label] * len(x))
        weights.extend([0.5 / len(x)] * len(x))
    x, y, a = np.concatenate(samples), np.asarray(labels), np.asarray(weights)

    # Anchor the small recalibration to the installed reader, including its bias.
    def objective(w):
        s = x @ w
        delta = w - incumbent
        return (
            a @ (np.logaddexp(0, s) - y * s) + 0.001 * (delta @ delta),
            x.T @ (a * (expit(s) - y)) + 0.002 * delta,
        )

    result = minimize(objective, incumbent, method="L-BFGS-B", jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def metrics(rows, w, threshold, split):
    summary = {}
    for source in ("room", "kth"):
        positive, negative, recalled, false, coverage, early = 0, 0, 0, 0, 0, 0
        for row in rows:
            if row["source"] != source or row["split"] != split:
                continue
            # Match the runtime's first greeting, including unusable windows.
            active = row["valid"] & (row["hidden"] @ w >= logit(threshold))
            matches = np.flatnonzero(active[1:] & active[:-1]) + 1
            seen = len(matches) > 0
            if row["wave"]:
                positive += 1
                coverage += row["valid"].any()
                timely = seen and (source == "kth" or 2 <= matches[0] <= 14)
                recalled += timely
                early += seen and not timely
            else:
                negative += 1
                false += seen
        summary[source] = dict(
            waves=positive,
            waves_with_landmarks=int(coverage),
            recalled=int(recalled),
            controls=negative,
            false_greetings=int(false),
            outside_wave=int(early),
        )
    return summary


def choose_threshold(rows, w, base, baseline_threshold):
    choices = []
    for t in np.unique(
        np.r_[np.linspace(0.01, 0.995, 198), baseline_threshold, 1 - 1e-6]
    ):
        perf = metrics(rows, w, t, "validation")
        if all(
            perf[s]["false_greetings"] + perf[s]["outside_wave"]
            <= base[s]["false_greetings"] + base[s]["outside_wave"]
            for s in base
        ):
            recall = [r["recalled"] / r["waves"] for r in perf.values()]
            choices.append((min(recall), sum(recall), -abs(baseline_threshold - t), t))
    if not choices:
        raise ValueError(
            "No threshold satisfied the baseline validation false-greeting counts"
        )
    return float(max(choices)[-1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("installed", "kth_landmarks", "clips", "composite_landmarks", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    reader = WaveReader(a.installed)
    original = np.r_[reader.w1.ravel(), reader.b1]
    rows = []
    for path in sorted(a.kth_landmarks.glob("*.npz")):
        person, action = re.search(r"person(\d+)_(\w+?)_d", path.stem).groups()
        split = (
            "train"
            if int(person) <= 12
            else "validation"
            if int(person) <= 15
            else "test"
        )
        with np.load(path) as data:
            rows.append(
                sequence(reader, data["points"], action == "handwaving", split, "kth")
            )
    for row in json.loads((a.clips / "clips.json").read_text()):
        with np.load((a.composite_landmarks / row["file"]).with_suffix(".npz")) as data:
            rows.append(
                sequence(
                    reader,
                    data["points"],
                    row["clip_action"] == "handwaving",
                    row["split"],
                    "room",
                    data["actor_visible"],
                )
            )
    base = metrics(rows, original, reader.threshold, "validation")
    original_only = fit(rows, original, include_rooms=False)
    original_only_threshold = choose_threshold(
        rows, original_only, base, reader.threshold
    )
    w = fit(rows, original, include_rooms=True)
    selected = choose_threshold(rows, w, base, reader.threshold)
    with np.load(a.installed) as data:
        updated = dict(data)
    updated.update(
        w1=w[None, :-1].astype(reader.w1.dtype),
        b1=w[-1:].astype(reader.b1.dtype),
        threshold=selected,
    )
    file = a.output / "wave-reader.npz"
    np.savez(file, **updated)
    deployed = WaveReader(file)
    weights = np.r_[deployed.w1.ravel(), deployed.b1]
    report = dict(
        threshold=selected,
        baseline_threshold=reader.threshold,
        original_only_threshold=original_only_threshold,
    )
    report["train_coverage"] = {}
    for source in ("room", "kth"):
        train = [r for r in rows if r["split"] == "train" and r["source"] == source]
        report["train_coverage"][source] = {
            str(label): {
                "clips_with_labels": sum(
                    bool((r["labels"] == label).any()) for r in train
                ),
                "usable_windows": sum(int((r["labels"] == label).sum()) for r in train),
            }
            for label in (0, 1)
        }
    for split in ("validation", "test"):
        report[split] = dict(
            baseline=metrics(rows, original, reader.threshold, split),
            original_only=metrics(rows, original_only, original_only_threshold, split),
            candidate=metrics(rows, weights, selected, split),
        )
    (a.output / "results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["test"]), flush=True)
