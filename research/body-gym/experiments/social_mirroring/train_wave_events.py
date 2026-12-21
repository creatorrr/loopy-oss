"""Compare clip and interval supervision using frozen v55 features and subject splits."""

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from train_wave_hands import scores, windows

FPS = 8
SOURCES = ("natural", "utd")


def load_annotations(path):
    labels = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = row["filename"]
            if key in labels:
                raise ValueError(f"Duplicate annotation {key}")
            text = row["intervals_8hz"]
            labels[key] = (
                None
                if text == "unclear"
                else [
                    tuple(map(int, entry.split("-")))
                    for entry in text.split("|")
                    if entry
                ]
            )
    return labels


def triggers(sequence, threshold):
    """One reply per excursion. Four quiet exposures re-arm the reader."""
    armed, quiet, result = True, 0, []
    for tick, score in enumerate(sequence):
        if score >= threshold:
            if armed:
                result.append(tick)
            armed, quiet = False, 0
        else:
            quiet += 1
            armed |= quiet >= 4
    return result


def measure(records, threshold):
    hits = events = false = dup = false_control = control_ticks = negative_clips = 0
    total_ticks = usable_events = 0
    delays = []
    for row, intervals, seq in records:
        if intervals is None:
            continue
        cues = triggers(seq, threshold)
        total_ticks += len(seq)
        # Split near-adjacent events at the next onset to prevent double attribution.
        used = set()
        for i, (lo, hi) in enumerate(intervals):
            end = min(
                hi + 2,
                intervals[i + 1][0] - 1 if i + 1 < len(intervals) else len(seq) - 1,
            )
            eligible = [t for t in cues if lo <= t <= end]
            events += 1
            usable_events += int(np.any(seq[lo : end + 1] >= 0))
            if eligible:
                hits += 1
                delays.append((eligible[0] - lo) / FPS)
                dup += len(eligible) - 1
                used.add(eligible[0])
        false += len(cues) - len(used)
        if not row["positive"]:
            negative_clips += 1
            false_control += len(cues)
            control_ticks += len(seq)
    return dict(
        hits=hits,
        events=events,
        usable_events=usable_events,
        false=false,
        duplicates=dup,
        false_on_controls=false_control,
        control_clips=negative_clips,
        control_minutes=control_ticks / (FPS * 60),
        false_per_control_min=false_control / (control_ticks / (FPS * 60))
        if control_ticks
        else None,
        scored_minutes=total_ticks / (FPS * 60),
        median_s=np.median(delays) if delays else None,
        p90_s=np.quantile(delays, 0.9) if delays else None,
    )


def prepare(root, annotations):
    rows = json.loads((root / "clean/manifest.json").read_text())
    data = []
    for r in rows:
        if r["domain"] not in SOURCES:
            continue
        key = Path(r["path"]).name
        intervals = annotations.get(key) if r["positive"] else []
        bag = windows(root, r)
        if intervals:
            last = -1
            for lo, hi in intervals:
                if not last < lo <= hi < bag[2]:
                    raise ValueError((key, lo, hi, bag[2]))
                last = hi
        data.append((r, intervals, bag))
    if not set(annotations) <= {Path(r["path"]).name for r, _, _ in data}:
        raise ValueError("Unknown public annotation")
    return data


def fit(data, teacher, timed, seed, *, emphasize_palm=False):
    blocks, labels, weights = [], [], []
    for row, spans, (features, pos, _) in data:
        if row["split"] != "train" or spans is None or not len(pos):
            continue
        ticks = pos[:, 0]
        y = np.zeros(len(pos), bool)
        use = np.ones(len(pos), bool)
        weight = np.ones(len(pos))
        palm_intervals = row.get("palm_intervals", ()) if emphasize_palm else ()
        if spans or palm_intervals:
            reference = teacher.predict_proba(features)[:, 1]
            # Same acting-hand proxy for both arms, selected only in training clips.
            side = max(
                range(2), key=lambda s: np.max(reference[pos[:, 1] == s], initial=-1)
            )
            active = pos[:, 1] == side
        if spans:
            if timed:
                for lo, hi in spans:
                    y |= active & (ticks >= lo) & (ticks <= hi)
                    use &= ~(
                        (ticks >= lo - 2) & (ticks < lo)
                        | (ticks > hi) & (ticks <= hi + 2)
                    )
                    weight[active & (ticks >= lo) & (ticks <= min(lo + 2, hi))] = 2
            else:
                y = active & (reference >= np.median(reference[active]))
                use = y.copy()
        for lo, hi in palm_intervals:
            weight[active & (ticks >= lo) & (ticks <= hi) & ~y] *= 2
        for label in (False, True):
            subset = use & (y == label)
            if subset.any():
                blocks.append(features[subset])
                labels.extend([label] * int(subset.sum()))
                weights.extend(weight[subset] / weight[subset].sum())
    weights, labels = np.array(weights), np.array(labels)
    for label in (False, True):
        weights[labels == label] /= weights[labels == label].sum()
    model = ExtraTreesClassifier(
        n_estimators=128, min_samples_leaf=3, random_state=seed, n_jobs=4
    )
    return model.fit(np.concatenate(blocks), labels, sample_weight=weights)


def evaluate(records, threshold, split):
    out = {}
    for domain in SOURCES:
        rows = [
            (r, sp, s)
            for r, sp, s in records
            if r["domain"] == domain and r["split"] == split
        ]
        m = measure(rows, threshold)
        pos = [s for r, _, s in rows if r["positive"]]
        m.update(
            clip_hits=sum(bool(np.any(s >= threshold)) for s in pos),
            positive_clips=len(pos),
        )
        out[domain] = m
    return out


def calibrate(records):
    valid = [x for x in records if x[0]["split"] == "val" and x[1] is not None]
    # Bound the search to a fixed grid and permit abstention.
    best = None
    for threshold in np.r_[np.arange(0.1, 1.001, 0.005), 1.01]:
        m = evaluate(valid, threshold, "val")
        if any(s["false_per_control_min"] > 0.5 for s in m.values()):
            continue
        rank = (
            sum(s["hits"] / s["events"] for s in m.values()),
            -sum(s["false"] for s in m.values()),
            -sum(s["p90_s"] if s["p90_s"] is not None else 5 for s in m.values()),
            threshold,
        )
        if best is None or rank > best[0]:
            best = (rank, float(threshold))
    return best[1]


def desk_training_examples(desk):
    with (desk / "fit-intervals.json").open() as stream:
        intervals = json.load(stream)
    r = dict(
        path="desk-fit",
        cache="fit.npz",
        split="train",
        domain="desk",
        positive=True,
    )
    bag = windows(desk, r)
    if not intervals or any(not 0 <= lo <= hi < bag[2] for lo, hi in intervals):
        raise ValueError("Invalid desk fit intervals")
    # Partition the continuous fitted take between waves. Each gesture has its own
    # acting hand and idle controls while features retain their full causal history.
    cuts = (
        [0]
        + [
            (left[1] + right[0]) // 2 + 1
            for left, right in zip(intervals[:-1], intervals[1:], strict=True)
        ]
        + [bag[2]]
    )
    desk_data = []
    for (lo, hi), start, end in zip(intervals, cuts[:-1], cuts[1:], strict=True):
        if not start <= lo <= hi < end:
            raise ValueError("Desk intervals must be ordered and distinct")
        keep = (bag[1][:, 0] >= start) & (bag[1][:, 0] < end)
        pos = bag[1][keep].copy()
        pos[:, 0] -= start
        desk_data.append(
            (r, [(lo - start, hi - start)], (bag[0][keep], pos, end - start))
        )
    return desk_data


def run(source, out, desk=None):
    out.mkdir(parents=True, exist_ok=True)
    ann = load_annotations(Path(__file__).with_name("public_wave_intervals.csv"))
    data = prepare(source, ann)
    saved = joblib.load(source / "clean/checkpoints/hand-first-real-255.joblib")
    teacher = saved["model"]
    models = [("v55", teacher)]
    for seed in (155, 255):
        for name, timed in [("clip", False), ("timed", True)]:
            models.append((f"{name}-{seed}", fit(data, teacher, timed, seed)))
    if desk:
        desk_data = desk_training_examples(desk)
        for seed in (155, 255):
            models.append(
                (f"timed-desk-{seed}", fit(data + desk_data, teacher, True, seed))
            )
    report = {}
    for name, model in models:
        rec = [(r, sp, scores(model, b)) for r, sp, b in data if r["split"] != "train"]
        thresholds = {name: calibrate(rec)}
        if name == "v55":
            thresholds["v55-original-threshold"] = saved["threshold"]
        for key, threshold in thresholds.items():
            report[key] = {
                "threshold": threshold,
                **{s: evaluate(rec, threshold, s) for s in ["val", "test"]},
            }
            joblib.dump(
                dict(model=model, threshold=threshold, fps=FPS),
                out / (key + ".joblib"),
                compress=3,
            )
    (out / "results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--desk", type=Path)
    a = p.parse_args()
    run(a.source, a.out, a.desk)
