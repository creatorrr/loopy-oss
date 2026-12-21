"""Audit matched inputs, safety receipts, independent affect changes and 1 Hz style separation."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path

import numpy as np

from .conversation_env import TOLERANCE
from .personas import PROFILES


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def signature(trace, onset, axes):
    # Sample on the actual 1 Hz exposure clock. Give the probe the onset of a
    # shared cue but no teacher decisions, profile name, or room identifier.
    ticks = ((onset + 49) // 50) * 50 + np.arange(5) * 50
    points = trace[np.minimum(ticks, len(trace) - 1)][:, axes]
    return ((points - trace[onset - 1, axes]) / TOLERANCE[axes]).ravel()


def classify(rows):
    keys = sorted(PROFILES)
    train = [r for r in rows if r[0] == "train"]
    test = [r for r in rows if r[0] == "test"]
    if not train or not test:
        return None
    train_x = np.stack([r[2] for r in train])
    scale = np.maximum(train_x.std(0), 0.20)
    centers = np.stack(
        [np.mean([r[2] for r in train if r[1] == k], axis=0) for k in keys]
    )
    confusion = np.zeros((len(keys), len(keys)), int)
    for _, label, x in test:
        predicted = np.mean(((centers - x) / scale) ** 2, axis=1).argmin()
        confusion[keys.index(label), predicted] += 1
    return dict(
        labels=keys,
        correct=int(np.trace(confusion)),
        total=len(test),
        confusion=confusion.tolist(),
    )


def audit(root):
    design = json.loads((root / "design.json").read_bytes())
    matched = defaultdict(list)
    for spec in design["episodes"]:
        matched[(spec["group"], spec["variant"], spec.get("affect_probe"))].append(spec)
    splits, sources, reasons, rooms, group_splits = (
        Counter(),
        Counter(),
        Counter(),
        defaultdict(set),
        defaultdict(set),
    )
    free, held, affect = [], [], defaultdict(dict)
    hold_intervals, max_head_drift, active, rows = 0, 0.0, 0, 0
    class_counts = Counter()
    for specs in matched.values():
        if {s["profile"] for s in specs} != set(PROFILES) or len(specs) != len(
            PROFILES
        ):
            raise ValueError("incomplete matched personality set")
        settings = set()
        for spec in specs:
            split = spec["split"]
            label = spec["profile"]
            path = root / split / spec["id"]
            data = json.loads((path / "episode.json").read_bytes())
            teacher = json.loads((path / "teacher.json").read_bytes())
            trace = np.load(path / "measured.npy")
            assert np.isfinite(trace).all() and len(trace) == 50 * spec["duration"]
            obs = data["steps"][0]["observation"]
            assert PROFILES[label].direction in obs["system"]
            assert all(
                "profile" not in row["observation"]
                and "affect_probe" not in row["observation"]
                for row in data["steps"]
            )
            settings.add(
                (
                    spec["room"],
                    spec["perch"],
                    json.dumps(teacher["requests"], sort_keys=True),
                    json.dumps(teacher["audio"], sort_keys=True),
                    tuple(obs["modes"]),
                    tuple(obs["state"]),
                    digest(path / "0.png"),
                    digest(path / "audio.wav"),
                    digest(path / "own_audio.wav"),
                )
            )
            rooms[split].add(spec["room"])
            group_splits[spec["group"]].add(split)
            splits[split] += 1
            class_counts[label] += 1
            positive = sum(bool(row["action"]["count"]) for row in data["steps"])
            active += positive
            rows += len(data["steps"])
            decisions = teacher["decisions"]
            for event in decisions:
                sources[event["source"]] += 1
                reasons.update(reason for _, reason in event["rejections"])
                assert (event["source"] == "blocked") == (
                    event["admitted"]["count"] == 0
                )
            cue = teacher["audio"][0]["at"]
            hold = next(
                (d["at"] for d in teacher["requests"] if d["kind"] == "hold"), None
            )
            if hold is None or hold > ((cue + 49) // 50 + 4) * 50:
                free.append((split, label, signature(trace, cue, list(range(9)))))
            if hold is not None:
                tick = ((hold + 11) // 12) * 12 + 8
                # Head hold includes the torso and all three translations in this corpus.
                drift = np.ptp(trace[tick:, :4], axis=0)
                max_head_drift = max(max_head_drift, float(drift.max()))
                if drift.max() > 1.4 or np.ptp(trace[tick:, 6:], axis=0).max() > 0.001:
                    raise ValueError(f"hold drift in {spec['id']}")
                hold_intervals += 1
                utter = next(
                    (
                        e
                        for e in teacher["audio"]
                        if e["role"] == "self"
                        and e["at"] >= hold
                        and e["act"] in ("yes", "no", "unsure")
                    ),
                    None,
                )
                if utter:
                    held.append((split, label, signature(trace, utter["at"], [4, 5])))
            if "affect_probe" in spec:
                key = (spec["group"], spec["variant"], label)
                affect[key][spec["affect_probe"]] = signature(
                    trace, cue, list(range(9))
                )
        if len(settings) != 1:
            raise ValueError("nuisance inputs differ across a matched personality set")
    assert all(len(v) == 1 for v in group_splits.values())
    if len(rooms) > 1:
        assert (
            not rooms["train"] & rooms["test"]
            and not rooms["train"] & rooms["validation"]
            and not rooms["validation"] & rooms["test"]
        )
    distances = defaultdict(list)
    for conditions in affect.values():
        if len(conditions) != 4:
            continue
        for k in ("high", "low"):
            for mode, a, b in (
                ("valence", f"v-high-a-{k}", f"v-low-a-{k}"),
                ("arousal", f"v-{k}-a-high", f"v-{k}-a-low"),
            ):
                distances[mode].append(
                    float(np.sqrt(np.mean((conditions[a] - conditions[b]) ** 2)))
                )
    return dict(
        episodes=sum(splits.values()),
        situations=len(group_splits),
        matched_sets=len(matched),
        episodes_by_split=splits,
        per_profile=class_counts,
        decisions=rows,
        positive_labels=active,
        teacher_sources=sources,
        rejection_reasons=reasons,
        head_holds=hold_intervals,
        max_held_head_or_torso_drift_deg=max_head_drift,
        affect_contrasts={
            k: dict(
                count=len(v), changed=sum(x > 0.001 for x in v), rms=float(np.mean(v))
            )
            for k, v in distances.items()
        },
        free_1hz_pose_probe=classify(free),
        held_1hz_antenna_probe=classify(held),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.write_text(json.dumps(audit(args.root), indent=2))
