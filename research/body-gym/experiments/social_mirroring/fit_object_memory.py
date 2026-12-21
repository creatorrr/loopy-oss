"""Predict the ball's reappearance from the last visible track on either side of the box."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from train_scene_phases import interval_mask


def example(root, row):
    tracks = json.loads((root / "review" / (row["actor"] + "-object.json")).read_text())
    visible = interval_mask(row["ball_visible"], len(tracks))
    intervals = row["ball_visible"].split("|")
    if len(intervals) != 2:
        raise ValueError("Expected a reviewed disappearance and return")
    start = int(intervals[1].split("-")[0])
    before = [
        (r["tick"], r["ball"][0])
        for r in tracks[:start]
        if visible[r["tick"]] and r["ball"]
    ]
    after = next(
        (r["tick"], r["ball"][0])
        for r in tracks[start:]
        if visible[r["tick"]] and r["ball"]
    )
    history = before[-4:]
    velocity = float(np.polyfit(*np.asarray(history).T, 1)[0])
    tick, x = history[-1]
    return dict(
        actor=row["actor"],
        split="test" if row["actor"] == "d" else "train",
        last_tick=tick,
        last_x=x,
        velocity_per_tick=velocity,
        return_tick=after[0],
        observed_return_x=after[1],
        visible_return_tick=start,
    )


def run(root, labels):
    with labels.open() as stream:
        rows = [
            example(root, r) for r in csv.DictReader(stream) if r["clip"] == "object"
        ]
    train = [r for r in rows if r["split"] == "train"]
    dx = np.array(
        [r["velocity_per_tick"] * (r["return_tick"] - r["last_tick"]) for r in train]
    )
    dy = np.array([r["observed_return_x"] - r["last_x"] for r in train])
    gain = float(np.clip(dx @ dy / (dx @ dx), 0, 2))
    estimates = []
    for r in rows:
        # Use only observations before the disappearance. Each missing tick has
        # an estimated bearing and age. No hidden positions are labeled as seen.
        trail = []
        for tick in range(r["last_tick"] + 1, r["return_tick"] + 1):
            age = tick - r["last_tick"]
            trail.append(
                dict(
                    tick=tick,
                    age_s=age / 8,
                    estimated_x=float(
                        np.clip(r["last_x"] + gain * r["velocity_per_tick"] * age, 0, 1)
                    ),
                )
            )
        last = trail[-1]["estimated_x"]
        cv = np.clip(
            r["last_x"] + r["velocity_per_tick"] * (r["return_tick"] - r["last_tick"]),
            0,
            1,
        )
        estimates.append(
            dict(
                **r,
                before_receiving_return=trail,
                hold_error=abs(r["last_x"] - r["observed_return_x"]),
                constant_velocity_error=float(abs(cv - r["observed_return_x"])),
                motion_error=abs(last - r["observed_return_x"]),
                correct_half=(last > 0.5) == (r["observed_return_x"] > 0.5),
            )
        )
    (root / "object-memory.json").write_text(
        json.dumps(dict(gain=gain, episodes=estimates), indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("labels", type=Path)
    a = p.parse_args()
    run(a.root, a.labels)
