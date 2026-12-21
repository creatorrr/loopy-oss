"""Transfer the timing of a complete demonstrated tilt to a new starting pose."""

import argparse
import json
from pathlib import Path

import numpy as np

from .actions import empty_action
from .conversation_contract import AXES


def fit(rows):
    """Fit roll progress across poses; an interrupted sequence lacks a final pose."""
    roll = AXES.index("roll_deg")
    profiles = {}
    for sign in (-1, 1):
        rows_on_side = [r for r in rows if r["label"] == f"tilt/{sign}" and r["tempo"] == "slow"]
        for amount in sorted({r["amount"] for r in rows_on_side}):
            performances = [r for r in rows_on_side if r["amount"] == amount]
            timings = [(t, a["seconds"][:a["count"]]) for t, a in performances[0]["actions"]]
            if not timings or timings[0][0] != 0 or any(not len(times) for _, times in timings):
                raise ValueError("Missing starting waypoint in tilt demonstration")
            axes = np.asarray(performances[0]["actions"][0][1]["axes"][0], dtype=bool)
            starts, ends, traces = [], [], []
            for row in performances:
                if [(t, a["seconds"][:a["count"]]) for t, a in row["actions"]] != timings:
                    raise ValueError("Inconsistent tilt demonstration timing")
                if any(not np.all(np.asarray(a["axes"][:a["count"]]) == axes) for _, a in row["actions"]):
                    raise ValueError("Inconsistent active axes in tilt demonstration")
                steps = [target for _, a in row["actions"] for target in a["target"][:a["count"]]]
                starts.append(row["initial"][roll])
                ends.append(steps[-1])
                traces.append(np.asarray(steps)[:, roll])
            start = np.asarray(starts)
            distance = np.asarray(ends)[:, roll] - start
            if distance @ distance < 1e-8:
                raise ValueError("The demonstrated tilts have no measurable travel")
            progress = (distance @ (np.asarray(traces) - start[:, None])) / (distance @ distance)
            packets = []
            offset = 0
            for at, seconds in timings:
                stop = offset + len(seconds)
                packets.append(dict(at=at, seconds=seconds, progress=progress[offset:stop].tolist()))
                offset = stop
            profiles[f"{sign}/{amount}"] = dict(
                axes=axes.astype(int).tolist(), target=np.median(ends, axis=0).tolist(),
                packets=packets, examples=len(performances),
            )
    if not profiles:
        raise ValueError("Missing slow tilt demonstrations")
    return profiles


def action_at(profile, age, start, torso_fit, measured_heading):
    start = np.asarray(start)
    end = np.array(profile["target"], dtype=float)
    end[torso_fit["output_index"]] = np.clip(
        measured_heading * torso_fit["slope"] + torso_fit["intercept"], *torso_fit["range"]
    )
    packet = next(p for p in reversed(profile["packets"]) if p["at"] <= age + .03)
    count = len(packet["seconds"])
    action = empty_action(len(start))
    progress = np.asarray(packet["progress"])[:, None]
    axes = np.asarray(profile["axes"], dtype=bool)
    action["count"] = count
    action["axes"][:count] = axes
    action["seconds"][:count] = packet["seconds"]
    action["target"][:count, axes] = start[axes] + progress * (end[axes] - start[axes])
    return packet["at"], action


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    profiles = fit(json.loads(args.examples.read_text()))
    with args.output.open("x") as f:
        json.dump(profiles, f, indent=2)
        f.write("\n")
