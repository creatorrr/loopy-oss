"""Realize train-split quiet-room performances from the robot's current pose."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from loopy.motion.expression import SLEW
from loopy.motion.pose_goals import ConversationalGoals

from .actions import empty_action
from .conversation_contract import AXES, FACTOR
from .style_bank import LIMIT, origin

YAW = AXES.index("yaw_deg")
BODY = AXES.index("body_yaw_deg")
SPEED = (
    np.array([SLEW[entry[0]] for entry in ConversationalGoals.axes.values()]) * FACTOR
)


def build(checkpoint, output, timing=None):
    # Reduced corrections and complete looks have different purposes. Keep the
    # observed, full gaze endpoints for each side on an unconstrained quiet start.
    source = json.loads((checkpoint / "quiet-scans.json").read_bytes())
    rows = []
    for side in ("positive", "negative"):
        samples = [r for r in source["samples"] if r["kind"] == "quiet-" + side]

        def final_yaw(row):
            a = row["action"]
            active = [i for i in range(a["count"]) if a["axes"][i][YAW]]
            return a["target"][active[-1]][YAW]

        extent = np.median([abs(final_yaw(r)) for r in samples])
        for r in samples:
            finish = final_yaw(r)
            if (
                abs(finish) < 0.95 * extent
                or abs(finish - r["origin"][YAW]) < extent / 2
            ):
                continue
            rows.append(dict(r, kind="ambient-" + side))
    if len({r["kind"] for r in rows}) != 2:
        raise ValueError("missing complete quiet looks on either side")
    schedules = (json.loads(timing.read_bytes()) if timing else source)["schedules"]
    if not all("from_start" in r for r in schedules):
        raise ValueError(
            "rebuild scan timing from the training corpus or pass --timing with session-relative onsets"
        )
    shutil.copytree(checkpoint, output)
    (output / "ambient.json").write_text(
        json.dumps(dict(samples=rows, schedules=schedules), separators=(",", ":"))
    )
    print("complete quiet performances", len(rows))


def gaze_action(sample, state):
    """Transfer each demonstrated gaze phase to the distance still to travel."""
    a = sample["action"]
    start = origin(state)
    old = np.array(sample["origin"])
    n = a["count"]
    targets = np.asarray(a["target"][:n]).copy()
    masks = np.asarray(a["axes"][:n], bool)
    for axis in (YAW, BODY):
        active = np.flatnonzero(masks[:, axis])
        if not len(active):
            continue
        end = targets[active[-1], axis]
        distance = end - old[axis]
        if abs(distance) > 0.01:
            phase = np.clip((targets[active, axis] - old[axis]) / distance, 0, 1)
            targets[active, axis] = start[axis] + phase * (end - start[axis])
    # Retain the demonstrated phrasing. A longer initial travel can require
    # removing an intermediate beat to fit the writer's two-second horizon.
    indices = list(range(n))
    while indices:
        result = empty_action(9)
        prev = start.copy()
        for j, i in enumerate(indices):
            dest = np.where(masks[i], targets[i], prev)
            min_time = np.max(abs(dest - prev) * LIMIT / SPEED) * np.pi / 2 + 0.06
            travel, hold = a["seconds"][i]
            result["axes"][j] = masks[i]
            result["target"][j] = np.where(masks[i], dest, 0)
            result["seconds"][j] = [np.ceil(25 * max(travel, min_time)) / 25, hold]
            prev = dest
        result["count"] = len(indices)
        if result["seconds"].sum() <= 2.00001:
            return result
        indices.pop(0)
    return empty_action(9)


def quiet_action(bank, obs):
    """Return None when another perception or instruction should drive the body."""
    if (
        obs.get("system2_directed", False)
        or "modes" not in obs
        or "coverage" not in obs
    ):
        return None
    if (
        obs.get("sound_direction", [0, 0, 0, 0])[1]
        or np.max(np.abs(obs["audio"]), initial=0) > 0.05
    ):
        return None
    # Defer to the vision backbone if a stationary camera sees a scene change.
    poses = np.asarray(obs["poses"][-2:])
    frames = np.asarray(obs["rgb"][-2:])[:, ::8, ::8].astype(np.int16)
    if (
        np.max(abs(poses[1, :4] - poses[0, :4])) < 1
        and np.mean(abs(frames[1] - frames[0])) > 4
    ):
        return None
    first, interval = bank.ambient_timing.cadence(
        obs.get("performance_style", obs["system"]), obs["modes"][2], directed=False
    )
    age = float(obs["time"][0]) - float(obs["issued"][0])
    if age < first:
        return None
    if obs["remaining"][0] > 0.06 or (age - first) % interval > 0.52:
        return empty_action(9)
    coverage = obs["coverage"]
    side = "positive" if min(coverage[3:]) > min(coverage[:2]) else "negative"
    if "trained-" + side in bank.groups:
        # A held-out starting pose can still be several degrees away from
        # the nearest verified correction. Fit its travel to the observed pose.
        return gaze_action(bank.sample("trained-" + side, obs), obs["state"])
    sample = bank.sample("ambient-" + side, obs)
    return gaze_action(sample, obs["state"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--timing", type=Path)
    args = parser.parse_args()
    build(args.checkpoint, args.output, args.timing)
