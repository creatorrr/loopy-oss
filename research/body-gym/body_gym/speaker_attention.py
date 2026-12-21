"""Transfer verified listening performances to a fresh lateral speech bearing."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from loopy.motion.body import Pose

from .actions import empty_action
from .ambient import BODY, YAW, gaze_action
from .conversation_contract import AXES, fresh_directive
from .style_bank import LIMIT, origin
from .waypoint_timing import rehearses, retime

NECK_AXES = [
    AXES.index(k) for k in ("pitch_deg", "roll_deg", "forward_mm", "lateral_mm")
]
HEIGHT = AXES.index("height_mm")
FACING_AXES = [
    YAW,
    BODY,
    AXES.index("right_antenna_deg"),
    AXES.index("left_antenna_deg"),
]


def build(checkpoint, output):
    source = json.loads((checkpoint / "style-bank.json").read_bytes())["samples"]
    examples, residuals, assists = [], [], []
    for row in source:
        if row["kind"] != "listen":
            continue
        plan = row["action"]
        target = np.asarray(plan["target"])[plan["count"] - 1]
        start = np.asarray(row["origin"])
        yaw = (target[YAW] - start[YAW]) * LIMIT[YAW]
        bearing = np.degrees(np.arcsin(np.clip(row["direction"], -1, 1)))
        if yaw * np.sign(bearing) < 5:
            continue
        residuals.append(abs(bearing - yaw))
        assists.append((target[BODY] - start[BODY]) * LIMIT[BODY] / yaw)
        examples.append(dict(row, kind="speaker-" + ("left" if yaw > 0 else "right")))
    if not examples or not all(
        any(e["kind"] == "speaker-" + s for e in examples) for s in ("left", "right")
    ):
        raise ValueError("missing verified listening turns on one or both sides")
    params = dict(
        deadband_deg=float(np.median(residuals)),
        torso_fraction=float(np.median(assists)),
        samples=examples,
    )
    shutil.copytree(checkpoint, output)
    (output / "speaker-attention.json").write_text(
        json.dumps(params, separators=(",", ":"))
    )
    print(
        len(examples),
        "listening turns",
        params["deadband_deg"],
        params["torso_fraction"],
    )


def recover_turn(plan, state, recovery):
    """Prepare the neck for a turn while preserving the learned heading and ear targets."""
    start = origin(state)
    end = start.copy()
    for i in range(plan["count"]):
        end = np.where(plan["axes"][i], plan["target"][i], end)
    first = start.copy()
    first[NECK_AXES] *= recovery["neck_fraction"]
    first[HEIGHT] = max(start[HEIGHT], recovery["height_mm"] / LIMIT[HEIGHT])
    first[[YAW, BODY]] += recovery["turn_lead"] * (
        end[[YAW, BODY]] - start[[YAW, BODY]]
    )
    last = first.copy()
    last[FACING_AXES] = end[FACING_AXES]
    targets = np.stack((first, last))
    active = np.abs(np.diff(np.stack((start, first, last)), axis=0)) > 1e-6
    if not np.all(active.any(axis=1)):
        return None
    action = empty_action(9)
    action["count"] = 2
    action["target"][:2] = targets * active
    action["axes"][:2] = active
    action["seconds"][:2, 0] = (0.20, 0.40)
    return retime(action, Pose(*state), 1)


def attend(bank, observation):
    valid, speech, lateral, age = observation.get("sound_direction", (0, 0, 0, 0))
    if not valid or not speech or age > 1 or observation["remaining"][0] > 0.06:
        return None
    angle = np.degrees(np.arcsin(np.clip(lateral, -1, 1)))
    face_error = observation.get("tracked_face_error_deg")
    if face_error is not None and abs(angle - face_error) <= 16 and not fresh_directive(observation):
        # The array and camera point to the same person. Keep the camera's
        # more precise gaze while still letting vocal affect move the body.
        return empty_action(9)
    remaining = abs(angle) - bank.listening["deadband_deg"]
    if remaining < 3:
        if bank.listening.get("maintain_aligned_gaze") and not fresh_directive(observation):
            return empty_action(9)
        return None
    sample = bank.sample("speaker-" + ("left" if angle > 0 else "right"), observation)
    a = sample["action"]
    current = origin(observation["state"])
    old = np.asarray(sample["origin"])
    targets = np.array(a["target"])
    n = a["count"]
    delta = np.copysign(remaining, angle)
    # The array supplies lateral evidence only. Re-evaluate the bearing after
    # a bounded turn instead of hypothesizing which side of the head plane spoke.
    delta = np.clip(delta, -24, 24)
    assist = bank.listening["torso_fraction"]
    fit = bank.listening.get("torso_assist")
    if fit is not None:
        # A head already turning away from its torso needs a different amount
        # of support than one turning back across it.
        head_lead = np.sign(angle) * (
            current[YAW] * LIMIT[YAW] - current[BODY] * LIMIT[BODY]
        )
        assist = fit["fractions"][
            np.searchsorted(fit["edges_deg"], head_lead, side="right")
        ]
    for axis, fraction in ((YAW, 1.0), (BODY, assist)):
        end = targets[n - 1, axis]
        span = end - old[axis]
        if abs(span) < 0.001:
            continue
        progress = np.clip((targets[:n, axis] - old[axis]) / span, 0, 1)
        targets[:n, axis] = np.clip(
            current[axis] + progress * delta * fraction / LIMIT[axis], -1, 1
        )
    sample = dict(sample, origin=current, action=dict(a, target=targets))
    state = observation["state"]
    plan = gaze_action(sample, state)
    recoveries = bank.listening.get("turn_recovery")
    if recoveries and plan["count"] and not rehearses(plan, state):
        for recovery in recoveries:
            candidate = recover_turn(plan, state, recovery)
            if candidate is not None and rehearses(candidate, state):
                return candidate
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.checkpoint, args.output)
