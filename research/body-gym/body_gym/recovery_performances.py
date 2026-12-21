"""Teach a visible retreat after a partially executed expressive performance."""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from body_gym.actions import json_action
from body_gym.controller import Writer, pack
from body_gym.conversation_contract import FACTOR, FIELD
from body_gym.conversation_corpus import retime, verify
from body_gym.event_rewards import gestures
from body_gym.style_bank import LIMIT, origin
from loopy.motion.body import Pose
from loopy.motion.pose_goals import ConversationalGoals


def recover(item):
    index, row = item
    fields = np.zeros(9)
    fields[FIELD] = row["origin"] * LIMIT / FACTOR
    start = dict(zip(Pose.__dataclass_fields__, fields, strict=True))
    writer = Writer(start, goal_type=ConversationalGoals)
    scene = SimpleNamespace(writer=writer, pose_history=[])
    for t in range(25):
        writer.step(t / 50)
    previous = {k: np.asarray(v) for k, v in row["action"].items()}
    try:
        writer.submit(verify(scene, previous, 25))
    except ValueError:
        return None
    frames = 20 + 12 * (index % 4)
    for t in range(25, 25 + frames):
        writer.step((t + 1) / 50)
        scene.pose_history.append(writer.measured.body)
    measured = writer.measured
    valence, arousal, _ = row["modes"]
    # The retreat crosses the resting plane even when the last gesture leaned
    # into the conversation. Other look-direction axes continue to face the subject.
    backward = min(-4.2, measured.x * 1000 - 4.4) - 0.8 * arousal
    side = row["direction"]
    peaks = dict(
        forward_mm=backward,
        roll_deg=side * (2 + arousal),
        right_antenna_deg=-8 - 4 * arousal,
        left_antenna_deg=15 + 8 * arousal,
    )
    settle = dict(peaks, forward_mm=backward + 0.8)
    action = pack(
        [(peaks, 0.48 + 0.10 * (1 - arousal), 0.21), (settle, 0.34, 0.14)],
        ConversationalGoals,
    )
    candidate = retime(action, measured, 1.0)
    if candidate is None:
        return None
    try:
        admitted = verify(scene, candidate, 25 + frames)
    except ValueError:
        return None
    trace = [astuple(measured)]
    writer.submit(admitted)
    for t in range(100):
        trace.append(writer.step((26 + frames + t) / 50))
    if [k for k, _ in gestures(np.array(trace))] != ["retreat"]:
        return None
    return dict(
        kind="recover-uncertain",
        system=row["system"],
        modes=row["modes"],
        direction=side,
        origin=origin(astuple(measured)).tolist(),
        action=json_action(admitted),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rows = json.loads((args.base / "delivery-performances.json").read_bytes())
    with ProcessPoolExecutor(14) as workers:
        recovered = [
            r
            for r in workers.map(recover, enumerate(rows), chunksize=4)
            if r is not None
        ]
    assert len({r["system"] for r in recovered}) == len({r["system"] for r in rows})
    shutil.copytree(args.base, args.out)
    (args.out / "delivery-performances.json").write_text(
        json.dumps(rows + recovered, separators=(",", ":"))
    )
    print(len(recovered), "verified retreats", flush=True)
