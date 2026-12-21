"""Local-only diagnostic replay of sampled eye angles, never media or text."""

import json
import sys
from pathlib import Path

from .social_data import Exposure, Sample, Take
from .social_replay import MirrorPolicy, track

FILES = (
    "physical-lean",
    "physical-voice-and-tracking",
    "responsive-noisy-room",
    "loopy-face-steady-after",
    "loopy-face-steady-after2",
)


def recorded(folder, name):
    frames = []
    last = object()
    first = None
    angle_count = 0
    for line in (folder / (name + ".jsonl")).read_text().splitlines():
        row = json.loads(line)
        tilt = row["tilt"]
        stamp = row["t"]
        count = tilt["responses"]
        if first is None:
            first = stamp
            start_count = count
        t = stamp - first
        angle = tilt["raw_eye_tilt_deg"]
        if angle == last:
            continue
        last = angle
        if angle is not None:
            angle_count += 1
        # The status log has no raw bounding boxes, exposure times, talking
        # indicator paired with an exposure, or calibrated detector score.
        # Duplicate status polls do not count as new evidence.
        value = None if angle is None else Sample(t, angle, 0.0, 0.0, 0.75)
        frames.append(Exposure(t, value, (False, False)))
    take = Take(
        name,
        0,
        1,
        0.0,
        0.0,
        t,
        0.0,
        0.0,
        tuple(frames),
        t + 1.0,
        (-10.0, -9.0),
        (False, False),
        False,
        False,
    )
    return take, dict(
        duration=round(t, 2),
        distinct_exposures_proxy=angle_count,
        logged_responses=count - start_count,
    )


def replay(root, policy_folder):
    result = {}
    policy = MirrorPolicy(root / policy_folder / "policy.npz")
    for name in FILES:
        take, out = recorded(root.parent / "loopy-face-follow-v2", name)
        for key, arm in (("reference", None), ("model", policy)):
            z = track(take, arm)
            g = z["gestures"][0]
            out[key] = dict(
                starts=g["starts"],
                sign=g["directions"],
                replies=len(g["starts"]),
                maximum=g["peak"],
                stale=z["stale"],
            )
        result[name] = out
        print(
            name,
            out["duration"],
            out["logged_responses"],
            out["reference"]["replies"],
            out["model"]["replies"],
        )
    (root / policy_folder / "local.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    replay(Path(sys.argv[1]), sys.argv[2])
