"""Turn held-out camera traces into side-by-side 50 Hz simulation inputs."""

import json
from dataclasses import asdict, astuple
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.io import wavfile

from loopy.motion.body import Pose
from loopy.motion.reach import WriterCheck
from loopy.perception.mirror_policy import MirrorPolicy

from ..panel import NEUTRAL
from ..sequence.linkage import controls, initialized
from .social_data import schedule
from .social_replay import track

# Deliberate examples, a loss of sight, a counterexample and a neutral scene.
PICKS = [
    (40, "An ear leads the tilt"),
    (4, "A long tilt gets one answer"),
    (1, "Moving closer"),
    (77, "Moving back"),
    (8, "The face leaves the frame"),
    (170, "A small tilt during speech"),
    (37, "A missed retreat"),
    (52, "A small, repeated bob"),
]


def run(take, policy):
    start = Pose(*NEUTRAL)
    writer = initialized(start)
    motion = writer.motion
    motion.reach = WriterCheck("refined")
    motion.body_policy = SimpleNamespace(
        effect=None,
        sample=lambda now, hold: Pose(**writer.reference),
        request_owns_body=lambda: False,
        can_follow_face=lambda now: False,
    )
    result = track(
        take, policy, trace=True, origin=start, fit_tilt=motion._fit_mirrored_tilt
    )
    frames = result.pop("samples")
    packets = [
        Pose(roll=r, pitch=p, x=mm / 1000.0, right=right, left=left)
        for t, r, mm, right, left, face, dist, phase, p in frames
    ]
    # Route the executor's targets through the actual conversation slew and
    # clearance checks before inverting to simulator actuator controls.
    writer.queue = iter(asdict(pose) for pose in packets)
    timeline = []
    path = []
    values = []
    for i, row in enumerate(frames):
        writer.step((31 + i) / 50)
        path.append(controls(writer))
        values.append(astuple(writer.measured))
        timeline.append(
            [
                row[5] if row[5] is not None else 0.0,
                row[6] if row[6] is not None else 0.0,
                row[6] is not None,
                writer.measured.roll,
                writer.measured.x * 1000,
            ]
        )
    return (
        np.asarray(path),
        np.asarray(timeline, dtype=float),
        result,
        np.asarray(values),
    )


AUDIT = [
    (0, "A quick answer"),
    (48, "The face disappears"),
    (61, "Moving closer"),
    (77, "Moving back"),
    (65, "A tilt at low frame rate"),
    (4, "One answer to a held tilt"),
    (55, "A false start"),
    (52, "A small, repeated bob"),
]


def build(root, output="mirror", audit=False):
    picks = AUDIT if audit else PICKS
    folder = root / output
    folder.mkdir(exist_ok=True)
    takes = {
        i: t
        for i, t in enumerate(
            schedule("audit" if audit else "test", max(k for k, _ in picks) + 1)
        )
        if i in dict(picks)
    }
    policy = MirrorPolicy(root / ("calibrated" if audit else "anchored") / "policy.npz")
    data = {}
    clips = []
    stats = []
    n = 0
    for j, (i, title) in enumerate(picks):
        take = takes[i]
        left, ls, lr, lm = run(take, None)
        right, rs, rr, rm = run(take, policy)
        size = 2 * (len(left) // 2)
        shape = np.array([left[:size], right[:size]])
        if not np.isfinite(shape).all() or not np.allclose(ls[:, :3], rs[:, :3]):
            raise ValueError("camera mismatch")
        data[f"scene_{j}"] = shape
        data[f"levels_{j}"] = np.zeros((size // 2, 2))
        data[f"social_{j}"] = np.c_[ls[:size:2], rs[:size:2, 3:]]
        data[f"axis_{j}"] = take.axis
        clips.append(
            dict(
                scene=j + 1,
                id=f"camera-{i}",
                panel="mirror",
                X="reflex",
                Y="learned",
                seconds=size / 50,
                identical=bool(np.array_equal(*shape)),
            )
        )
        sx = dict(
            scene=i,
            rate=take.rate,
            axis=take.axis,
            expected=take.invite,
            reference=lr,
            model=rr,
            max_command_difference=np.max(np.abs(lm - rm), axis=0).tolist(),
        )
        stats.append(sx)
        print(
            i,
            title,
            "max angular separation",
            round(sx["max_command_difference"][0], 2),
            "lean mm",
            round(sx["max_command_difference"][6] * 1000, 2),
        )
        n += size
    np.savez_compressed(folder / "scenes.npz", titles=[s for _, s in picks], **data)
    # Deliberately silent. Keep identical chapter and mux checks for the edit.
    wavfile.write(folder / "review.wav", 16000, np.zeros(n * 320, dtype=np.int16))
    (folder / "key.json").write_text(json.dumps(clips, indent=2))
    (folder / "measurements.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--output", default="mirror")
    p.add_argument("--audit", action="store_true")
    build(**vars(p.parse_args()))
