"""Change one modality while fixing words, body trajectory and the other modalities."""

import argparse
import json
from pathlib import Path

import numpy as np

from .actions import empty_action
from .audio import RATE
from .controller import LIMIT
from .env import BodyGym
from .policy import Policy, predict
from .teacher import demonstration


def target(action, axis):
    if action["count"] and action["axes"][0][axis]:
        return float(action["target"][0][axis] * LIMIT[axis])
    return 0.0


def paired(policy, bakes, seed, family):
    envs = [BodyGym(bakes, "test") for _ in range(2)]
    if family == "pursuit":
        opts = [{"mirror": False}, {"mirror": True}]
    else:
        opts = [{"fast": False}, {"fast": True}]
    obs = [
        e.reset(seed=seed, options=dict(family=family, **op))[0]
        for e, op in zip(envs, opts, strict=True)
    ]
    if family == "listen":
        # First policy decision after the faster speaker has been quiet for 0.25s.
        last = np.flatnonzero(np.abs(envs[1].audio) > 0.025)[-1] / RATE
        steps = int(np.ceil((last + 0.25) * 4))
    else:
        steps = 4
    for _ in range(steps):
        obs = [e.step(empty_action())[0] for e in envs]
    for k in ("system", "instruction", "affect", "time", "poses", "state"):
        np.testing.assert_array_equal(obs[0][k], obs[1][k])
    np.testing.assert_array_equal(
        obs[0]["audio" if family == "pursuit" else "rgb"],
        obs[1]["audio" if family == "pursuit" else "rgb"],
    )
    axis = 0 if family == "pursuit" else 1
    teacher = [
        target(demonstration(e, o), axis) for e, o in zip(envs, obs, strict=True)
    ]
    student = [target(a, axis) for a in predict(policy, obs)]
    return dict(
        seed=seed,
        seconds=float(obs[0]["time"][0]),
        teacher_deg=teacher,
        student_deg=student,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bakes", type=Path)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    p = Policy("cuda", args.checkpoint).eval()
    data = {}
    for family in ("pursuit", "listen"):
        rows = [paired(p, args.bakes, i, family) for i in range(30000, 30016)]
        expert = np.array([r["teacher_deg"] for r in rows])
        student = np.array([r["student_deg"] for r in rows])
        delta = np.diff(expert, axis=1).flatten()
        observed = np.diff(student, axis=1).flatten()
        selected = np.abs(delta) > 1
        data[family] = dict(
            pairs=len(rows),
            informative_pairs=int(selected.sum()),
            sign_correct=int(
                (np.sign(delta[selected]) == np.sign(observed[selected])).sum()
            ),
            teacher_mean_abs_delta=float(np.abs(delta).mean()),
            student_mean_abs_delta=float(np.abs(observed).mean()),
            rows=rows,
        )
    args.out.write_text(json.dumps(data, indent=2))
