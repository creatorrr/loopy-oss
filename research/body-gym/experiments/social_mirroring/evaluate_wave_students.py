"""Select on development data, then replay frozen wave students on untouched splits."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from body_gym.wave_student import MOTOR_SCALE, TIME_SCALE, WaveStudent, student_packet
from body_gym.wave_variations import PHRASES, head_greeting
from distill_wave_rows import score_path

from loopy.motion.body import Pose
from loopy.motion.body_policy import decode_plan
from loopy.motion.generated import validate_path
from loopy.motion.pose_goals import ConversationalGoals
from loopy.motion.reach import WriterCheck


def evaluate_direct(args):
    vector, m, c, name, tempo = args
    if vector[32] < 0:
        return None
    action = student_packet(vector[:32], c)
    if action is None:
        return None
    origin = Pose(*c)
    try:
        poses, _ = decode_plan(
            action, Pose(*m), origin, ConversationalGoals, writer_origin=True
        )
        if not head_greeting(poses):
            return None
        validate_path(poses, origin, WriterCheck(), {})
    except ValueError:
        return None
    return score_path(poses, name, tempo)


def kinematic_preference(rows):
    # A cheap movement-only control sees waypoint timing and displacement.
    # It has no candidate feasibility labels and performs no IK rehearsal.
    values = rows["candidate"][:, :, :32].reshape(*rows["candidate"].shape[:2], 4, 8)
    moves = values[:, :, :, :6] * MOTOR_SCALE
    timing = values[:, :, :, 6:] * TIME_SCALE
    roll, pitch = moves[:, :, :, 0], moves[:, :, :, 1]
    span_roll = roll.max(2) - roll.min(2)
    span_pitch = pitch.max(2) - pitch.min(2)
    first = np.maximum(np.abs(roll[:, :, 0]), np.abs(pitch[:, :, 0]))
    return (
        0.25 * np.clip(first / 9.0, 0, 1)
        + 0.24 * np.clip(span_roll / 17.0, 0, 1)
        + 0.19 * np.clip(span_pitch / 11.0, 0, 1)
        + 0.14 * np.clip(1 - (timing[:, :, :, 0].sum(2) - 1.35) / 0.65, 0, 1)
        + 0.18 * np.clip(np.minimum(roll.max(2), -roll.min(2)) / 5.0, 0, 1)
    )


def summaries(rows, order, raw_direct=None):
    scores = rows["scores"]
    available = rows["present"]
    n = len(scores)
    eligible = (scores[:, :, 0] >= 0).any(axis=1)
    delivered = []
    first_quality = []
    tries = []
    top3 = []
    first = []
    extra = 0
    for i in range(n):
        result = None
        attempt = 0
        if raw_direct is not None:
            attempt = 1
            result = raw_direct[i]
        for j in order[i]:
            if not available[i, j]:
                continue
            if result is not None:
                break
            attempt += 1
            if scores[i, j, 0] >= 0:
                result = scores[i, j]
        if not eligible[i]:
            extra += int(raw_direct is not None and raw_direct[i] is not None)
            continue
        if result is None:
            raise RuntimeError("ordered fallback lost an eligible greeting")
        delivered.append(result)
        if raw_direct is None:
            j = order[i, 0]
            raw = scores[i, j] if scores[i, j, 0] >= 0 else None
        else:
            raw = raw_direct[i]
        first.append(raw is not None)
        first_quality.append(raw[0] if raw is not None else 0.0)
        top3.append(attempt <= 3)
        tries.append(attempt)
    d = np.array(delivered)
    return dict(
        rows=n,
        eligible=int(eligible.sum()),
        first_admitted=int(sum(first)),
        within_three=int(sum(top3)),
        completed=len(delivered),
        direct_extra_clear_on_catalog_negative=extra,
        mean_first_utility=float(np.mean(first_quality)),
        mean_utility=float(d[:, 0].mean()),
        mean_attempts=float(np.mean(tries)),
        p95_attempts=float(np.percentile(tries, 95)),
        early_deg=float(d[:, 1].mean()),
        roll_deg=float(d[:, 2].mean()),
        pitch_deg=float(d[:, 3].mean()),
        onset_s=float(d[:, 4].mean()),
        duration_s=float(d[:, 5].mean()),
        max_gaze_error_deg=float(d[:, 6].max()),
    )


def score_split(data, models, pool):
    default = np.broadcast_to(
        np.arange(data["present"].shape[1]), data["present"].shape
    )

    def order(scores):
        return np.argsort(
            -np.where(data["present"], scores, -1e5), axis=1, kind="stable"
        )

    results = {
        "v60_paced": summaries(data, default),
        "movement_only": summaries(data, order(kinematic_preference(data))),
        "writer_oracle": summaries(data, order(data["scores"][:, :, 0])),
    }
    for name, path in models:
        model = WaveStudent(path)
        y = model.output(data["x"], data["candidate"])
        if model.direct:
            args = [
                (vec, m, c, tuple(PHRASES)[x[-3:].argmax()], x[22])
                for vec, m, c, x in zip(
                    y, data["measured"], data["command"], data["x"], strict=True
                )
            ]
            raw = list(pool.map(evaluate_direct, args, chunksize=8))
            results[name] = summaries(data, default, raw)
        else:
            results[name] = summaries(data, order(y))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("phase", choices=("select", "test"))
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument(
        "--visibility",
        action="store_true",
        help="select by final utility at 80% first admission",
    )
    a = p.parse_args()
    models = sorted(
        (f.parent.name, f) for f in (a.root / "students").glob("*/student.npz")
    )
    if not models:
        raise ValueError("no trained weights")
    if a.phase == "select":
        splits = ["dev"]
    else:
        name = json.loads((a.root / "selection.json").read_text())["selected"]
        models = [
            m
            for m in models
            if m[0] == name or a.visibility and m[0] == "expanded_joint"
        ]
        splits = ["test", "historical", "attended"]
    with ProcessPoolExecutor(a.jobs) as pool:
        for split in splits:
            with np.load(a.root / (split + ".npz")) as z:
                data = {k: z[k] for k in z.files}
            results = score_split(data, models, pool)
            (a.root / (split + "-results.json")).write_text(
                json.dumps(results, indent=2) + "\n"
            )
            print(
                split,
                [
                    (
                        k,
                        r["first_admitted"],
                        round(r["mean_first_utility"], 3),
                        round(r["mean_attempts"], 2),
                    )
                    for k, r in results.items()
                ],
                flush=True,
            )
            if a.phase == "select":
                criterion = "highest mean first-choice writer-checked utility, failures score zero"
                candidates = models
                metric = "mean_first_utility"
                if a.visibility:
                    metric = "mean_utility"
                    criterion = "highest final utility with full available coverage and at least 80% first admission"
                    candidates = [
                        m
                        for m in models
                        if results[m[0]]["completed"] == results[m[0]]["eligible"]
                        and results[m[0]]["first_admitted"]
                        >= 0.80 * results[m[0]]["eligible"]
                    ]
                    if not candidates:
                        raise ValueError(
                            "no checkpoint met the development admission gate"
                        )
                chosen = max(
                    candidates,
                    key=lambda m: (
                        results[m[0]][metric],
                        results[m[0]]["mean_utility"],
                        -results[m[0]]["mean_attempts"],
                    ),
                )[0]
                (a.root / "selection.json").write_text(
                    json.dumps(
                        dict(
                            selected=chosen,
                            split="dev",
                            criterion=criterion,
                        ),
                        indent=2,
                    )
                    + "\n"
                )


if __name__ == "__main__":
    main()
