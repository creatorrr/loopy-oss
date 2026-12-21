"""Fit a wave recovery from rehearsed poses and compare it with a recorded greeting."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, astuple
from itertools import product
from pathlib import Path

import numpy as np
from body_gym.social_gestures import SocialGestures, packet, recovery_conditions
from body_gym.waypoint_timing import rehearses
from fit_beats import fit_phase_loss
from scipy.spatial.transform import Rotation

from loopy.motion.body import Pose
from loopy.motion.body_policy import decode_plan
from loopy.motion.pose_goals import ConversationalGoals
from loopy.motion.reach import WriterCheck


def greeting_beats(path):
    """Use the two successive rolls in the middle of the pinned Marionette greeting."""
    recording = json.loads(path.read_text())
    clock = np.asarray(recording["time"])
    transforms = np.array([s["head"] for s in recording["set_target_data"]])
    roll = Rotation.from_matrix(transforms[:, :3, :3]).as_euler("xyz", degrees=True)[
        :, 0
    ]
    peaks = []
    for low, high, direction in ((2.29, 2.52, 1), (2.52, 2.73, -1), (2.73, 2.96, 1)):
        indices = np.flatnonzero((clock >= low) & (clock < high))
        peaks.append(indices[np.argmax(direction * roll[indices])])
    middle = (roll[peaks[0]] + roll[peaks[1]]) / 2
    return dict(times=clock[peaks].tolist(), rolls=(roll[peaks] - middle).tolist())


def synthetic_starts(seed, size):
    rng = np.random.default_rng(seed)
    check = WriterCheck()
    cases = []
    for i in range(size):
        # Sample the clearance boundary across orientations, including sparse
        # genuinely unreachable requests. Keep seeds disjoint across splits.
        body = rng.uniform(-23, 23)
        pitch_span = ((-16, -10), (-10, -4), (-4, 4), (4, 13))[i % 4]
        origin = Pose(
            roll=rng.uniform(-6, 6),
            pitch=rng.uniform(*pitch_span),
            yaw=body + rng.uniform(-15, 15),
            body=body,
            right=-12,
            left=12,
            x=rng.uniform(-0.001, 0.001),
            y=rng.uniform(-0.001, 0.001),
        )
        row = asdict(origin)
        heights = np.linspace(-0.006, 0.011, 35)
        legal = [z for z in heights if check.goal_clear(dict(row, z=z))]
        if legal:
            row["z"] = float(
                min(
                    0.012,
                    legal[0]
                    + rng.choice([-0.001, 0.00005, 0.0003, 0.001, 0.003, 0.006]),
                )
            )
        else:
            row["z"] = 0.012
        command = np.asarray(astuple(Pose(**row)))
        measured = command.copy()
        measured[[0, 1, 2, 8]] += rng.normal(0, [0.5, 0.55, 1.1, 0.00045])
        cases.append(
            dict(
                measured=measured.tolist(),
                command=command.tolist(),
                modes=[rng.uniform(-0.7, 0.85), rng.uniform(0.15, 0.95), 0.8],
                style=int(rng.integers(10)),
                tempo=int(rng.integers(-1, 2)),
            )
        )
    return cases


def recorded_starts(folder):
    groups = {}
    for name in ("wave-probe", "curious-comparison", "reload-continuation"):
        rows = [
            r
            for line in (folder / (name + ".jsonl")).read_text().splitlines()
            if (r := json.loads(line)).get("phase") == "awake" and "command" in r
        ]
        group = []
        for idx in np.linspace(0, len(rows) - 1, 32, dtype=int):
            command = list(astuple(Pose(**rows[idx]["command"])))
            v = rows[idx]["measured"]
            measured = [
                *(v[k] for k in ("roll", "pitch", "yaw", "body")),
                *command[4:6],
                *(v[k + "_mm"] / 1000 for k in ("x", "y", "z")),
            ]
            modes = (
                [0.10, 0.35, 0.20]
                if name == "reload-continuation"
                else [0.45, 0.85, 0.90]
            )
            group.append(
                dict(command=command, measured=measured, style=8, modes=modes, tempo=0)
            )
        groups[name] = group
    return groups


def labels(task):
    case, reference = task
    origin, measured = case["command"], case["measured"]
    if not WriterCheck().goal_clear(asdict(Pose(*origin))):
        return None, None
    strength = case["modes"][1]
    span = 0.80 + 0.22 * strength
    duration = 1.0 - 0.09 * case["tempo"] - 0.08 * (strength - 0.5)
    # Pitch down first when the person is high. When the person is low,
    # pitch up to obtain the same clearance and visible bob.
    away = float(np.clip(-origin[1] / 6, -1, 1))
    result = []
    for ref in (False, True):
        if ref:
            roll1, roll2 = reference["rolls"][:2]
            dt1, dt2 = np.diff(reference["times"])
        else:
            roll1, roll2 = 7.0, -6.0
            dt1 = dt2 = 0.32
        for prep, height in product((2.5, 4.0, 6.0), (1.0, 3.0, 5.0)):
            values = np.array(
                [
                    [away * prep, 0.0, height, 0.24],
                    [away * prep + 2.2, roll1 * span, height + 1.0, dt1],
                    [away * prep, roll2 * span, height, dt2],
                    [0.0, 0.0, 0.0, 0.34],
                ]
            )
            values[:, 3] *= duration
            action = packet(origin, values)
            if action is not None and rehearses(
                action, measured, commanded_state=origin
            ):
                result.append(values.ravel())
                break
        else:
            result.append(None)
    return tuple(result)


def fit_wave(features, targets):
    ridge = 0.3
    start = np.linalg.solve(
        features.T @ features + ridge * np.eye(features.shape[1]), features.T @ targets
    )
    weights = fit_phase_loss(features, targets, start, ridge, "wave")
    # All teachers restore the starting pose. Phase-loss coupling can shift
    # an otherwise constant output slightly beyond the clearance boundary.
    weights[:, np.all(targets == 0.0, axis=0)] = 0.0
    return weights


def generate(args):
    reference = greeting_beats(args.output / "hello.json")
    train = synthetic_starts(6021, 480)
    desk = json.loads(
        (args.library / "loopy-wave-matched-v59/body-replay.json").read_text()
    )["v57"]
    for events in desk.values():
        for e in events:
            train.append(
                dict(
                    command=e["origin"],
                    measured=e["measured_pose"],
                    style=8,
                    modes=[0.45, 0.85, 0.9],
                    tempo=0,
                )
            )
    splits = {
        "dev": synthetic_starts(6121, 144),
        "held": synthetic_starts(6221, 240),
        "reserve": synthetic_starts(6523, 320),
    }
    splits.update(recorded_starts(args.telemetry))
    (args.output / "poses.json").write_text(json.dumps(splits))
    with ProcessPoolExecutor(args.jobs) as pool:
        paired = list(pool.map(labels, ((c, reference) for c in train), chunksize=4))
    eligible = [i for i, (a, b) in enumerate(paired) if a is not None and b is not None]
    inputs = np.stack(
        [
            recovery_conditions(
                c["measured"], c["command"], c["style"], c["modes"], c["tempo"]
            )
            for c in train
        ]
    )
    # Retain both source labels and every rejection for reproducing the ablation.
    np.savez_compressed(
        args.output / "demonstrations.npz",
        x=inputs,
        synthetic=[a if a is not None else np.full(16, np.nan) for a, b in paired],
        greeting=[b if b is not None else np.full(16, np.nan) for a, b in paired],
        matched=eligible,
    )
    (args.output / "train-poses.json").write_text(json.dumps(train))
    parent = SocialGestures(args.baseline).weights
    for name, mix in (("synthetic", False), ("greeting", True)):
        y = np.stack(
            [paired[i][int(mix and j % 2 == 0)] for j, i in enumerate(eligible)]
        )
        np.savez(
            args.output / (name + ".npz"),
            weights=parent,
            wave_recovery=fit_wave(inputs[eligible], y),
        )
    with np.load(args.library / "loopy-expressive-gestures/train.npz") as archive:
        selected = (archive["kind"] == 3) & archive["admitted"]
        old_x = np.pad(archive["x"][selected], ((0, 0), (0, 4)))
        np.savez(
            args.output / "replay-only.npz",
            weights=parent,
            wave_recovery=fit_wave(old_x, archive["y"][selected]),
        )
    info = dict(
        reference=reference,
        starts=len(train),
        matched=len(eligible),
        reference_rows=(len(eligible) + 1) // 2,
        replay_control_rows=int(selected.sum()),
        synthetic_feasible=sum(a is not None for a, b in paired),
        reference_feasible=sum(b is not None for a, b in paired),
    )
    (args.output / "training.json").write_text(json.dumps(info, indent=2))
    print(info, flush=True)


def score_action(action, case):
    if action is None:
        return dict(admitted=False, shape=False)
    m = Pose(*case["measured"])
    c = Pose(*case["command"])
    steps, _ = decode_plan(action, m, c, ConversationalGoals, writer_origin=True)
    roll = np.array([p.roll - c.roll for p in steps])
    pitch = np.array([p.pitch - c.pitch for p in steps])
    visible = np.flatnonzero((abs(roll) >= 3) & (abs(pitch) >= 1))
    released = max(abs(roll[-1]), abs(pitch[-1]), abs(steps[-1].z - c.z) * 1000) < 1
    shape = (
        roll.max() > 1
        and roll.min() < -1
        and np.ptp(roll) >= 8
        and np.ptp(pitch) >= 2
        and released
        and bool(len(visible))
    )
    return dict(
        admitted=True,
        shape=bool(shape),
        roll=float(np.ptp(roll)),
        pitch=float(np.ptp(pitch)),
        seconds=(len(steps) - 1) / 50,
        onset=float(visible[0] / 50) if len(visible) else None,
    )


def compare(task):
    case, files, reference = task
    out = {}
    for name, file in files.items():
        head = SocialGestures(file)
        action = head.propose(
            "wave",
            case["measured"],
            case["style"],
            case["modes"],
            case["tempo"],
            commanded_state=case["command"],
        )
        out[name] = score_action(action, case)
    if reference is not None:
        targets = labels((case, reference))
        alternatives = [out["v53"]]
        for y in targets:
            if y is not None:
                alternatives.append(
                    score_action(packet(case["command"], y.reshape(4, 4)), case)
                )
        out["teacher"] = max(
            alternatives, key=lambda row: (row["shape"], row["admitted"])
        )
    return out


def evaluate(args):
    splits = json.loads((args.output / "poses.json").read_text())
    files = {
        k: args.output / (k + ".npz") for k in ("replay-only", "synthetic", "greeting")
    }
    files = {"v53": args.baseline, **files}
    results = {}
    reference = greeting_beats(args.output / "hello.json")
    with ProcessPoolExecutor(args.jobs) as pool:
        for split, cases in splits.items():
            rows = list(
                pool.map(
                    compare,
                    (
                        (c, files, reference if split == "reserve" else None)
                        for c in cases
                    ),
                    chunksize=3,
                )
            )
            results[split] = rows
            print(
                split,
                {
                    k: (
                        sum(r[k]["admitted"] for r in rows),
                        sum(r[k]["shape"] for r in rows),
                    )
                    for k in files
                },
                flush=True,
            )
            if split == "dev":
                # Select using development data only. Ties go to the synthetic fit.
                def rank(k, rows=rows):
                    good = [r[k] for r in rows if r[k]["shape"]]
                    return (
                        len(good),
                        -np.mean([r["onset"] for r in good]),
                        k == "synthetic",
                    )

                chosen = max(("synthetic", "greeting"), key=rank)
                (args.output / "selection.json").write_text(
                    json.dumps({"selected": chosen, "split": "dev"})
                )
    (args.output / "pose-scores.json").write_text(json.dumps(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--telemetry", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    generate(args)
    evaluate(args)
