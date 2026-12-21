"""Label competing, writer-rehearsed greetings and keep all variants of each pose together."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple, replace
from pathlib import Path

import numpy as np
from body_gym.social_gestures import SocialGestures
from body_gym.wave_student import candidate_vector, context
from body_gym.wave_variations import PHRASES, head_greeting, wave_candidates
from train_elevated_wave import synthetic_starts

from loopy.motion.body import Pose
from loopy.motion.body_policy import decode_plan
from loopy.motion.generated import validate_path
from loopy.motion.pose_goals import ConversationalGoals
from loopy.motion.reach import WriterCheck


def varied_starts(seed, size):
    cases = synthetic_starts(seed, size)
    rng = np.random.default_rng(seed + 1)
    for i, case in enumerate(cases):
        command, measured = map(np.asarray, (case["command"], case["measured"]))
        command[4:6] = rng.uniform([-54.0, 3.0], [-3.0, 54.0])
        measured[4:6] = command[4:6]
        if i % 3 == 0:
            # Raised gaze, misaligned torso and off-center neck translations
            # occur together in the physical desk sessions.
            command[1] = rng.uniform(-17.0, -4.0)
            command[2] = rng.uniform(-18.0, 24.0)
            command[3] = np.clip(command[2] + rng.uniform(-34.0, 34.0), -45.0, 45.0)
            command[6:9] = rng.uniform([-0.007, -0.002, 0.0], [0.001, 0.002, 0.006])
            measured[:4] = command[:4] + rng.normal(0, [1.8, 2.0, 3.0, 2.5])
            measured[6:9] = command[6:9] + rng.normal(0, 0.0007, 3)
        case.update(command=command.tolist(), measured=measured.tolist())
    return cases


def score_path(samples, name, tempo):
    p = np.array([(s.roll, s.pitch, s.yaw) for s in samples])
    delta = p - p[0]
    roll, pitch = np.ptp(p[:, :2], axis=0)
    onset = np.flatnonzero(np.abs(delta[:, :2]).max(axis=1) >= 3.0)[0] / 50
    early = np.abs(delta[:21, :2]).max()
    seconds = (len(samples) - 1) / 50
    endpoint = np.abs(delta[-1]).max()
    # A bounce has a second pronounced pitch beat; a sweep crosses laterally;
    # a peek crosses roll after its first tip. All should be visible promptly.
    if name == "bounce":
        stroke = min(1.0, np.abs(np.diff(p[:, 1])).sum() / 32.0)
    else:
        stroke = min(1.0, min(delta[:, 0].max(), -delta[:, 0].min()) / 5.0)
    goal = 1.70 if tempo < 0 else 1.35
    quality = (
        0.23 * min(1.0, early / 9.0)
        + 0.14 * np.clip(1.0 - (onset - 0.10) / 0.45, 0, 1)
        + 0.22 * min(1.0, roll / (18.0 if name == "sweep" else 15.0))
        + 0.15 * min(1.0, pitch / (13.0 if name == "bounce" else 11.0))
        + 0.13 * stroke
        + 0.10 * np.clip(1.0 - max(0.0, seconds - goal) / 0.65, 0, 1)
        + 0.03 * np.clip(1 - endpoint, 0, 1)
    )
    return [quality, early, roll, pitch, onset, seconds, endpoint]


def init_worker(weights):
    global head
    head = SocialGestures(weights)


def label(case):
    m, c = Pose(*case["measured"]), Pose(*case["command"])
    modes, style, tempo = case["modes"], case["style"], case["tempo"]
    base = head.propose(
        "wave", astuple(m), style, modes, tempo, commanded_state=astuple(c)
    )
    all_rows = []
    for name in PHRASES:
        x = context(astuple(m), astuple(c), style, modes, tempo, name)
        feats = np.zeros((20, 40), np.float32)
        present = np.zeros(20, bool)
        scores = np.full((20, 7), -1.0, np.float32)
        for i, (shape, a) in enumerate(
            wave_candidates(
                base, astuple(m), modes, tempo, name, commanded_state=astuple(c)
            )
        ):
            feats[i] = candidate_vector(shape, a, astuple(c))
            present[i] = True
            try:
                samples, _ = decode_plan(
                    a, m, c, ConversationalGoals, writer_origin=True
                )
                if head_greeting(samples):
                    validate_path(samples, c, WriterCheck(), {})
                    scores[i] = score_path(samples, name, tempo)
            except ValueError:
                pass
        all_rows.append(
            (x, feats, present, scores, np.asarray(astuple(m)), np.asarray(astuple(c)))
        )
    return all_rows


def base_splits(archive, physical):
    groups = {
        name: varied_starts(seed, size)
        for name, seed, size in (
            ("train", 793113, 1024),
            ("dev", 843003, 192),
            ("test", 972809, 320),
        )
    }
    historical = json.loads(archive.read_text())
    groups["historical"] = [
        r
        for k in ("wave-probe", "curious-comparison", "reload-continuation")
        for r in historical[k]
    ]
    trace = [
        json.loads(line) for line in (physical / "trace.jsonl").read_text().splitlines()
    ]
    groups["attended"] = []
    for e in json.loads((physical / "scores.json").read_text())["events"]:
        if e["decision"]["result"] != "admitted":
            continue
        r = next(r for r in reversed(trace) if r["t"] < e["t"] and r.get("command"))
        c = Pose(**r["command"])
        v = r["measured"]
        m = replace(
            c,
            **{k: v[k] for k in ("roll", "pitch", "yaw", "body")},
            **{k: v[k + "_mm"] / 1000 for k in ("x", "y", "z")},
        )
        groups["attended"].append(
            dict(
                command=astuple(c),
                measured=astuple(m),
                modes=[0.1, 0.35, 0.2],
                style=8,
                tempo=0,
            )
        )
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("physical", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=10)
    phases = parser.add_mutually_exclusive_group()
    phases.add_argument("--extra-train", action="store_true")
    phases.add_argument("--fresh-splits", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.fresh_splits:
        groups = {
            "dev": varied_starts(1661423, 256),
            "test": varied_starts(1768741, 384),
        }
    elif args.extra_train:
        groups = {"extra-train": varied_starts(128901, 2048)}
    else:
        groups = base_splits(args.archive, args.physical)
    (
        args.output / ("extra-poses.json" if args.extra_train else "pose-splits.json")
    ).write_text(json.dumps(groups))
    with ProcessPoolExecutor(
        args.jobs, initializer=init_worker, initargs=(args.weights,)
    ) as pool:
        for split, cases in groups.items():
            rows = [
                row for group in pool.map(label, cases, chunksize=3) for row in group
            ]
            arrays = {
                k: np.stack(v)
                for k, v in zip(
                    ("x", "candidate", "present", "scores", "measured", "command"),
                    zip(*rows, strict=True),
                    strict=True,
                )
            }
            np.savez_compressed(args.output / (split + ".npz"), **arrays)
            good = arrays["scores"][:, :, 0] >= 0
            print(
                split,
                len(cases),
                len(rows),
                good.any(axis=1).sum(),
                int(good.sum()),
                flush=True,
            )


if __name__ == "__main__":
    main()
