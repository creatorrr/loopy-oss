"""Generate disjoint tasks with safe kinematic witnesses; build verified SFT targets."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from .core import (
    CONTRACT,
    FAMILIES,
    SEEDS,
    attach_upstream,
    digest,
    evaluator,
    read_rows,
    write_json,
)

WORDS = {
    "nod": ("Give a repeated affirmative nod.", "Nod twice to signal agreement.", "Acknowledge with two clear nods."),
    "shake": ("Shake your head no repeatedly.", "Signal disagreement by shaking your head.", "Decline with a side-to-side head shake."),
    "tilt_left": ("Tilt your head to your left.", "Listen with a leftward head tilt.", "Show curiosity by tilting left."),
    "tilt_right": ("Tilt your head to your right.", "Listen with a rightward head tilt.", "Show curiosity by tilting right."),
    "look_up": ("Raise your gaze upward.", "Look toward a point above you.", "Direct your gaze higher."),
    "look_down": ("Lower your gaze downward.", "Look toward a point below you.", "Direct your gaze lower."),
    "look_left": ("Turn your gaze to your left.", "Orient toward a point on your left.", "Direct your gaze leftward."),
    "look_right": ("Turn your gaze to your right.", "Orient toward a point on your right.", "Direct your gaze rightward."),
    "sleepy": ("Let your head droop slowly with drowsiness.", "Express sleepiness with a slow downward head motion.", "Slowly droop your head as if dozing."),
    "wiggle": ("Wiggle your head playfully several times.", "Make several cheerful side-to-side wiggles.", "Express delight with a repeated head wiggle."),
}


def witness(ev, family, origin):
    """Existence check, not a training label or proof about generator realizations."""
    t = np.arange(0, 6.02, .02)
    base = np.array([origin[f] for f in ev.FIELDS])
    path = np.tile(base, (len(t), 1))
    if family in ("nod", "shake", "wiggle"):
        signal = np.sin(2 * np.pi * t / 1.8) * np.minimum(1, t / .6)
        field, amplitude = ("pitch", 5) if family == "nod" else ("yaw", 11)
    else:
        signal = .5 - .5 * np.cos(np.pi * np.minimum(t / 3, 1))
        field, amplitude = {"tilt_left": ("roll", -9), "tilt_right": ("roll", 9),
                            "look_up": ("pitch", -9), "look_down": ("pitch", 11),
                            "look_left": ("yaw", 17), "look_right": ("yaw", -17),
                            "sleepy": ("pitch", 11)}[family]
    path[:, ev.IX[field]] += amplitude * signal
    if field == "yaw":
        path[:, ev.IX["body"]] += amplitude * signal
    metrics = ev.path_metrics(path)
    valid = metrics["safe"] and ev.semantic(path, family, len(path))
    return valid, metrics


def make_tasks(upstream, per_family=(32, 8, 8)):
    attach_upstream(upstream)
    ev = evaluator()
    ev.worker_init(str(upstream))
    rows = []
    for i, (split, count) in enumerate(zip(SEEDS, per_family, strict=True)):
        rng = np.random.default_rng(8419 + i * 10007)
        for family in FAMILIES:
            accepted, attempts = 0, 0
            while accepted < count:
                attempts += 1
                if attempts > count * 1000:
                    raise RuntimeError(f"Could not find feasible states for {family}")
                body = rng.uniform(-10, 10)
                origin = dict(roll=round(rng.uniform(-4, 4), 2), pitch=round(rng.uniform(-7, 2), 2),
                              yaw=round(body + rng.uniform(-3, 3), 2), body=round(body, 2),
                              right=round(rng.uniform(-18, -6), 2), left=round(rng.uniform(6, 18), 2),
                              x=0., y=0., z=0.)
                okay, metrics = witness(ev, family, origin)
                if okay:
                    rows.append(dict(id=f"{split}/{family}/{accepted:04d}", split=split, family=family,
                                     instruction=WORDS[family][i], origin=origin, contract=CONTRACT,
                                     witness_metrics=metrics))
                    accepted += 1
    return rows


def seed_recipes(family):
    for energy in (0., .3):
        for factor in (1., .85, 1.15):
            def n(value, factor=factor):
                return f"{value * factor:.2f}"
            intro = f"go .6 e=15 E={energy}"
            if family == "nod":
                action = f"osc 3 p {n(7)} 1.1 | go .7 p=0"
            elif family in ("shake", "wiggle"):
                amp = 15 if family == "shake" else 9
                action = " | ".join(f"go .8 y={n(amp*s)} b={n(amp*s)}" for s in (-1, 1, -1, 1, 0))
            else:
                field, amp = {"tilt_left": ("r", -12), "tilt_right": ("r", 12),
                              "look_up": ("p", -12), "look_down": ("p", 14),
                              "look_left": ("y", 23), "look_right": ("y", -23),
                              "sleepy": ("p", 14)}[family]
                action = f"go 2 {field}={n(amp)}"
                if field == "y":
                    action += f" b={n(amp)}"
                action += " | hold 1"
            yield intro + " | " + action + " | hold .4"


def build_sft(args):
    from .reward import TrajectoryScorer
    rank, size = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    scorer = TrajectoryScorer(args.upstream, args.bundle, f"cuda:{local_rank}" if args.device == "cuda" else args.device)
    tasks = [t for t in read_rows(args.tasks) if t["split"] == "train"][rank::size]
    bank = {f: list(seed_recipes(f)) for f in FAMILIES}
    if args.candidates:
        for row in read_rows(args.candidates):
            if row.get("valid") and row["family"] in bank:
                bank[row["family"]].append(row["recipe"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / f"sft-candidates-rank{rank}.jsonl"
    targets = out / f"sft-rank{rank}.jsonl"
    if log.exists() or targets.exists():
        raise FileExistsError("Use a fresh SFT output directory; partial runs are not silently reused")
    counts = Counter()
    with log.open("w") as detail, targets.open("w") as accepted:
        for task in tasks:
            best = None
            # Cap the candidate search; avoid silently spending unbounded GPU time.
            for recipe in list(dict.fromkeys(bank[task["family"]]))[:args.max_candidates]:
                text = json.dumps(dict(idea="A measured gesture from the current pose.", recipe=recipe))
                result = scorer.score(text, task)
                detail.write(json.dumps(dict(task_id=task["id"], completion=text, **result)) + "\n")
                detail.flush()
                # Full-scale authored paths must be safe and semantically useful on both seeds.
                if result["valid"] and all(r["useful_safe"] for r in result["rows"]):
                    if best is None or result["reward"] > best["reward"]:
                        best = dict(task=task, completion=text, reward=result["reward"])
            if best:
                accepted.write(json.dumps(best) + "\n")
                accepted.flush()
                counts[task["family"]] += 1
            print(f"rank={rank} {task['id']} accepted={best is not None}", flush=True)
    write_json(out / f"sft-summary-rank{rank}.json", dict(counts=counts, tasks=len(tasks),
        rank=rank, world_size=size, tasks_sha256=digest(args.tasks),
        target_sha256=digest(targets), details_sha256=digest(log)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    make = sub.add_parser("tasks")
    make.add_argument("--upstream", type=Path, required=True)
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--counts", type=int, nargs=3, default=(32, 8, 8))
    sft = sub.add_parser("sft")
    for name in ("upstream", "bundle", "tasks", "out"):
        sft.add_argument("--" + name, type=Path, required=True)
    sft.add_argument("--candidates", type=Path)
    sft.add_argument("--device", default="cuda")
    sft.add_argument("--max-candidates", type=int, default=12)
    args = ap.parse_args()
    if args.command == "sft":
        build_sft(args)
    else:
        if args.out.exists():
            raise FileExistsError(args.out)
        rows = make_tasks(args.upstream, args.counts)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(dict(Counter(r["split"] for r in rows)))


if __name__ == "__main__":
    main()
