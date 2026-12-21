"""Matched, room-and-wording-held-out evaluation for the body curriculum."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from loopy.motion.pose_goals import ConversationalGoals

from .actions import empty_action
from .controller import FIELDS
from .curriculum import (
    GESTURES,
    GROUPS,
    TASKS,
    Lesson,
    episode_index,
    person_point,
    setup,
)
from .hud import add_dashboard

# Degrees except for head height, which is in metres in the measured SDK pose.
TOL = np.array([3.0, 3.0, 4.0, 4.0, 6.0, 6.0, 0.002, 0.002, 0.0018])
GESTURE_FIELDS = {
    "tilt": ("roll", "pitch", "body", "z"),
    "turn": ("yaw", "body"),
    "look_vertical": ("pitch", "z"),
    "torso": ("body",),
    "antennas": ("right", "left"),
    "one_antenna": ("right", "left"),
    "height": ("z",),
    "level": ("roll", "pitch"),
    "nod": ("pitch",),
    "double_nod": ("pitch",),
    "shake": ("yaw",),
    "scan": ("yaw", "body"),
    "sequence": ("roll", "yaw", "body"),
    "greet": ("yaw", "body", "right", "left"),
    "absolute_turn": ("yaw", "body"),
}


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def arrival(trace, origin, delta):
    threshold = 0.8 * abs(delta)
    crossed = (trace - origin) * np.sign(delta) >= threshold
    candidates = np.flatnonzero(crossed[:-1] & crossed[1:])
    return int(candidates[0]) if len(candidates) else None


def gesture_metrics(ep, measured):
    task = ep["task"]
    k = ep["issue_step"]
    indices = [FIELDS.index(name) for name in GESTURE_FIELDS[task]]
    expert = np.array([r["receipt"]["measured"] for r in ep["steps"]])
    delta = (measured[k:, indices] - expert[k:, indices]) / TOL[indices]
    rms = float(np.sqrt(np.mean(delta**2)))
    final_ratio = float(np.max(np.abs(delta[-3:])))
    row = dict(
        trajectory_rmse_tolerances=rms,
        matched_motion=rms <= 1 and final_ratio <= 1,
        final_pose_within_tolerance=final_ratio <= 1,
    )
    if task in ("tilt", "turn", "look_vertical", "torso", "absolute_turn", "height"):
        j = indices[0]
        origin = ep["steps"][k]["observation"]["state"][j]
        change = expert[-1, j] - origin
        # The six tilt controls include small requests from an already tilted
        # pose. Their gate measures signed travel even within the pose tolerance.
        if abs(change) > TOL[j] or (task == "tilt" and abs(change) > 1e-6):
            gold = arrival(expert[k:, j], origin, change)
            pred = arrival(measured[k:, j], origin, change)
            row.update(
                reached_80pct=pred is not None,
                time_to_80pct_s=None if pred is None else (pred + 1) * 0.25,
                timing_abs_error_s=None
                if gold is None or pred is None
                else abs(gold - pred) * 0.25,
            )
    return row


def rollouts(args, policy):
    from .policy import predict

    curves = json.loads((args.episodes / "design.json").read_text())["teacher"][
        "curves"
    ]
    indices = [
        episode_index(args.split, r, task, c)
        for r in args.repeats
        for task in TASKS
        for c in range(6)
    ]
    records = []
    for offset in range(0, len(indices), args.batch):
        batch = indices[offset : offset + args.batch]
        eps = [
            json.loads(
                (args.episodes / args.split / f"{i:05d}" / "episode.json").read_bytes()
            )
            for i in batch
        ]
        envs = [setup(args.bakes, ep) for ep in eps]
        if getattr(policy, "conversation_head", None) is not None:
            from .env import action_space

            for env in envs:
                env.writer.goal_type = ConversationalGoals
                env.writer.cancel()
                env.action_space = action_space(9)
                env.observation_space["plan"] = action_space(9)
        lessons = [Lesson(e, ep, curves) for e, ep in zip(envs, eps, strict=True)]
        actual = [[] for _ in eps]
        scores = [[] for _ in eps]
        invalid = np.zeros(len(eps), int)
        moves = np.zeros(len(eps), int)
        plans = [[] for _ in eps]
        try:
            for k in range(30):
                observations = []
                for e, lesson in zip(envs, lessons, strict=True):
                    lesson.update()
                    o = e.observe()
                    if args.hud:
                        add_dashboard(o, args.bakes, e.room, e.perch)
                    observations.append(o)
                if args.mode == "teacher":
                    actions = [
                        lesson.action(o)
                        for lesson, o in zip(lessons, observations, strict=True)
                    ]
                elif args.mode == "hold":
                    actions = [empty_action() for _ in eps]
                else:
                    actions = predict(policy, observations)
                for i, (ep, e, a) in enumerate(zip(eps, envs, actions, strict=True)):
                    if args.mode == "model":
                        plans[i].append(
                            [
                                [
                                    {
                                        axis: float(a["target"][slot][j] * limit)
                                        for j, (axis, limit) in enumerate(
                                            e.writer.goal_type.limits.items()
                                        )
                                        if a["axes"][slot][j]
                                    },
                                    *map(float, a["seconds"][slot]),
                                ]
                                for slot in range(a["count"])
                            ]
                        )
                    _, reward, _, _, info = e.step(a)
                    actual[i].append(info["measured"])
                    moves[i] += int(a["count"] > 0)
                    invalid[i] += int(info["invalid"])
                    if k < ep["issue_step"]:
                        continue
                    if ep["task"] == "attend_person":
                        pos = person_point(e)
                        scores[i].append(
                            0.0
                            if pos is None
                            else float(
                                np.exp(
                                    -np.hypot(
                                        (pos[0] - e.scene.K[0, 2])
                                        / (e.scene.K[0, 0] * 0.35),
                                        (pos[1] - e.scene.K[1, 2])
                                        / (e.scene.K[1, 1] * 0.35),
                                    )
                                )
                            )
                        )
                    else:
                        scores[i].append(reward / info["duration"])
            for i, ep in enumerate(eps):
                m = np.asarray(actual[i])
                row = dict(
                    index=ep["index"],
                    task=ep["task"],
                    tempo=ep["tempo"],
                    sign=ep["sign"],
                    moves=int(moves[i]),
                    invalid=int(invalid[i]),
                    last_pose=m[-1].tolist(),
                    measured=m.round(6).tolist(),
                )
                if args.mode == "model":
                    row["plans"] = plans[i]
                if ep["task"] in GESTURES:
                    row.update(gesture_metrics(ep, m))
                else:
                    row["task_reward"] = mean(scores[i])
                records.append(row)
        finally:
            for e in envs:
                e.close()
        if (offset // args.batch) % 10 == 0:
            print("rollouts", len(records), len(indices), flush=True)

    def summary(rows):
        return {
            k: mean([r.get(k) for r in rows])
            for k in (
                "matched_motion",
                "final_pose_within_tolerance",
                "trajectory_rmse_tolerances",
                "task_reward",
                "reached_80pct",
                "time_to_80pct_s",
                "timing_abs_error_s",
            )
        }

    return dict(
        episodes=len(records),
        invalid=sum(r["invalid"] for r in records),
        overall=summary(records),
        by_task={t: summary([r for r in records if r["task"] == t]) for t in TASKS},
        tilt_by_tempo={
            s: summary([r for r in records if r["task"] == "tilt" and r["tempo"] == s])
            for s in ("quick", "normal", "slow")
        },
        records=records,
    )


def action_metrics(data):
    counts = np.array([(ref["count"], pred["count"]) for ref, pred in data])
    move = counts > 0
    slot_tp = slot_fp = slot_fn = 0
    ax_tp = ax_fp = ax_fn = 0
    limits = tuple(ConversationalGoals.limits.items())
    err = defaultdict(list)
    timing = []
    for ref, pred in data:
        rn, pn = ref["count"], pred["count"]
        slot_tp += min(rn, pn)
        slot_fp += max(0, pn - rn)
        slot_fn += max(0, rn - pn)
        rm = np.asarray(ref["axes"], bool)
        pm = np.asarray(pred["axes"], bool)
        width = max(rm.shape[1], pm.shape[1])
        rm = np.pad(rm, ((0, 0), (0, width - rm.shape[1])))
        pm = np.pad(pm, ((0, 0), (0, width - pm.shape[1])))
        ax_tp += int((rm & pm).sum())
        ax_fp += int((~rm & pm).sum())
        ax_fn += int((rm & ~pm).sum())
        for i in range(min(rn, pn)):
            for j in np.flatnonzero(rm[i] & pm[i]):
                axis, limit = limits[j]
                err[axis].append(
                    abs(float(ref["target"][i][j]) - float(pred["target"][i][j]))
                    * limit
                )
            timing.append(
                np.abs(np.asarray(ref["seconds"][i]) - np.asarray(pred["seconds"][i]))
            )

    def f1(tp, fp, fn):
        return 2 * tp / max(1, 2 * tp + fp + fn)

    return dict(
        examples=len(data),
        count_accuracy=float(np.mean(counts[:, 0] == counts[:, 1])),
        new_plan_recall=float(
            (move[:, 0] & move[:, 1]).sum() / max(1, move[:, 0].sum())
        ),
        continue_recall=float(
            (~move[:, 0] & ~move[:, 1]).sum() / max(1, (~move[:, 0]).sum())
        ),
        waypoint_f1=f1(slot_tp, slot_fp, slot_fn),
        axis_f1=f1(ax_tp, ax_fp, ax_fn),
        active_target_mae={k: mean(v) for k, v in err.items()},
        matched_travel_hold_mae_s=np.mean(timing, axis=0).tolist() if timing else None,
    )


def labeled(args, policy):
    from .policy import predict
    from .train_curriculum import Decisions, batches

    dataset = Decisions(
        args.episodes, args.split, args.bakes, 6, 1.0 if args.hud else 0.0, seed=384
    )
    by_task = defaultdict(list)
    for obs, actions, tasks, *_ in batches(dataset, args.batch, False, args.workers):
        pred = (
            predict(policy, obs)
            if policy is not None
            else [empty_action() for _ in obs]
        )
        for task, target, guess in zip(tasks, actions, pred, strict=True):
            by_task[task].append((target, guess))
    return dict(
        index_sha256=dataset.digest,
        overall=action_metrics(sum(by_task.values(), [])),
        by_task={k: action_metrics(v) for k, v in by_task.items()},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episodes", type=Path)
    p.add_argument("bakes", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--mode", choices=("model", "hold", "teacher"), default="model")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--split", choices=("test", "validation"), default="test")
    p.add_argument("--repeats", nargs="+", type=int, default=[0, 3])
    p.add_argument("--hud", action="store_true")
    p.add_argument("--skip-labeled", action="store_true")
    args = p.parse_args()
    if any(not 0 <= r < GROUPS[args.split] for r in args.repeats):
        p.error("invalid test repeat")
    cv2.setNumThreads(1)
    if args.mode == "model":
        from .policy import Policy

        if not args.checkpoint:
            p.error("model requires a checkpoint")
        policy = Policy("cuda", args.checkpoint).eval()
    else:
        policy = None
    out = dict(
        mode=args.mode,
        hud=args.hud,
        repeats=args.repeats,
        split=args.split,
        checkpoint=str(args.checkpoint) if policy else None,
    )
    if args.mode != "teacher" and not args.skip_labeled:
        out["supervised"] = labeled(args, policy)
    out["rollouts"] = rollouts(args, policy)
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False))
    print(args.out, out["rollouts"]["overall"], flush=True)


if __name__ == "__main__":
    main()
