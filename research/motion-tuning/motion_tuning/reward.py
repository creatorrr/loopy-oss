"""Deterministic, versioned trajectory reward; all geometry is evaluated before correction."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .core import SEEDS, attach_upstream, evaluator, parse_completion

REWARD_VERSION = "raw-clearance-task-v1"


def reward_from_replay(row):
    raw, played = row["raw"], row["played"]
    # Bounded monotone penalties; no-op cannot collect the task/success bonuses.
    clearance = min(1., max(0., (3 - raw["min_gap_mm"]) / 3))
    limits = min(1., max(0., raw["max_limit_ratio"] - 1))
    speed = min(1., max(0., raw["max_slew_ratio"] - 1))
    ik = min(1., raw["ik_failed_frames"] / max(1, row["ticks"]))
    pitch = min(1., max(0., row.get("pitch_excess_deg", 0)) / 10)
    lag = min(1., max(0., (3 - raw["min_lagged_gap_mm"]) / 3))
    distortion = min(1., row["distortion"] / 6)
    useful = bool(row["useful"])
    safe = bool(raw["safe"] and played["safe"])
    value = (2.0 * useful + 2.0 * (useful and safe)
             - 2.0 * clearance - limits - speed - ik - pitch - .5 * lag
             - .5 * distortion - .5 * min(1., max(0., row["duration_s"] - 8) / 8))
    assert math.isfinite(value)
    return float(value)


class TrajectoryScorer:
    def __init__(self, upstream, bundle, device="cpu", *, capture=False):
        self.capture = capture
        attach_upstream(upstream)
        self.ev = evaluator()
        self.ev.worker_init(str(upstream))
        from generator.sample import load
        checkpoint = Path(bundle) / "generator.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        self.net, self.stats, self.device = load(str(checkpoint), device)
        self.net.requires_grad_(False)

    def score(self, text, task, seeds=None):
        recipe = parse_completion(text)
        if recipe is None:
            return dict(reward=-10., valid=False, error="invalid_json_or_recipe", rows=[])
        from common.motion import to_move
        from generator.sample import generate_batch
        from planner.dsl import expand, to_plan

        from loopy.motion.body import Pose
        seeds = tuple(seeds or SEEDS[task["split"]])
        plans = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            frames = expand(recipe, rng, amp=rng.uniform(.75, 1.25), tsc=rng.uniform(.8, 1.25))
            plans.append(to_plan(frames, rng, mirror=False, fc=2., kdt=.25))
        # Explicit CPU RNGs inside generate_batch do not disturb policy sampling RNG.
        trajectories = generate_batch(self.net, self.stats, plans, self.device, seeds=seeds, steps=8, cfg=1.5)
        rows = []
        origin = Pose(**task["origin"])
        for seed, traj in zip(seeds, trajectories, strict=True):
            if not np.isfinite(traj).all():
                return dict(reward=-10., valid=False, error="nonfinite_generator", rows=[])
            move = to_move(traj, task["instruction"])
            # Score BEFORE upstream IK projection, which would hide model violations.
            row = self.ev.replay(move, origin, task["family"], include_trajectory=self.capture)
            # Add the absolute pitch-cap violation omitted from the pilot severity tie-breaker.
            from loopy.motion.moves import MoveSpec, MoveTake
            take = MoveTake(self.ev.RecordedMove(move), MoveSpec("candidate", "candidate"), 1., 1., 0.)
            row["pitch_excess_deg"] = max(0., max(origin.pitch + take.offsets(t).pitch
                for t in np.arange(0, row["duration_s"] + self.ev.DT, self.ev.DT)) - self.ev.PITCH_DOWN_MAX)
            row["seed"] = seed
            row["reward"] = reward_from_replay(row)
            rows.append(row)
        # Mean plus worst seed prevents one lucky generator sample dominating.
        values = [r["reward"] for r in rows]
        return dict(valid=True, recipe=recipe, reward=.5 * float(np.mean(values)) + .5 * min(values), rows=rows)


class MotionReward:
    """TRL reward callback. Infrastructure errors propagate and stop the run."""
    __name__ = "trajectory_reward"

    def __init__(self, scorer, tasks, log_path, version=REWARD_VERSION):
        self.scorer = scorer
        self.version = version
        self.tasks = {t["id"]: t for t in tasks}
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, completions, task_id, trainer_state=None, **kwargs):
        values = []
        step = getattr(trainer_state, "global_step", 0)
        # Change generator draws per optimizer step, identically for every completion
        # of a task, independent of rank; dev/test never use this train-only seed range.
        seeds = (1_000_003 + step * 104729, 1_000_033 + step * 104729)
        with self.log_path.open("a") as stream:
            for completion, key in zip(completions, task_id, strict=True):
                task = self.tasks[key]
                if task["split"] != "train":
                    raise ValueError("Evaluation task reached training reward")
                text = completion if isinstance(completion, str) else completion[0]["content"]
                result = self.scorer.score(text, task, seeds=seeds)
                stream.write(json.dumps(dict(step=step, task_id=key, completion=text,
                                             version=self.version, **result), allow_nan=False) + "\n")
                values.append(result["reward"])
        return values
