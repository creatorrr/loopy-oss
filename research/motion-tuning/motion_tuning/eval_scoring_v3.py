"""Independent offline v3 scoring, with bounded private CPU replay workers.

Generation retains the frozen v2 generator settings. This module does not train,
connect to a robot, or change the existing v1/v2 reward implementation.
"""
from __future__ import annotations

import copy
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .core import attach_upstream, evaluator, parse_completion

VERSION = "independent-motion-eval-v3"
CORRECTION_TOLERANCES = {
    "roll": .5, "pitch": .5, "yaw": .5, "body": .5,
    "right": 2., "left": 2., "x": .0005, "y": .0005, "z": .0005,
}
_WORKER_EVALUATOR = None


def selected_seeds(task, seeds=None):
    """A scoring pass must use a nonempty, unique subset of the frozen seeds."""
    declared = task.get("generator_seeds")
    if not isinstance(declared, (list, tuple)) or not declared:
        raise ValueError("Task has no declared generator seeds")
    chosen = list(declared if seeds is None else seeds)
    for values in (declared, chosen):
        if (not values or len(values) > 16
                or any(type(s) is not int or not 0 <= s < 2**63 for s in values)
                or len(set(values)) != len(values)):
            raise ValueError("Generator seeds must be 1-16 unique nonnegative integers")
    if not set(chosen).issubset(declared):
        raise ValueError("Scoring seed is outside the frozen task declaration")
    return chosen


def correction_metrics(trace):
    """Measure output correction, not a count of guard branch activations.

    Raw/played differences include normal controller transforms and are only a
    proxy for interventions. Translations are reported in mm, angles in degrees.
    """
    fields = list(trace["fields"])
    raw, played = (np.asarray(trace[name], dtype=np.float64) for name in ("raw", "played"))
    if raw.shape != played.shape or raw.ndim != 2 or raw.shape[1] != len(fields):
        raise ValueError("Mismatched replay traces")
    if not len(raw) or not np.isfinite(raw).all() or not np.isfinite(played).all():
        raise ValueError("Nonfinite or empty replay trace")
    if set(fields) != set(CORRECTION_TOLERANCES):
        raise ValueError("Unexpected replay pose fields")
    clip_ticks = min(int(trace["clip_ticks"]), len(raw))
    if clip_ticks < 2:
        raise ValueError("Replay clip is too short")
    error = np.abs(raw - played)
    thresholds = np.asarray([CORRECTION_TOLERANCES[f] for f in fields])

    def summarize(values):
        if not len(values):
            return None
        corrected = np.any(values > thresholds, axis=1)
        axes = {}
        for index, field in enumerate(fields):
            multiplier = 1000. if field in ("x", "y", "z") else 1.
            value = values[:, index] * multiplier
            axes[field] = dict(max=float(value.max()), rms=float(np.sqrt(np.mean(value**2))),
                               unit="mm" if multiplier == 1000 else "degrees")
        return dict(fraction_proxy=float(corrected.mean()), frames=int(len(values)), axes=axes)

    return dict(full=summarize(error), clip=summarize(error[:clip_ticks]),
                hold_tail=summarize(error[clip_ticks:]),
                tolerances=dict(CORRECTION_TOLERANCES),
                tolerance_units="degrees for rotations/antennas; metres for x/y/z",
                definition="Fraction of frames with any raw/played difference above tolerance; correction proxy only")


def _worker_init(upstream):
    global _WORKER_EVALUATOR
    # The controller should also set these before Python starts, so spawned
    # workers do not initialize numerical libraries with oversized thread pools.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    attach_upstream(upstream)
    _WORKER_EVALUATOR = evaluator()
    _WORKER_EVALUATOR.worker_init(str(upstream))


def enrich_replay(row, task, seed, *, capture=False):
    """Apply the independent rubric to an existing captured numerical replay."""
    from .eval_suite_v3 import evaluate_path
    from .gesture import fidelity
    from .reward import reward_from_replay

    ev = evaluator()
    trace = row["trajectory"]
    for name in ("raw", "played"):
        row["eval_" + name] = evaluate_path(trace[name], trace["fields"], trace["dt"],
                                           trace["clip_ticks"], task)
    row["seed"] = seed
    row["pitch_excess_deg"] = max(0., float(np.asarray(trace["raw"])[:, trace["fields"].index("pitch")].max())
                                  - ev.PITCH_DOWN_MAX)
    row["joint_success"] = bool(row["raw"]["safe"] and row["played"]["safe"]
                                and row["eval_raw"]["success"] and row["eval_played"]["success"])
    row["lag_clear"] = bool(row["raw"]["min_lagged_gap_mm"] >= 3 - 1e-6
                            and row["played"]["min_lagged_gap_mm"] >= 3 - 1e-6)
    row["lag_stress_safe"] = bool(row["raw"]["safe"] and row["played"]["safe"] and row["lag_clear"])
    row["robust_success"] = bool(row["joint_success"] and row["lag_stress_safe"])
    row["clearance_margin_mm"] = min(row[name]["min_gap_mm"] for name in ("raw", "played")) - 3.
    row["lag_clearance_margin_mm"] = min(row[name]["min_lagged_gap_mm"] for name in ("raw", "played")) - 3.
    row["worst_clearance_margin_mm"] = min(row["clearance_margin_mm"], row["lag_clearance_margin_mm"])
    row["correction"] = correction_metrics(trace)
    row["correction_fraction_proxy"] = row["correction"]["clip"]["fraction_proxy"]
    row["legacy_reward_v1"] = reward_from_replay(row)
    if "gesture_spec" in task:
        for name in ("raw", "played"):
            row["legacy_gesture_" + name] = fidelity(trace[name], trace["fields"], trace["dt"],
                                                    trace["clip_ticks"], task["gesture_spec"])
        row["legacy_v2_eligible"] = bool(row["useful_safe"] and row["legacy_gesture_raw"]["success"]
                                         and row["legacy_gesture_played"]["success"])
    if not capture:
        del row["trajectory"]
    return row


def _replay_one(payload):
    move, task, seed, capture = payload
    if _WORKER_EVALUATOR is None:
        raise RuntimeError("Replay worker was not initialized")
    ev = _WORKER_EVALUATOR
    row = ev.replay(move, ev.Pose(**task["origin"]), task["family"], include_trajectory=True)
    return enrich_replay(row, task, seed, capture=capture)


class V3Scorer:
    def __init__(self, upstream, bundle, device="cpu", replay_workers=0):
        if type(replay_workers) is not int or not 0 <= replay_workers <= 8:
            raise ValueError("replay_workers must be an integer in [0, 8]")
        self.upstream = Path(upstream).resolve()
        self.replay_workers = replay_workers
        self._closed = False
        self._pool = None
        attach_upstream(self.upstream)
        self.ev = evaluator()
        self.ev.worker_init(str(self.upstream))
        from generator.sample import load
        checkpoint = Path(bundle) / "generator.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        self.net, self.stats, self.device = load(str(checkpoint), device)
        self.net.requires_grad_(False)
        if replay_workers:
            self._pool = ProcessPoolExecutor(max_workers=replay_workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_worker_init, initargs=(str(self.upstream),))
        else:
            _worker_init(str(self.upstream))

    def score(self, text, task, seeds=None, capture=False):
        if self._closed:
            raise RuntimeError("Scorer is closed")
        chosen = selected_seeds(task, seeds)
        if (set(task["origin"]) != set(self.ev.FIELDS)
                or any(not math.isfinite(float(v)) for v in task["origin"].values())):
            raise ValueError("Task origin must contain every finite pose field")
        recipe = parse_completion(text)
        base = dict(recipe=recipe, expected_seeds=chosen, rubric_version=VERSION)
        if recipe is None:
            return dict(**base, valid=False, error="invalid_json_or_recipe", rows=[])
        from common.motion import to_move
        from generator.sample import generate_batch
        from planner.dsl import expand, to_plan

        plans = []
        for seed in chosen:
            rng = np.random.default_rng(seed)
            frames = expand(recipe, rng, amp=rng.uniform(.75, 1.25), tsc=rng.uniform(.8, 1.25))
            plans.append(to_plan(frames, rng, mirror=False, fc=2., kdt=.25))
        trajectories = generate_batch(self.net, self.stats, plans, self.device,
                                      seeds=chosen, steps=8, cfg=1.5)
        if len(trajectories) != len(chosen):
            raise RuntimeError("Generator returned the wrong number of trajectories")
        if any(not np.isfinite(path).all() for path in trajectories):
            return dict(**base, valid=False, error="nonfinite_generator", rows=[])
        # No mutable model/runtime objects cross the worker boundary. Each draw
        # gets a fresh Motion instance and private chronological servo history.
        payloads = [(to_move(path, task["instruction"]), copy.deepcopy(task), seed, capture)
                    for seed, path in zip(chosen, trajectories, strict=True)]
        rows = list(self._pool.map(_replay_one, payloads)) if self._pool else [_replay_one(p) for p in payloads]
        if [row["seed"] for row in rows] != chosen:
            raise RuntimeError("Replay returned unexpected generator seeds")
        return dict(**base, valid=True, error=None, rows=rows)

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
