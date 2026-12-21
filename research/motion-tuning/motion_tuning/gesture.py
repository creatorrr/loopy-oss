"""V2 measurable gesture contract. Safety still uses the uncorrected trajectory."""
from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from .augmentation_api import StrictModel
from .core import evaluator
from .reward import TrajectoryScorer, reward_from_replay

VERSION = "raw-clearance-gesture-v2"


class GestureSpec(StrictModel):
    axis: Literal["pitch", "yaw", "roll"]
    mode: Literal["directional", "cyclic"]
    sign: Literal[-1, 1]
    min_excursion_deg: float = Field(gt=0, le=35)
    max_excursion_deg: float = Field(gt=0, le=60)
    min_reversals: int = Field(ge=0, le=6)
    absolute_target_deg: float | None = Field(ge=-40, le=40)
    target_tolerance_deg: float = Field(gt=0, le=10)
    min_duration_s: float = Field(ge=.5, le=8)
    max_duration_s: float = Field(ge=.5, le=8)

    @model_validator(mode="after")
    def consistent_bounds(self):
        if (self.max_excursion_deg < self.min_excursion_deg
                or self.max_duration_s < self.min_duration_s):
            raise ValueError("Invalid gesture bounds")
        if (self.mode == "cyclic") != (self.absolute_target_deg is None):
            raise ValueError("Only directional gestures have an absolute target")
        return self


def describe(spec):
    s = GestureSpec.model_validate(spec)
    common = (f"Duration {s.min_duration_s:g}-{s.max_duration_s:g} seconds. "
              f"The {s.axis} excursion must be {s.min_excursion_deg:g}-{s.max_excursion_deg:g} degrees. ")
    if s.mode == "cyclic":
        return common + (f"Make at least {s.min_reversals} clear direction reversals on {s.axis}; "
                         "return within 4 degrees of the starting angle by the end of the clip.")
    return common + (f"Move {s.axis} in the {'positive' if s.sign == 1 else 'negative'} direction; "
                     f"finish the clip at absolute {s.axis} {s.absolute_target_deg:g} degrees "
                     f"(+/- {s.target_tolerance_deg:g}). The final angle is a robot pose, not a DSL value.")


def fidelity(path, fields, dt, clip_ticks, spec):
    """Separate components, with a strict success bit; evaluated before the release tail."""
    s = GestureSpec.model_validate(spec)
    if s.max_excursion_deg < s.min_excursion_deg or s.max_duration_s < s.min_duration_s:
        raise ValueError("Invalid gesture bounds")
    values = np.asarray(path, dtype=float)[:clip_ticks]
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Invalid trajectory")
    signal = values[:, fields.index(s.axis)]
    rel = signal - signal[0]
    duration = (len(values) - 1) * dt
    ev = evaluator()
    if s.mode == "cyclic":
        excursion = float(np.ptp(rel))
        reversals = int(ev.ml.swings(rel, 4 if s.axis != "yaw" else 5))
        direction = min(1., reversals / max(1, s.min_reversals))
        error = abs(float(rel[-1]))
        tolerance = 4.
    else:
        excursion = float(np.max(rel * s.sign))
        reversals = 0
        direction = float(excursion > 0 and excursion >= float(np.max(-rel * s.sign)))
        # Median of final 100 ms reduces one-frame noise without hiding a wrong hold.
        error = abs(float(np.median(signal[-max(1, round(.1 / dt)):])) - s.absolute_target_deg)
        tolerance = s.target_tolerance_deg
    amplitude = max(0., min(1., excursion / s.min_excursion_deg,
                            s.max_excursion_deg / max(excursion, 1e-8)))
    timing = max(0., min(1., duration / s.min_duration_s, s.max_duration_s / max(duration, 1e-8)))
    endpoint = max(0., 1. - max(0., error - tolerance) / max(tolerance, 1.))
    components = dict(amplitude=amplitude, direction=direction, timing=timing, endpoint=endpoint)
    success = (s.min_excursion_deg <= excursion <= s.max_excursion_deg and direction == 1
               and s.min_duration_s <= duration <= s.max_duration_s and error <= tolerance)
    # Multiplicative score makes a wrong direction / no-op worth zero.
    score = float(math.prod(components.values()))
    return dict(score=score, success=bool(success), components=components,
                excursion_deg=excursion, reversals=reversals, endpoint_error_deg=error, duration_s=duration)


def reward_v2(row):
    # Preserve bounded violation penalties, replace the v1 task bonuses.
    penalties = reward_from_replay({**row, "useful": False})
    safe = row["raw"]["safe"] and row["played"]["safe"]
    gesture = min(row["gesture_raw"]["score"], row["gesture_played"]["score"])
    success = row["useful"] and row["gesture_raw"]["success"] and row["gesture_played"]["success"]
    # Unsafe motions cannot collect positive gesture or success bonuses.
    return float(penalties + (2 * gesture + 2 * success if safe else 0))


class GestureScorer(TrajectoryScorer):
    def __init__(self, *args, capture=False, **kwargs):
        super().__init__(*args, capture=True, **kwargs)
        self.retain_trajectory = capture

    def score(self, text, task, seeds=None):
        GestureSpec.model_validate(task["gesture_spec"])
        result = super().score(text, task, seeds or task["generator_seeds"])
        result["reward_version"] = VERSION
        if not result["valid"]:
            return result
        for row in result["rows"]:
            trace = row["trajectory"]
            for name in ("raw", "played"):
                row["gesture_" + name] = fidelity(trace[name], trace["fields"], trace["dt"],
                                                trace["clip_ticks"], task["gesture_spec"])
            row["v2_eligible"] = bool(row["useful_safe"] and row["gesture_raw"]["success"]
                                      and row["gesture_played"]["success"])
            row["reward"] = reward_v2(row)
            if not self.retain_trajectory:
                del row["trajectory"]
        values = [r["reward"] for r in result["rows"]]
        result["reward"] = .5 * float(np.mean(values)) + .5 * min(values)
        return result


def eligible(result):
    return bool(result.get("valid") and len(result.get("rows", [])) >= 2
                and all(r.get("v2_eligible", False) for r in result["rows"]))
