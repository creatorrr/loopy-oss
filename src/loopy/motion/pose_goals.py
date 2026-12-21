"""Sparse, timed pose goals for the simulator's v4 generator experiment."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from loopy.motion.expression import CLAMP
from loopy.motion.view import PATH_AXES, safe_pose

FPS = 25
# Public name -> Loopy pose field, conditioning channel, Loopy-to-public unit factor.
AXES = {
    "yaw_deg": ("yaw", "yaw", 1), "pitch_deg": ("pitch", "pitch", 1),
    "roll_deg": ("roll", "roll", 1), "body_yaw_deg": ("body", "body", 1),
    "height_mm": ("z", "z", 1000), "right_antenna_deg": ("right", "earR", 1),
    "left_antenna_deg": ("left", "earL", 1),
}
MAX_GOALS = 8
MAX_SECONDS = 16
AXIS_LIMITS = {axis: CLAMP[field] * factor for axis, (field, _, factor) in AXES.items()}


def suggested_upward_pitch(origin, clear):
    """A modest pitch-only target, leaving one degree of room at the shell limit."""
    pitch = origin.pitch
    for degrees in range(1, 11):
        target = round(origin.pitch - degrees, 2)
        if not safe_pose(replace(origin, pitch=target - 1), clear) or not safe_pose(replace(origin, pitch=target), clear):
            break
        pitch = target
    return pitch


def tool_parameters():
    number = {"type": "NUMBER"}
    axis_value = {"type": "OBJECT", "properties": {
        "axis": {"type": "STRING", "enum": list(AXES)}, "value": number,
    }, "required": ["axis", "value"]}
    item = {"type": "OBJECT", "properties": {
        "frame": {"type": "STRING", "enum": ["absolute", "start_offset"]},
        "target": {"type": "ARRAY", "description": "List only the axes requested to change at this waypoint.",
                   "items": axis_value},
        "move_s": number, "hold_s": number,
    }, "required": ["frame", "target", "move_s"]}
    return {"type": "OBJECT", "properties": {"goals": {"type": "ARRAY", "items": item}},
            "required": ["goals"]}


def _number(value, lower, upper):
    if type(value) not in (float, int) or not lower <= value <= upper:
        raise ValueError("invalid_pose_goals")
    return value


@dataclass(frozen=True)
class Waypoint:
    frame: str
    target: tuple[tuple[str, float], ...]
    travel: int
    hold: int

    def shorten(self, origin, previous, fraction, axes=AXES):
        """Shorten shell-coupled travel in this waypoint's own coordinate frame."""
        values = []
        for axis, value in self.target:
            field, _, factor = axes[axis]
            if field in PATH_AXES:
                zero = origin[field] if self.frame == "start_offset" else 0.
                start = (previous[field] - zero) * factor
                value = start + (value - start) * fraction
            values.append((axis, value))
        return replace(self, target=tuple(values))


@dataclass(frozen=True)
class PoseGoals:
    waypoints: tuple[Waypoint, ...]
    axes = AXES
    limits = AXIS_LIMITS

    @classmethod
    def parse(cls, args):
        if not isinstance(args, dict):
            raise ValueError("invalid_pose_goals")
        items = args.get("goals")
        if set(args) != {"goals"} or not isinstance(items, list) or not 1 <= len(items) <= MAX_GOALS:
            raise ValueError("invalid_pose_goals")
        steps = []
        for item in items:
            if (not isinstance(item, dict) or set(item) - {"frame", "target", "move_s", "hold_s"}
                    or item.get("frame") not in ("absolute", "start_offset")):
                raise ValueError("invalid_pose_goals")
            target = item.get("target")
            if not isinstance(target, list) or not 1 <= len(target) <= len(cls.axes):
                raise ValueError("invalid_pose_goals")
            values = {}
            for entry in target:
                if not isinstance(entry, dict) or set(entry) != {"axis", "value"}:
                    raise ValueError("invalid_pose_goals")
                axis = entry["axis"]
                if not isinstance(axis, str) or axis not in cls.axes or axis in values:
                    raise ValueError("invalid_pose_goals")
                values[axis] = _number(entry["value"], -360, 360)
            travel = round(_number(item.get("move_s"), 1 / FPS, MAX_SECONDS) * FPS)
            hold_s = _number(item.get("hold_s", 0), 0, MAX_SECONDS)
            hold = max(1, math.ceil(hold_s * FPS - 1e-9)) if hold_s else 0
            steps.append(Waypoint(item["frame"], tuple(values.items()), travel, hold))
        if sum(w.travel + w.hold for w in steps) > FPS * MAX_SECONDS:
            raise ValueError("invalid_pose_goals")
        return cls(tuple(steps))

    def trace_goals(self):
        """Validated numeric targets with the actual 25 Hz schedule."""
        return {"goals": [{"frame": w.frame, "target": dict(w.target),
                           "move_s": w.travel / FPS, "hold_s": w.hold / FPS} for w in self.waypoints]}

    def clamp_warning(self, accepted):
        """Describe changed targets once, in the request's original units and frame."""
        changes = []
        for wanted, fitted in zip(self.waypoints, accepted.waypoints, strict=True):
            actual = dict(fitted.target)
            for axis, before in wanted.target:
                before = round(before, 1) or 0.
                after = round(actual[axis], 1) or 0.
                if before == after:
                    continue
                unit = " mm" if axis.endswith("_mm") else "°"
                name = axis.rsplit("_", 1)[0].replace("_", " ")
                if wanted.frame == "start_offset":
                    name += " offset"
                change = f"requested {name} {before:+g}{unit}, clamped to {after:+g}{unit}"
                if change not in changes:
                    changes.append(change)
        return "Warning: " + ", ".join(changes) + "." if changes else None

    def clamp_targets(self, measured, writer):
        """Bound each requested axis at both the measurement and playback origins."""
        steps = []
        for w in self.waypoints:
            target = []
            for axis, value in w.target:
                field, _, factor = self.axes[axis]
                base = measured[field] * factor if w.frame == "start_offset" else 0.
                writer_base = base + (writer[field] - measured[field]) * factor
                limit = self.limits[axis]
                low = -limit - min(base, writer_base)
                high = limit - max(base, writer_base)
                target.append((axis, min(high, max(low, value))))
            target = tuple(target)
            steps.append(replace(w, target=target) if target != w.target else w)
        return self if tuple(steps) == self.waypoints else type(self)(tuple(steps))

    def schedule(self, origin):
        """Yield move start, arrival, hold end and the complete target in Loopy units."""
        target = dict(origin)
        tick = 0
        for w in self.waypoints:
            target = target.copy()
            for key, value in w.target:
                field, _, factor = self.axes[key]
                target[field] = value / factor + (origin[field] if w.frame == "start_offset" else 0)
            arrival = tick + w.travel
            yield tick, arrival, arrival + w.hold, target
            tick = arrival + w.hold

    def samples(self, origin, samples_per_tick=1):
        """Full poses along the eased reference, including every arrival and hold."""
        yield origin
        previous = origin
        for start, arrival, end, target in self.schedule(origin):
            travel = (arrival - start) * samples_per_tick
            for i in range(1, travel + 1):
                ease = (1 - math.cos(math.pi * i / travel)) / 2
                yield {k: previous[k] + ease * (target[k] - previous[k]) for k in origin}
            for _ in range((end - arrival) * samples_per_tick):
                yield target
            previous = target

    def has_excursion(self, origin, degrees):
        """Check a spoken relative distance against the planned angular moves."""
        previous = origin
        for _, _, _, target in self.schedule(origin):
            for field in ("roll", "pitch", "yaw", "body", "right", "left"):
                distance = abs(target[field] - previous[field])
                if math.isclose(distance, degrees, abs_tol=.05):
                    return True
            previous = target
        return False

    def conditioning(self, origin):
        """A zero-origin reference path. The writer anchors it exactly once."""
        keys = []
        for tick, sample in enumerate(self.samples(origin)):
            key = {"t": tick / FPS}
            for field, channel, factor in self.axes.values():
                delta = sample[field] - origin[field]
                key[channel] = delta * factor * (-1 if channel == "earR" else 1)
            keys.append(key)
        segments = [(start, arrival, end) for start, arrival, end, _ in self.schedule(origin)]
        # The fork's duration counts samples. Playback ends at the last timestamp.
        return {"plan": {"duration": len(keys) / FPS, "keys": keys}, "segments": segments}


class ConversationalGoals(PoseGoals):
    """Nine-axis waypoint format for the conversational simulator corpus."""
    axes = {**AXES, "forward_mm": ("x", "x", 1000), "lateral_mm": ("y", "y", 1000)}
    limits = {axis: CLAMP[field] * scale for axis, (field, _, scale) in axes.items()}
