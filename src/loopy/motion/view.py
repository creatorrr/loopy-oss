"""Pure camera-relative view planning through the existing shell envelope."""

import copy
import math
from bisect import bisect_right
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial.transform import Rotation

from loopy.contracts.embodiment import (
    HORIZONTAL_MAX,
    QUEUE_MAX_SECONDS,
    VERTICAL_MAX,
    bounded,
    valid_body_args,
)
from loopy.motion.body import Pose
from loopy.motion.expression import CLAMP, SLEW

# SDK optical axes (right, down, forward) in the head frame (forward, left, up).
OPTICAL_TO_HEAD = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
AXES = ("yaw", "pitch", "body")
PATH_AXES = (*AXES, "roll", "x", "y", "z")
# Deliberate view transitions run at 1.25x their original pace. The writer's
# per-axis slew caps remain hard limits; emergency braking is independent.
TRANSITION_RATE = 1.25


def camera_target(origin, horizontal, vertical, optical=OPTICAL_TO_HEAD):
    if horizontal == 0 and vertical == 0:
        return origin
    ray = np.array(
        [math.tan(math.radians(horizontal)), -math.tan(math.radians(vertical)), 1.0]
    )
    rotation = Rotation.from_euler(
        "xyz", (origin.roll, origin.pitch, origin.yaw), degrees=True
    ).as_matrix()
    ray = rotation @ optical @ ray
    ray /= np.linalg.norm(ray)
    # Keep roll. Solve yaw/pitch so the mounted optical axis faces the new ray.
    axis = Rotation.from_euler("x", origin.roll, degrees=True).apply(optical[:, 2])
    radius = math.hypot(axis[0], axis[2])
    pitch = math.atan2(axis[2], axis[0]) - math.asin(
        np.clip(ray[2] / radius, -1.0, 1.0)
    )
    flat_x = math.cos(pitch) * axis[0] + math.sin(pitch) * axis[2]
    yaw = math.atan2(ray[1], ray[0]) - math.atan2(axis[1], flat_x)
    yaw = origin.yaw + (math.degrees(yaw) - origin.yaw + 180) % 360 - 180
    return replace(origin, yaw=yaw, pitch=math.degrees(pitch))


def camera_delta(origin, target, optical=OPTICAL_TO_HEAD):
    a = Rotation.from_euler(
        "xyz", (origin.roll, origin.pitch, origin.yaw), degrees=True
    ).as_matrix()
    b = Rotation.from_euler(
        "xyz", (target.roll, target.pitch, target.yaw), degrees=True
    ).as_matrix()
    ray = optical.T @ a.T @ b @ optical[:, 2]
    return {
        "horizontal": math.degrees(math.atan2(ray[0], ray[2])),
        "vertical": -math.degrees(math.atan2(ray[1], ray[2])),
    }


def blend(a, b, u):
    return replace(
        a, **{k: getattr(a, k) + (getattr(b, k) - getattr(a, k)) * u for k in PATH_AXES}
    )


def duration(a, b):
    # Quintic max velocity = 1.875*d/T, max acceleration < 5.8*d/T².
    return max(
        0.6 / TRANSITION_RATE,
        *(
            max(
                1.875 * abs(getattr(b, k) - getattr(a, k)) / min(SLEW[k], 35.0 * TRANSITION_RATE),
                math.sqrt(
                    5.8
                    * abs(getattr(b, k) - getattr(a, k))
                    / ((0.08 if k in ("x", "y", "z") else 60.0) * TRANSITION_RATE**2)
                ),
            )
            for k in PATH_AXES
        ),
    )


def ease(u):
    u = max(0.0, min(1.0, u))
    return u * u * u * (10 + u * (-15 + 6 * u))


@dataclass(frozen=True, slots=True)
class ViewPlan:
    origin: Pose
    target: Pose
    horizontal: float
    vertical: float
    fraction: float

    def result(self, status="queued", reason=None):
        accepted = {
            "horizontal": self.horizontal * self.fraction,
            "vertical": self.vertical * self.fraction,
        }
        requested = {"horizontal": self.horizontal, "vertical": self.vertical}
        clipped = self.fraction < 1.0 - 1e-6

        def describe(v):
            parts = [
                f"{abs(v[k]):.1f}° {positive if v[k] >= 0 else negative}"
                for k, positive, negative in (
                    ("horizontal", "right", "left"),
                    ("vertical", "up", "down"),
                )
                if abs(v[k]) > 0.001
            ]
            return ", ".join(parts) or "hold current view"

        message = f"{'Queued' if status == 'queued' else status.capitalize()} {describe(accepted)}."
        if clipped:
            message += f" Requested {describe(requested)}; only {describe(accepted)} was available."
        return {
            "status": status,
            "result": message,
            "requested": requested,
            "accepted": accepted,
            "clamped": clipped,
            "reason": reason or ("travel_or_shell_limit" if clipped else None),
            "physical_completion": "unconfirmed",
        }


def safe_pose(p, clear):
    return (
        abs(p.yaw) <= HORIZONTAL_MAX + 1e-6
        and abs(p.pitch) <= CLAMP["pitch"] + 1e-6
        and abs(p.body) <= CLAMP["body"] + 1e-6
        and abs(p.yaw - p.body) <= CLAMP["yaw"] + 1e-6
        and clear({k: getattr(p, k) for k in PATH_AXES})
    )


def path_clear(origin, target, clear):
    seconds = duration(origin, target)
    samples = max(
        12, math.ceil(max(abs(getattr(target, k) - getattr(origin, k)) for k in AXES))
    )
    for u in np.linspace(0, 1, samples + 1):
        p = blend(origin, target, ease(u))
        lagged = blend(origin, target, ease(u - 0.25 / seconds)).body
        if not safe_pose(p, clear) or not safe_pose(replace(p, body=lagged), clear):
            return False
    return True


def reachable_target(origin, aim, clear, *, fixed_body=False):
    if abs(aim.yaw) > HORIZONTAL_MAX or abs(aim.pitch) > CLAMP["pitch"]:
        return None
    # Prefer no torso movement, then the smallest extra rotation toward the target.
    direction = 1 if aim.yaw >= origin.body else -1
    edge = direction * CLAMP["body"]
    bodies = (
        [aim.body]
        if fixed_body
        else [origin.body]
        + list(np.arange(origin.body + direction, edge, direction))
        + [edge]
    )
    for body in bodies:
        target = replace(aim, body=float(body))
        if safe_pose(target, clear) and path_clear(origin, target, clear):
            return target
    return None


def plan_view(origin, horizontal, vertical, clear, optical=OPTICAL_TO_HEAD):
    if not bounded(horizontal, HORIZONTAL_MAX) or not bounded(vertical, VERTICAL_MAX):
        raise ValueError("Invalid view movement")
    if not safe_pose(origin, clear):
        raise ValueError("Current pose has no verified clearance")

    def candidate(fraction):
        aim = camera_target(origin, horizontal * fraction, vertical * fraction, optical)
        return reachable_target(origin, aim, clear)

    full = candidate(1.0)
    if full is not None:
        return ViewPlan(origin, full, horizontal, vertical, 1.0)
    low, high, target = 0.0, 1.0, origin
    for _ in range(12):
        mid = (low + high) / 2
        possible = candidate(mid)
        if possible is None:
            high = mid
        else:
            low, target = mid, possible
    return ViewPlan(origin, target, horizontal, vertical, low)


@dataclass(frozen=True, slots=True)
class SequencePlan:
    origin: Pose
    legs: tuple[ViewPlan, ...]
    moves: tuple[tuple[float, float], ...]  # horizontal, vertical; request order
    fraction: float

    @property
    def seconds(self):
        return sum(duration(leg.origin, leg.target) for leg in self.legs)

    def result(self, status="queued", reason=None):
        requested = [dict(horizontal=h, vertical=v) for h, v in self.moves]
        accepted = [
            dict(horizontal=h * self.fraction, vertical=v * self.fraction)
            for h, v in self.moves
        ]
        clamped = self.fraction < 1 - 1e-6
        message = f"Queued {len(self.moves)} movements in order; holding the final view afterward."
        if clamped:

            def deltas(values):
                return "; ".join(
                    f"H {p['horizontal']:+.1f}°, V {p['vertical']:+.1f}°"
                    for p in values
                )

            message += (
                f" Requested [{deltas(requested)}]; available [{deltas(accepted)}]. "
                f"Scaled the whole sequence to {100 * self.fraction:.1f}% for travel, clearance or duration limits."
            )
        return dict(
            status=status,
            result=message,
            requested=requested,
            accepted=accepted,
            clamped=clamped,
            scale=self.fraction,
            reason=reason
            or ("sequence_travel_clearance_or_duration_limit" if clamped else None),
            duration_seconds=self.seconds,
            physical_completion="unconfirmed",
        )


def sequence_pose(legs, at):
    for leg in legs:
        seconds = duration(leg.origin, leg.target)
        if at <= seconds:
            return blend(leg.origin, leg.target, ease(at / seconds))
        at -= seconds
    return legs[-1].target


def sequence_clear(legs, clear, writer_check=None):
    if writer_check is not None and writer_check.servo is not None:
        return sequence_writer_clear(legs, writer_check)
    # Across reversals, the delayed torso may still belong to the previous leg.
    elapsed = 0.0
    for leg in legs:
        seconds = duration(leg.origin, leg.target)
        samples = max(
            12,
            math.ceil(
                max(abs(getattr(leg.target, k) - getattr(leg.origin, k)) for k in AXES)
            ),
        )
        for at in np.linspace(elapsed, elapsed + seconds, samples + 1):
            p = sequence_pose(legs, at)
            body = sequence_pose(legs, max(0.0, at - 0.25)).body
            if not safe_pose(replace(p, body=body), clear):
                return False
        elapsed += seconds
    return True


def sequence_writer_clear(legs, writer_check):
    """Rehearse the whole path on a private servo history, including reversals.

    A goal queried against the starting history is not a promise for a later
    leg: intervening pitch/roll travel can widen the yaw deadband again.
    """
    check = copy.copy(writer_check)
    check.servo = copy.deepcopy(writer_check.servo)
    elapsed = 0.0
    history = [(0.0, legs[0].origin.body)]
    for leg in legs:
        seconds = duration(leg.origin, leg.target)
        ticks = math.ceil(seconds / 0.02)
        for tick in range(1, ticks + 1):
            at = elapsed + tick * 0.02
            p = blend(leg.origin, leg.target, ease(tick * 0.02 / seconds))
            v = {k: getattr(p, k) for k in PATH_AXES}
            check.now = writer_check.now + at
            history.append((at, p.body))
            # Match the writer's interpolation of its delayed torso command.
            cut = at - 0.25
            index = bisect_right(history, (cut, math.inf))
            lagged = history[0][1]
            if index:
                t0, b0 = history[index - 1]
                t1, b1 = history[index]
                lagged = b0 + (b1 - b0) * (cut - t0) / (t1 - t0)
            if (not safe_pose(p, check.goal_clear)
                    or not safe_pose(replace(p, body=lagged), check.goal_clear)
                    or not check.clear(v)):
                return False
            check.commit(v, check.now)
        elapsed += ticks * 0.02
    return True


def plan_sequence(origin, moves, clear, optical=OPTICAL_TO_HEAD, *, writer_check=None):
    if not valid_body_args("queue_moves", {"moves": moves}):
        raise ValueError("Invalid movement sequence")
    if not safe_pose(origin, clear):
        raise ValueError("Current pose has no verified clearance")
    frozen = tuple((float(p["horizontal"]), float(p["vertical"])) for p in moves)

    def candidate(fraction):
        h = v = 0.0
        previous = origin
        legs = []
        seconds = 0.0
        for dh, dv in frozen:
            h, v = h + dh * fraction, v + dv * fraction
            if abs(h) > HORIZONTAL_MAX + 1e-6 or abs(v) > VERTICAL_MAX + 1e-6:
                return None
            # Anchor cumulative angles to the original camera, never to a clipped leg.
            returning = abs(h) < 1e-8 and abs(v) < 1e-8
            aim = origin if returning else camera_target(origin, h, v, optical)
            target = reachable_target(previous, aim, clear, fixed_body=returning)
            if target is None:
                return None
            leg = ViewPlan(previous, target, dh, dv, fraction)
            legs.append(leg)
            seconds += duration(previous, target)
            if seconds > QUEUE_MAX_SECONDS:
                return None
            previous = target
        return tuple(legs) if sequence_clear(legs, clear, writer_check) else None

    full = candidate(1.0)
    if full is not None:
        return SequencePlan(origin, full, frozen, 1.0)
    low, high = 0.0, 1.0
    best = candidate(0.0)
    for _ in range(12):
        mid = (low + high) / 2
        possible = candidate(mid)
        if possible is None:
            high = mid
        else:
            low, best = mid, possible
    if best is None:
        raise ValueError("Current pose has no verified sequence path")
    return SequencePlan(origin, best, frozen, low)
