"""Body-yaw gaze assist: turn the body so the head can face a wide target. No robot I/O.

The head-shell envelope (reachy_reach) limits the head's yaw relative to the body to
about 33 deg level, 19 at pitch 10 and 11 at pitch 17. The body can turn 45 deg
(CLAMP body). Head yaw is commanded in the world frame, so turning the body under a
held gaze does not move the gaze; it only changes yaw - body, which is what the
envelope limits.

The assist is a body-yaw offset added by the writer (Motion.step) on top of whatever
the composer, a recorded take or a handoff brake authors. It moves pose-to-pose:

- **Out.** While a sustained gaze owns the head (face or object tracking, a pinned
  embodied look) and the gaze comes within ``LEAD_DEG`` (plus ``LEAD_S`` of its
  outward speed) of the envelope edge, the body picks a new stance that puts the
  gaze ``comfort(reach)`` inside the edge. Only then does it move again, so a target
  hovering at the edge moves the body once and then it holds.
- **Back.** Once the gaze has stayed inside the home stance's comfort zone for
  ``RETURN_DWELL_S``, the body returns home in one move. Home is the authored body,
  so the assist only ever undoes what it did. Other owners (poses, gestures, glances,
  holds) may only bring the body toward home, never away from it.
- **Frozen** while a take plays or a handoff brakes: the offset decelerates to a stop
  and holds. Wake, sleep and holds reset it (their trajectories are absolute).

Every move follows one accel-limited profile (``SPEED``, ``ACCEL``), re-planned from the
current state, so a new stance mid-move blends without a jerk. The writer's envelope
clamp and its "toward the shell only while clear" check stay authoritative.
"""
from __future__ import annotations

import math

from loopy.motion.expression import CLAMP
from loopy.motion.reach import (
    PITCH_DOWN_MAX,
    ease_up_limit,
    pitch_reach,
    pitch_up_reach,
    reach_yaw,
    rel_reach,
)

# World yaw a gaze target may take with the assist on. Without it CLAMP yaw (50)
# bounds the world yaw; with it the head stays within CLAMP yaw of the body instead.
GAZE_YAW_MAX = 70.0
# Start turning this far inside the edge, plus this many seconds of outward gaze speed.
LEAD_DEG = 3.0
LEAD_S = 0.4
# After a turn the gaze sits this far inside the edge (at most half the reach).
COMFORT_DEG = 10.0
# A still body only takes a new stance at least this far from its own. Low down the
# worst-case reach is a few degrees (4.8 at pitch 10 toward the idle roll), so the comfort
# zone is too, and stance nudges of a fraction of a degree read as a restless body.
MIN_MOVE_DEG = 2.0
# The gaze stays inside the home comfort zone this long before the body returns.
RETURN_DWELL_S = 1.5
# Body profile: under SLEW body (40 deg/s); the acceleration is the writer's handoff brake.
SPEED = 35.0
ACCEL = 60.0
BODY_MAX = CLAMP["body"]
BODY_EDGE_DEG = 2.0  # stances stay this far inside BODY_MAX
REL_MAX = CLAMP["yaw"]  # the head's yaw relative to the body, as CLAMP yaw was before
# The body trails its command (best fit 0.17-0.20 s in the motion auditions, up to 9.8 deg
# at 40 deg/s). In the same recordings the head's measured yaw relative to the body, and
# its pitch, trail by the same 0.17-0.20 s, and the daemon's IK uses the commanded body,
# so that lag should not move the head against the shell. Until attended turns confirm
# it, a sustained gaze that waits at the edge while the body turns also stays clear of the
# body as commanded BODY_LAG_S ago, and TURN_MARGIN_DEG inside that edge at full speed
# (the margin ramps with the body's speed, so the edge never jumps). Cross-review
# 2026-09-28, S4.
BODY_LAG_S = 0.25
TURN_MARGIN_DEG = 3.0


def turn_margin(body_speed: float) -> float:
    """Degrees a turning body keeps a waiting head inside its lagged edge."""
    return TURN_MARGIN_DEG * min(1.0, abs(body_speed) / SPEED)


_EPS = 0.05


def comfort(reach: float) -> float:
    return min(COMFORT_DEG, max(reach, 0.0) / 2)


def assisted_reach(pitch: float) -> float:
    """World |yaw| a level-rolled gaze can take at ``pitch`` with the body turned as far as a stance goes."""
    if pitch > pitch_reach() + 1e-6:
        return 0.0
    return min(GAZE_YAW_MAX, BODY_MAX - BODY_EDGE_DEG + min(REL_MAX, reach_yaw(pitch)))


def assisted_reachable(yaw: float, pitch: float) -> bool:
    return pitch_up_reach() - 1e-6 <= pitch <= pitch_reach() + 1e-6 and abs(yaw) <= assisted_reach(pitch) + 1e-6


def assisted_reach_clamp(yaw: float, pitch: float) -> tuple[float, float]:
    """(yaw, pitch) inside the assisted reach: cap the pitch (at the looking-up limit, a little lower if that
    keeps the yaw: reachy_reach.ease_up_limit), then bring the yaw in."""
    pitch = max(min(pitch, pitch_reach()), pitch_up_reach())
    pitch = ease_up_limit(pitch, abs(yaw), assisted_reach)
    limit = assisted_reach(pitch)
    return max(-limit, min(limit, yaw)), pitch


def gaze_reach(goal: dict, body: float, side: float) -> float:
    """|yaw - body| the envelope allows toward ``side`` for the rest of ``goal`` (degrees, metres)."""
    return rel_reach(goal["roll"], min(goal["pitch"], PITCH_DOWN_MAX), body,
                     goal["x"], goal["y"], goal["z"], side, REL_MAX)


class BodyAssist:
    """Body-yaw offset state and its stance decisions. Angles in degrees."""

    speed = SPEED

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.offset = 0.0  # current offset (commanded body minus authored body)
        self.velocity = 0.0
        self.stance = 0.0  # where the offset is headed
        self.home_since: float | None = None
        self.moves = 0  # stance decisions, for traces and tests
        self.reason = ""

    @property
    def still(self) -> bool:
        return abs(self.velocity) < 0.01 and abs(self.stance - self.offset) < 1e-6

    def _set(self, stance: float, reason: str) -> None:
        if abs(stance - self.stance) > _EPS:
            self.stance, self.reason = stance, reason
            self.moves += 1
        self.home_since = None

    def stop(self) -> None:
        """Stop where an accel-limited stop lands, then hold (takes, brakes)."""
        v = self.velocity
        self.stance = self.offset + math.copysign(v * v / (2 * ACCEL), v)
        self.home_since = None

    def _in_comfort(self, want: float, goal: dict, body: float) -> bool:
        rel = want - body
        reach = gaze_reach(goal, body, rel)
        return abs(rel) <= reach - comfort(reach)

    def plan(self, now: float, want: float, goal: dict, authored: float, gaze_speed: float, *,
             sustained: bool) -> None:
        """Choose the stance for a head goal (world yaw ``want``, rest of ``goal``).

        ``authored`` is the authored body goal (home); ``gaze_speed`` the head's yaw
        speed; ``sustained`` whether a sustained gaze owns the head.
        """
        body = authored + self.stance
        rel = want - body
        side = 1.0 if rel >= 0 else -1.0
        reach = gaze_reach(goal, body, side)
        away = abs(self.stance) > _EPS
        # The lead stays within half the comfort, so a new stance always leaves a hysteresis band
        # (with half-reach comfort and a fixed 3 deg lead, a reach under 6 deg left none).
        lead = min(LEAD_DEG, comfort(reach) / 2) + (LEAD_S * max(0.0, side * gaze_speed) if sustained else 0.0)
        if abs(rel) > reach - lead:
            if not away and not sustained:
                return  # the writer's clamp handles it, as without the assist
            if away and self._in_comfort(want, goal, authored):
                self._set(0.0, "home")
                return
            aim = want - side * (reach - comfort(reach)) - authored
            if not sustained:  # anything else only brings the body toward home
                aim = max(min(0.0, self.stance), min(max(0.0, self.stance), aim))
            # A little inside CLAMP body, so a drifting authored body never has the writer's clamp
            # cut a moving body dead.
            edge = BODY_MAX - BODY_EDGE_DEG
            aim = max(-edge - authored, min(edge - authored, aim))
            if side * (aim - self.stance) > (MIN_MOVE_DEG if self.still else _EPS):
                self._set(aim, "out" if sustained else "toward_home")
            return
        if away and self._in_comfort(want, goal, authored):
            if self.home_since is None:
                self.home_since = now
            elif now - self.home_since >= RETURN_DWELL_S:
                self._set(0.0, "return")
        else:
            self.home_since = None

    def advance(self, dt: float) -> float:
        """The next offset along the profile toward the stance."""
        remaining = self.stance - self.offset
        if dt <= 0 or (abs(remaining) < 1e-9 and abs(self.velocity) < 1e-9):
            return self.offset
        # The fastest speed from which steps of ACCEL * dt still stop exactly on the stance.
        dv = ACCEL * dt
        stop_speed = dv * (math.sqrt(1 + 8 * abs(remaining) / (dv * dt)) - 1) / 2
        want_speed = math.copysign(min(self.speed, stop_speed), remaining)
        v = self.velocity + max(-dv, min(dv, want_speed - self.velocity))
        step = v * dt
        if remaining * step >= 0 and abs(step) >= abs(remaining) and abs(v) <= dv + 1e-9:
            return self.stance  # arrives this tick, slow enough to stop on it
        # A stance switched inside the braking distance (the gaze reversing mid-turn) is passed at
        # ACCEL and come back to, never reached by stopping dead.
        return self.offset + step

    def settle(self, offset: float, dt: float) -> None:
        """Adopt the offset the writer actually commanded (a clamp or the shell hold may cut it)."""
        if abs(offset - self.offset) < 1e-9:
            offset = self.offset  # float noise from the writer's frame arithmetic, not motion
        if dt > 0:
            self.velocity = (offset - self.offset) / dt
        self.offset = offset
