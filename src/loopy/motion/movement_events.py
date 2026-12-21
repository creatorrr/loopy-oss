"""Report salient, finite actions from the existing writer. No device access."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import astuple, dataclass
from math import isfinite

import numpy as np

from loopy.runtime.runtime import Scope

# A continuous gaze follower, idle offsets and speech emphasis never propose
# plans here. Incidental Gemma plans must also clear a noticeable excursion.
AXES = ("roll", "pitch", "yaw", "torso", "right antenna", "left antenna", "forward", "sideways", "height")
LARGE = np.array([12, 14, 24, 24, 40, 40, .009, .009, .009])
DETECTABLE = np.array([2, 2, 2, 2, 4, 4, .002, .002, .002])


@dataclass(eq=False, slots=True)
class Movement:
    scope: Scope
    label: str
    source: str
    start: float
    duration: float
    axis: int | None = None
    number: int = 0
    last_write: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    terminal: bool = False
    incidental: bool = False
    observations: int = 0
    ranges: tuple | None = None
    first_change_at: float | None = None

    @property
    def end(self):
        return self.start + self.duration


def movement_for_plan(scope, start, samples, origin, *, source, request=None, gesture=None, directed=False):
    if not samples:
        return None
    # Report the principal axis for incidental motion. For a deliberate
    # gesture measure its actual axis, not the torso's preparatory turn.
    points = np.array([astuple(origin)] + [astuple(p) for p in samples])
    fractions = np.ptp(points, axis=0) / LARGE
    axis = int(fractions.argmax())
    intentional = bool(directed or request or gesture or source == "hand_wave")
    if not intentional and fractions[axis] < 1:
        return None
    label = str(gesture or source)
    if request and request["movement"] != "wave":
        label = request["movement"]
        axis = {"nod": 1, "shake": 2, "tilt_left": 0, "tilt_right": 0, "look_up": 1,
                "look_down": 1, "look_left": 2, "look_right": 2}.get(label, axis)
        label += f" x{request.get('cycles', 1)} {request.get('size', 'normal')} {request.get('speed', 'normal')}"
    elif gesture in ("nod", "shake"):
        axis = 1 if gesture == "nod" else 2
    elif not gesture and source != "hand_wave":
        label = AXES[axis] + " gesture"
    return Movement(scope, label, source, start, (len(samples)-1) / 50, axis, incidental=not intentional)


class MovementEvents:
    """One start per issued trajectory, one terminal outcome, within one Live epoch."""

    def __init__(self):
        self.active = None
        self.waiting = None
        self.serial = 0
        self.recent = deque(maxlen=16)
        self.pending = deque(maxlen=32)
        self.counts = Counter()
        self.last_measurement = None
        self.read_pose = None
        self.next_measurement = 0.

    def _emit(self, move, phase, now, reason=None):
        if move.terminal:
            return
        # Discard tentative incidental plans that never became conspicuous.
        # An intentional gesture always has a receipt, however small.
        if not move.number and move.incidental and phase != "start":
            if self.waiting is move:
                self.waiting = None
            if self.active is move:
                self.active = None
            self.counts["quiet"] += 1
            move.terminal = True
            return
        if not move.number:
            self.serial += 1
            move.number = self.serial
        event = dict(id=move.number, movement=move.label, phase=phase, source=move.source)
        if phase == "start":
            event.update(expected_s=round(max(0., move.end - now), 2))
        else:
            move.terminal = True
            if self.active is move:
                self.active = None
            if self.waiting is move:
                self.waiting = None
            if reason:
                event["reason"] = reason[:120]
            if move.axis is not None and move.observations >= 2:
                i = move.axis
                span = move.maximum - move.minimum
                unit = "deg" if i < 6 else "mm"
                event["observation"] = f"{AXES[i]} span {span * (1 if i < 6 else 1000):.1f} {unit}"
                if span < DETECTABLE[i]:
                    event["observation"] += ", little movement observed"
        self.counts[phase] += 1
        # Keep timestamps on the local monotonic clock for the Mac partner.
        local = dict(event, at=now)
        if move.first_change_at is not None:
            local["first_change_at"] = move.first_change_at
        self.recent.append(local)
        if len(self.pending) == self.pending.maxlen:
            self.counts["expired"] += 1
        self.pending.append((move.scope.epoch, now + 8., event))

    def expect(self, move, now):
        """Track an admission even if the writer never gets its first sample."""
        if self.waiting is not None:
            self._emit(self.waiting, "interrupted", now, "plan replaced before first output")
        self.waiting = move

    def reject(self, scope, label, reason, now, *, timed_out=False):
        description = {
            "clearance": "no trajectory cleared the head and body from this posture",
            "pose_or_rate_limit": "the pose or required speed is outside the movement limits",
            "inverse_kinematics": "the joints could not reach this pose",
        }.get(reason, reason)
        self._emit(Movement(scope, label, "request", now, 0.),
                   "timeout" if timed_out else "error", now, description)

    def fail(self, reason, now):
        for move in (self.active, self.waiting):
            if move:
                self._emit(move, "error", now, reason)

    def interrupt(self, move, reason, now):
        if move is not None and (move is self.active or move is self.waiting):
            self._emit(move, "interrupted", now, reason)

    def measure(self, pose, now):
        if not all(isfinite(x) for x in pose):
            self.counts["measurement_unavailable"] += 1
            return
        self.last_measurement = (now, pose)
        move = self.active
        if move is not None and (move.axis is None or move.ranges is not None):
            # An authored performance has no predefined principal axis.
            # Report its largest observed excursion, relative to each axis's
            # scale, without inferring success from the planned choreography.
            values = np.asarray(pose)
            low, high = move.ranges if move.ranges is not None else (values, values)
            low, high = move.ranges = np.minimum(low, values), np.maximum(high, values)
            move.axis = int(((high - low) / LARGE).argmax())
            move.minimum, move.maximum = float(low[move.axis]), float(high[move.axis])
            move.observations += 1
        elif move is not None:
            value = float(pose[move.axis])
            move.observations += 1
            move.minimum = value if move.minimum is None else min(move.minimum, value)
            move.maximum = value if move.maximum is None else max(move.maximum, value)
            if (move.first_change_at is None and now >= move.start and move.observations >= 2
                    and move.maximum - move.minimum >= DETECTABLE[move.axis] * .5):
                move.first_change_at = now
            if move.incidental and not move.number and move.maximum - move.minimum >= LARGE[move.axis]:
                self._emit(move, "start", now)

    def written(self, move, now):
        """Called only after set_target returned. Never a claim of physical arrival."""
        self.tick(now)
        current = self.active
        if current is not None and current is not move:
            if current.last_write >= current.end - .04 and now >= current.end:
                self._emit(current, "end", now)
            else:
                self._emit(current, "interrupted", now, "writer switched to a different target")
        if move is None or move.terminal:
            return
        if self.active is not move:
            if self.waiting is move:
                self.waiting = None
            if move.duration > .06 and now >= move.end:
                self._emit(move, "timeout", now, "first output missed the trajectory")
                return
            self.active = move
            if not move.incidental:
                self._emit(move, "start", now)
            if self.last_measurement and 0 <= now - self.last_measurement[0] <= .3:
                self.measure(self.last_measurement[1], self.last_measurement[0])
        move.last_write = now
        if now >= move.end:
            self._emit(move, "end", now)

    def tick(self, now):
        if self.waiting and now > self.waiting.start + .75:
            self._emit(self.waiting, "timeout", now, "no first writer output after admission")
        if self.active and now > min(self.active.end + .5, self.active.last_write + .75):
            self._emit(self.active, "timeout", now, "writer output stopped before the last sample")

    def deliver(self, now, provider, epoch, fault=None):
        if fault:
            self.fail(str(fault), now)
        self.tick(now)
        # Only read the SDK client's already cached state. Short gestures and
        # performances can otherwise fall entirely between policy decisions.
        if self.read_pose and (self.waiting or self.active) and now >= self.next_measurement:
            self.next_measurement = now + .05
            try:
                self.measure(astuple(self.read_pose()), now)
            except (AssertionError, ValueError, RuntimeError, OSError):
                self.counts["measurement_unavailable"] += 1
        while self.pending:
            owner, expiry, event = self.pending[0]
            if epoch != owner or expiry <= now:
                self.counts["expired"] += 1
            elif getattr(provider, "movement_updates", False):
                # Use the provider's existing admission and data channel. A
                # congested queue retries the same event before later ones.
                if not provider.offer_movement(event, expiry):
                    break
                self.counts["queued"] += 1
            self.pending.popleft()

    def status(self):
        return dict(counts=dict(self.counts), recent=list(self.recent))
