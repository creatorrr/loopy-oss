"""Report salient, finite actions from the existing writer. No device access."""
from __future__ import annotations

import re
from collections import Counter, deque
from dataclasses import astuple, dataclass
from math import isfinite

import numpy as np

from loopy.contracts.performance import MOODS, SKILLS
from loopy.runtime.runtime import Scope

# A continuous gaze follower, idle offsets and speech emphasis never propose
# plans here. Incidental Gemma plans must also clear a noticeable excursion.
AXES = ("roll", "pitch", "yaw", "torso", "right antenna", "left antenna", "forward", "sideways", "height")
LARGE = np.array([12, 14, 24, 24, 40, 40, .009, .009, .009])
DETECTABLE = np.array([2, 2, 2, 2, 4, 4, .002, .002, .002])

# Labels for ordinary attention and idle life would only be chatter.
ORDINARY = frozenset({"look", "follow", "listen", "settle", "still", "hold"})
LABEL_GAP_S = 1.5
LABEL_OLD_S = 5.  # the same thing done again after so long is news, or nobody would know that it goes on
LABEL_SCALE = .5  # a small gesture with something new to say still counts as noticeable


@dataclass(frozen=True, slots=True)
class Label:
    """What the body model says it is doing. Its guess, never evidence that anything moved."""
    skill: str
    about: str = ""
    mood: str = ""
    note: str = ""

    def event(self):
        fields = dict(doing=self.skill, about=self.about, mood=self.mood, note=self.note)
        return {name: value for name, value in fields.items() if value}


def _plain(text):
    """Model text goes to another model. Keep at most six ordinary words on one short line."""
    if not isinstance(text, str):
        return ""
    clean = " ".join(re.sub(r"[^A-Za-zÀ-ɏ0-9 ,'’-]+", " ", text[:200]).split()[:6])
    return (clean if len(clean) <= 48 else clean[:48].rpartition(" ")[0]).strip(" ,'’-")


def read_label(raw):
    """Accept {skill, about, mood, note} from a body model. None unless it names a known skill."""
    if not isinstance(raw, dict) or raw.get("skill") not in SKILLS:
        return None
    mood = raw.get("mood")
    return Label(raw["skill"], _plain(raw.get("about")), mood if mood in MOODS else "", _plain(raw.get("note")))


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
    intent: Label | None = None
    requested: bool = False
    exact: bool = False  # a turn by so many degrees. How far it went is measured and told once the head has come to rest
    holds: bool = False  # it ends in a pose that stays. The motors get there a third of a second after its last sample

    @property
    def end(self):
        return self.start + self.duration


def movement_for_plan(scope, start, samples, origin, *, source, request=None, gesture=None, directed=False,
                      intent=None):
    """``intent`` is the body model's own unchecked label for this plan."""
    if not samples:
        return None
    intent = read_label(intent)
    # Report the principal axis for incidental motion. For a deliberate
    # gesture measure its actual axis, not the torso's preparatory turn.
    points = np.array([astuple(origin)] + [astuple(p) for p in samples])
    fractions = np.ptp(points, axis=0) / LARGE
    axis = int(fractions.argmax())
    intentional = bool(directed or request or gesture or source == "hand_wave")
    if not intentional and fractions[axis] < (LABEL_SCALE if intent and intent.skill not in ORDINARY else 1):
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
    return Movement(scope, label, source, start, (len(samples)-1) / 50, axis, incidental=not intentional,
                    intent=intent, requested=bool(directed or request), exact=bool(request and request.get("degrees")))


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
        self.last_label = None  # (epoch, label) System 2 was last given
        self.labelled_at = float("-inf")

    def _news(self, move, now):
        """The label to attach to this start, or None when System 2 has it or it would be chatter."""
        if move.intent is None or self.last_label == (move.scope.epoch, move.intent) and now - self.labelled_at < LABEL_OLD_S:
            return None
        if not move.requested and (move.intent.skill in ORDINARY or now - self.labelled_at < LABEL_GAP_S):
            return None
        return move.intent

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
            if label := self._news(move, now):
                event.update(label.event())
                self.last_label, self.labelled_at = (move.scope.epoch, label), now
        else:
            move.terminal = True
            if self.active is move:
                self.active = None
            if self.waiting is move:
                self.waiting = None
            if reason:
                event["reason"] = reason[:120]
            if (move.exact or move.holds) and phase == "end":
                event["observation"] = "still settling" + ", the degrees follow" * move.exact
            elif move.axis is not None and move.observations >= 2:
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
            if move.incidental and not move.number:
                need = LARGE[move.axis] * (LABEL_SCALE if self._news(move, now) else 1)
                if move.maximum - move.minimum >= need:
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
                if "doing" in event:
                    self.last_label = None  # never delivered, so the same label is still news
            elif getattr(provider, "movement_updates", False):
                # Use the provider's existing admission and data channel. A
                # congested queue retries the same event before later ones.
                if not provider.offer_movement(event, expiry):
                    break
                self.counts["queued"] += 1
            self.pending.popleft()

    def status(self):
        return dict(counts=dict(self.counts), recent=list(self.recent))
