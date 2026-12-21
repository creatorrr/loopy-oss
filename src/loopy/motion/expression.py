"""Pure expression primitives: offsets, hold poses, envelopes. No robot I/O."""

from __future__ import annotations

import math
import random
import re
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from loopy.contracts.embodiment import EMOTION_PROFILES, Emotion
from loopy.motion.reach import (  # noqa: F401 - re-exported
    PITCH_DOWN_MAX,
    reach_clamp,
    reach_yaw,
    reachable,
)

CLAMP = dict(
    roll=20.0,
    pitch=30.0,
    yaw=50.0,
    body=45.0,
    right=110.0,
    left=110.0,
    x=0.012,
    y=0.012,
    z=0.012,
)
SLEW = dict(
    roll=55.0,
    pitch=70.0,
    yaw=80.0,
    body=40.0,
    right=250.0,
    left=250.0,
    x=0.05,
    y=0.05,
    z=0.05,
)
# Where the head can go without touching the body shell (PITCH_DOWN_MAX and the
# full-pose clearance table, in commanded units) lives in reachy_reach; the names
# are re-exported here. Every writer target except wake/sleep stays inside.


# right, left so ant(up) perks: right=-up, left=+up (measured).
ANT_MIRROR = (-1.0, 1.0)
FIELDS = ("roll", "pitch", "yaw", "body", "right", "left", "x", "y", "z")
ANTENNA_FIELDS = ("right", "left")
HEAD_FIELDS = ("roll", "pitch", "yaw", "x", "y", "z")
BODY_FIELDS = ("body",)
ANTENNA_LEAD_S = 0.10
BODY_LAG_S = 0.08
SWAY_GAIN = 0.35
TURN_END_S = 0.8
THINK_AFTER_S = 1.5
THINK_UNTIL_S = 4.0
VOICED_HOLD_S = 0.6
ECHO_GATE_S = 0.5
MOOD_ATTACK_S = 0.8
MOOD_RELEASE_S = 2.5
EMPATHY_ATTACK_S = 0.35  # user emotion moves Loopy fast (profile §8)
AT_EASE_WARMUP_S = 60.0
SULK_S = 25.0
COMMAND_PAUSE_S = 0.8
PERSONA_EASE = 0.7

PALETTE_LABELS = (
    "none",
    "curious",
    "happy",
    "excited",
    "laugh",
    "sad",
    "surprised",
    "thoughtful",
    "confused",
    "agree",
    "disagree",
    "calm",
    "proud",
    "shy",
    "grateful",
    "relief",
    "attentive",
    "waiting",
    "annoyed",
    "tired",
    "bored",
    "scared",
    "oops",
    "welcoming",
    "helpful",
    "success",
)


def ant(up: float, asym: float = 0.0) -> tuple[float, float]:
    """Antenna degrees (right, left). up>0 perks; asym>0 raises the right ear."""
    right = ANT_MIRROR[0] * (up + asym)
    left = ANT_MIRROR[1] * (up - asym)
    return right, left


def clamp01(u: float) -> float:
    return 0.0 if u < 0.0 else 1.0 if u > 1.0 else u


def ease(u: float) -> float:
    """Min-jerk 0→1."""
    u = clamp01(u)
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def bump(u: float) -> float:
    """Raised-cosine 0→1→0 on [0, 1]."""
    u = clamp01(u)
    return 0.5 - 0.5 * math.cos(2.0 * math.pi * u)


def plateau(u: float, up: float, down: float) -> float:
    """Ease in to 1, hold, ease out. up+down must be < 1."""
    u = clamp01(u)
    if up <= 0.0 and down <= 0.0:
        return 1.0
    if u < up:
        return ease(u / up) if up else 1.0
    if u > 1.0 - down:
        return ease((1.0 - u) / down) if down else 0.0
    return 1.0


def decaying_sine(u: float, cycles: float) -> float:
    u = clamp01(u)
    return math.sin(2.0 * math.pi * cycles * u) * (1.0 - u)


def overshoot(u: float, amount: float = 0.08) -> float:
    """Ease to 1+amount then settle to 1."""
    u = clamp01(u)
    peak_at = 0.55
    if u <= peak_at:
        return (1.0 + amount) * ease(u / peak_at)
    return (1.0 + amount) - amount * ease((u - peak_at) / (1.0 - peak_at))


@dataclass(frozen=True, slots=True)
class Offsets:
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    body: float = 0.0
    right: float = 0.0
    left: float = 0.0
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def __add__(self, other: Offsets) -> Offsets:
        return Offsets(*(getattr(self, f) + getattr(other, f) for f in FIELDS))

    def scaled(self, k: float) -> Offsets:
        return Offsets(*(getattr(self, f) * k for f in FIELDS))

    def clamped(self, yaw: float | None = None) -> Offsets:
        """Inside CLAMP; ``yaw`` replaces CLAMP yaw (the body assist widens the world yaw)."""
        limits = CLAMP if yaw is None else {**CLAMP, "yaw": yaw}
        return Offsets(
            *(max(-limits[f], min(limits[f], getattr(self, f))) for f in FIELDS)
        )


def _lag(field: str) -> float:
    if field in ANTENNA_FIELDS:
        return 0.0
    if field in BODY_FIELDS:
        return ANTENNA_LEAD_S + BODY_LAG_S
    return ANTENNA_LEAD_S


def mix_led(a: Offsets, b: Offsets, elapsed: float, snap_s: float) -> Offsets:
    """Blend a→b with antennas first, head next, body last."""
    snap_s = max(snap_s, 1e-6)
    values = []
    for f in FIELDS:
        u = ease(clamp01((elapsed - _lag(f)) / snap_s))
        values.append(getattr(a, f) + (getattr(b, f) - getattr(a, f)) * u)
    return Offsets(*values)


def _pose(name, snap_s, keep_gaze=True, **kw) -> PoseSpec:
    right, left = kw.pop("ears", (0.0, 0.0))
    return PoseSpec(
        name,
        Offsets(
            kw.get("roll", 0.0),
            kw.get("pitch", 0.0),
            kw.get("yaw", 0.0),
            kw.get("body", 0.0),
            right,
            left,
            kw.get("x", 0.0),
            kw.get("y", 0.0),
            kw.get("z", 0.0),
        ).clamped(),
        snap_s,
        keep_gaze,
    )


@dataclass(frozen=True, slots=True)
class PoseSpec:
    name: str
    offsets: Offsets
    snap_s: float = 0.25
    keep_gaze: bool = True


# Named hold poses. Names are Loopy's, not a licensed character's.
POSES: dict[str, PoseSpec] = {
    "neutral": _pose("neutral", 0.4, ears=ant(0)),
    "perk": _pose("perk", 0.15, pitch=-12, z=0.004, ears=ant(50)),
    "alarm": _pose("alarm", 0.12, z=0.003, ears=ant(55)),
    "startle": _pose("startle", 0.08, x=-0.004, z=0.002, ears=ant(55)),
    "orient": _pose(
        "orient", 0.35, pitch=-8, x=0.005, ears=ant(22, 16)
    ),
    "sulk": _pose("sulk", 0.6, pitch=6, yaw=25, z=-0.003, ears=ant(-35)),
    # Keep the right idle antenna away from the near-vertical backlash zone,
    # including after familiarity scaling. Left rest remains unchanged.
    "rest": _pose("rest", 0.8, roll=3, pitch=-6, yaw=4, ears=(18, -26)),
    "peek": _pose(
        "peek", 0.3, keep_gaze=False, pitch=4, yaw=12, ears=ant(-22)
    ),
    "watch": _pose(
        "watch", 0.4, keep_gaze=False, pitch=18, ears=ant(-25)
    ),
    "lean": _pose(
        "lean",
        1.0,
        keep_gaze=False,
        roll=8,
        pitch=-10,
        yaw=18,
        body=12,
        ears=ant(20, 15),
    ),
    "deadpan": _pose("deadpan", 0.2, roll=5, yaw=8, ears=ant(5, 18)),
    "smug": _pose("smug", 0.4, pitch=-8, ears=ant(-10)),
    "work": _pose("work", 0.5, pitch=10, ears=ant(-12)),
    "glance": _pose(
        "glance", 0.6, keep_gaze=False, roll=8, pitch=12, ears=ant(5, -12)
    ),
    "notice": _pose("notice", 0.2, ears=ant(10, 18)),
    "attentive": _pose("attentive", 0.22, roll=1, pitch=-2, z=0.001, ears=ant(24, 6)),
    "command": _pose("command", 0.12, pitch=-6),
    "anticipate": _pose("anticipate", 0.2, z=0.002, ears=ant(35)),
    "follow": _pose("follow", 0.8, ears=ant(-8)),
    "wistful": _pose("wistful", 0.5, pitch=6, yaw=8, ears=ant(-8)),
    "dream": _pose("dream", 1.5, pitch=-16, z=-0.004, ears=ant(-20, 10)),
    "night": _pose(
        "night", 1.0, keep_gaze=False, pitch=2, ears=ant(-18)
    ),
    "detective": _pose(
        "detective", 0.4, keep_gaze=False, pitch=10, ears=ant(-6, 22)
    ),
    "explorer": _pose(
        "explorer", 0.4, keep_gaze=False, pitch=-10, z=0.004, ears=ant(40)
    ),
    "counsel": _pose("counsel", 0.35, pitch=-8, ears=ant(12, 22)),
}


class PosePlayer:
    """Snap to a named pose and hold it. Antennas lead the head."""

    def __init__(self):
        self.name = "neutral"
        self.keep_gaze = True
        self._from = Offsets()
        self._target = Offsets()
        self._started = 0.0
        self._snap_s = 0.4

    def goto(self, spec: PoseSpec, now: float) -> None:
        self._from = self.offsets(now)
        self._target = spec.offsets
        self._started = now
        self._snap_s = spec.snap_s
        self.name = spec.name
        self.keep_gaze = spec.keep_gaze

    def goto_name(self, name: str, now: float) -> None:
        if name not in POSES:
            raise ValueError(f"Unknown pose {name}")
        self.goto(POSES[name], now)

    def offsets(self, now: float) -> Offsets:
        return mix_led(self._from, self._target, now - self._started, self._snap_s)

    def settled(self, now: float) -> bool:
        return (now - self._started) >= self._snap_s + ANTENNA_LEAD_S + BODY_LAG_S


@dataclass(frozen=True, slots=True)
class LookAway:
    """One gaze trajectory; observation continues while this owns yaw/pitch.

    A pinned look (an admitted embodied look) holds its target through
    ``hold`` and has no built-in return. ``return_to`` is kept only for a
    release, which hands the gaze back exactly as it does for a glance.
    """

    started: float
    origin: tuple[float, float]
    target: tuple[float, float]
    return_to: tuple[float, float] | None
    travel: float = 0.55
    hold: float = 0.7
    return_s: float = 0.65
    velocity: tuple[float, float] = (0.0, 0.0)
    antenna_asym: float = 0.0
    search: bool = False
    pinned: bool = False

    @property
    def end(self):
        if self.pinned:
            return self.started + self.travel + self.hold
        return self.started + self.travel + (self.hold + self.return_s if self.return_to else 0)

    def angles(self, now):
        t = now - self.started
        if t < self.travel:
            u = clamp01(t / self.travel)
            # Quintic handoff retains the current commanded velocity, ends at
            # rest, and stays behind the composer's existing clamps/slew limits.
            return tuple(
                a + (b - a) * ease(u) + v * self.travel * (u - 6*u**3 + 8*u**4 - 3*u**5)
                for a, b, v in zip(self.origin, self.target, self.velocity, strict=True)
            )
        if self.pinned or self.return_to is None or t < self.travel + self.hold:
            return self.target
        u = ease((t - self.travel - self.hold) / self.return_s)
        return tuple(a + (b - a) * u for a, b in zip(self.target, self.return_to, strict=True))


@dataclass(frozen=True, slots=True)
class SpeechSample:
    at: float
    sway: Offsets
    env: float
    onset: bool = False
    boundary: bool = False
    f0_slope: float = 0.0


@dataclass(frozen=True, slots=True)
class Gesture:
    name: str
    duration: float
    max_amp: float
    curve: Callable[[float, float], Offsets]
    keep_gaze: bool = True


@dataclass(frozen=True, slots=True)
class Beat:
    gesture: Gesture
    start: float
    amplitude: float
    fade_from: float = math.inf


def _nod_curve(u: float, a: float) -> Offsets:
    return Offsets(pitch=a * bump(u))


def _agree_curve(u: float, a: float) -> Offsets:
    if u < 0.5:
        return Offsets(pitch=a * bump(u / 0.5))
    return Offsets(pitch=0.75 * a * bump((u - 0.5) / 0.5))


def _shake_curve(u: float, a: float) -> Offsets:
    return Offsets(yaw=a * decaying_sine(u, 2))


def _disagree_curve(u: float, a: float) -> Offsets:
    right, left = ant(-6)
    return Offsets(
        pitch=3.0 * plateau(u, 0.15, 0.2),
        yaw=a * decaying_sine(u, 2),
        right=right,
        left=left,
    )


def _blink_curve(u: float, a: float) -> Offsets:
    # 40 ms down, 80 ms up, right leads 20 ms. Duration 0.12 s.
    t = u * 0.12
    def dip(local: float) -> float:
        if local < 0.0 or local > 0.12:
            return 0.0
        if local < 0.04:
            return a * ease(local / 0.04)
        return a * (1.0 - ease((local - 0.04) / 0.08))

    rd, ld = ant(-dip(t), 0.0)
    # one-sided default: left stays mostly still
    return Offsets(right=rd, left=ld * 0.15)


def _nuzzle_curve(u: float, a: float) -> Offsets:
    # 250 ms in, 400 ms out of 0.65 s.
    if u < 0.25 / 0.65:
        k = ease(u / (0.25 / 0.65))
    else:
        k = 1.0 - ease((u - 0.25 / 0.65) / (0.4 / 0.65))
    return Offsets(x=a * k, pitch=10.0 * k)


def _check_in_curve(u: float, a: float) -> Offsets:
    k = bump(u)
    right, left = ant(a * k, a * 0.4 * k)
    return Offsets(right=right, left=left, pitch=-2.0 * k)


def _curiosity_curve(u: float, a: float) -> Offsets:
    return Offsets(roll=a * plateau(u, .5 / 2.4, .7 / 2.4))


def _surprise_curve(u: float, a: float) -> Offsets:
    k = plateau(u, .2, .45)
    right, left = ant(a * k)
    return Offsets(pitch=.3 * a * k, z=.0001 * a * k, right=right, left=left)


def _exhale_curve(u: float, a: float) -> Offsets:
    k = bump(u)
    return Offsets(pitch=a * k, z=-0.002 * k)


def _inhale_curve(u: float, a: float) -> Offsets:
    k = bump(u)
    return Offsets(pitch=-2.0 * k, z=a * k)


def _beat_nod_curve(u: float, a: float) -> Offsets:
    return Offsets(pitch=a * bump(u))


def _play_invite_curve(u: float, a: float) -> Offsets:
    """Untested: antenna accent, small dip/lift, hold, gentle release."""
    t = u * 3.2
    right, left = ant(4 * a, 1.5 * a)
    antenna = plateau(u, 0.10, 0.20)
    head = max(0.0, t - ANTENNA_LEAD_S)
    dip = bump(head / 0.7) if head < 0.7 else 0.0
    lift = plateau((head - 0.7) / 2.4, 0.25, 0.25) if head >= 0.7 else 0.0
    return Offsets(
        pitch=a * (dip - 0.35 * lift),
        z=0.0003 * a * lift,
        right=right * antenna,
        left=left * antenna,
    )


GESTURES: dict[str, Gesture] = {
    "curiosity": Gesture("curiosity", 2.4, 12.0, _curiosity_curve),
    "surprise": Gesture("surprise", 1.6, 20.0, _surprise_curve),
    "play_invite": Gesture("play_invite", 3.2, 6.0, _play_invite_curve),
    "nod": Gesture("nod", 1.6, 12.0, _nod_curve),
    "agree": Gesture("agree", 2.0, 10.0, _agree_curve),
    "shake": Gesture("shake", 2.0, 8.0, _shake_curve),
    "disagree": Gesture("disagree", 2.2, 8.0, _disagree_curve),
    "blink": Gesture("blink", 0.12, 10.0, _blink_curve),
    "beat_nod": Gesture("beat_nod", 0.35, 3.0, _beat_nod_curve),
    "exhale": Gesture("exhale", 0.6, 3.0, _exhale_curve),
    "inhale": Gesture("inhale", 0.3, 0.003, _inhale_curve),
    "nuzzle": Gesture("nuzzle", 0.65, 0.005, _nuzzle_curve),
    "sigh": Gesture("sigh", 0.6, 3.0, _exhale_curve),
    "check_in": Gesture("check_in", 0.45, 6.0, _check_in_curve),
}


def gesture_offsets(gesture: Gesture, u: float, amplitude: float) -> Offsets:
    return gesture.curve(clamp01(u), amplitude)


def beat_offsets(beat: Beat, now: float) -> Offsets | None:
    if now < beat.start:
        return None
    elapsed = now - beat.start
    fading = not math.isinf(beat.fade_from) and now >= beat.fade_from
    if fading and now - beat.fade_from >= 0.3:
        return None
    if elapsed >= beat.gesture.duration and not fading:
        return None
    u = elapsed / beat.gesture.duration if beat.gesture.duration else 1.0
    off = gesture_offsets(beat.gesture, u, beat.amplitude)
    if fading:
        off = off.scaled(1.0 - ease((now - beat.fade_from) / 0.3))
    return off


class BeatSlot:
    """Latest-wins micro-gestures that return to the held pose."""

    def __init__(self):
        self.beat: Beat | None = None
        self.source = "auto"

    def trigger(
        self, name: str, now: float, amplitude: float, source: str = "auto"
    ) -> bool:
        if name not in GESTURES:
            raise ValueError(f"Unknown gesture {name}")
        gesture = GESTURES[name]
        if source == "tool" and name == "nod":
            # One clearer requested nod; 12 degrees peaks below 30 degrees/s.
            gesture = replace(gesture, duration=1.3)
        if self.beat is not None and source in ("auto", "local"):
            if (self.source == "tool"
                    and now < self.beat.start + self.beat.gesture.duration):
                return False
            remaining = (
                self.beat.start + self.beat.gesture.duration - now
            ) / self.beat.gesture.duration
            if remaining > 0.70:
                return False
        self.beat = Beat(gesture, now, amplitude)
        self.source = source
        return True

    def offsets(self, now: float) -> Offsets:
        if self.beat is None:
            return Offsets()
        off = beat_offsets(self.beat, now)
        if off is None:
            self.beat = None
            return Offsets()
        return off

    def clear(self) -> None:
        self.beat = None


_MOOD_ALIAS = {
    "excited": "happy",
    "confused": "thoughtful",
    "relief": "grateful",
    "waiting": "attentive",
    "bored": "tired",
    "laugh": "laugh",
}


@dataclass(slots=True)
class Mood:
    emotion: Emotion | None = None
    valence: float = 0.0
    arousal: float = 0.0
    label: str = "none"
    strength: float = 0.0
    sway_gain: float = 1.0
    blink_interval: float = 5.0
    breath_hz: float = 0.2
    offsets: Offsets = field(default_factory=Offsets)
    _want_label: str = "none"
    _want: float = 0.0
    _empathy: bool = False

    def set(self, label: str, intensity: float) -> None:
        if self.emotion is not None:
            return
        intensity = clamp01(float(intensity))
        self._want_label = label if intensity > 0.05 else "none"
        self._want = intensity
        self._empathy = False
        if label and label != "none":
            self.label = label

    def set_emotion(self, state: Emotion):
        self.emotion = state
        self._want_label = self.label = EMOTION_PROFILES[state.emotion]
        self._want = .5
        self._empathy = False

    def mirror(self, label: str, intensity: float) -> None:
        """User emotion: fast visible match, then the composer can lighten."""
        self.set(label, intensity)
        self._empathy = self.emotion is None and intensity > 0.05

    def step(self, dt: float) -> None:
        if self._empathy and self._want >= self.strength:
            tau = EMPATHY_ATTACK_S
        elif self._want >= self.strength:
            tau = MOOD_ATTACK_S
        else:
            tau = MOOD_RELEASE_S
        k = 1.0 - math.exp(-max(dt, 0.0) / tau)
        self.strength += (self._want - self.strength) * k
        if abs(self.strength - self._want) < 0.03:
            self._empathy = False
        if self.strength < 0.04 and self._want == 0.0:
            self.label = "none"
            self.strength = 0.0
        self._apply()

    def _apply(self) -> None:
        s = self.strength
        canon = _MOOD_ALIAS.get(self.label, self.label)
        sway, blink, breath = 1.0, 5.0, 0.2
        off = Offsets()
        if canon == "curious":
            right, left = ant(8 * s)
            off = Offsets(pitch=-2 * s, right=right, left=left)
            sway = 1.05
        elif canon == "happy":
            right, left = ant(6 * s)
            off = Offsets(z=0.001 * s, right=right, left=left)
            sway, blink = 1.15, 5.0 * 0.7
        elif canon == "laugh":
            sway = 1.2
        elif canon == "sad":
            right, left = ant(-10 * s)
            off = Offsets(pitch=4 * s, z=-0.003 * s, right=right, left=left)
            sway, breath = 0.5, 0.18
        elif canon == "surprised":
            right, left = ant(12 * s)
            off = Offsets(right=right, left=left)
        elif canon == "thoughtful":
            off = Offsets(roll=3 * s, pitch=-2 * s)
            sway = 0.8
        elif canon == "calm":
            sway, breath = 0.7, 0.18
        elif canon == "proud":
            off = Offsets(pitch=-3 * s, z=0.002 * s)
        elif canon == "shy":
            right, left = ant(-6 * s)
            off = Offsets(pitch=3 * s, yaw=5 * s, right=right, left=left)
        elif canon == "grateful":
            right, left = ant(4 * s)
            off = Offsets(right=right, left=left)
        elif canon == "attentive":
            right, left = ant(8 * s)
            off = Offsets(x=0.004 * s, right=right, left=left)
        elif canon == "annoyed":
            right, left = ant(0.0, -5 * s)
            off = Offsets(roll=-2 * s, right=right, left=left)
        elif canon == "averse":
            right, left = ant(-5*s, -6*s)
            off = Offsets(roll=-2*s, right=right, left=left)
            sway = .6
        elif canon == "firm":
            right, left = ant(2*s)
            off = Offsets(pitch=-2*s, right=right, left=left)
            sway = .5
        elif canon == "tired":
            off = Offsets(pitch=3 * s, z=-0.002 * s)
            sway, blink = 0.6, 5.0 * 1.5
        if self.emotion is not None:
            v = self.emotion.valence
            right, left = ant(4*v*s, -2*(1-v)*s)
            off = off + Offsets(pitch=-v*s, right=right, left=left)
        self.offsets = off
        self.sway_gain = sway
        self.blink_interval = blink
        self.breath_hz = breath
        self.arousal = s if canon in ("happy", "laugh", "surprised", "excited") else 0.4 * s
        self.valence = {
            "sad": -0.7,
            "annoyed": -0.4,
            "tired": -0.3,
            "happy": 0.7,
            "proud": 0.5,
            "grateful": 0.5,
            "laugh": 0.8,
        }.get(canon, 0.0) * s
        if self.emotion is not None:
            self.valence = self.emotion.valence


def persona_allowed(at_ease: float) -> bool:
    return at_ease >= PERSONA_EASE


def amplitude_gate(off: Offsets, at_ease: float) -> Offsets:
    """Shy: smaller, peeking, antennas lower. At ease: full range."""
    ease = clamp01(at_ease)
    scale = 0.4 + 0.6 * ease
    gated = off.scaled(scale)
    if ease >= 0.5:
        return gated
    peek = 1.0 - ease / 0.5
    right, left = ant(-12.0 * peek)
    return gated + Offsets(yaw=10.0 * peek, pitch=3.0 * peek, right=right, left=left)


@dataclass(slots=True)
class AtEase:
    """Familiarity gate. Starts shy; children skip the warm-up."""

    value: float = 0.2

    def note_stranger(self) -> None:
        self.value = min(self.value, 0.15)

    def note_new_face(self) -> None:
        self.value = min(self.value, 0.25)

    def note_known(self) -> None:
        self.value = max(self.value, 0.55)

    def note_child(self) -> None:
        self.value = 1.0

    def note_friendly(self, dt: float) -> None:
        self.value = clamp01(self.value + max(dt, 0.0) / AT_EASE_WARMUP_S)

    def peeking(self) -> bool:
        return self.value < 0.5


class StartleOrient:
    """Large startle, then turn toward the source. Tremble and approach overlap."""

    def __init__(self):
        self.t0: float | None = None
        self.source_yaw = 12.0

    def fire(self, now: float, source_yaw: float = 12.0) -> None:
        self.t0 = now
        self.source_yaw = source_yaw

    def active(self, now: float) -> bool:
        return self.t0 is not None and 0.0 <= now - self.t0 < 1.6

    def offsets(self, now: float) -> Offsets | None:
        if self.t0 is None:
            return None
        t = now - self.t0
        if t < 0.0 or t >= 1.6:
            return None
        startle = POSES["startle"].offsets
        orient = POSES["orient"].offsets
        orient = Offsets(
            orient.roll,
            orient.pitch,
            self.source_yaw,
            orient.body,
            orient.right,
            orient.left,
            orient.x,
            orient.y,
            orient.z,
        )
        u = ease(clamp01((t - 0.12) / 0.9))
        pose = startle.scaled(1.0 - u) + orient.scaled(u)
        tremble = 0.0
        if t < 1.0:
            tremble = (1.0 - t) * math.sin(2.0 * math.pi * 8.0 * t)
        return pose + Offsets(yaw=1.8 * tremble, roll=1.2 * tremble)


class SulkHold:
    """Hurt is shown, 20–30 s, then a look back. Never a grudge."""

    def __init__(self):
        self.t0: float | None = None
        self.duration = SULK_S

    def start(self, now: float, duration: float = SULK_S) -> None:
        self.t0 = now
        self.duration = duration

    def active(self, now: float) -> bool:
        return self.t0 is not None and now - self.t0 < self.duration

    def offsets(self, now: float) -> Offsets | None:
        if self.t0 is None:
            return None
        t = now - self.t0
        if t < 0.0 or t >= self.duration:
            self.t0 = None
            return None
        pose = POSES["sulk"].offsets
        look = 2.5
        if t < look:
            return pose.scaled(ease(t / look))
        remaining = self.duration - t
        if remaining < look:
            return pose.scaled(1.0 - ease(1.0 - remaining / look))
        return pose


class CommandPause:
    """Dignified still hold on a curt imperative."""

    def __init__(self):
        self.t0: float | None = None
        self.hold = COMMAND_PAUSE_S

    def start(self, now: float, hold: float = COMMAND_PAUSE_S) -> None:
        self.t0 = now
        self.hold = hold

    def holding(self, now: float) -> bool:
        return self.t0 is not None and 0.0 <= now - self.t0 < self.hold

    def offsets(self, now: float) -> Offsets:
        if not self.holding(now):
            return Offsets()
        return POSES["command"].offsets


class Envelopes:
    """Independent audible / user_voiced clocks. Not an exclusive state machine.

    ``user_voiced_at`` is turn state: mic energy or a transcript fragment.
    ``user_heard_at`` is mic energy only and alone drives the visible listening
    cue (the ``listening`` weight). Gemini Live sends the input transcript at
    activityEnd, after the person has stopped; an antenna move at that moment
    reaches the mic about 0.5 s later and opens a ghost Live activity
    (research/measurements/live-mishearing-2026-09-27.md).
    """

    def __init__(self):
        self.audible_until = 0.0
        self.user_voiced_at = -1e9
        self.user_heard_at = -1e9
        self.last_input_transcript_at = -1e9
        self.delegation_pending = 0
        self._voiced: deque[tuple[float, float]] = deque(maxlen=64)
        self._weights = {
            "speaking": 0.0,
            "listening": 0.0,
            "thinking": 0.0,
            "idle": 1.0,
        }
        self._was_speaking = False
        self._quiet_since = 0.0
        self._turn_end_armed = False

    def note_audible(self, audible_at: float, duration: float = 0.1) -> None:
        """Record a voiced playback interval [audible_at, audible_at+duration)."""
        self.note_voiced(audible_at, duration)

    def note_voiced(self, start: float, duration: float) -> None:
        end = start + max(duration, 0.02)
        if self._voiced and start <= self._voiced[-1][1] + 0.08:
            first, last = self._voiced[-1]
            self._voiced[-1] = (first, max(last, end))
        else:
            self._voiced.append((start, end))
        self.audible_until = max(self.audible_until, end)
        while len(self._voiced) > 1 and self._voiced[0][1] < start - 8:
            self._voiced.popleft()

    def is_speaking(self, now: float) -> bool:
        return any(start <= now < end for start, end in self._voiced)

    def is_listening(self, now: float) -> bool:
        # Mic events are echo-gated. Transcript fragments can establish barge-in
        # even while our own audio is still playing.
        return 0 <= now - self.user_voiced_at < VOICED_HOLD_S

    def is_hearing(self, now: float) -> bool:
        """The mic hears the person now; transcripts do not count (see class doc)."""
        return 0 <= now - self.user_heard_at < VOICED_HOLD_S

    def speech_pending(self, now: float) -> bool:
        return now < self.audible_until

    def note_mic_rms(self, now: float, rms: float, playing: bool) -> None:
        gated = playing or now < self.audible_until + ECHO_GATE_S
        if rms > 0.02 and not gated:
            self.user_voiced_at = now
            self.user_heard_at = now

    def note_input_transcript(self, now: float) -> None:
        self.user_voiced_at = now
        self.last_input_transcript_at = now

    def delegation_enter(self) -> None:
        self.delegation_pending += 1

    def delegation_leave(self) -> None:
        self.delegation_pending = max(0, self.delegation_pending - 1)

    def weights(self, now: float, dt: float = 0.02) -> dict[str, float]:
        speaking = self.is_speaking(now)
        listening = self.is_listening(now)
        hearing = self.is_hearing(now)  # the listening cue; turn state stays on `listening`
        thinking = (not speaking) and (
            (self.delegation_pending > 0)
            or (
                not listening
                and THINK_AFTER_S <= now - self.user_voiced_at < THINK_UNTIL_S
                and now - self.last_input_transcript_at >= THINK_AFTER_S
            )
        )
        target = {
            "speaking": 1.0 if speaking else 0.0,
            "listening": 1.0 if hearing else 0.0,
            "thinking": 1.0 if thinking else 0.0,
            "idle": 0.0,
        }
        if not speaking and not listening and not thinking:
            target["idle"] = 1.0
        k = min(1.0, 2.0 * max(dt, 0.0))  # 0.5 s ease
        for key in self._weights:
            attack = min(1.0, 8.0 * max(dt, 0.0)) if key == "listening" and hearing else k
            self._weights[key] += (target[key] - self._weights[key]) * attack
        return dict(self._weights)

    def turn_end(self, now: float) -> bool:
        speaking = self.is_speaking(now)
        if speaking:
            self._was_speaking = True
            self._turn_end_armed = True
            self._quiet_since = now
            return False
        if self._was_speaking and self._turn_end_armed:
            if now - self._quiet_since >= TURN_END_S:
                self._turn_end_armed = False
                self._was_speaking = False
                return True
            return False
        self._quiet_since = now
        return False


def _rms_db(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    return 20.0 * math.log10(rms + 1e-12)


def _f0_hz(frame: np.ndarray, rate: int) -> float | None:
    if frame.size < 32:
        return None
    x = frame.astype(np.float64) - float(frame.mean())
    if np.max(np.abs(x)) < 1e-4:
        return None
    min_lag = max(1, int(rate / 400))
    max_lag = min(frame.size - 1, int(rate / 80))
    if max_lag <= min_lag:
        return None
    corr = np.correlate(x, x, mode="full")[len(x) - 1 :]
    window = corr[min_lag : max_lag + 1]
    lag = int(np.argmax(window)) + min_lag
    if corr[lag] < 0.3 * corr[0]:
        return None
    return rate / lag


class Prosody:
    """Quiet speech sway + onset/boundary flags. 24 kHz float32 mono."""

    def __init__(self, sample_rate: int = 24000, sway_gain: float = SWAY_GAIN):
        from reachy_mini.motion.speech_tapper import SwayRollRT

        self.rate = sample_rate
        self.sway_gain = sway_gain
        self.rt = SwayRollRT(sample_rate=sample_rate)
        self.samples: deque[SpeechSample] = deque(maxlen=400)
        self._last_db = -80.0
        self._low_since: float | None = None
        self._last_onset = -1e9
        self._f0s: deque[tuple[float, float]] = deque(maxlen=16)
        self._last_voiced_at: float | None = None
        self._was_voiced = False
        self._emitted_onset_at = None
        self._emitted_boundary_at = None

    def flush(self) -> None:
        self.samples.clear()
        self.rt.reset()
        self._last_voiced_at = None
        self._emitted_onset_at = None
        self._emitted_boundary_at = None

    def feed(self, pcm: np.ndarray, audible_at: float) -> None:
        pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
        hops = self.rt.feed(pcm)
        hop_s = 0.050
        db = _rms_db(pcm) if pcm.size else -80.0
        onset = False
        if db - self._last_db > 6.0 and (
            self._low_since is not None and audible_at - self._low_since >= 0.12
        ):
            if audible_at - self._last_onset >= 0.25:
                onset = True
                self._last_onset = audible_at
        if db < -40.0:
            self._low_since = self._low_since or audible_at
        else:
            self._low_since = None
        self._last_db = db
        f0 = _f0_hz(pcm[: int(self.rate * 0.03)] if pcm.size else pcm, self.rate)
        if f0:
            self._f0s.append((audible_at, f0))
        slope = 0.0
        aged = [p for p in self._f0s if audible_at - p[0] <= 0.25]
        if len(aged) >= 2:
            dt = aged[-1][0] - aged[0][0]
            if dt > 1e-3:
                slope = (aged[-1][1] - aged[0][1]) / dt
        env = float(self.rt.sway_env)
        boundary = False
        if env > 0.5:
            self._was_voiced = True
        elif self._was_voiced and env < 0.4:
            boundary = True
            self._was_voiced = False
        if not hops:
            return
        for i, hop in enumerate(hops):
            at = audible_at + i * hop_s
            sway = Offsets(
                roll=math.degrees(hop["roll_rad"]) * self.sway_gain,
                pitch=math.degrees(hop["pitch_rad"]) * self.sway_gain,
                yaw=math.degrees(hop["yaw_rad"]) * self.sway_gain,
                x=(hop["x_mm"] / 1000.0) * self.sway_gain,
                y=(hop["y_mm"] / 1000.0) * self.sway_gain,
                z=(hop["z_mm"] / 1000.0) * self.sway_gain,
            )
            sample = SpeechSample(
                at,
                sway,
                env,
                onset=onset and i == 0,
                boundary=boundary and i == 0,
                f0_slope=slope,
            )
            self.samples.append(sample)
            if env > 0.05:
                self._last_voiced_at = at

    def at(self, now: float) -> SpeechSample | None:
        if not self.samples:
            return None
        due = [s for s in self.samples if s.at <= now]
        future = [s for s in self.samples if s.at > now]
        if not due:
            return None
        last = due[-1]
        onset = False
        boundary = False
        if last.onset and last.at != self._emitted_onset_at:
            onset = True
            self._emitted_onset_at = last.at
        if last.boundary and last.at != self._emitted_boundary_at:
            boundary = True
            self._emitted_boundary_at = last.at
        if future:
            nxt = future[0]
            span = nxt.at - last.at
            u = 0.0 if span <= 0 else clamp01((now - last.at) / span)
            sway = last.sway.scaled(1.0 - u) + nxt.sway.scaled(u)
            env = last.env * (1.0 - u) + nxt.env * u
            slope = last.f0_slope * (1.0 - u) + nxt.f0_slope * u
            return SpeechSample(now, sway, env, onset, boundary, slope)
        hold = 0.08
        if now - last.at <= hold:
            return SpeechSample(now, last.sway, last.env, onset, boundary, last.f0_slope)
        voiced_at = self._last_voiced_at if self._last_voiced_at is not None else last.at
        decay_u = clamp01((now - voiced_at - hold) / 0.12)
        env = last.env * (1.0 - decay_u)
        return SpeechSample(
            now, last.sway.scaled(env / (last.env + 1e-9)), env, onset, boundary, 0.0
        )


_SENTENCE = re.compile(r"[.!?…]+(\s|$)")


class SentenceSplitter:
    def __init__(self):
        self.buf = ""

    def feed(self, delta: str) -> list[str]:
        self.buf += delta
        out = []
        while True:
            match = _SENTENCE.search(self.buf)
            if match:
                end = match.end()
                sentence = self.buf[:end].strip()
                self.buf = self.buf[end:]
                if sentence:
                    out.append(sentence)
                continue
            if len(self.buf) > 120:
                cut = self.buf.rfind(" ", 0, 120)
                cut = cut if cut > 40 else 120
                out.append(self.buf[:cut].strip())
                self.buf = self.buf[cut:].lstrip()
                continue
            break
        return out


@dataclass(frozen=True, slots=True)
class Cue:
    kind: str
    name: str
    amplitude: float = 1.0


_LEXICON = (
    (re.compile(r"\b(yes|exactly|absolutely)\b", re.I), Cue("beat", "nod", 4.0)),
    (re.compile(r"\b(no|nope|unfortunately|sorry)\b", re.I), Cue("beat", "shake", 4.0)),
    (re.compile(r"\b(wow|amazing|incredible)\b", re.I), Cue("pose", "perk", 1.0)),
)


def heuristic_cue(sentence: str, rng: random.Random | None = None) -> Cue | None:
    rng = rng or random.Random(0)
    if "?" in sentence:
        return Cue("pose", "notice", 1.0)
    for pattern, cue in _LEXICON:
        if pattern.search(sentence):
            return cue
    if "!" in sentence:
        return Cue("pose", "perk", 1.0)
    if sentence.rstrip().endswith("."):
        if rng.random() < 0.40:
            return Cue("beat", "beat_nod", 2.0)
        return None
    return None


_CHILD = re.compile(
    r"\b(she'?s|he'?s|they'?re)\s+"
    r"(six|seven|eight|nine|ten|eleven|twelve|[1-9]|1[0-2])\b"
    r"|\b([1-9]|1[0-2])\s+years?\s+old\b"
    r"|\b(a child|the child|\bkid\b|toddler)\b",
    re.I,
)
_STRANGER = re.compile(r"\b(this is my friend|meet |this is )\b", re.I)
_KNOWN = re.compile(r"\bit'?s just me\b", re.I)
_CURT = re.compile(
    r"^\s*(stop|look|nod|come|go|do|wait|quiet|listen|move|turn|center)\b",
    re.I,
)
_PLAY = re.compile(
    r"\b(play (?:a |some )?(?:games?|riddles?)|tell me a riddle|riddle time)\b"
    r"|\blet['’]?s play[.!?]?\s*$",
    re.I,
)
_PLAY_REPLY = re.compile(r"\b(play|game|riddle|your move|ready)\b", re.I)
_NO_PLAY = re.compile(r"\b(no|not|never|don['’]?t|can['’]?t|won['’]?t|stop|busy|serious|sad)\b", re.I)
MOOD_POSE = {
    "curious": "watch",
    "happy": "perk",
    "excited": "perk",
    "laugh": "perk",
    "sad": "sulk",
    "surprised": "alarm",
    "thoughtful": "work",
    "confused": "glance",
    "calm": "rest",
    "proud": "smug",
    "shy": "peek",
    "grateful": "wistful",
    "relief": "rest",
    "attentive": "notice",
    "waiting": "anticipate",
    "annoyed": "deadpan",
    "tired": "rest",
    "bored": "rest",
    "scared": "alarm",
    "oops": "glance",
    "welcoming": "perk",
    "helpful": "notice",
    "success": "smug",
    "agree": "perk",
    "disagree": "deadpan",
}


class Expression:
    """Select one head movement; compose independent antenna cues. No robot I/O."""

    def __init__(
        self,
        *,
        expressiveness: float = 1.0,
        sway: bool = False,
        clips_under_speech: bool = False,
        force_state: str | None = None,
    ):
        self.behavior_controlled = False
        self.streaming_behavior = False
        # Set by the motor writer while an embodied object track owns the
        # gaze: no automatic glance may pull the head off the object.
        self.object_tracking = False
        self.expressiveness = max(0.0, float(expressiveness))
        self.sway_on = sway
        self.clips_under_speech = clips_under_speech
        self.force_state = force_state
        self.player = PosePlayer()
        self.ease = AtEase()
        self.mood = Mood()
        self.env = Envelopes()
        self.prosody = Prosody()
        self.beats = BeatSlot()
        self.startle = StartleOrient()
        self.sulk = SulkHold()
        self.command = CommandPause()
        self.splitter = SentenceSplitter()
        self.user_split = SentenceSplitter()
        self.pending_take = None
        self.gaze_yaw = 0.0
        self.gaze_pitch = 0.0
        self.gaze_until = 0.0
        # World yaw bound for composed gaze; the motor writer widens it only with
        # the body assist on (reachy_assist.GAZE_YAW_MAX).
        self.yaw_limit = CLAMP["yaw"]
        self.view_held = False
        self.look_override = False
        self._look: LookAway | None = None
        self._look_return_until = 0.0
        self._quiet_gaze: tuple[float, float] | None = None
        self._quiet_gaze_at = -1e9
        self.current_gaze = (0.0, 0.0)
        self.current_gaze_velocity = (0.0, 0.0)
        self.current_pose = Offsets()
        self.current_velocity = Offsets()
        self.head_interrupted = False
        self._head_owner = None
        self._head_origin = Offsets()
        self._pose_finished = None
        self._pose_absolute = False
        self._now = 0.0
        self._look_phase = "idle"
        self._last_look_attempt = -1e9
        self._last_look_variant = None
        self.tracking = True
        self.antenna_hold: Offsets | None = None
        self.antenna_until = 0.0
        self._booted = False
        self._armed: tuple[Cue, float] | None = None
        self._attention_at = -1e9
        self._was_listening = False
        self._was_hearing = False
        self._play_context_until = 0.0
        self._play_pending_until = 0.0
        self._play_ready = False
        self.play_invited = False
        self.rng = random.Random(7)

    def boot(self, now: float) -> None:
        if not self._booted:
            self._pose_absolute = False
            self.player.goto_name("rest", now)
            self._booted = True

    def hear_playback(self, pcm, audible_at: float) -> None:
        pcm = np.asarray(pcm, dtype=np.float32)
        if self.expressiveness > 0:
            self.prosody.feed(pcm, audible_at)
        rms = float(np.sqrt(np.mean(pcm * pcm) + 1e-12))
        if rms > 0.02:
            self.env.note_voiced(audible_at, pcm.size / 24000.0)

    def hear_mic(self, now: float, rms: float) -> None:
        playing = self.env.is_speaking(now)
        self.env.note_mic_rms(now, rms, playing)
        if self.env.is_listening(now) and not self._was_listening:
            self.interrupt(now)

    def interrupt(self, now: float | None = None) -> None:
        """Drop automatic flourishes; the motor writer handles smooth stopping.

        A pinned (embodied) look is not a flourish: it answers the person who
        is speaking, so listening onset does not release it. Revocation of its
        effect, a new head owner, sleep and fault still do.
        """
        self._armed = None
        self.pending_take = None
        self._play_pending_until = 0.0
        self._play_ready = False
        self.prosody.flush()
        if self._look is None or not self._look.pinned:
            self.release_look(self._now if now is None else now)
        if self.beats.source in ("auto", "local") or (
            self.beats.beat and self.beats.beat.gesture.name == "play_invite"
        ):
            self.head_interrupted |= self.beats.beat is not None
            self.beats.clear()

    def revoke_output(self, now: float) -> None:
        """Revoke a provider's held poses/cues while retaining local mood/ease."""
        self.interrupt(now)
        self.release_look(now)  # also a pinned look, which listening leaves alone
        self.beats.clear()
        self._head_owner = None
        self._head_origin = self.current_pose
        self.look_override = False
        self.gaze_until = 0.0
        self.antenna_hold = None
        self.antenna_until = 0.0
        self.startle = StartleOrient()
        self.sulk = SulkHold()
        self.command = CommandPause()
        self.splitter = SentenceSplitter()
        self._play_context_until = 0.0
        self._pose_absolute = False
        self.player.goto_name("rest", now)

    def clear_playback(self) -> None:
        """Forget scheduled audible speech only after the player is revoked."""
        self.prosody.flush()
        self.env._voiced.clear()
        self.env.audible_until = 0.0

    def release_channel(self, channel: str, now: float) -> None:
        """Expire one semantic channel without resetting current speech motion."""
        if channel == "gaze":
            self.release_look(now)
        elif channel == "antennas":
            self.antenna_hold = None
            self.antenna_until = 0.0
        elif channel == "beat":
            self.head_interrupted |= self.beats.beat is not None
            self.beats.clear()
        elif channel == "base":
            was_active = self._head_owner is None or self._head_owner[0] == "pose"
            self._pose_absolute = False
            self.player.goto_name("rest", now)
            if was_active:
                self.head_interrupted = True
            else:
                # A later head action owns the path; an old base lease must
                # neither cancel it nor leave a deferred rest pose behind it.
                self._pose_finished = self.player._started
        elif channel == "startle":
            self.head_interrupted |= self.startle.active(now)
            self.startle = StartleOrient()
        elif channel == "sulk":
            self.head_interrupted |= self.sulk.active(now)
            self.sulk = SulkHold()
        elif channel == "command":
            self.head_interrupted |= self.command.holding(now)
            self.command = CommandPause()

    def note_user_text(self, now: float, text: str) -> list[str]:
        if text.strip():
            self.env.note_input_transcript(now)
            if not self.streaming_behavior:
                self.interrupt(now)
            self._play_context_until = 0.0
        done = []
        for sentence in self.user_split.feed(text):
            self._on_user_sentence(now, sentence)
            done.append(sentence)
        return done

    @property
    def head_is_still(self) -> bool:
        return all(abs(getattr(self.current_velocity, f)) < (0.01 if f in
                   ("roll", "pitch", "yaw", "body") else 1e-6)
                   for f in (*HEAD_FIELDS, *BODY_FIELDS))

    def hold_head(self) -> None:
        """Forget a head path without flushing speech or independent antennas."""
        self.beats.clear()
        self.release_look(self._now, return_to=False)
        self.startle = StartleOrient()
        self.sulk = SulkHold()
        self.command = CommandPause()
        self.pending_take = None
        self._armed = None
        self._head_owner = ("hold", None)
        self._head_origin = self.current_pose
        self._pose_finished = self.player._started
        self.head_interrupted = False

    def _on_user_sentence(self, now: float, sentence: str) -> None:
        self.env.note_input_transcript(now)
        self._play_context_until = (
            now + 15.0 if _PLAY.search(sentence) and not _NO_PLAY.search(sentence) else 0.0
        )
        if _CHILD.search(sentence):
            self.ease.note_child()
        elif _KNOWN.search(sentence):
            self.ease.note_known()
        elif _STRANGER.search(sentence):
            self.ease.note_stranger()
        words = sentence.split()
        if (
            not self.behavior_controlled
            and _CURT.match(sentence)
            and "please" not in sentence.lower()
            and len(words) <= 6
            and self.head_is_still
        ):
            self.command.start(now)

    def note_output_text(self, now: float, delta: str) -> list[str]:
        if self.behavior_controlled:
            return []
        done = []
        for sentence in self.splitter.feed(delta):
            if self.env.is_listening(now):
                # Late text from an interrupted reply must not re-arm a flourish.
                continue
            if (
                now < self._play_context_until
                and _PLAY_REPLY.search(sentence)
                and not _NO_PLAY.search(sentence)
                and not self.play_invited
            ):
                self._play_pending_until = now + 8.0
                self._play_ready = False
                self._play_context_until = 0.0
            elif _NO_PLAY.search(sentence):
                self._play_pending_until = 0.0
            cue = heuristic_cue(sentence, self.rng)
            if cue:
                self._armed = (cue, now + 3.0)
            done.append(sentence)
        return done

    def hold_offsets(self, off: Offsets, now: float, keep_gaze: bool = True) -> None:
        self._booted = True
        self._pose_absolute = True
        self.player.goto(PoseSpec("held", off, 0.05, keep_gaze), now)

    def note_new_face(self) -> None:
        self.ease.note_new_face()

    def look(self, yaw: float, pitch: float, now: float, ttl: float = 3.0, *,
             pinned: bool = False) -> None:
        """Glance and return within ``ttl``; a pinned look holds for all of it."""
        self.beats.clear()
        self._head_owner = None
        origin = self.current_gaze
        reference = self._quiet_gaze if self._quiet_gaze is not None and now - self._quiet_gaze_at < 5 else origin
        if self._look is not None and self._look.return_to is not None:
            reference = self._look.return_to
        target = (max(-self.yaw_limit, min(self.yaw_limit, yaw)),
                  max(-CLAMP["pitch"], min(CLAMP["pitch"], pitch)))
        # A pinned look ends at now + ttl: the default 0.55 s travel, then hold.
        hold = max(0.1, ttl - 0.55) if pinned else max(0.1, min(ttl - 1.2, 1.8))
        self._look = LookAway(now, origin, target, reference, hold=hold,
                             velocity=self.current_gaze_velocity, pinned=pinned)
        self._look_return_until = now + 5.0
        self.gaze_yaw, self.gaze_pitch = target
        self.gaze_until = self._look.end
        self.look_override = True

    def release_look(self, now: float, *, return_to: bool = True) -> None:
        self.look_override = False
        self.gaze_until = 0.0
        if not return_to:
            self._quiet_gaze = None
        if self._look is None:
            return
        target = self._look.return_to or self._look.target
        if not return_to or now > self._look_return_until:
            self._look = None
            self._quiet_gaze = None if not return_to else self.current_gaze
            return
        if self._look.return_to is not None:  # repeated interrupts do not restart return
            self._look = LookAway(now, self.current_gaze, target, None,
                                 travel=0.55, velocity=self.current_gaze_velocity)

    @property
    def searching(self) -> bool:
        return self._look is not None and self._look.search

    def search_face(self, direction: float, now: float) -> None:
        origin = self.current_gaze
        yaw = max(-self.yaw_limit, min(self.yaw_limit, origin[0] + direction * 14))
        self._look = LookAway(
            now, origin, (yaw, origin[1]), origin, travel=1.2, hold=0.9,
            return_s=1.2, velocity=self.current_gaze_velocity, search=True,
        )
        self._look_return_until = now + 4
        self.look_override = True
        self.gaze_until = self._look.end

    def finish_search(self, now: float) -> None:
        # Brake from the commanded position/velocity before accepting a fresh
        # settled camera estimate. Do not finish the old out-and-back routine.
        if self.searching:
            self._quiet_gaze = self.current_gaze
            self._look = LookAway(
                now, self.current_gaze, self.current_gaze, None, travel=0.3,
                velocity=self.current_gaze_velocity,
            )
            self.look_override = False
            self.gaze_until = self._look.end

    def owns_gaze(self, now: float) -> bool:
        listening = self.env.is_listening(now) or self.force_state == "listening"
        beat = self.beats.beat
        return bool(
            self._look is not None or self.look_override
            or self.startle.active(now) or self.sulk.active(now) or self.command.holding(now)
            or ((self.expressiveness > 0 or self._pose_absolute) and (
                self._pose_finished != self.player._started
                or (not listening and not self.player.keep_gaze)))
            or (self._head_owner is not None and self._head_owner[0] == "beat")
            or (beat and now < beat.start + beat.gesture.duration
                and beat.gesture.name != "blink")
        )

    def _consider_look(self, phase: str, now: float, face) -> None:
        if self.behavior_controlled:
            return
        changed = phase != self._look_phase
        self._look_phase = phase
        if self.object_tracking:
            return
        if not (changed and phase in ("speaking", "thinking")
                and now - self._last_look_attempt > 12 and self.tracking
                and face is not None and now - face.seen < 0.9
                and not self.owns_gaze(now) and self.expressiveness > 0):
            return
        self._last_look_attempt = now
        quiet = self.mood.label in ("sad", "scared", "helpful", "attentive", "tired")
        if self.rng.random() >= (0.2 if quiet else 0.35 + 0.3 * self.ease.value):
            return  # stillness is a selected variant too
        variants = ("left", "right", "up")
        variant = self.rng.choice([v for v in variants if v != self._last_look_variant])
        self._last_look_variant = variant
        scale = (0.4 + 0.6 * self.ease.value) * min(self.expressiveness, 1.0)
        size = self.rng.uniform(7, 14) * scale * (0.6 if quiet else 1.0)
        yaw = face.yaw + (size if variant == "left" else -size if variant == "right" else 0)
        pitch = face.pitch - (size * 0.65 if variant == "up" else self.rng.uniform(0, 3))
        self.look(yaw, pitch, now, self.rng.uniform(1.65, 2.5))
        self._look = replace(self._look, antenna_asym=self.rng.uniform(3, 7) * (1 if variant == "left" else -1))

    def fire_cue(self, cue: Cue, now: float) -> None:
        if self.behavior_controlled:
            return
        if self.owns_gaze(now) or not self.head_is_still:
            return
        if cue.kind == "pose":
            if cue.name in POSES:
                self.go_pose(cue.name, now)
        elif cue.kind == "beat" and cue.name in GESTURES:
            self.beats.trigger(cue.name, now, cue.amplitude, "auto")

    def go_pose(self, name: str, now: float, *, absolute: bool = False) -> str:
        if name in ("detective", "explorer", "counsel") and not persona_allowed(
            self.ease.value
        ):
            return "Too shy for that bit."
        if name not in POSES:
            return "Unknown pose."
        self.beats.clear()
        self.release_look(now, return_to=False)
        self._head_owner = None
        self._pose_absolute = absolute
        self._booted = True
        self.player.goto_name(name, now)
        return f"Pose {name}."

    def compose(self, now: float, dt: float, face=None) -> Offsets:
        self._now = now
        self.boot(now)
        self.mood.step(dt)
        weights = self.env.weights(now, dt)
        if self.view_held:
            # Intentional view owns the head and torso; antennas retain their own channel.
            ears = amplitude_gate((POSES['rest'].offsets + self.mood.offsets).scaled(self.expressiveness), self.ease.value)
            if now < self.antenna_until and self.antenna_hold is not None:
                ears = self.antenna_hold
            return replace(self.current_pose, right=ears.right, left=ears.left)

        if self.force_state:
            weights = {k: 1.0 if k == self.force_state else 0.0 for k in weights}
        if weights.get("listening", 0) > 0.3:
            self.ease.note_friendly(dt)
        speaking = weights.get("speaking", 0) > 0.4
        listening = self.env.is_listening(now) or self.force_state == "listening"
        if listening and not self._was_listening:
            self.interrupt(now)
            self._pose_finished = self.player._started
        self._was_listening = listening
        # The antenna listening cue starts on mic energy only. A transcript
        # arrives after the person stopped; restarting the cue then would snap
        # the antennas into the next Live activity (Envelopes docstring).
        hearing = self.env.is_hearing(now) or self.force_state == "listening"
        if hearing and not self._was_hearing:
            self._attention_at = now
        self._was_hearing = hearing
        if speaking and (now - self.env.user_voiced_at) < VOICED_HOLD_S:
            self.prosody.flush()
        # Boundaries still drive discrete cues when speech bobbing is disabled.
        # Consume current samples even when another motion owns the head.
        sample = self.prosody.at(now)
        if self.behavior_controlled:
            self._armed = self.pending_take = None
            self._play_pending_until = 0.0
        if not self.behavior_controlled and not listening and sample and sample.boundary and self._armed:
            cue, expires = self._armed
            if now <= expires:
                self.fire_cue(cue, now)
            self._armed = None
        elif self._armed and now > self._armed[1]:
            self._armed = None
        turn_end = self.env.turn_end(now)
        if not self.behavior_controlled and turn_end and not listening and self.expressiveness > 0:
            self._play_ready = now < self._play_pending_until
            pose_name = MOOD_POSE.get(self.mood.label)
            if (self.mood.strength >= 0.6 and pose_name and pose_name in POSES
                    and not self.owns_gaze(now) and self.head_is_still):
                self.go_pose(pose_name, now)
            if self.clips_under_speech and self.mood.label in MOOD_POSE:
                self.pending_take = self.mood.label

        if self.command.holding(now):
            origin = self._special_head("command", self.command.t0, now)
            target = amplitude_gate(
                self.command.offsets(now).scaled(self.expressiveness or 1.0),
                self.ease.value,
            )
            return self._finish(mix_led(origin, target, now - self.command.t0, .35))

        startle = self.startle.offsets(now)
        if startle is not None:
            origin = self._special_head("startle", self.startle.t0, now)
            target = amplitude_gate(startle, max(self.ease.value, 0.5))
            return self._finish(mix_led(origin, target, now - self.startle.t0, .35))

        sulk = self.sulk.offsets(now)
        if sulk is not None:
            origin = self._special_head("sulk", self.sulk.t0, now)
            target = amplitude_gate(sulk, self.ease.value)
            return self._finish(mix_led(origin, target, now - self.sulk.t0, .35))

        # Both sides of a playful exchange must be present. Never infer an
        # invitation merely from a positive mood or a period of silence.
        if (
            not self.behavior_controlled
            and 0 < now < self._play_pending_until
            and self._play_ready
            and not self.play_invited
            and persona_allowed(self.ease.value)
            and not listening
            and not self.env.speech_pending(now)
            and not self.env.delegation_pending
            and self.player.settled(now)
            and not self.look_override
            and now >= self.antenna_until
            and self.expressiveness > 0
            and self.head_is_still
        ):
            self.beats.offsets(now)  # retire a completed beat before checking
            if self.beats.beat is None:
                self.beats.trigger("play_invite", now, 6.0)
                self._pose_absolute = False
                self.player.goto_name("rest", now)
                self.play_invited = True
                self._play_pending_until = 0.0
                self._armed = None
        elif now >= self._play_pending_until:
            self._play_pending_until = 0.0

        phase = ("listening" if listening else "speaking" if self.env.is_speaking(now)
                 else "thinking" if weights.get("thinking", 0) > 0.5 else "idle")
        self._consider_look(phase, now, face)
        if self._look is not None and now >= self._look.end:
            yaw, pitch = self._look.angles(self._look.end)
            self.current_pose = replace(self.current_pose, yaw=yaw, pitch=pitch)
            if self._look.pinned:
                self._quiet_gaze = self._look.target  # the gaze stays where it was pinned
            else:
                self._quiet_gaze = (
                    self._look.return_to or self._look.target
                    if now <= self._look_return_until else self.current_gaze
                )
            self._look = None
            self.look_override = False
            self.gaze_until = 0.0

        beat = self.beats.offsets(now)
        active_beat = self.beats.beat
        k = self.expressiveness
        pose = self.player.offsets(now)
        # A gesture is relative to one frozen commanded pose. Camera targets,
        # changing mood, listening and audio cannot bend its authored path.
        if active_beat is not None and active_beat.gesture.name != "blink" and k > 0:
            owner = ("beat", active_beat)
            origin = self._head_base(owner)
            if self._look is not None:
                self.release_look(now, return_to=False)
            gain = 1.0 if self.beats.source == "tool" else k * (0.4 + 0.6 * self.ease.value)
            off = origin + beat.scaled(gain)
        elif self._head_owner is not None and self._head_owner[0] == "beat":
            # Finish at the exact frozen origin before attention may resume.
            off = self._head_origin
            self._head_owner = ("hold", None)
        elif self._look is not None:
            origin = self._head_base(("look", self._look.started))
            yaw, pitch = self._look.angles(now)
            off = replace(origin, yaw=yaw, pitch=pitch)
        elif (k > 0 or self._pose_absolute) and self._pose_finished != self.player._started:
            origin = self._head_base(("pose", self.player._started))
            target = (self.player._target if self._pose_absolute else
                      amplitude_gate(self.player._target.scaled(k), self.ease.value))
            off = mix_led(origin, target, now - self.player._started, self.player._snap_s)
            # A short authored transition can outrun Motion's final slew limit.
            # Keep its target until the commanded pose catches up; otherwise the
            # next hold freezes an incomplete pose and tracking resumes too soon.
            bounded = target.clamped()
            if self.player.settled(now) and all(
                abs(getattr(self.current_pose, f) - getattr(bounded, f)) < 1e-6
                for f in (*HEAD_FIELDS, *BODY_FIELDS)
            ):
                self._pose_finished = self.player._started
        elif (self.tracking and (self.player.keep_gaze or listening)
              and face is not None and now - face.seen < 1.0):
            origin = self._head_base(("tracking", None))
            off = replace(origin, yaw=face.yaw, pitch=face.pitch)
            self._quiet_gaze = (face.yaw, face.pitch)
            self._quiet_gaze_at = face.seen
        elif (self.sway_on and not self.tracking and not listening and speaking
              and sample is not None and k > 0):
            # Experimental opt-in only: speech owns the whole head, never an
            # additive layer on tracking, a pose, look or deliberate gesture.
            off = self._head_base(("speech", None)) + sample.sway.scaled(k * self.mood.sway_gain)
        else:
            off = self.current_pose
            self._head_owner = ("hold", None)

        # Antennas do not steer the camera. Retain their listening/mood cues,
        # but no breathing or continuously varying mood offset reaches the head.
        ears = amplitude_gate((pose + self.mood.offsets).scaled(k), self.ease.value)
        attention = weights.get("listening", 0) if k > 0 else 0
        if attention > 0:
            held = amplitude_gate(POSES["attentive"].offsets.scaled(k), self.ease.value)
            staged = mix_led(ears, held, now - self._attention_at, 0.22)
            ears = ears.scaled(1 - attention) + staged.scaled(attention)
        ears = ears + beat.scaled(k)
        if self._look is not None:
            progress = (now - self._look.started) / (self._look.end - self._look.started)
            accent = self._look.antenna_asym * plateau(progress, 0.06, 0.25)
            ears = ears + Offsets(right=-accent, left=-accent)
        if now < self.antenna_until and self.antenna_hold is not None:
            ears = self.antenna_hold
        return self._finish(replace(off, right=ears.right, left=ears.left))

    def _head_base(self, owner) -> Offsets:
        if owner != self._head_owner:
            self._head_owner = owner
            self._head_origin = self.current_pose
            if owner[0] in ("beat", "look", "special"):
                self._pose_finished = self.player._started
        return self._head_origin

    def _special_head(self, kind: str, started: float, now: float) -> Offsets:
        origin = self._head_base(("special", (kind, started)))
        self.beats.clear()
        self.release_look(now, return_to=False)
        return origin

    @property
    def gaze_sustained(self) -> bool:
        """The last compose() gave the head to a held gaze: tracking or a pinned look.

        Glances, searches, poses, gestures and holds are not sustained; the body
        assist turns the body only for a sustained gaze.
        """
        owner = self._head_owner
        return owner is not None and (
            owner[0] == "tracking"
            or (owner[0] == "look" and self._look is not None and self._look.pinned))

    @property
    def gaze_destination(self) -> tuple[float, float] | None:
        """Where a pinned look is headed (yaw, pitch), known before its travel ends."""
        look = self._look
        owner = self._head_owner
        if look is None or not look.pinned or owner is None or owner[0] != "look":
            return None
        return look.target

    def _finish(self, off: Offsets) -> Offsets:
        off = off.clamped(self.yaw_limit)
        self.current_pose = off
        self.current_gaze = (off.yaw, off.pitch)
        return off
