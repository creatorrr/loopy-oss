"""Recorded-move playback as relative Offsets. No robot I/O."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass

import numpy as np
from reachy_mini.motion.recorded_move import RecordedMove, RecordedMoves
from scipy.spatial.transform import Rotation

from loopy.contracts.embodiment import DANCE_ROUTINES
from loopy.motion.expression import CLAMP, FIELDS, SLEW, Offsets
from loopy.paths import CHECKOUT_ROOT

EMOTIONS_DATASET = "pollen-robotics/reachy-mini-emotions-library"
DANCES_DATASET = "pollen-robotics/reachy-mini-dances-library"

_EPS = 1e-6
_FIT_PEAK = 0.9
_FIT_VEL = 0.7
_AUTO_FIT = 0.25
_FADE = 0.4


@dataclass(frozen=True, slots=True)
class MoveSpec:
    library: str
    name: str
    scale: float = 1.0
    speed: float = 1.0
    keep_gaze: bool = True
    auto: bool = True
    timed_goals: bool = False


def _e(name: str, **kw) -> MoveSpec:
    return MoveSpec("emotions", name, **kw)


def _d(name: str) -> MoveSpec:
    return MoveSpec("dances", name, keep_gaze=False, auto=False)


MOVE_PALETTE: dict[str, tuple[MoveSpec, ...]] = {
    "curious": (
        _e("curious1", keep_gaze=False),
        _e("inquiring1"),
        _e("inquiring2"),
        _e("inquiring3"),
    ),
    "happy": (_e("cheerful1"), _e("enthusiastic1"), _e("enthusiastic2")),
    "laugh": (_e("laughing1"), _e("laughing2")),
    "surprised": (_e("surprised1"), _e("surprised2"), _e("amazed1")),
    "thoughtful": (_e("thoughtful1"), _e("thoughtful2"), _e("uncertain1")),
    "sad": (_e("sad1"), _e("sad2"), _e("downcast1")),
    "agree": (_e("yes1"), _e("understanding1"), _e("understanding2")),
    "disagree": (_e("no1"), _e("no_excited1")),
    "oops": (_e("oops1"), _e("oops2")),
    "proud": (_e("proud1"), _e("proud2"), _e("proud3")),
    "grateful": (_e("grateful1"),),
    "relief": (_e("relief1"), _e("relief2")),
    "confused": (_e("confused1"), _e("lost1")),
    "shy": (_e("shy1"),),
    "attentive": (_e("attentive1"), _e("attentive2")),
    "welcoming": (_e("welcoming1"), _e("welcoming2")),
    "helpful": (_e("helpful1"), _e("helpful2")),
    "calm": (_e("calming1"), _e("serenity1")),
    "excited": (_e("electric1"),),
    "bored": (_e("boredom1"),),
    "tired": (_e("tired1"),),
    "scared": (_e("scared1"), _e("fear1")),
    "annoyed": (
        _e("irritated1"),
        _e("irritated2"),
        _e("displeased1"),
        _e("displeased2"),
    ),
    "success": (_e("success1"), _e("success2")),
    "waiting": (_e("waiting"),),
}

DANCES: tuple[MoveSpec, ...] = (
    *(MoveSpec("pollen_dance", name, keep_gaze=False, auto=False) for name in DANCE_ROUTINES),
    _d("chicken_peck"),
    _d("chin_lead"),
    _d("dizzy_spin"),
    _d("grid_snap"),
    _d("groovy_sway_and_roll"),
    _d("head_tilt_roll"),
    _d("interwoven_spirals"),
    _d("jackson_square"),
    _d("neck_recoil"),
    _d("pendulum_swing"),
    _d("polyrhythm_combo"),
    _d("sharp_side_tilt"),
    _d("side_glance_flick"),
    _d("side_peekaboo"),
    _d("side_to_side_sway"),
    _d("simple_nod"),
    _d("stumble_and_recover"),
    _d("uh_huh_tilt"),
    _d("yeah_nod"),
    _e("dance1", keep_gaze=False, auto=False),
    _e("dance2", keep_gaze=False, auto=False),
    _e("dance3", keep_gaze=False, auto=False),
)

TOOL_ONLY_EMOTIONS = frozenset(
    {
        "rage1",
        "furious1",
        "reprimand1",
        "reprimand2",
        "reprimand3",
        "contempt1",
        "disgusted1",
        "go_away1",
    }
)
EXCLUDED = frozenset(
    {
        "sleep1",
        "mini-deep-sleep",
        "wake-mini-up",
        "dying1",
        "toc-toc-toc",
        "boredom2",
        "exhausted1",
        "lonely1",
    }
)


def bundled_dances() -> dict[str, RecordedMove]:
    folder = CHECKOUT_ROOT / "assets/dances"
    return {name: RecordedMove(json.loads((folder / f"{name}.json").read_text()))
            for name in DANCE_ROUTINES}


def load_libraries() -> dict[str, RecordedMoves | dict[str, RecordedMove]]:
    # A missing optional Hub cache must not disable the bundled routines.
    libraries: dict[str, RecordedMoves | dict[str, RecordedMove]] = {"pollen_dance": bundled_dances()}
    for label, dataset in (("emotions", EMOTIONS_DATASET), ("dances", DANCES_DATASET)):
        try:
            libraries[label] = RecordedMoves(dataset)
        except (OSError, ValueError) as exc:
            logging.getLogger(__name__).warning("Unavailable move library %s (%s)", label, type(exc).__name__)
    return libraries


def pick_move(label: str, rng) -> MoveSpec | None:
    variants = MOVE_PALETTE.get(label)
    if not variants:
        return None
    auto = [spec for spec in variants if spec.auto]
    if not auto:
        return None
    return auto[rng.randrange(len(auto))]


def is_auto_playable(spec: MoveSpec, fit: float) -> bool:
    if spec.name in EXCLUDED or spec.name in TOOL_ONLY_EMOTIONS:
        return False
    if not spec.auto or fit < _AUTO_FIT:
        return False
    return True


def _ref(move: RecordedMove):
    t0 = move.timestamps[0]
    head, ant, body = move.evaluate(t0)
    R0 = Rotation.from_matrix(np.asarray(head)[:3, :3])
    p0 = np.asarray(head[:3, 3], dtype=float).copy()
    ant0 = np.asarray(ant, dtype=float).copy()
    return t0, R0, p0, ant0, float(body)


def _relative(head, ant, body, R0, p0, ant0, body0) -> Offsets:
    rot = Rotation.from_matrix(np.asarray(head)[:3, :3])
    roll, pitch, yaw = (R0.inv() * rot).as_euler("xyz", degrees=True)
    pos = np.asarray(head)[:3, 3] - p0
    ears = np.degrees(np.asarray(ant, dtype=float) - ant0)
    return Offsets(
        float(roll),
        float(pitch),
        float(yaw),
        math.degrees(float(body) - body0),
        float(ears[0]),
        float(ears[1]),
        float(pos[0]),
        float(pos[1]),
        float(pos[2]),
    )


def analyze_move(move: RecordedMove, dt: float = 0.02) -> dict:
    t0, t1 = move.timestamps[0], move.timestamps[-1]
    duration = t1 - t0
    _, R0, p0, ant0, body0 = _ref(move)
    times = []
    i = 0
    while True:
        t = t0 + i * dt
        if t >= t1:
            break
        times.append(t)
        i += 1
    samples = []
    for t in times:
        samples.append(_relative(*move.evaluate(t), R0, p0, ant0, body0))
    peaks = {f: 0.0 for f in FIELDS}
    vels = {f: 0.0 for f in FIELDS}
    for sample in samples:
        for f in FIELDS:
            peaks[f] = max(peaks[f], abs(getattr(sample, f)))
    for i in range(1, len(samples)):
        prev, cur = samples[i - 1], samples[i]
        for f in FIELDS:
            vel = abs(getattr(cur, f) - getattr(prev, f)) / dt
            vels[f] = max(vels[f], vel)
    fit = min(
        1.0,
        *(
            _FIT_PEAK * CLAMP[f] / peaks[f] if peaks[f] > 1e-9 else 1.0
            for f in FIELDS
        ),
        *(_FIT_VEL * SLEW[f] / vels[f] if vels[f] > 1e-9 else 1.0 for f in FIELDS),
    )
    return {
        "duration": duration,
        "peaks": peaks,
        "vels": vels,
        "fit": fit,
        "auto": fit >= _AUTO_FIT,
    }


def _cosine_edge(u: float) -> float:
    u = 0.0 if u < 0.0 else 1.0 if u > 1.0 else u
    return 0.5 - 0.5 * math.cos(math.pi * u)


class MoveTake:
    """Play a RecordedMove as scaled, faded, relative Offsets."""

    def __init__(
        self,
        move: RecordedMove,
        spec: MoveSpec,
        intensity: float,
        expressiveness: float,
        start: float,
    ):
        self.move = move
        self.spec = spec
        self.intensity = intensity
        self.expressiveness = expressiveness
        self.start = start
        self.k = spec.scale * (0.5 + 0.5 * intensity) * expressiveness
        self._t0, self._R0, self._p0, self._ant0, self._body0 = _ref(move)
        self._t1 = move.timestamps[-1]
        # Hold the last frame (Loopy: end on stillness). Dances may return.
        self.hold_end = spec.library not in ("dances", "pollen_dance")
        self._fade_from: float | None = None
        self._fade_dur = 0.3
        self._fade_w0 = 1.0

    def _move_duration(self) -> float:
        return self._t1 - self._t0

    def _wall_duration(self) -> float:
        speed = self.spec.speed if self.spec.speed > 0 else 1.0
        return self._move_duration() / speed

    @property
    def duration(self) -> float:
        return float(self._wall_duration())

    def _done(self, now: float) -> bool:
        if self._fade_from is not None and now >= self._fade_from + self._fade_dur:
            return True
        if self.hold_end and self._fade_from is None:
            return False
        t_rel = (now - self.start) * self.spec.speed
        return t_rel >= self._move_duration() + 1e-9

    def held(self, now: float) -> bool:
        """True after the clip duration when we would otherwise freeze forever."""
        if self._fade_from is not None or not self.hold_end:
            return False
        return (now - self.start) * self.spec.speed >= self._move_duration()

    def _envelope(self, now: float) -> float:
        if self.hold_end and self.spec.timed_goals:
            return 1.0
        elapsed = now - self.start
        if elapsed <= 0.0:
            return 0.0
        dur = self._wall_duration()
        fade_in = fade_out = _FADE
        if dur < 2.0 * _FADE:
            fade_in = fade_out = dur / 2.0
        if elapsed < fade_in:
            return _cosine_edge(elapsed / fade_in) if fade_in else 1.0
        if self.hold_end:
            return 1.0
        if elapsed >= dur:
            return 0.0
        if elapsed > dur - fade_out:
            remaining = dur - elapsed
            return _cosine_edge(remaining / fade_out) if fade_out else 0.0
        return 1.0

    def _weight(self, now: float) -> float:
        w = self._envelope(now)
        if self._fade_from is None:
            return w
        dur = self._fade_dur
        u = (now - self._fade_from) / dur if dur > 0 else 1.0
        if u >= 1.0:
            return 0.0
        if u <= 0.0:
            return self._fade_w0
        return self._fade_w0 * (0.5 + 0.5 * math.cos(math.pi * u))

    def fade(self, now: float, duration: float = 0.3) -> None:
        self._fade_w0 = self._weight(now)
        self._fade_from = now
        self._fade_dur = duration

    def active(self, now: float) -> bool:
        return not self._done(now)

    def gaze_weight(self, now: float) -> float:
        if self.spec.keep_gaze:
            return 1.0
        if now < self.start or self._done(now):
            return 1.0
        w = self._weight(now)
        return 1.0 - w * (1.0 - float(self.spec.keep_gaze))

    def offsets(self, now: float) -> Offsets | None:
        if now < self.start:
            return Offsets()
        if self._done(now):
            return None
        t_rel = (now - self.start) * self.spec.speed
        # RecordedMove.evaluate raises at t >= timestamps[-1].
        eval_t = min(self._t0 + t_rel, self._t1 - _EPS)
        raw = _relative(
            *self.move.evaluate(eval_t),
            self._R0,
            self._p0,
            self._ant0,
            self._body0,
        )
        return raw.scaled(self.k * self._weight(now))
