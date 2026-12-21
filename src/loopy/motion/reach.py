"""Where Loopy's head can go without touching its shell, in commanded units. No robot I/O.

The head touches the body shell's top rim when it is low and turned (2026-09-27:
stage B, the reach sweep, about a third of the audition clips). The rim is not level,
so the gap depends on the whole pose: pitch, yaw relative to the body, roll, z and x.

``assets/reach/head_clearance.npz`` holds that gap in mm, from the SDK's own head and
shell meshes (research/measurements/head_reach.py). It is the worst case over every pose
the head may physically hold for a command (2026-09-28, the user's call): up to 6 deg further
down, 0.7-3 mm lower, 0-6 mm back and up to 7 deg of yaw backlash either way relative to
the body, as measured in the 2026-09-27 reach sweep; and, from every recorded session, up to
14 deg *higher* when the command looks up (8 deg level or down), since looking up the head
sits higher than commanded. Every observed contact reads 0-1.1 mm in that mesh model; every
hold the user saw free reads 7.8 mm or more. The stored nodes are lowered wherever
interpolating between them would read more than that worst case (checked on a 1 deg / 2 mm
grid), so the table is not optimistic against the model there. The rise closes looking up
straight ahead past about -14 deg commanded (``PITCH_UP_REACH``).

A command is clear when the predicted gap is at least ``CLEARANCE_MM`` and the pitch
is at most ``PITCH_DOWN_MAX``. Poses outside the table (roll beyond 20 deg, z below
-12 mm, a shift beyond the tabulated x or the sampled y) count as touching, never as the
nearest tabulated pose. The writer keeps every command clear (reachy_motion). The table
is checked against the SHA-256 in ``assets/reach/README.md`` when this module loads.

Two models (``use_model``): "worst" (the default, above) and "refined", opt-in. The refined
model replaces the fixed +-7 deg yaw backlash with the writer's own servo model
(reachy_servo): from its command history it knows which side of the deadband the head sits
on, so a head that came out from the body is not assumed to sit 7 deg past its command. Its
table (``assets/reach/head_clearance_refined.npz``, own checksum, loaded only when chosen)
is indexed by that yaw box's outer edge; see "Refined model" below.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from loopy.motion.servo import Box, ServoModel, ServoParams
from loopy.paths import CHECKOUT_ROOT

TABLE_PATH = CHECKOUT_ROOT / "assets" / "reach" / "head_clearance.npz"
TABLE_README = TABLE_PATH.with_name("README.md")
AXES = ("rel_yaw", "pitch", "roll", "z_mm", "x_mm")

# Commanded degrees down. The head sags 2.3-5.8 deg below the command; the table limits
# pitch further (to the worst case of that sag) wherever z, roll or yaw bring the rim closer.
PITCH_DOWN_MAX = 17.0
# Worst-case predicted gap to keep (mm). The table already takes the worst physical pose
# for each command, so this is what remains for the model itself: it reads 0-1.1 mm at
# real contact, and roll (+-2 deg), print tolerance and assembly are not modelled.
CLEARANCE_MM = 3.0
# Lateral shift is not tabulated. It costs at most 0.2 mm of gap per mm (sampled on the
# worst-case model, head_reach.py validate). Beyond the sampled range it counts as touching.
Y_MM_PER_MM = 0.2
Y_MAX_MM = 12.0
_EPS = 1e-6


class TableMismatch(RuntimeError):
    """The clearance table on disk is not the one assets/reach/README.md documents."""


def expected_sha256(readme: Path = TABLE_README) -> str:
    match = re.search(r"SHA-256:\s*`([0-9a-f]{64})`", readme.read_text(encoding="utf-8"))
    if match is None:
        raise TableMismatch(f"{readme}: no SHA-256 for the clearance table")
    return match.group(1)


def verify_table(path: Path = TABLE_PATH, readme: Path = TABLE_README) -> str:
    """The table's SHA-256, or TableMismatch when it differs from the README's."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = expected_sha256(readme)
    if digest != expected:
        raise TableMismatch(f"{path.name} has SHA-256 {digest}, but {readme} documents {expected}. "
                            "Regenerate with research/measurements/head_reach.py table and update the "
                            "README, or restore the documented table. The head envelope depends on it.")
    return digest


class _Table:
    def __init__(self, path: Path = TABLE_PATH, readme: Path | None = TABLE_README):
        self.sha256 = verify_table(path, readme) if readme is not None else None
        with np.load(path) as data:
            gap = np.asarray(data["gap_decimm"], dtype=np.float64) / 10.0
            self.axes = tuple(np.asarray(data[name], dtype=np.float64) for name in AXES)
            self.prediction = {name: tuple(np.atleast_1d(data[name]).astype(float).tolist())
                               for name in ("sag_pitch_deg", "sag_z_mm", "sag_x_mm", "backlash_deg", "rise_deg")
                               if name in data.files}  # rise_deg: the worst-case table only (up, level)
        if gap.shape != tuple(len(a) for a in self.axes):
            raise ValueError(f"{path}: table shape {gap.shape} does not match its axes")
        self.shape = gap.shape
        self.flat = gap.ravel().tolist()
        self.strides = [int(s // gap.itemsize) for s in gap.strides]
        self.lo = [float(a[0]) for a in self.axes]
        self.hi = [float(a[-1]) for a in self.axes]
        self.step = [float(a[1] - a[0]) for a in self.axes]
        self.n = [len(a) for a in self.axes]

    def __call__(self, *point: float) -> float:
        """Multilinear interpolation inside the table (callers check the range; see head_clearance)."""
        base, fracs, strides = 0, [], []
        for value, lo, step, n, stride in zip(point, self.lo, self.step, self.n, self.strides, strict=True):
            u = min(max((value - lo) / step, 0.0), n - 1.0)
            i = min(int(u), n - 2)
            base += i * stride
            fracs.append(u - i)
            strides.append(stride)
        total = 0.0
        for corner in range(1 << len(fracs)):
            weight, offset = 1.0, base
            for d, (f, stride) in enumerate(zip(fracs, strides, strict=True)):
                if corner >> d & 1:
                    weight *= f
                    offset += stride
                else:
                    weight *= 1.0 - f
            if weight:
                total += weight * self.flat[offset]
        return total

    def batch(self, points: np.ndarray) -> np.ndarray:
        """``__call__`` for an (n, 5) array of points at once (callers check the range)."""
        if not hasattr(self, "_array"):
            self._array = np.asarray(self.flat)
            self._np = [np.asarray(v, dtype=float) for v in (self.lo, self.step, self.n, self.strides)]
            self._corners = np.array([[corner >> d & 1 for d in range(len(self.n))] for corner in range(1 << len(self.n))])
        lo, step, n, strides = self._np
        u = np.clip((points - lo) / step, 0.0, n - 1.0)
        i = np.minimum(u.astype(int), (n - 2).astype(int))
        f = u - i
        base = (i * strides).sum(axis=1).astype(int)
        weights = np.prod(np.where(self._corners[None, :, :], f[:, None, :], 1.0 - f[:, None, :]), axis=2)
        offsets = base[:, None] + (self._corners * strides).sum(axis=1).astype(int)[None, :]
        return (weights * self._array[offsets]).sum(axis=1)


TABLE = _Table()


def head_clearance(roll: float, pitch: float, yaw: float, body: float = 0.0,
                   x: float = 0.0, y: float = 0.0, z: float = 0.0) -> float:
    """Predicted gap in mm between head and shell for a commanded pose, under the active model.

    Angles in degrees (positive pitch looks down), x/y/z in metres as the writer
    commands them. The shell turns with the body, so yaw and x/y count relative to it.
    Outside the table the head counts as touching (0.0): nothing is clamped into it,
    except that lifting (z above 0) earns no credit. Under "refined" this is the static
    reading (the head came to rest there from the body's side, reach_refined.STATIC_SPEED);
    the writer itself uses its own history (``WriterCheck``).
    """
    if _ACTIVE == "refined":
        return refined().static_gap(roll, pitch, yaw, body, x, y, z)
    return worst_clearance(roll, pitch, yaw, body, x, y, z)


def worst_clearance(roll: float, pitch: float, yaw: float, body: float = 0.0,
                    x: float = 0.0, y: float = 0.0, z: float = 0.0) -> float:
    """The worst-case table's gap in mm, whatever model is active."""
    rel = yaw - body
    b = math.radians(body)
    xb = (x * math.cos(b) + y * math.sin(b)) * 1000.0
    yb = (-x * math.sin(b) + y * math.cos(b)) * 1000.0
    zmm = min(z * 1000.0, 0.0)  # no credit for lifting the head
    lo, hi = TABLE.lo, TABLE.hi
    if not (abs(rel) <= hi[0] + _EPS and lo[1] - _EPS <= pitch <= hi[1] + _EPS and abs(roll) <= hi[2] + _EPS
            and zmm >= lo[3] - _EPS and lo[4] - _EPS <= xb <= hi[4] + _EPS and abs(yb) <= Y_MAX_MM + _EPS):
        return 0.0  # beyond the table: treat as touching
    side = 1.0 if rel >= 0 else -1.0  # the model is mirror-symmetric: turn left == turn right, roll mirrored
    gap = TABLE(abs(rel), pitch, side * roll, zmm, xb)
    return gap - Y_MM_PER_MM * abs(yb)


def pose_clear(roll: float, pitch: float, yaw: float, body: float = 0.0,
               x: float = 0.0, y: float = 0.0, z: float = 0.0) -> bool:
    return pitch <= PITCH_DOWN_MAX + _EPS and head_clearance(roll, pitch, yaw, body, x, y, z) >= CLEARANCE_MM - _EPS


def reach_yaw(pitch: float) -> float:
    """Largest |yaw - body| to command at ``pitch`` with roll, x, y and z neutral."""
    if _ACTIVE == "refined":
        return refined().reach_yaw(pitch)
    return _worst_reach_yaw(pitch)


def _worst_reach_yaw(pitch: float) -> float:
    rels, pitches = TABLE.axes[0], TABLE.axes[1]
    if pitch > pitches[-1]:
        return 0.0
    u = min(max((pitch - pitches[0]) / TABLE.step[1], 0.0), len(pitches) - 1.0)
    j = min(int(u), len(pitches) - 2)
    f = u - j
    roll0 = int(round(-TABLE.lo[2] / TABLE.step[2]))
    z0 = len(TABLE.axes[3]) - 1  # z = 0 is the last z node
    x0 = int(round(-TABLE.lo[4] / TABLE.step[4]))

    def gap(i: int) -> float:
        at = [i, j, roll0, z0, x0]
        low = sum(k * s for k, s in zip(at, TABLE.strides, strict=True))
        return (1 - f) * TABLE.flat[low] + f * TABLE.flat[low + TABLE.strides[1]]

    previous = gap(0)
    if previous < CLEARANCE_MM:
        return 0.0
    for i in range(1, len(rels)):
        current = gap(i)
        if current < CLEARANCE_MM:
            return float(rels[i - 1] + (previous - CLEARANCE_MM) / (previous - current) * (rels[i] - rels[i - 1]))
        previous = current
    return float(rels[-1])


def rel_reach(roll: float, pitch: float, body: float = 0.0, x: float = 0.0, y: float = 0.0,
              z: float = 0.0, side: float = 1.0, limit: float | None = None) -> float:
    """Largest |yaw - body| toward ``side`` that keeps this pose clear (reach_yaw for any pose).

    Scans outward from the body at the table's 5 deg spacing and bisects the first
    crossing, as reach_yaw does, so a pocket beyond the first contact never counts.
    0 when the pose is not clear even facing straight over the body.
    """
    limit = float(TABLE.axes[0][-1]) if limit is None else min(limit, float(TABLE.axes[0][-1]))
    sign = 1.0 if side >= 0 else -1.0

    def clear(rel: float) -> bool:
        return pose_clear(roll, pitch, body + sign * rel, body, x, y, z)

    if limit <= 0 or not clear(0.0):
        return 0.0
    low = 0.0
    while low < limit:
        high = min(limit, low + TABLE.step[0])
        if not clear(high):
            return low + _bisect(lambda f, a=low, b=high: clear(a + f * (b - a)), steps=8) * (high - low)
        low = high
    return limit


def _pitch_reach() -> float:
    """Largest commanded pitch (down) that is clear looking straight over the body, head neutral."""
    if pose_clear(0.0, PITCH_DOWN_MAX, 0.0):
        return PITCH_DOWN_MAX
    low = 0.0
    if not pose_clear(0.0, low, 0.0):
        raise ValueError("the clearance table leaves no clear level pose")
    return low + _bisect(lambda f: pose_clear(0.0, low + f * (PITCH_DOWN_MAX - low), 0.0), steps=16) * (
        PITCH_DOWN_MAX - low)


def pitch_reach() -> float:
    """``PITCH_REACH`` under the active model: the deepest clear commanded pitch straight over the body."""
    return refined().pitch_reach if _ACTIVE == "refined" else PITCH_REACH


def pitch_up_reach() -> float:
    """The highest (most negative) clear commanded pitch straight over the body, under the active model:
    looking up the head sits higher than commanded, so the back rim closes it (``PITCH_UP_REACH`` under
    "worst", the refined table's own limit under "refined")."""
    return refined().pitch_up_reach if _ACTIVE == "refined" else PITCH_UP_REACH


def _pitch_up_reach(top: float = -30.0) -> float:
    """The worst-case table's highest clear commanded pitch straight over the body, head neutral, up to CLAMP's -30."""
    def clear(pitch: float) -> bool:
        return worst_clearance(0.0, pitch, 0.0) >= CLEARANCE_MM - _EPS

    if clear(top):
        return top
    if not clear(0.0):
        raise ValueError("the clearance table leaves no clear level pose")
    return _bisect(lambda f: clear(f * top), steps=16) * top


def reachable(yaw: float, pitch: float, body: float = 0.0) -> bool:
    """A gaze target (roll, x, y, z neutral) the head can take without nearing the shell."""
    return (pitch_up_reach() - _EPS <= pitch <= pitch_reach() + _EPS
            and abs(yaw - body) <= reach_yaw(pitch) + _EPS)


def reach_clamp(yaw: float, pitch: float, body: float = 0.0) -> tuple[float, float]:
    """(yaw, pitch) moved inside the reach: pitch down (or up) first, then yaw at that pitch.

    At the looking-up limit the pitch comes down a little further if that lets the yaw stay
    (``ease_up_limit``)."""
    pitch = max(min(pitch, pitch_reach()), pitch_up_reach())
    pitch = ease_up_limit(pitch, abs(yaw - body))
    limit = reach_yaw(pitch)
    return max(body - limit, min(body + limit, yaw)), pitch


UP_EASE_DEG = 3.0   # how far below the looking-up limit a gaze may come down to keep its yaw
UP_EASE_STEP = 0.1


def ease_up_limit(pitch: float, want: float, reach=None) -> float:
    """The pitch to hold, looking up, for a gaze ``want`` degrees out (``reach``: the yaw reach by pitch).

    Straight ahead the back rim closes looking up at ``pitch_up_reach``, but turned it closes within
    about a degree of that: under the worst case the reach goes from 0 at -14.3 to 35 at -13.5. So at
    the limit, rather than cutting the yaw to nothing, the pitch comes down (toward level, by at most
    UP_EASE_DEG) until ``want`` fits, or to where the reach stops growing.
    """
    reach = reach or reach_yaw
    most = reach(pitch) if pitch < 0.0 else math.inf
    if most >= want - _EPS:
        return pitch
    best = pitch
    start = math.floor(pitch / UP_EASE_STEP + 1e-9)  # a fixed grid, so a cached reach (refined) is reused
    for k in range(1, int(round(UP_EASE_DEG / UP_EASE_STEP)) + 1):
        p = min(0.0, round((start + k) * UP_EASE_STEP, 6))
        r = reach(p)
        if r >= want - _EPS:
            return p
        if r < most - _EPS:
            break  # past the peak
        if r > most:
            best, most = p, r
        if p >= 0.0:
            break
    return best


def _bisect(clear, low: float = 0.0, high: float = 1.0, steps: int = 12) -> float:
    """Largest fraction in [low, high] for which ``clear`` holds, given it holds at ``low``."""
    for _ in range(steps):
        mid = (low + high) / 2
        if clear(mid):
            low = mid
        else:
            high = mid
    return low


def _pose_gap(v: dict) -> float:
    """The active model's static gap for a pose dict (roll, pitch, yaw, body, x, y, z)."""
    return head_clearance(v["roll"], v["pitch"], v["yaw"], v["body"], v["x"], v["y"], v["z"])


def _clear_by(gap, v: dict) -> bool:
    return v["pitch"] <= PITCH_DOWN_MAX + _EPS and gap(v) >= CLEARANCE_MM - _EPS


def pose_clamp(roll: float, pitch: float, yaw: float, body: float = 0.0,
               x: float = 0.0, y: float = 0.0, z: float = 0.0, *, gap=None
               ) -> tuple[float, float, float, float, float, float]:
    """A clear version of a commanded pose: (roll, pitch, yaw, x, y, z).

    Pitch is capped first. Then whatever holds the head toward the shell (looking
    down, lowering, a roll or shift toward the rim) shrinks together toward neutral,
    only as far as needed, so a gesture keeps its shape at a smaller size; what holds
    it away is kept. The yaw is kept too. Only if that is not enough does the yaw
    come in toward the body, again only as far as needed.

    ``gap`` reads a pose dict (default: the active model's static reading); the writer
    passes its own (``WriterCheck.goal_gap``).
    """
    gap = gap or _pose_gap
    pitch = min(pitch, PITCH_DOWN_MAX)

    def pose(v: dict, w: float = yaw) -> dict:
        return {"roll": v["roll"], "pitch": v["pitch"], "yaw": w, "body": body, "x": v["x"], "y": v["y"], "z": v["z"]}

    offsets = {"roll": roll, "pitch": pitch, "x": x, "y": y, "z": z}
    if _clear_by(gap, pose(offsets)):
        return roll, pitch, yaw, x, y, z
    base = gap(pose(offsets))

    def reading(v: dict, w: float = yaw) -> float:
        return gap(pose(v, w))

    # Looking up and lifting are never shrunk here. Anything else counts if dropping it helps, or
    # always once the pose is at or past contact (the model has no gradient there). Looking up
    # does near the back rim (the worst case lets the head sit 14 deg higher), but toward level
    # is not monotone: turned, a head a little up clears the side rim better than a level one.
    # A look past the looking-up limit falls through to reach_clamp, which caps it there.
    hurts = {k for k, v in offsets.items()
             if v and not (k == "pitch" and v < 0) and not (k == "z" and v > 0)
             and (base <= 0.0 or reading({**offsets, k: 0.0}) > base)}

    def shrunk(s: float) -> dict:
        return {k: v * s if k in hurts else v for k, v in offsets.items()}

    def out(v: dict, w: float = yaw) -> tuple[float, float, float, float, float, float]:
        return v["roll"], v["pitch"], w, v["x"], v["y"], v["z"]

    def clear(v: dict, w: float = yaw) -> bool:
        return _clear_by(gap, pose(v, w))

    if clear(shrunk(0.0)):
        return out(shrunk(_bisect(lambda s: clear(shrunk(s)))))
    kept = shrunk(0.0)
    if clear(kept, body):  # bring the yaw in only as far as needed
        keep = _bisect(lambda f: clear(kept, body + (yaw - body) * f))
        return out(kept, body + (yaw - body) * keep)
    neutral = {"roll": 0.0, "pitch": kept["pitch"], "x": 0.0, "y": 0.0, "z": max(z, 0.0)}
    yaw, neutral["pitch"] = reach_clamp(yaw, neutral["pitch"], body)
    return out(neutral, yaw)


_MOVES = (("pitch",), ("z",), ("roll",), ("x",), ("y",), ("yaw", "body"))
_HEAD = ("roll", "pitch", "yaw", "body", "x", "y", "z")


def tilt_apex(origin: dict, requested: float, goal_clear) -> tuple[float, float]:
    """Fit one roll, borrowing pitch only during an otherwise cramped tilt.

    The clearance table isn't monotone in pitch, especially over a turned
    torso. Prefer a readable tilt close to the eye line. The writer still
    checks the path, including servo lag, on every tick.
    """
    pitch = origin["pitch"]
    best = (origin["roll"], pitch)
    amount = 0.
    for degrees in range(6):
        adjusted = pitch - math.copysign(min(abs(pitch), degrees), pitch)
        for scale in (1., .9, .8, .7, .6, .5, .4, .3, .2, .1):
            roll = origin["roll"] + (requested - origin["roll"]) * scale
            if scale <= amount:
                break
            if goal_clear(dict(origin, roll=roll, pitch=adjusted)):
                best, amount = (roll, adjusted), scale
                break
        if amount >= .8 or adjusted == 0:
            break
    return best


def hold_toward_shell(new: dict, old: dict, gap=None) -> dict:
    """One tick from ``old`` toward ``new`` that keeps the head off the shell, if one exists.

    Keys: roll, pitch, yaw, body (degrees), x, y, z (metres). Each move is tried alone
    from ``old``, since which way is toward the shell depends on the pose (rolling away
    from the turn widens the gap, toward it narrows it). Moves that widen the gap are
    taken; each move that narrows it is taken only if the head stays clear. ``gap`` as
    ``pose_clamp`` (the writer passes its per-tick reading, ``WriterCheck.gap``).
    """
    gap = gap or _pose_gap
    base = gap(old)
    out, narrowing = dict(new), []
    out.update({k: old[k] for k in _HEAD})
    for keys in _MOVES:
        trial = dict(old)
        trial.update({k: new[k] for k in keys})
        if gap(trial) < base:
            narrowing.append(keys)
        else:
            out.update({k: new[k] for k in keys})
    for keys in narrowing:
        trial = dict(out)
        trial.update({k: new[k] for k in keys})
        if _clear_by(gap, trial):
            out = trial
    return out


_NEUTRAL_TOWARD = {  # a move brings the head toward neutral when it shrinks this (old, new) -> bool
    ("pitch",): lambda o, n: abs(n["pitch"]) <= abs(o["pitch"]) + _EPS,  # either way: looking up nears the back rim
    ("z",): lambda o, n: min(n["z"], 0.0) >= min(o["z"], 0.0) - _EPS,  # lifting never hurts
    ("roll",): lambda o, n: abs(n["roll"]) <= abs(o["roll"]) + _EPS,
    ("x",): lambda o, n: abs(n["x"]) <= abs(o["x"]) + _EPS,
    ("y",): lambda o, n: abs(n["y"]) <= abs(o["y"]) + _EPS,
    ("yaw", "body"): lambda o, n: abs(n["yaw"] - n["body"]) <= abs(o["yaw"] - o["body"]) + _EPS,
}


def escape_shell(new: dict, old: dict, gap=None, noise: float = 1e-9) -> dict:
    """One tick from ``old``, already too close to the shell, toward ``new`` that never closes the gap.

    Keys as ``hold_toward_shell``. Each move is tried alone from ``old`` and taken if it
    widens the predicted gap. Where the model reads contact it has no gradient, so there
    a move is taken only if it brings the head toward neutral (less pitch either way, less
    lowering, less roll, shift or turn relative to the body). Anything else holds. If the
    moves taken together would close the gap, only the best single one is taken. ``noise``
    (mm) is how much a move toward neutral may read narrower and still count as not closing
    it: the table's own interpolation wobble (the refined writer passes 0.05).
    """
    gap = gap or _pose_gap
    base = max(gap(old), 0.0)
    out, taken, best = dict(new), [], (base, None)
    out.update({k: old[k] for k in _HEAD})
    for keys in _MOVES:
        trial = dict(old)
        trial.update({k: new[k] for k in keys})
        if all(abs(trial[k] - old[k]) < 1e-12 for k in keys):
            continue
        reading = max(gap(trial), 0.0)
        if reading > base + 1e-9 or (reading >= base - noise and _NEUTRAL_TOWARD[keys](old, trial)):
            taken.append(keys)
            if reading > best[0]:
                best = (reading, keys)
    for keys in taken:
        out.update({k: new[k] for k in keys})
    if taken and max(gap(out), 0.0) < base - noise:
        out.update({k: old[k] for k in _HEAD})
        if best[1] is not None:
            out.update({k: new[k] for k in best[1]})
    return out


# ----- model choice ------------------------------------------------------------------------------

MODELS = ("worst", "refined")
_ACTIVE = "worst"


def use_model(name: str) -> str:
    """Choose the process-wide reach model: "worst" (default) or "refined" (loads and checks its table)."""
    global _ACTIVE
    if name not in MODELS:
        raise ValueError(f"reach model must be one of {MODELS}, not {name!r}")
    if name == "refined":
        refined()  # refuse a missing or mismatched refined table now, before any motion
    _ACTIVE = name
    return name


def active_model() -> str:
    return _ACTIVE


# ----- refined model (opt-in) --------------------------------------------------------------------
#
# The writer keeps a servo model (reachy_servo.ServoModel) of its own commands: yaw relative to the
# body as a physical interval (the one-sided deadband envelope, overshoot and re-seating), the other
# axes as their commanded hull over the command-to-physical delay. ``head_clearance_refined.npz`` is
# in commanded units for pitch, roll, z and x, with the worst-case table's sag sets for them (pitch
# 2-6 deg deeper, z 0.7-3 mm lower, x 0-6 mm back) widened by the recorded data where it shows the
# head higher than commanded (looking up); its yaw axis is the outer edge of the physical yaw
# interval, each node the smallest gap over the table's yaw window back toward the body. Nodes are
# lowered against interpolation as the worst-case table's are (research/measurements/reach_refined.py).

REFINED_PATH = TABLE_PATH.with_name("head_clearance_refined.npz")
_REFINED_SUM = re.compile(r"Refined table checksum \(sha256\):\s*`([0-9a-f]{64})`")


def refined_sha256(readme: Path = TABLE_README) -> str:
    match = _REFINED_SUM.search(readme.read_text(encoding="utf-8"))
    if match is None:
        raise TableMismatch(f"{readme}: no checksum for the refined table")
    return match.group(1)


def verify_refined(path: Path = REFINED_PATH, readme: Path = TABLE_README) -> str:
    """The refined table's SHA-256, or TableMismatch when it differs from the README's (its own line)."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = refined_sha256(readme)
    if digest != expected:
        raise TableMismatch(f"{path.name} has SHA-256 {digest}, but {readme} documents {expected}. "
                            "Regenerate with research/measurements/reach_refined.py table and update the "
                            "README, or restore the documented table. The refined envelope depends on it.")
    return digest


def _roll_points(low: float, high: float, step: float) -> list[float]:
    """Both ends and every table node between (the table interpolates roll linearly between nodes)."""
    inner = [k * step for k in range(math.ceil(low / step + 1e-9), math.floor(high / step - 1e-9) + 1)]
    return sorted({low, high, *inner})


def _spread(low: float, high: float, step: float) -> list[float]:
    """Points from ``high`` down to ``low``, at most ``step`` apart, both ends included."""
    out = [high]
    while out[-1] - step > low + 1e-9:
        out.append(out[-1] - step)
    if out[-1] > low + 1e-9:
        out.append(low)
    return out


class RefinedTable:
    """The refined table, its servo parameters and the box query."""

    def __init__(self, path: Path = REFINED_PATH, readme: Path | None = TABLE_README):
        self.sha256 = verify_refined(path, readme) if readme is not None else None
        self.table = _Table(path, None)
        with np.load(path) as data:
            meta = json.loads(str(data["model_json"]))
        self.meta = meta
        self.params = ServoParams(**meta["servo"])
        self.window = float(meta["yaw_window_deg"])
        self.static_speed = float(meta["static_speed_dps"])
        self.goal_speed = float(meta["goal_speed_dps"])
        self.steps = {k: float(v) for k, v in meta["query_steps"].items()}
        self._static = ServoModel(self.params)
        self.pitch_reach = self._pitch_reach()
        self.pitch_up_reach = self._pitch_up_reach()

    def box_gap(self, box: Box) -> float:
        """Smallest predicted gap (mm) over a box; 0 where any part leaves the table (touching)."""
        ylo, yhi = box.yaw
        roll = box.roll
        flipped = (-roll[1], -roll[0])
        if -ylo > yhi:  # mirror so the outer edge is positive: the model is symmetric, roll flipped
            ylo, yhi, roll, flipped = -yhi, -ylo, flipped, roll
        ymax = max(abs(box.y[0]), abs(box.y[1]))
        if ymax > Y_MAX_MM + _EPS:
            return 0.0
        window = self.window
        # Yaw segments, each (edges, roll): a node covers [edge - window, edge]. A box within one window is
        # one node at its outer edge; a wider one is split, and a wider one across the body's line is cut
        # there and its far side mirrored (roll flipped), so no edge falls below zero.
        if yhi - ylo <= window + _EPS:
            segments = [([yhi], roll)]
        elif ylo >= 0.0:
            segments = [(_spread(ylo + window, yhi, window), roll)]
        else:
            segments = [(_spread(window, yhi, window) if yhi > window else [yhi], roll),
                        (_spread(window, -ylo, window) if -ylo > window else [-ylo], flipped)]
        z = (min(box.z[0], 0.0), min(box.z[1], 0.0))
        rest = (_spread(*box.pitch, self.steps["pitch"]), _spread(*z, self.steps["z"]), _spread(*box.x, self.steps["x"]))
        lo, hi = self.table.lo, self.table.hi
        if (max(max(e) for e, _r in segments) > hi[0] + _EPS or box.pitch[0] < lo[1] - _EPS
                or box.pitch[1] > hi[1] + _EPS or max(abs(roll[0]), abs(roll[1])) > hi[2] + _EPS
                or z[0] < lo[3] - _EPS or box.x[0] < lo[4] - _EPS or box.x[1] > hi[4] + _EPS):
            return 0.0
        blocks = []
        for edges, r in segments:
            axes = (edges, rest[0], _roll_points(*r, self.steps["roll"]), rest[1], rest[2])
            blocks.append(np.array(np.meshgrid(*axes, indexing="ij")).reshape(5, -1).T)
        grid = blocks[0] if len(blocks) == 1 else np.concatenate(blocks)
        if len(grid) == 1:
            best = self.table(*grid[0])
        else:
            best = float(self.table.batch(grid).min())
        return best - Y_MM_PER_MM * ymax

    def static_gap(self, roll: float, pitch: float, yaw: float, body: float = 0.0,
                   x: float = 0.0, y: float = 0.0, z: float = 0.0) -> float:
        v = {"roll": roll, "pitch": pitch, "yaw": yaw, "body": body, "x": x, "y": y, "z": z}
        return self.box_gap(self._static.static_box(v, self.static_speed))

    def static_clear(self, roll, pitch, yaw, body=0.0, x=0.0, y=0.0, z=0.0) -> bool:
        return pitch <= PITCH_DOWN_MAX + _EPS and self.static_gap(roll, pitch, yaw, body, x, y, z) >= CLEARANCE_MM - _EPS

    @functools.lru_cache(maxsize=4096)  # noqa: B019 - one table per process, cached by pitch
    def _reach_yaw(self, pitch: float) -> float:
        if pitch > self.pitch_reach + _EPS:
            return 0.0
        limit = float(self.table.axes[0][-1])

        def clear(rel: float) -> bool:
            return self.static_clear(0.0, pitch, rel)

        if not clear(0.0):
            return 0.0
        low = 0.0
        while low < limit:
            high = min(limit, low + 2.5)
            if not clear(high):
                return low + _bisect(lambda f, a=low, b=high: clear(a + f * (b - a)), steps=10) * (high - low)
            low = high
        return limit

    def reach_yaw(self, pitch: float) -> float:
        return self._reach_yaw(round(float(pitch), 3))

    def _pitch_up_reach(self, top: float = -30.0) -> float:
        """The highest commanded pitch (looking up) clear straight over the body, down to CLAMP's -30."""
        if self.static_clear(0.0, top, 0.0):
            return top
        return _bisect(lambda f: self.static_clear(0.0, f * top, 0.0), steps=16) * top

    def _pitch_reach(self) -> float:
        if self.static_clear(0.0, PITCH_DOWN_MAX, 0.0):
            return PITCH_DOWN_MAX
        if not self.static_clear(0.0, 0.0, 0.0):
            raise ValueError("the refined table leaves no clear level pose")
        return _bisect(lambda f: self.static_clear(0.0, f * PITCH_DOWN_MAX, 0.0), steps=16) * PITCH_DOWN_MAX


@functools.lru_cache(maxsize=1)
def refined() -> RefinedTable:
    """The refined table, loaded and checked once (only when the refined model is used)."""
    return RefinedTable()


class WriterCheck:
    """The writer's shell check. Worst case: stateless, the table as ever. Refined: its servo model.

    ``gap``/``clear`` read a candidate command for this tick (``now``), ``goal_gap`` a goal the
    writer will travel to, ``commit`` records the command sent, ``reset`` forgets the history.
    """

    def __init__(self, model: str | None = None):
        self.model = model or _ACTIVE
        if self.model not in MODELS:
            raise ValueError(f"reach model must be one of {MODELS}, not {self.model!r}")
        self.now = 0.0
        self.table = refined() if self.model == "refined" else None
        self.servo = ServoModel(self.table.params) if self.table is not None else None
        self.last_box: Box | None = None  # the box of the last command sent (refined), for offline checks
        self._last: dict | None = None
        self._last_clear = False

    def gap(self, v: dict) -> float:
        if self.servo is None:
            return worst_clearance(v["roll"], v["pitch"], v["yaw"], v["body"], v["x"], v["y"], v["z"])
        return self.table.box_gap(self.servo.box(v, self.now))

    def clear(self, v: dict) -> bool:
        return _clear_by(self.gap, v)

    def clear_hold(self, v: dict) -> bool:
        """Holding the last command sent: the head's box can only shrink, so it stays as clear as it was.

        (The table reading of a shrinking box can dip a little, as the query points move with it.)
        """
        if self.servo is not None and self._last is not None and self._last_clear \
                and all(abs(v[k] - self._last[k]) <= 1e-12 for k in _HEAD):
            return True
        return self.clear(v)

    def goal_gap(self, v: dict) -> float:
        if self.servo is None:
            return self.gap(v)
        return self.table.box_gap(self.servo.goal_box(v, self.table.goal_speed))

    def goal_clear(self, v: dict) -> bool:
        return _clear_by(self.goal_gap, v)

    def escape_gap(self, v: dict) -> float:
        """The reading an escape from an unclear start is judged by (``escape_shell``).

        Refined: the static reading of the pose (the head at rest there, history aside). A move
        back toward neutral takes the head away from where it is, but this tick's box still holds
        the old pose (the delay span), the yaw's far side, and the yaw re-seating the move itself
        may cause, so judged by it every step reads a little narrower and an escape can hold
        forever at an unclear pose (a replay of 20260927T082525Z did, looking up at -22.6 deg).
        """
        if self.servo is None:
            return self.gap(v)
        return self.table.static_gap(v["roll"], v["pitch"], v["yaw"], v["body"], v["x"], v["y"], v["z"])

    @property
    def escape_noise(self) -> float:
        """How much narrower an escape's move toward neutral may read (mm): none under "worst"; under
        "refined" the static reading wobbles ~0.02 mm with interpolation where its looking-up floor is
        flat, which held an escape at -21 deg looking up. The lifecycle check allows 0.2 mm."""
        return 1e-9 if self.servo is None else 0.05

    def box(self, v: dict) -> Box | None:
        return None if self.servo is None else self.servo.box(v, self.now)

    def commit(self, v: dict, now: float) -> None:
        if self.servo is not None:
            if self.servo.fresh:
                self.servo.reset(v, now)
            self.last_box = self.servo.commit(v, now)
            self._last = {k: v[k] for k in _HEAD}
            self._last_clear = _clear_by(lambda _v: self.table.box_gap(self.last_box), v)

    def reset(self, v: dict | None = None, now: float | None = None) -> None:
        if self.servo is not None:
            self.servo.reset(v, now if now is not None else self.now)
            self._last, self._last_clear = None, False


# The table can limit looking down below PITCH_DOWN_MAX even straight ahead (worst-case sag).
PITCH_REACH = _pitch_reach()
# And looking up above CLAMP's -30 (worst-case rise: the back of the head nears the back rim).
PITCH_UP_REACH = _pitch_up_reach()
