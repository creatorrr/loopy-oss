"""The public Reachy Mini massive motion library as Loopy recorded takes. No robot I/O.

Dataset: binhpham/reachy-mini-massive-motion-library (Apache-2.0, LeRobot v3.0).
Data lives outside git, under ~/loopy-data/external/ (override with
LOOPY_MOTION_LIBRARY). Each episode is a 25 fps, 9-DoF target trajectory
``[x y z roll pitch yaw antenna_right antenna_left body_yaw]`` in metres and
radians, in the SDK's own conventions: the head pose is
``create_head_pose(x, y, z, roll, pitch, yaw, degrees=False)`` (scipy "xyz"),
antennas are ``[right, left]`` joint angles and body_yaw is the base joint.

``episode_to_move`` turns one episode into the SDK recorded-move dict that
``reachy_mini.motion.recorded_move.RecordedMove`` and Loopy's ``MoveTake``
consume. ``emulate_take`` replays the relative offsets through a numpy copy of
the writer's clamp and slew so the whole library can be screened quickly;
``playback_sim.py`` checks that copy against the real ``Motion``.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopy.motion.expression import CLAMP, FIELDS, SLEW  # noqa: E402

DATASET = "binhpham/reachy-mini-massive-motion-library"
DATA_ROOT = Path(os.environ.get(
    "LOOPY_MOTION_LIBRARY", "~/loopy-data/external/reachy-mini-massive-motion-library")).expanduser()
FPS = 25
STATE_NAMES = ("x", "y", "z", "roll", "pitch", "yaw", "antenna_right", "antenna_left", "body_yaw")
LIBRARY_NAME = "massive"  # key in Motion.libraries and MoveSpec.library

# Loopy playback constants mirrored from reachy_moves / reachy_motion (tests pin them).
FADE_S = 0.4
WRITER_DT = 0.02
HEAD_BODY_DEG = 65.0
FIT_PEAK = 0.9
FIT_VEL = 0.7
AUTO_FIT = 0.25
EAR_KNEE_DEG = 60.0   # ear retarget: relative excursions past this are compressed ...
EAR_LIMIT_DEG = 95.0  # ... smoothly toward this, inside Loopy's 110 deg clamp

ANGULAR = ("roll", "pitch", "yaw", "body")
HEAD_ANGULAR = ("roll", "pitch", "yaw")
EARS = ("right", "left")
LINEAR = ("x", "y", "z")
IDX = {f: i for i, f in enumerate(FIELDS)}

# Words that make a clip tool-only for Loopy (mirrors reachy_moves.TOOL_ONLY_EMOTIONS
# and the persona canon: no hostility, no score-keeping, no despair on autopilot).
PERSONA_FLAG = re.compile(
    r"\b(rage|enrag|furious|fury|contempt|disgust|sneer|glar|menac|threat|punch|kick|karate|slap|"
    r"strike|attack|revenge|mock|taunt|scorn|reprimand|scold|go away|dying|death|dead\b|despair|"
    r"miserable|hopeless|sob\b|sobbing|vomit|nause)", re.I)


# --------------------------------------------------------------------------- loading


@dataclass(frozen=True)
class Library:
    root: Path
    states: np.ndarray            # (frames, 9) float64, dataset column order
    starts: np.ndarray            # (episodes,) first row of each episode
    lengths: np.ndarray           # (episodes,) frames per episode
    rows: tuple[dict, ...]        # teacher rows: id, prompt, source, family, idea, recipe
    fps: int = FPS
    _moves: dict = field(default_factory=dict, compare=False, repr=False)

    def __len__(self) -> int:
        return len(self.starts)

    def episode(self, ep: int) -> np.ndarray:
        s = int(self.starts[ep])
        return self.states[s:s + int(self.lengths[ep])]

    def duration(self, ep: int) -> float:
        return (int(self.lengths[ep]) - 1) / self.fps

    def move(self, ep: int, *, mirror: bool = False, retarget: bool = True) -> dict:
        states = self.episode(ep)
        if mirror:
            states = mirror_states(states)
        if retarget:
            states = prepare_states(states)
        return episode_to_move(states, self.fps, self.rows[ep]["prompt"])

    def get(self, name: str):
        """``Motion.libraries`` adapter: ``lib.get("1234")`` or ``lib.get("1234m")`` (mirrored)."""
        from reachy_mini.motion.recorded_move import RecordedMove

        ep, mirror = parse_name(name)
        if not 0 <= ep < len(self):
            raise ValueError(f"episode {name} not in {DATASET}")
        if (ep, mirror) not in self._moves:
            self._moves[(ep, mirror)] = RecordedMove(self.move(ep, mirror=mirror))
        return self._moves[(ep, mirror)]


def parse_name(name: str | int) -> tuple[int, bool]:
    """'1234' -> (1234, False); 'ep1234m' -> (1234, True). A trailing m asks for the mirror."""
    text = str(name).removeprefix("ep")
    return int(text.removesuffix("m")), text.endswith("m")


def load_library(root: Path = DATA_ROOT) -> Library:
    """Read the parquet shards and teacher rows; checks the LeRobot bookkeeping."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(root)
    files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet shards under {root / 'data'}; see README for the download")
    tab = pa.concat_tables(pq.read_table(f, columns=["observation.state", "episode_index", "frame_index"])
                           for f in files)
    states = np.asarray(tab.column("observation.state").combine_chunks().flatten(),
                        dtype=np.float64).reshape(-1, 9)
    ep = tab.column("episode_index").to_numpy()
    frame = tab.column("frame_index").to_numpy()
    if np.any(np.diff(ep) < 0):
        raise ValueError("episode_index is not sorted")
    starts = np.r_[0, np.flatnonzero(np.diff(ep)) + 1]
    if not np.array_equal(ep[starts], np.arange(len(starts))):
        raise ValueError("episode_index is not contiguous from 0")
    if np.any(frame[starts] != 0):
        raise ValueError("an episode does not start at frame 0")
    lengths = np.diff(np.r_[starts, len(ep)])
    meta = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet", columns=["episode_index", "length"])
    if not np.array_equal(meta.column("length").to_numpy(), lengths):
        raise ValueError("episode lengths disagree with meta/episodes")
    with open(root / "meta/teacher_rows.jsonl", encoding="utf-8") as fh:
        rows = tuple(json.loads(line) for line in fh if line.strip())
    if [r["episode_index"] for r in rows] != list(range(len(starts))):
        raise ValueError("teacher_rows.jsonl is not one row per episode in order")
    if not np.isfinite(states).all():
        raise ValueError("non-finite state values")
    return Library(root, states, starts, lengths, rows)


# --------------------------------------------------------------------------- conversion


def heads_from_states(states: np.ndarray) -> np.ndarray:
    """(n, 4, 4) head poses, identical to SDK create_head_pose(..., degrees=False)."""
    states = np.asarray(states, dtype=np.float64)
    heads = np.tile(np.eye(4), (len(states), 1, 1))
    heads[:, :3, :3] = Rotation.from_euler("xyz", states[:, 3:6]).as_matrix()
    heads[:, :3, 3] = states[:, :3]
    return heads


def episode_to_move(states: np.ndarray, fps: float = FPS, description: str = "") -> dict:
    """One episode -> SDK recorded-move dict (``RecordedMove`` / ``MoveTake`` input).

    Units stay SI: head translation in metres, rotations in the 4x4 matrix,
    antennas ``[right, left]`` and body_yaw in radians. No sign flips, no
    baseline removal: ``MoveTake`` plays offsets relative to the first frame.
    """
    states = np.asarray(states, dtype=np.float64)
    if states.ndim != 2 or states.shape[1] != 9 or len(states) < 2:
        raise ValueError("states must be (frames >= 2, 9)")
    if not np.isfinite(states).all():
        raise ValueError("states must be finite")
    heads = heads_from_states(states)
    return {
        "description": description,
        "time": [i / fps for i in range(len(states))],
        "set_target_data": [
            {"head": heads[i].tolist(),
             "antennas": [float(states[i, 6]), float(states[i, 7])],
             "body_yaw": float(states[i, 8])}
            for i in range(len(states))
        ],
    }


def soft_limit_ears(states: np.ndarray, knee_deg: float = EAR_KNEE_DEG,
                    limit_deg: float = EAR_LIMIT_DEG) -> np.ndarray:
    """Compress ear excursions (relative to frame 0) past ``knee_deg`` smoothly toward ``limit_deg``.

    The library droops ears 150-200 degrees; Loopy clamps them at 110. A soft
    knee keeps the droop's timing and keeps the head at full scale, where one
    MoveSpec.scale for every channel would shrink the head to fit the ears.
    """
    out = np.array(states, dtype=np.float64, copy=True)
    rel = np.degrees(out[:, 6:8] - out[0, 6:8])
    mag = np.abs(rel)
    span = limit_deg - knee_deg
    squeezed = np.where(mag > knee_deg, knee_deg + span * np.tanh((mag - knee_deg) / span), mag)
    out[:, 6:8] = out[0, 6:8] + np.radians(np.sign(rel) * squeezed)
    return out


def prepare_states(states: np.ndarray) -> np.ndarray:
    """The playback retarget: ears soft-limited, everything else untouched."""
    return soft_limit_ears(states)


def mirror_states(states: np.ndarray) -> np.ndarray:
    """Left-right mirror: negate roll, yaw, body and y; swap the ears (their signs are mirrored)."""
    out = np.array(states, dtype=np.float64, copy=True)
    out[:, [1, 3, 5, 8]] *= -1
    out[:, 6], out[:, 7] = -states[:, 7], -states[:, 6]
    return out


def query_side(query: str) -> tuple[int, str] | None:
    """(+1 left / -1 right, axis) when a request names exactly one side; axis is roll for tilts."""
    words = set(re.findall(r"[a-z]+", query.lower()))
    left, right = "left" in words, "right" in words
    if left == right:
        return None
    return (1 if left else -1), ("roll" if words & {"tilt", "tilts", "tilted", "tilting", "cock", "cocked"}
                                 else "yaw")


def clip_side(states: np.ndarray, axis: str) -> int:
    """Dominant side of a clip: +1 left, -1 right, 0 none. Roll + tilts right; yaw + turns left."""
    rel = relative_offsets(states)[:, IDX[axis]]
    hi, lo = rel.max(), -rel.min()
    if max(hi, lo) < 3.0:
        return 0
    side = 1 if hi >= lo else -1
    return -side if axis == "roll" else side


def orient_for_query(states: np.ndarray, query: str) -> tuple[np.ndarray, bool]:
    """Mirror a clip whose dominant side contradicts the side the request names."""
    want = query_side(query)
    if want is None:
        return states, False
    side = clip_side(states, want[1])
    if side and side != want[0]:
        return mirror_states(states), True
    return states, False


def relative_offsets(states: np.ndarray) -> np.ndarray:
    """(n, 9) Loopy Offsets (FIELDS order, degrees / metres) relative to frame 0.

    Same maths as reachy_moves._relative: rotation relative to the first head
    orientation as xyz Euler degrees, translation minus the first position,
    ears and body minus their first values.
    """
    states = np.asarray(states, dtype=np.float64)
    rot = Rotation.from_euler("xyz", states[:, 3:6])
    rpy = (rot[0].inv() * rot).as_euler("xyz", degrees=True)
    body = np.degrees(states[:, 8] - states[0, 8])
    ears = np.degrees(states[:, 6:8] - states[0, 6:8])
    pos = states[:, :3] - states[0, :3]
    return np.column_stack([rpy, body, ears, pos])


# --------------------------------------------------------------------------- screening


def fit_factors(rel: np.ndarray, fps: float = FPS) -> dict:
    """Loopy's analyze_move fit, plus an amplitude-only scale.

    ``fit`` is reachy_moves.analyze_move's number (0.9 * clamp / peak and
    0.7 * slew / velocity, min over all fields). ``scale`` shrinks the head
    and body rotation until every peak is within 0.9 of its clamp. Ears are
    retargeted by ``soft_limit_ears`` instead, and head translation is left
    to the clamp (a few millimetres of drift coupled to the rotations;
    scaling the whole gesture for it would flatten the clip).
    """
    peaks = np.abs(rel).max(axis=0)
    vels = np.abs(np.diff(rel, axis=0)).max(axis=0) * fps
    clamp = np.array([CLAMP[f] for f in FIELDS])
    slew = np.array([SLEW[f] for f in FIELDS])
    with np.errstate(divide="ignore"):
        peak_fit = np.where(peaks > 1e-9, FIT_PEAK * clamp / peaks, np.inf)
        vel_fit = np.where(vels > 1e-9, FIT_VEL * slew / vels, np.inf)
    fit = float(min(1.0, peak_fit.min(), vel_fit.min()))
    scale = float(min(1.0, peak_fit[[IDX[f] for f in ANGULAR]].min()))
    return {"fit": fit, "scale": scale, "peaks": peaks, "vels": vels}


def envelope(elapsed: np.ndarray, wall: float) -> np.ndarray:
    """MoveTake._envelope for a held (non-dance) take: cosine fade-in, then hold."""
    fade = FADE_S if wall >= 2 * FADE_S else wall / 2
    u = np.clip(elapsed / fade, 0.0, 1.0) if fade > 0 else np.ones_like(elapsed)
    w = 0.5 - 0.5 * np.cos(np.pi * u)
    return np.where(elapsed <= 0, 0.0, w)


def emulate_take(rel: np.ndarray, fps: float = FPS, *, origin: np.ndarray | None = None,
                 k: float = 1.0, speed: float = 1.0, tail_s: float = 1.0) -> dict:
    """Numpy copy of MoveTake + Motion.step (clamp, slew, head-body coupling) at 50 Hz.

    Returns the ideal target (origin + k * weight * offsets, unclamped) and the
    commanded pose the writer would send, both (ticks, 9) in FIELDS order.
    After the clip the final frame is held (Loopy hands off to hold_offsets).
    """
    n = len(rel)
    move_dur = (n - 1) / fps
    wall = move_dur / speed
    ticks = int(math.ceil((wall + tail_s) / WRITER_DT)) + 1
    elapsed = np.arange(ticks) * WRITER_DT
    t_rel = np.minimum(elapsed * speed, move_dur)
    frame_t = np.arange(n) / fps
    sampled = np.column_stack([np.interp(t_rel, frame_t, rel[:, j]) for j in range(9)])
    w = envelope(elapsed, wall)
    base = np.zeros(9) if origin is None else np.asarray(origin, dtype=float)
    ideal = base + k * w[:, None] * sampled
    clamp = np.array([CLAMP[f] for f in FIELDS])
    step = np.array([SLEW[f] for f in FIELDS]) * WRITER_DT
    goal = np.clip(ideal, -clamp, clamp)
    played = np.empty_like(goal)
    pose = base.copy()
    for i in range(ticks):
        pose = pose + np.clip(goal[i] - pose, -step, step)
        yaw = pose[IDX["yaw"]]
        pose[IDX["body"]] = min(max(pose[IDX["body"]], yaw - HEAD_BODY_DEG), yaw + HEAD_BODY_DEG)
        played[i] = pose
    return {"t": elapsed, "ideal": ideal, "played": played, "wall_s": wall}


def distortion(result: dict) -> dict:
    """Max |commanded - ideal| per field and the worst head/ear/body/translation errors."""
    err = np.abs(result["played"] - result["ideal"]).max(axis=0)
    by = dict(zip(FIELDS, err.tolist(), strict=True))
    return {"per_field": by,
            "head_deg": max(by[f] for f in HEAD_ANGULAR),
            "ears_deg": max(by[f] for f in EARS),
            "body_deg": by["body"],
            "xyz_mm": 1000 * max(by[f] for f in LINEAR)}


@dataclass(frozen=True)
class Screen:
    """Thresholds for the usable-fraction estimate (documented in README)."""
    min_head_deg: float = 4.0        # below this on every head axis ...
    min_ears_deg: float = 15.0       # ... and ears ...
    min_body_deg: float = 4.0        # ... and body: near-empty
    max_duration_s: float = 8.0      # conversational expressions; longer ones are stories
    material_head_deg: float = 6.0   # writer bends the head path by more than this (max over the take)
    material_ears_deg: float = 30.0
    material_body_deg: float = 6.0
    min_scale: float = 0.5           # a fitted take keeps at least half the authored amplitude ...
    min_speed: float = 0.5           # ... at no less than half the authored speed
    speed_step: float = 0.05


DEFAULT_SCREEN = Screen()


def material(d: dict, screen: Screen = DEFAULT_SCREEN) -> bool:
    """Would the writer's clamp/slew change this take visibly? Translation is reported, not judged."""
    return (d["head_deg"] > screen.material_head_deg or d["ears_deg"] > screen.material_ears_deg
            or d["body_deg"] > screen.material_body_deg)


def fit_take(rel: np.ndarray, fps: float = FPS, screen: Screen = DEFAULT_SCREEN, *,
             origin: np.ndarray | None = None) -> dict:
    """Largest scale (amplitude fit) and speed (clock) at which the writer no longer bends the take.

    Scale comes from the clamp headroom; speed is searched downward from 1 in
    ``speed_step`` steps with the writer emulation, because the slew limit, not
    the clamp, is what bends most of this library.
    """
    scale = fit_factors(rel, fps)["scale"]
    speed = 1.0
    while True:
        d = distortion(emulate_take(rel, fps, origin=origin, k=scale, speed=speed))
        ok = not material(d, screen)
        if ok or speed - screen.speed_step < screen.min_speed - 1e-9:
            break
        speed = round(speed - screen.speed_step, 4)
    return {"scale": scale, "speed": speed, "distortion": d,
            "fits": bool(ok and scale >= screen.min_scale)}


def fade_loss(rel: np.ndarray, fps: float = FPS) -> float:
    """Head degrees the 0.4 s MoveTake fade-in hides from the clip's opening."""
    t = np.arange(len(rel)) / fps
    w = envelope(t, t[-1])
    head = rel[:, [IDX[f] for f in HEAD_ANGULAR]]
    return float(np.abs(head * (1 - w)[:, None]).max())


def profile_episode(states: np.ndarray, fps: float = FPS, screen: Screen = DEFAULT_SCREEN) -> dict:
    """Authored ranges and raw playback use the clip as published; the fit uses the retarget."""
    rel = relative_offsets(states)
    fits = fit_factors(rel, fps)
    raw = distortion(emulate_take(rel, fps))
    fitted = fit_take(relative_offsets(prepare_states(states)), fps, screen)
    peaks = dict(zip(FIELDS, fits["peaks"].tolist(), strict=True))
    ranges = {f: (float(rel[:, IDX[f]].min()), float(rel[:, IDX[f]].max())) for f in FIELDS}
    head_peak = max(peaks[f] for f in HEAD_ANGULAR)
    ears_peak = max(peaks[f] for f in EARS)
    near_empty = (head_peak < screen.min_head_deg and ears_peak < screen.min_ears_deg
                  and peaks["body"] < screen.min_body_deg)
    return {
        "duration": (len(states) - 1) / fps,
        "ranges": ranges,
        "peaks": peaks,
        "vels": dict(zip(FIELDS, fits["vels"].tolist(), strict=True)),
        "end": dict(zip(FIELDS, rel[-1].tolist(), strict=True)),
        "fit": fits["fit"], "scale": fitted["scale"], "speed": fitted["speed"],
        "raw_distortion": raw,
        "fitted_distortion": fitted["distortion"],
        "fade_loss": fade_loss(rel, fps),
        "ears_retargeted": bool(ears_peak > EAR_KNEE_DEG),
        "near_empty": bool(near_empty),
        "material_raw": material(raw, screen),
        "fits": fitted["fits"],
        "long": bool((len(states) - 1) / fps > screen.max_duration_s),
    }


def swings(x: np.ndarray, amp: float) -> int:
    """Number of direction reversals whose swing is at least ``amp`` (hysteresis peak count)."""
    count, direction, ref = 0, 0, x[0]
    for v in x[1:]:
        if direction >= 0 and v <= ref - amp:
            count += direction > 0
            direction, ref = -1, v
        elif direction <= 0 and v >= ref + amp:
            count += direction < 0
            direction, ref = 1, v
        elif (direction > 0 and v > ref) or (direction < 0 and v < ref):
            ref = v
    return count


def describe(rel: np.ndarray, fps: float = FPS) -> str:
    """Plain-words motion descriptor from the relative trajectory (SDK frame: +pitch down,
    +yaw left, +roll tilts right; ears swinging right-negative/left-positive fold back)."""
    p, y, r = rel[:, IDX["pitch"]], rel[:, IDX["yaw"]], rel[:, IDX["roll"]]
    right, left = rel[:, IDX["right"]], rel[:, IDX["left"]]
    back = (left - right) / 2
    z = rel[:, IDX["z"]] * 1000
    body = rel[:, IDX["body"]]
    speed = float(np.abs(np.diff(rel[:, :3], axis=0)).max() * fps)
    dur = (len(rel) - 1) / fps
    # Thresholds keep each phrase to roughly the top quarter of the library or less,
    # so a phrase carries information (see README, "Motion descriptor").
    words = []
    nods = swings(p, 4)
    if nods >= 2 and np.ptp(p) >= 6 and np.ptp(p) >= 1.5 * max(np.ptp(y), np.ptp(r)):
        words.append("nods" + (" several times" if nods >= 4 else ""))
    if swings(y, 5) >= 3 and np.ptp(y) >= 10 and np.ptp(y) >= 1.5 * np.ptp(p):
        words.append("shakes head side to side")
    if -p.min() >= 12 and -p.min() >= p.max():
        words.append("looks up")
    elif p.max() >= 12:
        words.append("looks down" if p.max() < 30 else "head drops low")
    if y.max() >= 15 and y.min() <= -15:
        words.append("looks left and right")
    elif y.max() >= 15:
        words.append("turns to the left")
    elif y.min() <= -15:
        words.append("turns to the right")
    if r.max() >= 8 and r.max() >= -r.min():
        words.append("tilts head to the right")
    elif r.min() <= -8:
        words.append("tilts head to the left")
    if swings(r, 6) + swings(y, 6) >= 4:
        words.append("wiggles")
    if swings(z, 4) >= 4:
        words.append("bounces")
    elif z.max() >= 10:
        words.append("rises tall")
    elif z.min() <= -10:
        words.append("sinks low")
    if abs(body).max() >= 15:
        words.append("body turns " + ("left" if body[np.argmax(abs(body))] > 0 else "right"))
    if back.max() >= 70:
        words.append("ears droop far back")
    elif back.max() >= 35:
        words.append("ears fold back")
    if back.min() <= -25:
        words.append("ears perk up")
    if swings(right, 20) >= 3 or swings(left, 20) >= 3:
        words.append("ears flick")
    elif abs((left + right) / 2).max() >= 25:
        words.append("one ear cocked")
    if speed >= 250:
        words.append("sudden fast moves")
    elif speed <= 72:
        words.append("slow gentle moves")
    words.append("brief" if dur < 3 else "long" if dur > 7 else "")
    text = ", ".join(w for w in words if w)
    return f"Motion: {text}." if text else "Motion: nearly still."


def persona_flag(row: dict) -> bool:
    return bool(PERSONA_FLAG.search(f"{row.get('prompt', '')} {row.get('idea', '')}"))


def usable(profile: dict, row: dict) -> bool:
    """Library-wide usable: moves, fits Loopy after bounded scaling/slowing, short, persona-safe."""
    return (not profile["near_empty"] and profile["fits"]
            and not profile["long"] and not persona_flag(row))


def take_spec(ep: int, profile: dict):
    """MoveSpec that plays this episode inside CLAMP/SLEW without the writer bending it."""
    from loopy.motion.moves import MoveSpec

    return MoveSpec(LIBRARY_NAME, str(ep), scale=round(profile["scale"], 3),
                    speed=round(profile["speed"], 3), keep_gaze=True, auto=False)
