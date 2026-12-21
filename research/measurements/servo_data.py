"""Recorded commands and telemetry, re-timed and scored against the mesh, for the servo model fit.

Every 2026-09-27 session under ~/loopy-data/sessions with targets.jsonl (the writer's
set_target calls) and robot_state.jsonl (daemon telemetry) and at least 20 awake samples.

Timing. Telemetry rows carry the monotonic time the request *started*. A read can take up to
1.6 s (TCP retries), and the pose is sampled near its end, so that time can be a second early.
Each sample is re-timed from the daemon's own stamp (``value.timestamp``): the daemon clock
drifts against the laptop by ~40 ppm, so its offset is taken per sample from the fast reads
within 30 s (90th percentile of request start minus stamp), plus 15 ms.

Samples are scored with the raw-mesh model (head_reach.MeshClearance) and flagged:
- ``contact``: measured gap <= 1.5 mm (contact reads 0-1.1 mm);
- ``post``: within POST_CONTACT_S after a contact, when the shell may have displaced the head;
- ``seat``: commanded z below -12.5 mm, the lifecycle seat and the old wake hold.
The fit uses none of these; the replay reports all of them.
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SESSIONS = Path.home() / "loopy-data" / "sessions"
DAY = "20260927T"
POST_CONTACT_S = 3.0
CONTACT_MM = 1.5
SEAT_Z_MM = -12.5
AWAKE_Z_MM = -25.0      # measured z below this is the head down in its seat
DELAY_MIN_S = 0.10      # telemetry at t reflects a command sent between DELAY_MAX_S and DELAY_MIN_S before it
DELAY_MAX_S = 0.35      # (0.16-0.30 s best fit per session and axis; the axes share it, within ~0.05 s)
CACHE_VERSION = 1


def _rows(path: Path) -> list[dict]:
    out = []
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def retime(t: np.ndarray, stamp: np.ndarray, window: float = 60.0) -> np.ndarray:
    """Monotonic sample times from daemon stamps: request start <= stamp + offset; fast reads set it."""
    diff = t - stamp
    off = np.empty_like(t)
    order = np.argsort(t)
    ts = t[order]
    for i, ti in enumerate(t):
        a, b = np.searchsorted(ts, ti - window / 2), np.searchsorted(ts, ti + window / 2)
        off[i] = np.percentile(diff[order[a:b]], 90)
    return stamp + off + 0.015


def load_raw(session: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Commands (t, roll, pitch, yaw, body, x, y, z; deg and mm, world frame) and awake measured samples."""
    targets = _rows(session / "targets.jsonl")
    states = _rows(session / "robot_state.jsonl")
    if not targets or not states:
        return None
    t = np.array([r["t"] for r in targets], float)
    head = np.array([r["head"] for r in targets], float)
    euler = Rotation.from_matrix(head[:, :3, :3]).as_euler("xyz", degrees=True)
    body = np.degrees([float(r.get("body_yaw") or 0.0) for r in targets])
    cmd = np.column_stack([t, euler, body, head[:, 0, 3] * 1000, head[:, 1, 3] * 1000, head[:, 2, 3] * 1000])
    cmd = cmd[np.argsort(cmd[:, 0], kind="stable")]
    meas, start, stamp = [], [], []
    for r in states:
        v = r.get("value") or {}
        h = v.get("head_pose")
        if r.get("error") or not isinstance(h, dict) or not v.get("timestamp"):
            continue
        start.append(r["t"])
        stamp.append(datetime.fromisoformat(v["timestamp"].replace("Z", "+00:00")).timestamp())
        meas.append([0.0, math.degrees(h["roll"]), math.degrees(h["pitch"]), math.degrees(h["yaw"]),
                     math.degrees(v.get("body_yaw") or 0.0), h["x"] * 1000, h["y"] * 1000, h["z"] * 1000])
    if len(meas) < 20:
        return None
    meas = np.array(meas)
    meas[:, 0] = retime(np.array(start), np.array(stamp))
    meas = meas[np.argsort(meas[:, 0], kind="stable")]
    keep = np.concatenate([[True], np.diff(meas[:, 0]) > 1e-4])  # the same daemon sample read twice
    meas = meas[keep]
    awake = (meas[:, 7] > AWAKE_Z_MM) & (meas[:, 0] > cmd[0, 0]) & (meas[:, 0] < cmd[-1, 0] + 1.0)
    if awake.sum() < 20:
        return None
    return cmd, meas[awake]


def body_frame(a: np.ndarray) -> dict[str, np.ndarray]:
    """(t, roll, pitch, yaw, body, x, y, z) rows as named relative axes: yaw - body; x, y in the body frame."""
    b = np.radians(a[:, 4])
    x, y = a[:, 5], a[:, 6]
    return {"t": a[:, 0], "yaw": a[:, 3] - a[:, 4], "pitch": a[:, 2], "roll": a[:, 1], "z": a[:, 7],
            "x": x * np.cos(b) + y * np.sin(b), "y": -x * np.sin(b) + y * np.cos(b), "body": a[:, 4],
            "world_yaw": a[:, 3], "world_x": x, "world_y": y}


def _gaps(rows: np.ndarray) -> list[float]:
    import head_reach as hr
    return [hr._model(hr.pose(x=r[5], y=r[6], z=r[7], roll=r[1], pitch=r[2], yaw=r[3]), math.radians(r[4])) * 1000
            for r in rows]


def build(jobs: int = 30, cache: Path | None = None, refresh: bool = False) -> dict:
    """{session: (cmd, meas, gap)} for every usable session of the day; cached (~25 s on 30 processes)."""
    import head_reach as hr
    cache = cache or hr.CACHE / f"servo-dataset-v{CACHE_VERSION}.npz"
    if cache.exists() and not refresh:
        with np.load(cache) as data:
            names = sorted({k.split("|")[0] for k in data.files})
            return {n: (data[f"{n}|cmd"], data[f"{n}|meas"], data[f"{n}|gap"]) for n in names}
    raw = {}
    for session in sorted(SESSIONS.glob(f"{DAY}*")):
        if session.is_dir():
            loaded = load_raw(session)
            if loaded is not None:
                raw[session.name] = loaded
    order = [(n, i) for n, (_c, m) in raw.items() for i in range(len(m))]
    rows = np.array([raw[n][1][i] for n, i in order])
    chunks = [rows[i:i + 200] for i in range(0, len(rows), 200)]
    with Pool(jobs, initializer=hr._init, initargs=(hr.mjcf(),)) as pool:
        gaps = np.concatenate([np.array(g) for g in pool.map(_gaps, chunks)])
    out, k = {}, 0
    for n, (c, m) in raw.items():
        out[n] = (c, m, gaps[k:k + len(m)])
        k += len(m)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **{f"{n}|{part}": arr for n, v in out.items()
                                  for part, arr in zip(("cmd", "meas", "gap"), v, strict=True)})
    return out


class Session:
    """One recorded session: commands, measured samples, their mesh gap and flags."""

    def __init__(self, name: str, cmd: np.ndarray, meas: np.ndarray, gap: np.ndarray):
        self.name, self.cmd_raw, self.meas_raw, self.gap = name, cmd, meas, gap
        self.c, self.m = body_frame(cmd), body_frame(meas)
        self.contact = gap <= CONTACT_MM
        tc = self.m["t"][self.contact]
        post = np.zeros(len(gap), bool)
        if len(tc):
            j = np.searchsorted(tc, self.m["t"], side="right") - 1
            post = (j >= 0) & (self.m["t"] - tc[np.clip(j, 0, None)] <= POST_CONTACT_S) & ~self.contact
        self.post = post
        self.seat = np.interp(self.m["t"] - DELAY_MIN_S, self.c["t"], self.c["z"]) < SEAT_Z_MM
        self.use = ~self.contact & ~self.post & ~self.seat
        self.tick = np.clip(np.searchsorted(self.c["t"], self.m["t"] - DELAY_MIN_S, side="right") - 1,
                            0, len(self.c["t"]) - 1)
        # The commands each sample may reflect: every tick sent DELAY_MAX_S..DELAY_MIN_S before it.
        self.first = np.clip(np.searchsorted(self.c["t"], self.m["t"] - DELAY_MAX_S, side="left"), 0, self.tick)

    @property
    def short(self) -> str:
        return self.name[9:15] + self.name[16:].split("-", 1)[-1][:0]

    def pose(self, i: int) -> dict:
        """Command ``i`` as a writer pose dict (degrees, metres, world frame)."""
        r = self.cmd_raw[i]
        return {"roll": r[1], "pitch": r[2], "yaw": r[3], "body": r[4], "x": r[5] / 1000, "y": r[6] / 1000,
                "z": r[7] / 1000}


def sessions(names=None, exclude=("153042Z",), **kw) -> list[Session]:
    data = build(**kw)
    out = []
    for n, (c, m, g) in sorted(data.items()):
        if names is not None and n not in names:
            continue
        if any(e in n for e in exclude):
            continue
        out.append(Session(n, c, m, g))
    return out


def regimes(s: Session, window: float = 0.8, reversal_s: float = 1.2, reversal_deg: float = 2.0) -> dict:
    """Per measured sample: 'hold', 'transition', and whether it follows a yaw reversal."""
    t, yaw = s.c["t"], s.c["yaw"]
    axes = [s.c[a] for a in ("yaw", "pitch", "roll", "z", "x", "y")]
    hold = np.zeros(len(s.m["t"]), bool)
    for k, tk in enumerate(s.m["t"] - DELAY_MIN_S):
        a, b = np.searchsorted(t, tk - window), np.searchsorted(t, tk, side="right")
        hold[k] = b - a >= 5 and all(np.ptp(v[a:b]) <= 0.3 for v in axes)
    # yaw turning points: a run of >= reversal_deg one way, then the other way
    turns, run_start, direction = [], yaw[0], 0
    for i in range(1, len(yaw)):
        d = yaw[i] - yaw[i - 1]
        if abs(d) < 1e-3:
            continue
        sign = 1 if d > 0 else -1
        if direction and sign != direction:
            if abs(yaw[i - 1] - run_start) >= reversal_deg:
                turns.append(t[i - 1])
            run_start = yaw[i - 1]
        elif not direction:
            run_start = yaw[i - 1]
        direction = sign
    turns = np.array(turns)
    rev = np.zeros(len(s.m["t"]), bool)
    if len(turns):
        j = np.searchsorted(turns, s.m["t"] - DELAY_MIN_S, side="right") - 1
        rev = (j >= 0) & (s.m["t"] - DELAY_MIN_S - turns[np.clip(j, 0, None)] <= reversal_s)
    return {"hold": hold, "transition": ~hold, "reversal": rev}


def replay_boxes(s: Session, params) -> list:
    """The ServoModel's box after each command (the writer's view), indexed like the commands."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from loopy.motion.servo import ServoModel

    model = ServoModel(params)
    boxes = []
    for i in range(len(s.c["t"])):
        v = s.pose(i)
        if i == 0:
            model.reset(v, s.c["t"][i])
            boxes.append(model.commit(v, s.c["t"][i]))
        else:
            boxes.append(model.commit(v, s.c["t"][i]))
    return boxes


def _union(values: np.ndarray, s: Session, low: bool) -> np.ndarray:
    """Per sample, the lowest (or highest) value over the ticks it may reflect (DELAY_MAX_S..DELAY_MIN_S before)."""
    out = np.empty(len(s.tick))
    for k, (a, b) in enumerate(zip(s.first, s.tick, strict=True)):
        seg = values[a:b + 1]
        out[k] = seg.min() if low else seg.max()
    return out


def yaw_residuals(s: Session, boxes: list) -> dict:
    """Measured yaw vs the boxes of the ticks it may reflect: outward (away from the body) and inward excess.

    The axes share the command-to-physical delay, so a sample is inside when some single tick's box
    holds it; for yaw alone that is the span of those boxes.
    """
    lo = _union(np.array([b.yaw[0] for b in boxes]), s, True)
    hi = _union(np.array([b.yaw[1] for b in boxes]), s, False)
    y = s.m["yaw"]
    above, below = np.maximum(y - hi, 0.0), np.maximum(lo - y, 0.0)
    outward = np.where(y > 0, above, 0.0) + np.where(y < 0, below, 0.0)
    inward = np.where(y <= 0, above, 0.0) + np.where(y >= 0, below, 0.0)
    u = s.c["yaw"][s.tick]
    reach_side = np.where(u >= 0, hi - u, u - lo)  # how far past the command the box reaches, outward
    return {"lo": lo, "hi": hi, "outward": outward, "inward": inward, "allowance": reach_side}


def axis_hull(s: Session, boxes: list, axis: str) -> tuple[np.ndarray, np.ndarray]:
    """Per sample, the span of an axis's commanded interval over the ticks it may reflect."""
    return (_union(np.array([getattr(b, axis)[0] for b in boxes]), s, True),
            _union(np.array([getattr(b, axis)[1] for b in boxes]), s, False))


def jobs() -> int:
    return max(1, (os.cpu_count() or 2) - 2)
