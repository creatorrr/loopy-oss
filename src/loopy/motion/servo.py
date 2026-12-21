"""Where the head physically is, from the writer's own commands: a servo model. No robot I/O.

The Stewart motors are P-only position loops (PID 300, 0, 0). Friction turns that into a
deadband: a motor stops wherever its error falls inside it. In head terms, from the recorded
sessions of 2026-09-27 (research/measurements/reach-refined-2026-09-28.md):

- **Yaw relative to the body** stays within ``band`` of the command and, left alone, only
  moves when the command pushes it, so it stops short in the direction it travelled. A move
  can carry it past the command by up to ``overshoot`` (more the faster the run was, plus the
  fitted ``tail``, never past ``band``), and friction then holds it there. Motion on the other axes
  (pitch, roll, z, x) re-seats it anywhere in its deadband, in proportion to that motion (even slow
  motion: a pitch move at ~12 deg/s left the head 5 deg past its yaw command on 2026-09-27).
- The physical pose follows the command 0.1-0.35 s late, all axes together (0.18-0.22 s for
  yaw, pitch and body alike in the auditions). Every command's box is checked when it is sent,
  so the head, at some recent command's pose, is inside a box that read clear. Each box spans
  the last ``window_s`` of each axis, for the small spread between the axes' delays.

``ServoModel`` keeps a one-sided play envelope on the commanded yaw relative to the body, and
the recent commands of the other axes. ``box`` is the set of physical poses the head may be
in once a candidate command is committed: yaw as a physical interval, the other axes as
commanded intervals (their sag and spread is in the refined table, reachy_reach). The model
starts, and restarts on ``reset``, with no history: the full deadband either side.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ServoParams:
    band: float = 7.7               # yaw deadband either side of the command (deg); never exceeded
    relax: float = 0.2              # deg of yaw re-seating per deg (pitch, roll) or mm (z; x half) of other motion
    relax_speed: float = 0.0        # other motion counts only this fast (deg/s, mm/s; x at half weight)
    overshoot0: float = 1.0         # past the command at rest (deg)
    overshoot_per_dps: float = 0.03  # extra past the command per deg/s of the run's peak speed
    overshoot_max: float = 4.5
    window_s: float = 0.05          # spread of the delay between axes: the box spans each axis over this
    tail: float = 2.1               # added to the overshoot: the residual tail past it (deg)

    def reseat(self, r: tuple, r0: tuple, dt: float | None) -> float:
        """Yaw re-seating (deg) from other-axis motion between two commands ``dt`` apart (None: one move)."""
        total = 0.0
        for i, weight in ((1, 1.0), (2, 1.0), (3, 1.0), (4, 0.5)):
            d = abs(r[i] - r0[i]) * weight
            if dt is None or d > self.relax_speed * dt:
                total += d
        return self.relax * total

    def overshoot(self, speed: float) -> float:
        return min(self.overshoot_max, self.overshoot0 + self.overshoot_per_dps * speed) + self.tail


@dataclass(frozen=True, slots=True)
class Box:
    """Physical yaw relative to the body (deg) and the commanded hulls of the rest (deg; mm, body frame)."""
    yaw: tuple[float, float]
    pitch: tuple[float, float]
    roll: tuple[float, float]
    z: tuple[float, float]
    x: tuple[float, float]
    y: tuple[float, float]


def rel(v: dict) -> tuple[float, float, float, float, float, float]:
    """(yaw - body, pitch, roll, z mm, x mm, y mm) with x, y in the body frame. ``v`` in degrees and metres."""
    b = math.radians(v["body"])
    x, y = v["x"] * 1000.0, v["y"] * 1000.0
    return (v["yaw"] - v["body"], v["pitch"], v["roll"], v["z"] * 1000.0,
            x * math.cos(b) + y * math.sin(b), -x * math.sin(b) + y * math.cos(b))


_TINY = 1e-3  # deg per tick that counts as moving


class ServoModel:
    """One-sided yaw play envelope and a short command history; ``box`` never mutates, ``commit`` does."""

    def __init__(self, params: ServoParams | None = None):
        self.params = params or ServoParams()
        self._history: deque = deque()  # (t, yaw_lo, yaw_hi, pitch, roll, z, x, y)
        self._last: tuple | None = None  # (t, rel pose)
        self.lo = self.hi = 0.0
        self.up_peak = self.down_peak = 0.0

    def reset(self, v: dict | None = None, now: float | None = None) -> None:
        """No history: the head may be anywhere in the deadband either side of ``v``."""
        self._history.clear()
        self._last = None
        self.up_peak = self.down_peak = 0.0
        if v is not None:
            r = rel(v)
            self.lo, self.hi = r[0] - self.params.band, r[0] + self.params.band
            self._last = (now, r)
            self._history.append((now, self.lo, self.hi, *r[1:]))

    @property
    def fresh(self) -> bool:
        return self._last is None

    def _step(self, r: tuple, now: float) -> tuple[float, float, float, float]:
        """The envelope after committing ``r`` at ``now``: (lo, hi, up_peak, down_peak)."""
        p = self.params
        u = r[0]
        if self._last is None:
            return u - p.band, u + p.band, 0.0, 0.0
        t0, r0 = self._last
        d = u - r0[0]
        dt = max((now - t0) if (now is not None and t0 is not None) else 0.02, 0.005)
        speed = abs(d) / dt
        up, down = self.up_peak, self.down_peak
        if d > _TINY:
            up, down = max(up, speed), 0.0
        elif d < -_TINY:
            up, down = 0.0, max(down, speed)
        relax = p.reseat(r, r0, dt)
        hi = min(u + p.band, max(self.hi + relax, u + p.overshoot(up)))
        lo = max(u - p.band, min(self.lo - relax, u - p.overshoot(down)))
        return lo, hi, up, down

    def box(self, v: dict, now: float | None = None) -> Box:
        """Physical poses the head may take once ``v`` is committed at ``now`` (this tick)."""
        r = rel(v)
        lo, hi, _up, _down = self._step(r, now)
        return self._hull((now, lo, hi, *r[1:]), now)

    def commit(self, v: dict, now: float | None = None) -> Box:
        r = rel(v)
        self.lo, self.hi, self.up_peak, self.down_peak = self._step(r, now)
        self._last = (now, r)
        entry = (now, self.lo, self.hi, *r[1:])
        self._history.append(entry)
        if now is not None:
            while len(self._history) > 1 and self._history[0][0] is not None \
                    and self._history[0][0] < now - self.params.window_s:
                self._history.popleft()
        else:
            while len(self._history) > max(1, round(self.params.window_s / 0.02)) + 1:
                self._history.popleft()
        return self._hull(entry, now)

    def _hull(self, entry: tuple, now: float | None) -> Box:
        cut = None if now is None else now - self.params.window_s
        rows = [h for h in self._history if cut is None or h[0] is None or h[0] >= cut - 1e-9]
        rows.append(entry)
        cols = list(zip(*(h[1:] for h in rows), strict=True))
        span = [(min(c), max(c)) for c in cols[2:]]
        return Box((min(cols[0]), max(cols[1])), *span)

    def goal_box(self, v: dict, speed: float) -> Box:
        """Where the head may settle after travelling to ``v`` from here at up to ``speed`` deg/s (no hull)."""
        p = self.params
        r = rel(v)
        u = r[0]
        if self._last is None:
            lo, hi = u - p.band, u + p.band
        else:
            r0 = self._last[1]
            relax = p.reseat(r, r0, None) if speed > p.relax_speed else 0.0  # the whole move, at up to ``speed``
            up = max(self.up_peak, speed) if u > r0[0] + _TINY else self.up_peak if u >= r0[0] - _TINY else 0.0
            down = max(self.down_peak, speed) if u < r0[0] - _TINY else self.down_peak if u <= r0[0] + _TINY else 0.0
            hi = min(u + p.band, max(self.hi + relax, u + p.overshoot(up)))
            lo = max(u - p.band, min(self.lo - relax, u - p.overshoot(down)))
        return Box((lo, hi), *((c, c) for c in r[1:]))

    def static_box(self, v: dict, speed: float) -> Box:
        """From rest, approached from the body's side at up to ``speed`` deg/s: the reach, history aside."""
        p = self.params
        r = rel(v)
        u = r[0]
        ahead = min(p.band, p.overshoot(speed))
        lo, hi = (u - p.band, u + ahead) if u >= 0 else (u - ahead, u + p.band)
        return Box((lo, hi), *((c, c) for c in r[1:]))
