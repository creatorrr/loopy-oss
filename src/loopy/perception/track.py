"""Local object tracking seeded by a Robotics ER point; pure image and gaze math.

ER picks WHAT to look at (one point in one frame it saw). This module follows
that point on the full-rate camera stream: a bounded ring of small grayscale
frames lets a seed from a 1-5 s old frame catch up to now, then a point
tracker (pyramidal Lucas-Kanade on corners inside a box, verified by
normalised cross-correlation against the seed and a slowly refreshed template)
follows it at camera rate.

No motor, network or SDK I/O here. ``ObjectTracker`` owns one worker thread for
image work and hands gaze targets to a callback on the host loop; the only
motion effect is ``Motion.update_track`` behind an admitted EMBODIED lease.
See research/measurements/er-local-tracker-design-2026-09-27.md.
"""
from __future__ import annotations

import bisect
import math
import re
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

WIDTH = 640  # tracking resolution; 1280x720 camera frames become 640x360


# OpenCV hue is circular with a period of 180. Only use explicit hues of
# the subject itself. A "cup on the blue table" tells us nothing about the cup.
_HUES = {"red": (0, 11), "orange": (15, 9), "yellow": (29, 9), "green": (59, 24),
         "blue": (111, 20), "purple": (139, 16), "pink": (164, 15)}


def color_point(jpeg: bytes, label: str, x: float, y: float, *, dim: bool = False) -> tuple[float, float] | None:
    """Check one proposed seed against its camera frame, never search the room by color.

    Keep the proposed point when plausible. Recover a near miss only for
    one compact patch of the named hue close to the proposal. A contradiction
    cannot start or confirm a track, even if the background has good texture.
    With ``dim`` the light may be low: then a red cup is as dark as a black one is by day.
    """
    subject = re.split(r"\b(?:with|on|by|in|near|under|behind|next|beside)\b", label.lower(), maxsplit=1)[0]
    colors = _HUES.keys() & set(re.findall(r"[a-z]+", subject))
    if len(colors) != 1:
        return x, y
    import cv2

    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_COLOR_4) if jpeg else None
    if image is None:
        return None
    height, width = image.shape[:2]
    px, py = x * (width - 1) / 1000, y * (height - 1) / 1000
    hue, tolerance = _HUES[colors.pop()]
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    delta = np.abs(h.astype(np.int16) - hue)
    lit = min(50., max(12., np.percentile(v, 90) / 3)) if dim else 50
    mask = ((np.minimum(delta, 180 - delta) <= tolerance) & (s >= 65) & (v >= lit)).astype(np.uint8)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    nearby = []
    for (left, top, w, h, area), (cx, cy) in zip(stats[1:], centers[1:], strict=True):
        if area < max(6, width * height * .0002):
            continue
        if left - width * .02 <= px <= left + w + width * .02 and top - width * .02 <= py <= top + h + width * .02:
            return x, y
        if (math.hypot(cx - px, cy - py) <= min(width * .13, 1.6 * max(w, h))
                and max(w, h) < width * .25 and area >= .2 * w * h):
            nearby.append((float(cx * 1000 / (width - 1)), float(cy * 1000 / (height - 1))))
    return nearby[0] if len(nearby) == 1 else None


@dataclass(frozen=True, slots=True)
class TrackPoint:
    """One tracker result in normalised image coordinates (0-1000, like ER)."""
    y: float
    x: float
    score: float  # verification NCC, -1..1
    ok: bool  # position trusted this frame
    at: float  # camera receipt time of the frame


class FrameRing:
    """Bounded full-rate history of small grayscale frames, oldest first."""

    def __init__(self, seconds: float = 8.0, max_frames: int = 160):
        self.seconds = seconds
        self._frames: deque[tuple[float, int, np.ndarray]] = deque(maxlen=max_frames)

    def push(self, received_at: float, sequence: int, gray: np.ndarray) -> None:
        if self._frames and sequence <= self._frames[-1][1]:
            return
        self._frames.append((received_at, sequence, gray))
        while self._frames and received_at - self._frames[0][0] > self.seconds:
            self._frames.popleft()

    def nearest(self, at: float, tolerance: float = .04) -> int | None:
        times = [f[0] for f in self._frames]
        i = bisect.bisect_left(times, at)
        best = min((j for j in (i - 1, i) if 0 <= j < len(times)), key=lambda j: abs(times[j] - at),
                   default=None)
        return None if best is None or abs(times[best] - at) > tolerance else best

    def since(self, index: int) -> list[tuple[float, int, np.ndarray]]:
        return list(self._frames)[index:]

    def __len__(self) -> int:
        return len(self._frames)

    @property
    def newest(self) -> tuple[float, int, np.ndarray] | None:
        return self._frames[-1] if self._frames else None

    def clear(self) -> None:
        self._frames.clear()


def small_gray(frame: np.ndarray, width: int = WIDTH) -> np.ndarray:
    import cv2

    height = round(frame.shape[0] * width / frame.shape[1])
    small = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    return small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


class PatchTracker:
    """Point-seeded single-target tracker, about 1-3 ms a frame at 640x360.

    Flow moves the box; NCC decides whether to believe it. When flow fails
    (blur, occlusion, a fast swing) a wider NCC search may re-detect the seed
    template. Scale is fixed: ER gives a point, not a box.
    """

    BOX = 64  # pixels at WIDTH; about 8 deg of view
    ACCEPT = .45  # NCC to trust a flow step
    REDETECT = .65  # NCC to jump back after flow lost the patch
    REFRESH = .75  # NCC to refresh the adaptive template
    ANCHORED = .35  # ...and the seed must still match this well, so it cannot creep onto background

    def __init__(self, box: int | None = None):
        self.box = box or self.BOX
        self.center: np.ndarray | None = None
        self.points: np.ndarray | None = None
        self.prev: np.ndarray | None = None
        self.seed: np.ndarray | None = None
        self.adaptive: np.ndarray | None = None
        self.score = 0.0
        self.anchor = 0.0  # NCC of the seed template alone near the position
        self._anchor = -1.0
        self.frames = 0
        self._since_refresh = 0

    def _patch(self, gray: np.ndarray, center) -> np.ndarray | None:
        half = self.box // 2
        x, y = int(round(center[0])), int(round(center[1]))
        if x - half < 0 or y - half < 0 or x + half > gray.shape[1] or y + half > gray.shape[0]:
            return None
        return gray[y - half:y + half, x - half:x + half].copy()

    def _features(self, gray: np.ndarray, center) -> np.ndarray:
        import cv2

        half = self.box // 2
        x0 = int(max(0, center[0] - half))
        y0 = int(max(0, center[1] - half))
        roi = gray[y0:int(min(gray.shape[0], center[1] + half)), x0:int(min(gray.shape[1], center[0] + half))]
        corners = None
        if roi.size >= 64:
            corners = cv2.goodFeaturesToTrack(roi, maxCorners=48, qualityLevel=.01, minDistance=4, blockSize=5)
        if corners is None or len(corners) < 8:
            # Texture-poor seed: a coarse grid still carries flow on edges.
            grid = np.linspace(-half * .7, half * .7, 5)
            gx, gy = np.meshgrid(grid, grid)
            return np.stack([gx.ravel() + center[0], gy.ravel() + center[1]], 1).astype(np.float32).reshape(-1, 1, 2)
        return (corners.reshape(-1, 2) + [x0, y0]).astype(np.float32).reshape(-1, 1, 2)

    def start(self, gray: np.ndarray, x: float, y: float) -> bool:
        """Seed at pixel (x, y). False if the seed box leaves the frame."""
        half = self.box // 2
        center = np.array([min(max(x, half), gray.shape[1] - half), min(max(y, half), gray.shape[0] - half)],
                          dtype=np.float64)
        patch = self._patch(gray, center)
        if patch is None:
            return False
        self.center, self.prev = center, gray
        self.seed = self.adaptive = patch
        self.points = self._features(gray, center)
        self.score, self.anchor, self.frames, self._since_refresh = 1.0, 1.0, 0, 0
        return True

    def _ncc(self, gray: np.ndarray, center, radius: int) -> tuple[float, np.ndarray]:
        """Best NCC of either template within ``radius`` pixels of ``center``."""
        import cv2

        half = self.box // 2
        x0 = int(round(center[0])) - half - radius
        y0 = int(round(center[1])) - half - radius
        x1, y1 = x0 + self.box + 2 * radius, y0 + self.box + 2 * radius
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(gray.shape[1], x1), min(gray.shape[0], y1)
        window = gray[cy0:cy1, cx0:cx1]
        if window.shape[0] < self.box or window.shape[1] < self.box:
            return -1.0, np.asarray(center, dtype=np.float64)
        best, where = -1.0, np.asarray(center, dtype=np.float64)
        for template in (self.seed, self.adaptive):
            result = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
            _, value, _, loc = cv2.minMaxLoc(result)
            if template is self.seed:
                self._anchor = float(value)
            if value > best:
                best, where = float(value), np.array([cx0 + loc[0] + half, cy0 + loc[1] + half], dtype=np.float64)
        return best, where

    def update(self, gray: np.ndarray) -> tuple[bool, float]:
        """Advance one frame; (trusted, score). Keeps the last trusted position."""
        import cv2

        if self.center is None:
            return False, -1.0
        self.frames += 1
        moved = None
        if self.points is not None and len(self.points):
            lk = dict(winSize=(21, 21), maxLevel=3,
                      criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, .03))
            forward, status, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.points, None, **lk)
            back, status_back, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, forward, None, **lk)
            error = np.linalg.norm((back - self.points).reshape(-1, 2), axis=1)
            good = (status.ravel() == 1) & (status_back.ravel() == 1) & (error < 1.0)
            if good.sum() >= max(4, .25 * len(self.points)):
                step = np.median((forward - self.points).reshape(-1, 2)[good], axis=0)
                moved = self.center + step
        radius = max(8, self.box // 4)
        self._anchor = -1.0
        trusted = False
        if moved is not None:
            score, peak = self._ncc(gray, moved, radius)
            if score >= self.ACCEPT:
                # Flow proposes, the template disposes: settle on the NCC peak
                # when it is close, which stops slow drift off the patch.
                self.center = peak if np.linalg.norm(peak - moved) <= radius else moved
                trusted = True
        else:
            score = -1.0
        if not trusted:
            wide, peak = self._ncc(gray, self.center, self.box)
            if wide >= self.REDETECT:
                self.center, score, trusted = peak, wide, True
            else:
                score = max(score, wide)
        self.score = score
        self.anchor = self._anchor
        self.prev = gray
        half = self.box // 2
        inside = half <= self.center[0] <= gray.shape[1] - half and half <= self.center[1] <= gray.shape[0] - half
        if trusted and inside:
            self._since_refresh += 1
            if score >= self.REFRESH and self.anchor >= self.ANCHORED and self._since_refresh >= 5:
                patch = self._patch(gray, self.center)
                if patch is not None:
                    self.adaptive, self._since_refresh = patch, 0
        # Fresh corners on the current patch each frame: flow only ever spans
        # one frame, so a bad step cannot accumulate across many.
        self.points = self._features(gray, self.center)
        # A comparison against center's NumPy scalar yields np.bool_. This
        # result also travels in the control socket's JSON tracking receipts.
        return bool(trusted and inside), score


def inside_box(center_y: float, center_x: float, y: float, x: float, *, aspect: float,
               box: int | None = None) -> bool:
    """Whether normalised [y, x] lies in the tracker's box around its centre, same frame.

    ``aspect`` is frame height over width; the box is PatchTracker.BOX pixels at WIDTH.
    """
    half = (box or PatchTracker.BOX) / 2
    return (abs(x - center_x) / 1000 * WIDTH <= half
            and abs(y - center_y) / 1000 * WIDTH * aspect <= half)


@dataclass(frozen=True, slots=True)
class TrackPolicy:
    max_s: float = 20.0  # hard cap per seed; the host gives up sooner without re-grounding
    lost_s: float = .7  # untrusted this long: lost
    low_score: float = .55  # below this, ask ER to re-ground early
    regrounding_s: float = 3.0  # re-ground on a timer while tracking
    catchup_max_frames: int = 150
    catchup_budget_s: float = .6  # a longer catch-up is too stale to move on
    gap_s: float = math.inf  # a camera that was silent for longer than this has lost nothing meanwhile


class TrackSession:
    """One seed: catch up through the ring, then follow; pure, no threads."""

    def __init__(self, ring: FrameRing, *, seed_at: float, y: float, x: float,
                 policy: TrackPolicy | None = None, box: int | None = None, ident: int = 0):
        self.policy, self.ring, self.ident = policy or TrackPolicy(), ring, ident
        self.tracker = PatchTracker(box)
        self.seed_at, self.y, self.x = seed_at, y, x
        self.last: TrackPoint | None = None
        self.last_ok_at = self.last_at = -math.inf
        self.last_sequence = 0
        self.catchup_frames = 0
        self.catchup_s = 0.0
        self.status = "new"  # new | tracking | lost | done | failed
        self.reason = ""

    def seed(self) -> bool:
        started = time.perf_counter()
        index = self.ring.nearest(self.seed_at)
        if index is None:
            self.status, self.reason = "failed", "seed_frame_missing"
            return False
        frames = self.ring.since(index)
        at, sequence, gray = frames[0]
        height, width = gray.shape[:2]
        if not self.tracker.start(gray, self.x / 1000 * width, self.y / 1000 * height):
            self.status, self.reason = "failed", "seed_outside"
            return False
        self.last_ok_at, self.last_at, self.last_sequence = at, at, sequence
        self.last = TrackPoint(self.y, self.x, 1.0, True, at)
        for at, sequence, gray in frames[1:self.policy.catchup_max_frames + 1]:
            self._step(at, sequence, gray)
            self.catchup_frames += 1
            if self.status == "lost":
                break
        self.catchup_s = time.perf_counter() - started
        if self.status == "lost":
            self.reason = "lost_in_catchup"
            self.status = "failed"
            return False
        if self.catchup_s > self.policy.catchup_budget_s:
            self.status, self.reason = "failed", "catchup_too_slow"
            return False
        self.status = "tracking"
        return True

    def _step(self, at: float, sequence: int, gray: np.ndarray) -> TrackPoint:
        ok, score = self.tracker.update(gray)
        height, width = gray.shape[:2]
        cx, cy = self.tracker.center
        point = TrackPoint(cy / height * 1000, cx / width * 1000, score, ok, at)
        self.last_sequence = sequence
        if at - self.last_at > self.policy.gap_s:
            self.last_ok_at += at - self.last_at
        self.last_at = at
        if ok:
            self.last_ok_at = at
            self.last = point
        elif at - self.last_ok_at > self.policy.lost_s:
            self.status, self.reason = "lost", "lost"
        return point

    def step(self, at: float, sequence: int, gray: np.ndarray) -> TrackPoint | None:
        if self.status != "tracking" or sequence <= self.last_sequence:
            return None
        point = self._step(at, sequence, gray)
        if self.status == "tracking" and at - self.seed_at > self.policy.max_s:
            self.status, self.reason = "done", "max_duration"
        return point


class LagEstimator:
    """Camera receipt lag behind the commanded pose, from global image shift.

    Measured offline at 0.30-0.53 s between sessions (WebRTC buffering), so it
    is refitted online: phase correlation of consecutive tiny frames against
    the commanded yaw/pitch history. Until the head has moved enough for a
    confident fit the conservative default holds; a lag that is too long only
    slows convergence, one that is too short overshoots.
    """

    def __init__(self, default: float = .5, *, window: int = 240, lags=None,
                 bounds: tuple[float, float] = (.15, .85)):
        self.value = default
        self.fit_r2 = 0.0
        self.bounds = bounds
        self._samples: deque[tuple[float, float, float, float]] = deque(maxlen=window)
        self._lock = threading.Lock()
        self.lags = np.arange(.1, .9, .02) if lags is None else np.asarray(lags, dtype=float)
        self._prev: tuple[float, np.ndarray] | None = None
        self._window = None

    def observe(self, at: float, gray: np.ndarray) -> None:
        import cv2

        tiny = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self._window is None:
            self._window = cv2.createHanningWindow((160, 90), cv2.CV_32F)
        if self._prev is not None and 0 < at - self._prev[0] < .3:
            (dx, dy), response = cv2.phaseCorrelate(self._prev[1], tiny, self._window)
            if response > .08:
                with self._lock:
                    self._samples.append((self._prev[0], at, dx, dy))
        self._prev = (at, tiny)

    def add(self, t0: float, t1: float, dx: float, dy: float) -> None:
        with self._lock:
            self._samples.append((t0, t1, dx, dy))

    def fit(self, times, yaw, pitch, *, min_motion_deg: float = 15.0, min_r2: float = .5) -> float:
        """Refit against commanded (time, yaw, pitch) arrays; vectorised, about 1 ms."""
        with self._lock:
            data = np.array(self._samples, dtype=float)
        times, yaw, pitch = (np.asarray(v, dtype=float) for v in (times, yaw, pitch))
        if len(data) < 40 or len(times) < 2:
            return self.value
        best = None
        for lag in self.lags:
            a, b = data[:, 0] - lag, data[:, 1] - lag
            inside = (a >= times[0]) & (b <= times[-1])
            if inside.sum() < 40:
                continue
            dyaw = np.interp(b[inside], times, yaw) - np.interp(a[inside], times, yaw)
            dpitch = np.interp(b[inside], times, pitch) - np.interp(a[inside], times, pitch)
            if np.abs(dyaw).sum() + np.abs(dpitch).sum() < min_motion_deg:
                continue
            score = 0.0
            for x, y in ((dyaw, data[inside, 2]), (dpitch, data[inside, 3])):
                if np.var(x) > 0 and np.var(y) > 0:
                    score = max(score, float(np.corrcoef(x, y)[0, 1] ** 2))
            if best is None or score > best[1]:
                best = (float(lag), score)
        if best is not None and best[1] >= min_r2:
            self.value = min(max(best[0], self.bounds[0]), self.bounds[1])
            self.fit_r2 = best[1]
        return self.value


class ObjectTracker:
    """Camera consumer plus one worker thread; results are polled by the host.

    ``offer_frame`` is latest-only and never blocks the camera reader. The
    worker downsizes every frame it takes into the ring (so a seed can catch
    up), steps the active track and at most one candidate, and queues events
    that the host drains on its own loop with ``poll``:

    - ("seeded", id, {"point", "catchup_frames", "catchup_ms"}) a candidate caught up;
    - ("failed", id, {"reason"}) a candidate could not be seeded or was lost;
    - ("point", id, {"point"}) the active track, once per camera frame;
    - ("ended", id, {"reason"}) the active track was lost or timed out.

    A candidate keeps tracking until it is promoted or cancelled, so an
    admission that waits (for the primary's decision) still starts from now.
    """

    def __init__(self, *, policy: TrackPolicy | None = None, ring_seconds: float = 8.0,
                 box: int | None = None, max_events: int = 256):
        self.policy, self.box = policy or TrackPolicy(), box
        self.ring = FrameRing(ring_seconds)
        self.lag = LagEstimator()
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._offered: tuple[float, int, np.ndarray] | None = None
        self._requests: deque[tuple] = deque()
        self._events: deque[tuple[str, int, dict]] = deque(maxlen=max_events)
        self._active: TrackSession | None = None
        self._candidate: TrackSession | None = None
        self._next_id = 0
        self._thread: threading.Thread | None = None
        self._stop = False
        self.enabled = False  # the host enables it only while engaged
        self.fault: str | None = None
        self.frames = 0
        self.dropped = 0
        self.step_ms: deque[float] = deque(maxlen=300)

    # ----- camera side ---------------------------------------------------

    def offer_frame(self, frame, *, received_at: float, sequence: int) -> None:
        if self.fault is not None or not self.enabled:
            return
        with self._lock:
            if self._offered is not None:
                self.dropped += 1
            self._offered = (received_at, sequence, frame)
        self._wake.set()

    # ----- host side -----------------------------------------------------

    def start(self) -> None:
        if self._thread is None:
            self._stop = False
            self._thread = threading.Thread(target=self._run, name="er-object-tracker", daemon=True)
            self._thread.start()

    def close(self, timeout: float = 2.0) -> None:
        self._stop = True
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    def _request(self, *item) -> None:
        with self._lock:
            self._requests.append(item)
        self._wake.set()

    def seed(self, *, seed_at: float, y: float, x: float) -> int:
        """Start a candidate from the frame received at ``seed_at``; returns its id."""
        with self._lock:
            self._next_id += 1
            ident = self._next_id
        self._request("seed", ident, seed_at, y, x)
        return ident

    def promote(self, ident: int) -> None:
        """Make a seeded candidate the active track, replacing any other."""
        self._request("promote", ident)

    def cancel(self, ident: int | None = None) -> None:
        """Drop that track (active or candidate), or everything for None."""
        self._request("cancel", ident)

    def reset(self) -> None:
        """Forget tracks, history and pending events (sleep, stop)."""
        self._request("reset")

    def poll(self) -> list[tuple[str, int, dict]]:
        with self._lock:
            events = list(self._events)
            self._events.clear()
        return events

    @property
    def active(self) -> bool:
        return self._active is not None

    def status(self) -> dict:
        ms = sorted(self.step_ms)
        return {"enabled": self.enabled, "fault": self.fault, "frames": self.frames, "dropped": self.dropped,
                "ring": len(self.ring), "lag_s": round(self.lag.value, 3), "lag_r2": round(self.lag.fit_r2, 3),
                "active": None if self._active is None else self._active.ident,
                "step_ms_p50": round(ms[len(ms) // 2], 2) if ms else None,
                "step_ms_p95": round(ms[int(len(ms) * .95)], 2) if ms else None}

    # ----- worker ----------------------------------------------------------

    def _emit(self, kind: str, ident: int, **values) -> None:
        with self._lock:
            self._events.append((kind, ident, values))

    def _handle(self, request: tuple) -> None:
        kind = request[0]
        if kind == "seed":
            _, ident, seed_at, y, x = request
            if self._candidate is not None:
                self._emit("failed", self._candidate.ident, reason="replaced")
            session = TrackSession(self.ring, seed_at=seed_at, y=y, x=x, policy=self.policy, box=self.box,
                                   ident=ident)
            if session.seed():
                self._candidate = session
                self._emit("seeded", ident, point=session.last, catchup_frames=session.catchup_frames,
                           catchup_ms=round(session.catchup_s * 1000, 1))
            else:
                self._candidate = None
                self._emit("failed", ident, reason=session.reason)
        elif kind == "promote":
            ident = request[1]
            if self._candidate is not None and self._candidate.ident == ident:
                if self._active is not None:
                    self._emit("ended", self._active.ident, reason="replaced")
                self._active, self._candidate = self._candidate, None
            elif self._active is None or self._active.ident != ident:
                self._emit("ended", ident, reason="not_seeded")
        elif kind == "cancel":
            ident = request[1]
            if self._candidate is not None and ident in (None, self._candidate.ident):
                self._candidate = None
            if self._active is not None and ident in (None, self._active.ident):
                self._active = None
        elif kind == "reset":
            self._candidate = self._active = None
            self.ring.clear()
            with self._lock:
                self._events.clear()

    def _run(self) -> None:
        try:
            while not self._stop:
                self._wake.wait(.5)
                self._wake.clear()
                with self._lock:
                    offered, self._offered = self._offered, None
                    requests = list(self._requests)
                    self._requests.clear()
                if offered is not None:
                    at, sequence, frame = offered
                    gray = small_gray(frame)
                    self.ring.push(at, sequence, gray)
                    self.lag.observe(at, gray)
                    self.frames += 1
                    started = time.perf_counter()
                    for session in (self._candidate, self._active):
                        if session is None:
                            continue
                        point = session.step(at, sequence, gray)
                        if point is not None:
                            # A seed can wait on the interaction owner. Keep its
                            # current position separate from the live gaze lease.
                            kind = "point" if session is self._active else "candidate"
                            self._emit(kind, session.ident, point=point)
                        if session.status != "tracking":
                            if session is self._active:
                                self._emit("ended", session.ident, reason=session.reason)
                                self._active = None
                            else:
                                self._emit("failed", session.ident, reason=session.reason)
                                self._candidate = None
                    if self._active is not None:
                        self.step_ms.append((time.perf_counter() - started) * 1000)
                # Seeds run after the newest frame is in the ring, so they catch up to it.
                for request in requests:
                    self._handle(request)
        except Exception as exc:  # noqa: BLE001 - a tracker bug ends tracking, never the host
            self.fault = f"tracker_failed:{type(exc).__name__}"
            for session in (self._active, self._candidate):
                if session is not None:
                    self._emit("ended", session.ident, reason=self.fault)
            self._active = self._candidate = None
