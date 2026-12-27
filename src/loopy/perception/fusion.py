"""Typed facts, frozen Robotics ER request bundles, views and gaze geometry.

Pure and synchronous: no network, device, model or motor I/O. The host
publishes facts; views derive one immutable request per ER turn; replies are
validated against the request they answer, never against whatever is current.
See research/multimodal-fusion-plan.md.
"""
from __future__ import annotations

import math
import struct
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from loopy.motion.assist import assisted_reachable
from loopy.motion.expression import reachable
from loopy.motion.pose_goals import tool_parameters
from loopy.runtime.runtime import Scope

KINDS = ("utterance", "transcript", "direction", "frame", "addressed")
RETENTION = {"utterance": 32, "transcript": 64, "direction": 64, "frame": 12, "addressed": 32}
POSE_FIELDS = ("roll", "pitch", "yaw", "body", "right", "left", "x", "y", "z")


def _finite(*values) -> bool:
    """Real finite numbers. numpy scalars count: the robot writer's pose is numpy.float64 (a
    builtin-only check refused every live pose sample, so every look was untrusted_geometry)."""
    return all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))
               and math.isfinite(v) for v in values)


@dataclass(frozen=True, slots=True)
class Envelope:
    id: str
    producer: str
    captured_at: float | None
    received_at: float
    valid_until: float

    def live(self, now: float) -> bool:
        return now < self.valid_until


@dataclass(frozen=True, slots=True)
class Utterance(Envelope):
    """Local speech segment. Onset and end are separate immutable facts."""
    utterance: str
    phase: str  # onset | end
    onset_at: float
    end_at: float | None
    echo: bool  # overlapped Loopy's own audible speech or its echo tail
    bearing: float | None  # degrees, positive left; None when unknown


@dataclass(frozen=True, slots=True)
class Transcript(Envelope):
    utterance: str | None  # canonical local utterance; None when unattached
    live_utterance: str
    version: int
    text: str = field(repr=False)
    final: bool
    ambiguous: bool


@dataclass(frozen=True, slots=True)
class Direction(Envelope):
    bearing: float  # degrees, positive left, 0 along the front/back axis
    speech: bool


@dataclass(frozen=True, slots=True)
class Frame(Envelope):
    sequence: int
    width: int
    height: int
    pose: tuple[float, ...] | None  # POSE_FIELDS, degrees and metres
    pose_provenance: str | None
    jpeg: bytes = field(repr=False)
    context: str = ''
    dashboard_jpeg: bytes | None = field(default=None, repr=False)
    camera_rect: tuple[int, int, int, int] | None = None


@dataclass(frozen=True, slots=True)
class Addressed(Envelope):
    utterance: str
    addressed: bool | None
    reason: str


FACT_TYPES = {"utterance": Utterance, "transcript": Transcript, "direction": Direction,
              "frame": Frame, "addressed": Addressed}


class FactRings:
    """Bounded per-kind retention. Facts are values; rings never mutate them."""

    def __init__(self, retention: dict[str, int] | None = None):
        sizes = {**RETENTION, **(retention or {})}
        if set(sizes) != set(KINDS) or any(type(v) is not int or v < 1 for v in sizes.values()):
            raise ValueError("Every fact kind needs a positive retention")
        self._rings = {kind: deque(maxlen=sizes[kind]) for kind in KINDS}
        self.published = dict.fromkeys(KINDS, 0)

    def publish(self, fact: Envelope) -> Envelope:
        kind = next((k for k, t in FACT_TYPES.items() if type(fact) is t), None)
        if kind is None:
            raise TypeError("Unknown fact type")
        if not _finite(fact.received_at, fact.valid_until) or (
                fact.captured_at is not None and not _finite(fact.captured_at)):
            raise ValueError("Fact times must be finite")
        self._rings[kind].append(fact)
        self.published[kind] += 1
        return fact

    def all(self, kind: str) -> tuple[Envelope, ...]:
        return tuple(self._rings[kind])

    def latest(self, kind: str, predicate: Callable[[Envelope], bool] = lambda _f: True):
        for fact in reversed(self._rings[kind]):
            if predicate(fact):
                return fact
        return None

    def sizes(self) -> dict[str, int]:
        return {kind: len(ring) for kind, ring in self._rings.items()}

    def clear(self) -> None:
        for ring in self._rings.values():
            ring.clear()


class PoseHistory:
    """Commanded head angles sampled by the host tick; speeds in deg/s."""

    def __init__(self, *, seconds: float = 12.0, max_samples: int = 2400):
        self.seconds = seconds
        self._samples: deque[tuple[float, float, float, float]] = deque(maxlen=max_samples)

    def sample(self, at: float, roll: float, pitch: float, yaw: float) -> None:
        if not _finite(at, roll, pitch, yaw):
            return
        if self._samples and at <= self._samples[-1][0]:
            return
        self._samples.append((at, roll, pitch, yaw))
        while self._samples and at - self._samples[0][0] > self.seconds:
            self._samples.popleft()

    def max_speed(self, start: float, end: float) -> float | None:
        """Peak angular speed over [start, end], or None without coverage."""
        points = [s for s in self._samples if start - .1 <= s[0] <= end + .1]
        if len(points) < 2 or points[0][0] > start or points[-1][0] < end:
            return None
        peak = 0.0
        for (t0, *a), (t1, *b) in zip(points, points[1:], strict=False):
            dt = t1 - t0
            if dt <= 0 or dt > .25:
                return None  # a gap would hide motion
            peak = max(peak, math.sqrt(sum((y - x) ** 2 for x, y in zip(a, b, strict=True))) / dt)
        return peak

    def at(self, at: float) -> tuple[float, float, float] | None:
        """Interpolated (roll, pitch, yaw) at ``at``, or None outside gap-free coverage."""
        samples = self._samples
        if len(samples) < 2 or not _finite(at) or at < samples[0][0] or at > samples[-1][0]:
            return None
        lo, hi = 0, len(samples) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if samples[mid][0] <= at:
                lo = mid
            else:
                hi = mid
        (t0, *a), (t1, *b) = samples[lo], samples[hi]
        if t1 - t0 > .25:
            return None
        u = 0.0 if t1 <= t0 else (at - t0) / (t1 - t0)
        return tuple(x + (y - x) * u for x, y in zip(a, b, strict=True))

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(times, roll, pitch, yaw) copies for vectorised fits."""
        data = np.array(self._samples, dtype=float).reshape(-1, 4)
        return data[:, 0], data[:, 1], data[:, 2], data[:, 3]


@dataclass(frozen=True, slots=True)
class FrameRef:
    """Capture metadata of one frame sent in a request; no image bytes."""
    tag: int
    fact_id: str
    captured_at: float
    width: int
    height: int
    pose: tuple[float, ...] | None
    pose_provenance: str | None
    received_at: float | None = None
    camera_rect: tuple[int, int, int, int] | None = None
    part: tuple[int, float, float, float, float] | None = None  # of which frame it is a part, and left, top, width and height in it, 0 to 1


@dataclass(frozen=True, slots=True)
class ErRequest:
    """Immutable evidence bundle for one ER turn, frozen when it is sent."""
    id: str
    kind: str  # utterance | heartbeat
    arm: str  # transcript | audio | vision
    scope: Scope
    generation: int
    created_at: float
    valid_until: float
    utterance: str | None
    transcript_version: int | None
    addressed: bool | None
    bearing: float | None
    frames: tuple[FrameRef, ...]
    depends: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Outcome:
    status: str  # commanded | deferred | rejected | timed_out | cancelled | acknowledged | shadow
    reason: str
    yaw: float | None = None
    pitch: float | None = None

    request_id: str | None = None

    def response(self) -> dict:
        """The action result and the request id used to correlate queued playback."""
        body = {"status": self.status}
        if self.request_id:
            body["request_id"] = self.request_id
        if self.reason:
            body["reason"] = self.reason
        return body


def jpeg_size(data: bytes) -> tuple[int, int] | None:
    """Width and height from a baseline or progressive JPEG header."""
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        length = struct.unpack(">H", data[i + 2:i + 4])[0]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            height, width = struct.unpack(">HH", data[i + 5:i + 9])
            return (width, height) if width and height else None
        i += 2 + length
    return None


# Focal lengths (px) of the Reachy Mini Wireless camera's 1280x720 stream, measured offline from
# the 2026-09-27 recordings (research/measurements/pitch-calibration-2026-09-28.md). The SDK's K
# for that stream (fx 667, fy 556) scales the full-sensor calibration per axis with crop 1.0, but
# the stream has square pixels and a narrower view: the images alone give fx = fy = 809. These
# values are in the head's commanded units, what gaze() turns into a command: the image turns
# 5-7% more than the head's telemetry says, so they sit that much above 809. Principal point
# and distortion are left to the SDK's (the fit agrees on the centre within 4 px; the lens is
# near-rectilinear, so the measured modes drop the distortion model).
MEASURED_FOCAL_720P = (862.0, 868.0)
CALIBRATION_MODES = ("sdk", "measured", "measured-pitch")
ABOUT_M = .7  # how far away a thing is taken to be, since nobody knows


class Calibration:
    """Pixel to absolute head gaze using the pose stored with a frame.

    K and D are for the full camera resolution; the sent JPEG is that image
    resized without cropping, so ER's normalised [y, x] maps through it.
    """

    def __init__(self, K, D, width: int, height: int, T_head_cam=None, *, source: str = "sdk"):
        self.K = np.asarray(K, dtype=np.float64)
        self.D = np.zeros(5) if D is None else np.asarray(D, dtype=np.float64)
        self.width, self.height, self.source = int(width), int(height), source
        if T_head_cam is None:
            T_head_cam = np.eye(4)
            T_head_cam[:3, 3] = [0.0437, 0.0, 0.0512]
            T_head_cam[:3, :3] = [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
        self.T_head_cam = np.asarray(T_head_cam, dtype=np.float64)
        if self.K.shape != (3, 3) or self.T_head_cam.shape != (4, 4) or self.width < 2 or self.height < 2:
            raise ValueError("Invalid camera calibration")

    @classmethod
    def pinhole(cls, width=1280, height=720, hfov_deg=80.0):
        f = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
        return cls([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], None, width, height, source="pinhole")

    def with_measured_focal(self, mode: str) -> Calibration:
        """This calibration with the measured focal lengths, for the 1280x720 stream.

        ``sdk`` returns it unchanged. ``measured`` replaces fx and fy; ``measured-pitch``
        replaces fy only and keeps the SDK's fx, whose overshoot now offsets the yaw
        backlash (the head stops short of yaw commands). Both drop the distortion model.
        """
        if mode not in CALIBRATION_MODES:
            raise ValueError(f"Unknown calibration mode {mode!r}")
        if mode == "sdk":
            return self
        if (self.width, self.height) != (1280, 720):
            raise ValueError("The measured focal lengths are for the 1280x720 stream")
        K = self.K.copy()
        if mode == "measured":
            K[0, 0] = MEASURED_FOCAL_720P[0]
        K[1, 1] = MEASURED_FOCAL_720P[1]
        return Calibration(K, None, self.width, self.height, self.T_head_cam, source=f"{self.source}+{mode}")

    def matches(self, frame: FrameRef) -> bool:
        return abs(frame.width / frame.height - self.width / self.height) < .02

    def gaze(self, pose: tuple[float, ...], y: float, x: float) -> tuple[float, float]:
        """Return (yaw, pitch) degrees in the writer's convention, positive yaw left."""
        values = dict(zip(POSE_FIELDS, pose, strict=True))
        u = min(max(x / 1000 * self.width, 1), self.width - 1)
        v = min(max(y / 1000 * self.height, 1), self.height - 1)
        head = np.eye(4)
        head[:3, :3] = Rotation.from_euler(
            "xyz", [values["roll"], values["pitch"], values["yaw"]], degrees=True).as_matrix()
        head[:3, 3] = [values["x"], values["y"], values["z"]]
        if self.D.any():
            from reachy_mini.media.camera_utils import undistort_points
            xn, yn = undistort_points(u, v, self.K, self.D)
        else:
            xn, yn = (u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1]
        ray = (head @ self.T_head_cam)[:3, :3] @ np.array([xn, yn, 1.0])
        ray /= np.linalg.norm(ray)
        # Same result as the SDK's look_at_world_pose Euler angles for a
        # zero-roll aim, without its rotation-vector detour.
        return _direction(ray)

    # The camera swings with the head, so what is close shifts when the head turns: from straight ahead to looking at it (35 to 62
    # degrees, poses of the real head) by 4.0 degrees in the median at .4 m, 2.3 at .7 m and 1.1 at 1.5 m. Taken for ``ABOUT_M`` away,
    # 1.7, 0 and 1.2 of that are left. So a thing is remembered in the direction in which it is once the head looks at it.

    def _camera(self, pose):
        """Its turn, and where it is in metres."""
        turn = Rotation.from_euler("xyz", pose[:3], degrees=True).as_matrix()
        return turn @ self.T_head_cam[:3, :3], turn @ self.T_head_cam[:3, 3] + np.asarray(pose[6:9], float)

    def turn(self, pose):
        """From directions in the picture (right, down, away) to directions in the room (ahead, left, up)."""
        return self._camera(pose)[0]

    def settle(self, pose, yaw, pitch, metres=ABOUT_M):
        """The direction that a thing has once the head looks at it, which from this pose was seen at ``yaw`` and ``pitch``."""
        thing, there = self._camera(pose)[1] + metres * _ray(yaw, pitch), (yaw, pitch)
        for _ in range(3):
            there = _direction(thing - self._camera((0., there[1], there[0], 0., 0., 0., 0., 0., 0.))[1])
        return there

    def seen_from(self, pose, yaw, pitch, metres=ABOUT_M):
        """The way back: in which direction the camera sees it from this pose."""
        return _direction(self._camera((0., pitch, yaw, 0., 0., 0., 0., 0., 0.))[1] + metres * _ray(yaw, pitch) - self._camera(pose)[1])

    def spot(self, pose, yaw, pitch, metres=ABOUT_M):
        """(x, y) of that thing in a picture from this pose, as shares of its width and height. Outside of 0 to 1 it is out of view, and
        None is behind the camera. Lens distortion is left out, which matters only near the edge."""
        x, y, deep = _ray(*self.seen_from(pose, yaw, pitch, metres)) @ self._camera(pose)[0]
        if deep < .05:
            return None
        return float(x / deep * self.K[0, 0] + self.K[0, 2]) / self.width, float(y / deep * self.K[1, 1] + self.K[1, 2]) / self.height

    def beside(self, pose, yaw, pitch, metres=ABOUT_M):
        """How far to the left and up of the direction of view that thing is, in degrees. It may be behind."""
        x, y, deep = _ray(*self.seen_from(pose, yaw, pitch, metres)) @ self._camera(pose)[0]
        return math.degrees(math.atan2(-x, deep)), math.degrees(math.atan2(-y, math.hypot(x, deep)))


def _ray(yaw, pitch):
    y, p = math.radians(yaw), math.radians(pitch)
    return np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)])


def _direction(ray):
    yaw = math.degrees(math.atan2(ray[1], ray[0]))
    return yaw, -math.degrees(math.asin(max(-1.0, min(1.0, ray[2] / math.sqrt(ray @ ray)))))


@dataclass(frozen=True, slots=True)
class GeometryPolicy:
    quiet_deg_s: float = 6.0
    before_s: float = .35  # receipt time lags exposure
    after_s: float = .10
    reach_yaw: float = 60.0
    reach_pitch: float = 35.0
    max_frame_age: float = 10.0
    # With the writer's body assist on, a sustained look may need the body to turn toward it.
    body_assist: bool = False


def validate_look(request: ErRequest, args: dict, *, now: float, poses: PoseHistory,
                  calibration: Calibration | None, policy: GeometryPolicy, sustained: bool = False,
                  body: float | None = None) -> Outcome:
    """Bundle-bound geometry; never the current pose, never look_at_image.

    The gaze comes from the frame's stored head pose, at exposure (head yaw is in the
    world frame, so the body never enters it). Reach is judged from ``body``: the body
    yaw the writer will turn the head from, which is the live one when the look is
    admitted (default: the frame's stored body). That is the convention a track's
    reach check uses too (Motion.gaze_reachable). With the body assist on, the wider
    assisted reach applies only to a ``sustained`` look, a pinned embodied look: the
    assist turns the body only for a sustained gaze (Expression.gaze_sustained), so
    any other look past the head's own reach would be admitted and then clipped.
    """
    if set(args) - {"frame", "y", "x", "label"} or not {"frame", "y", "x"} <= set(args):
        return Outcome("rejected", "invalid_arguments")
    tag, y, x = args["frame"], args["y"], args["x"]
    if not _finite(tag, y, x) or not (0 <= y <= 1000 and 0 <= x <= 1000):
        return Outcome("rejected", "invalid_arguments")
    ref = next((f for f in request.frames if f.tag == int(tag)), None)
    if ref is None:
        return Outcome("rejected", "unknown_frame")
    if now - ref.captured_at > policy.max_frame_age:
        return Outcome("rejected", "expired_frame")  # enforced at admission, every arm
    if calibration is None or ref.pose is None:
        return Outcome("rejected", "no_calibration")
    if not calibration.matches(ref):
        return Outcome("rejected", "calibration_mismatch")
    # From before exposure through receipt, when the stored pose was sampled.
    end = max(ref.captured_at, ref.received_at if ref.received_at is not None else ref.captured_at)
    speed = poses.max_speed(ref.captured_at - policy.before_s, end + policy.after_s)
    if speed is None or speed > policy.quiet_deg_s:
        return Outcome("rejected", "untrusted_geometry")
    yaw, pitch = calibration.gaze(ref.pose, float(y), float(x))
    within = (assisted_reachable(yaw, pitch) if policy.body_assist and sustained
              else reachable(yaw, pitch, ref.pose[3] if body is None else body))  # pose[3] is the body yaw
    if abs(yaw) > policy.reach_yaw or abs(pitch) > policy.reach_pitch or not within:
        return Outcome("rejected", "out_of_reach", yaw, pitch)
    return Outcome("commanded", "", yaw, pitch)


def validate_track(request: ErRequest, args: dict, *, now: float, calibration: Calibration | None,
                   policy: GeometryPolicy) -> Outcome:
    """Arguments and frame checks for a tracker seed; no quiet-head gate.

    The seed is visual: the local tracker follows the point from the exact
    frame ER saw to the current one, so head motion at that frame's exposure
    does not matter. Gaze comes later from each tracked frame's own pose.
    The reach check here is coarse (stored pose); the tracker rechecks it.
    """
    if set(args) - {"frame", "y", "x", "label"} or not {"frame", "y", "x"} <= set(args):
        return Outcome("rejected", "invalid_arguments")
    tag, y, x = args["frame"], args["y"], args["x"]
    if not _finite(tag, y, x) or not (0 <= y <= 1000 and 0 <= x <= 1000):
        return Outcome("rejected", "invalid_arguments")
    ref = next((f for f in request.frames if f.tag == int(tag)), None)
    if ref is None:
        return Outcome("rejected", "unknown_frame")
    if now - ref.captured_at > policy.max_frame_age:
        return Outcome("rejected", "expired_frame")
    if calibration is None or ref.pose is None:
        return Outcome("rejected", "no_calibration")
    if not calibration.matches(ref):
        return Outcome("rejected", "calibration_mismatch")
    yaw, pitch = calibration.gaze(ref.pose, float(y), float(x))
    if abs(yaw) > policy.reach_yaw + 15 or abs(pitch) > policy.reach_pitch + 15:
        return Outcome("rejected", "out_of_reach", yaw, pitch)
    return Outcome("commanded", "", yaw, pitch)


class Segmenter:
    """Energy speech segmentation on canonical 16 kHz PCM; echo-aware.

    A reflex, not a classifier: onset after ``onset_s`` of voiced audio, end
    after ``hangover_s`` of silence. Utterance ids are minted here, locally.
    """

    def __init__(self, *, threshold: float = .02, onset_s: float = .12, hangover_s: float = .7,
                 max_s: float = 20.0):
        self.threshold, self.onset_s, self.hangover_s, self.max_s = threshold, onset_s, hangover_s, max_s
        self._voiced_run = 0.0
        self._silence = 0.0
        self._count = 0
        self.last_rms = 0.0
        self.active: str | None = None
        self.onset_at: float | None = None
        self.echo = False

    def feed(self, pcm: bytes, at: float, *, echo: bool) -> list[tuple[str, str, float]]:
        """Return (phase, utterance, at) events for this chunk."""
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        duration = samples.size / 16000
        self.last_rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
        voiced = self.last_rms > self.threshold
        events = []
        if self.active is None:
            self._voiced_run = self._voiced_run + duration if voiced else 0.0
            if self._voiced_run >= self.onset_s:
                self._count += 1
                self.active = f"u{self._count}"
                self.onset_at = at - self._voiced_run
                self.echo = echo
                self._silence = 0.0
                events.append(("onset", self.active, self.onset_at))
            return events
        self.echo |= echo
        self._silence = 0.0 if voiced else self._silence + duration
        if self._silence >= self.hangover_s or at - self.onset_at >= self.max_s:
            events.append(("end", self.active, at - self._silence))
            self.active = self.onset_at = None
            self._voiced_run = 0.0
        return events

    def reset(self) -> list[tuple[str, str, float]]:
        events = [("end", self.active, self.onset_at)] if self.active else []
        self.active = self.onset_at = None
        self._voiced_run = self._silence = 0.0
        self.last_rms = 0.0
        return events


def doa_bearing(angle_rad: float) -> float:
    """XVF3800 angle (0 left, pi/2 front or back, pi right) to degrees, positive left."""
    return 90.0 - math.degrees(angle_rad)


def describe_bearing(bearing: float | None, hfov: float = 80.0) -> str:
    if bearing is None:
        return "direction unknown"
    side = "left" if bearing > 0 else "right"
    if abs(bearing) < 8:
        return "near the midline, ahead or behind"
    where = ("the front candidate falls within the camera's horizontal field of view"
             if abs(bearing) <= hfov / 2 else "both candidates are outside the camera's horizontal field of view")
    return f"from your {side}, about {abs(round(bearing / 5) * 5):.0f} degrees off the front or rear axis. {where}"


SYSTEM = """You are the body sense of Loopy, a small tabletop robot with a camera in its head. \
You never speak and you write no prose. You only decide where Loopy's head should look.

Inputs arrive as turns:
- [FRAME n] precedes one camera image; n identifies that exact image.
- [AUDIO] lines come from a local microphone array: speech direction and whether the \
speech was probably meant for Loopy. The audio you hear is mono, so trust [AUDIO] for direction.
- [USER] is a transcript of what a person just said.
- [BODY] describes Loopy's head state.
- [HEARTBEAT] asks whether anything in view needs the head right now.

Tools:
- look_at_point(frame, y, x, label): look at one point in the image tagged [FRAME frame]. \
Points are [y, x] normalised 0-1000. Use it when someone refers to or shows a specific object \
or place ("look at this", "what do you think of my mug"), when a person newly appears, or when \
something is held up to the camera.
- ack(): nothing needs the head. Local reflexes already keep Loopy facing whoever is talking, \
so do not look at a person just because they spoke.

Call exactly one tool per turn, then stop. Only use frames tagged in the current turn. \
A tool result "rejected" means nothing moved; do not retry it in the same turn."""


GESTURE_SYSTEM = """You are Loopy's body in a tabletop simulator. You choose
one action per turn. The laptop camera is fixed when the simulated head moves. [FRAME n] identifies
a current image, [USER] is speech, [BODY] reports state and [LAST GESTURE] reports playback.
Use look_at_point on a current tagged frame for a named or newly shown object, with normalized
[y,x] in 0–1000 and its label. For "look at the mug" point to the mug.
When someone asks to straighten, level the head, face forward, or return to neutral, use
center_pose. It levels roll and pitch and brings the head back to the forward heading.
Use perform_gesture for a single nod, head shake, wiggle, sleepy droop, tilt left/right or
look left/right/up/down. Give one short instruction. Preserve stated counts, angles, duration
and whether to hold or return. For "nod twice slowly" ask for "Nod twice slowly and return."
Copy explicit numeric constraints into the instruction. "By 20 degrees" means a relative
excursion from the current pose. "To an absolute yaw of 20 degrees" names a final heading.
Loopy is observant and quietly playful. An occasional conversational tilt or nod should return
to its starting pose. An unchanged scene, routine speech, or a gesture already underway calls for ack.
Decide from the newest turn. If a heartbeat says the scene is unchanged, ack even if there
is an interesting object in it. A direct request to look at a visible object applies even
if you already saw it. After a tool response, end the turn immediately without another call.
Use ack(reason="still") to keep still. Reserve unsupported for impossible body actions.
Recent dialogue is context, never a second request. For a physically unsupported explicit request
such as waving a hand, use ack with reason unsupported. Never speak. Queued means pending."""


POSE_GOAL_SYSTEM = """You control Loopy's simulated body. Choose one tool for the newest
turn and end the turn after the tool response. Never speak. The camera is fixed. For a request
about a visible object use look_at_point on a current [FRAME n] with its label and normalized [y,x].
Use ack(reason="still") for routine speech, unchanged scenes or an ongoing gesture. For impossible
actions such as waving a hand use ack(reason="unsupported"). Recent dialogue is context.

For an explicit gesture, use perform_gesture with up to eight ordered pose goals and sixteen seconds
total. Each target is a list of {axis,value} pairs. A request naming a single axis changes that axis
alone. Preserve any existing tilt, elevation or body heading when only yaw is requested. Never add
zero-valued targets to fill a list. Angles are degrees, height is mm.
Positive yaw turns left, positive pitch nods down, positive roll tilts to Loopy's right.
For "turn left as far as possible", turn the whole robot: in one absolute waypoint target
both yaw_deg and body_yaw_deg at their positive limits in [BODY]. Use the negative limits for
the farthest right turn. If the person specifies head only or body only, use only that axis.
Loopy can raise and lower its head straight from the neck along the vertical Z axis.
Use perform_gesture with height_mm alone for a neck lift, dip or vertical bob. Positive
height raises the head and keeps its orientation. For "move up and down" from the neck
with no distance specified, rise about 8 mm within the height range in [BODY], then return
to the starting height. Use about 0.6 seconds per leg. Repeat the pair when asked.
For "look up" without an explicit angle, use the suggested absolute pitch_deg in [BODY] as
the sole target with one second of travel. If it equals the current pitch, stay still.
For frame absolute, zero is upright, level and forward. For start_offset, zero is the pose at the
start of this entire gesture. Omitted axes keep their preceding targets. Each move_s is travel time
from the previous target. Use hold_s to stay exactly there before the next move. After playback the head and body hold position and ordinary antenna cues can resume. Preserve explicit angles, repetitions and timing. Allow about a second for
a modest turn. For an absolute yaw of 9 degrees the entire list is [{"axis":"yaw_deg","value":9}],
even if [BODY] reports an existing roll or pitch. For
straightening from a tilt, set absolute roll_deg, pitch_deg and yaw_deg to zero. A nod goes down and back.
A pause between repetitions belongs at the starting pose after completing the first repetition.
Use small, readable excursions for unspecified amplitudes. [BODY] gives the current commanded pose.
A queued response means the motion is pending."""


TRACK_SYSTEM = """

Tracking is on. After look_at_point, Loopy's head keeps following that thing for a few \
seconds on its own, so put the point on the thing itself, near its middle, not on empty \
space beside it. A [TRACKING] turn names what the head is following now: call \
look_at_point on that thing in the new frame to keep following it, look_at_point on \
something else if that matters more now, or ack if it is gone (the head then stops \
following)."""


def tools(*, track: bool = False, gestures: bool = False, pose_goals: bool = False) -> list[dict]:
    integer, text = {"type": "INTEGER"}, {"type": "STRING"}
    look = "Turn Loopy's head to centre one point of a tagged frame. [y, x] normalised 0-1000."
    if track:
        look += " The head then follows that thing for a few seconds."
    declarations = [
        {"name": "look_at_point", "behavior": "BLOCKING",
         "description": look,
         "parameters": {"type": "OBJECT", "properties": {"frame": integer, "y": integer, "x": integer,
                                                         "label": text},
                        "required": ["frame", "y", "x", "label"]}},
        {"name": "ack", "behavior": "BLOCKING", "description": "Nothing needs Loopy's head right now.",
         "parameters": {"type": "OBJECT", "properties": {}}},
    ]
    if gestures:
        declarations[-1]["parameters"]["properties"]["reason"] = {"type": "STRING", "enum": ["still", "unsupported"]}
        declarations[-1]["description"] = "Stay still. Use unsupported only for an impossible explicit body action."
    if pose_goals:
        declarations.append({"name": "perform_gesture", "behavior": "BLOCKING",
                             "description": "Play timed pose goals with optional holds at each arrival.",
                             "parameters": tool_parameters()})
    elif gestures:
        declarations.append({"name": "center_pose", "behavior": "BLOCKING",
                             "description": "Straighten up and face forward when asked.",
                             "parameters": {"type": "OBJECT", "properties": {}}})
        declarations.append({"name": "perform_gesture", "behavior": "BLOCKING",
                             "description": "Request one supported expressive movement.",
                             "parameters": {"type": "OBJECT", "properties": {"instruction": text},
                                            "required": ["instruction"]}})
    return [{"functionDeclarations": declarations}]


def body_note(pose: tuple[float, ...] | None, moving: bool) -> str:
    if pose is None:
        return "[BODY] head pose unknown"
    values = dict(zip(POSE_FIELDS, pose, strict=True))
    turn = values["yaw"]
    side = "left" if turn > 0 else "right"
    state = "moving" if moving else "still"
    return f"[BODY] head turned {abs(turn):.0f} degrees {side}, {state}"


def frame_parts(frames: Iterable[Frame]) -> list[dict]:
    import base64

    parts = []
    for frame in frames:
        parts.append({"text": f"[FRAME {frame.sequence}]" + ("\n" + frame.context if frame.context else "")})
        pixels = frame.dashboard_jpeg if frame.dashboard_jpeg is not None else frame.jpeg
        parts.append({"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(pixels).decode()}})
    return parts


def utterance_parts(request: ErRequest, frames: Iterable[Frame], *, transcript: str | None,
                    body: str, hfov: float, gestures: bool = False, pose_goals: bool = False) -> list[dict]:
    """Pure view: request plus its own frames and text; no current-state reads."""
    addressed = {True: "probably speaking to Loopy", False: "probably not speaking to Loopy",
                 None: "addressee unknown"}[request.addressed]
    parts = [{"text": f"[AUDIO] speech {describe_bearing(request.bearing, hfov)}; {addressed}."},
             {"text": body}, *frame_parts(frames)]
    if transcript is not None:
        parts.append({"text": f"[USER] {transcript}"})
    parts.append({"text": ("Choose one: perform_gesture with pose goals, look_at_point on a current frame, or ack."
                           if pose_goals else "Choose one: perform_gesture, center_pose, look_at_point on a current frame, or ack." if gestures
                           else "Call exactly one tool: look_at_point on a frame from this turn, or ack.")})
    return parts


def heartbeat_parts(frames: Iterable[Frame], *, body: str, gestures: bool = False) -> list[dict]:
    return [{"text": body}, *frame_parts(frames),
            {"text": ("[HEARTBEAT] Choose ack for an unchanged scene. A genuinely new event may merit a look or gesture."
                      if gestures else "[HEARTBEAT] If something newly shown or a newly arrived person needs Loopy's "
                     "head, call look_at_point on this frame; otherwise call ack.")}]


def regrounding_parts(frames: Iterable[Frame], *, body: str, label: str) -> list[dict]:
    what = " ".join(label.split())[:80] or "the thing you chose"
    return [{"text": body}, *frame_parts(frames),
            {"text": f"[TRACKING] Loopy's head is following: {what}. Call look_at_point on it in this "
                     "frame, look_at_point on something that matters more, or ack if it is gone."}]


def frame_ref(frame: Frame) -> FrameRef:
    return FrameRef(frame.sequence, frame.id, frame.captured_at if frame.captured_at is not None
                    else frame.received_at, frame.width, frame.height, frame.pose, frame.pose_provenance,
                    frame.received_at, frame.camera_rect)


def camera_look_args(request: ErRequest, args: dict) -> dict | None:
    """Map an ER point from its tagged 768-square dashboard into camera coordinates."""
    tag = args.get("frame")
    if not _finite(tag, args.get("x"), args.get("y")):
        return args
    ref = next((f for f in request.frames if f.tag == int(tag)), None)
    if ref is not None and ref.part is not None:  # a closer look at a part of another frame, which is where the point belongs
        whole, left, top, width, height = ref.part
        return {**args, "frame": whole, "x": 1000 * left + args["x"] * width, "y": 1000 * top + args["y"] * height}
    if ref is None or ref.camera_rect is None:
        return args
    left, top, width, height = ref.camera_rect
    # The normalized 0 and 1000 endpoints denote the outermost pixel centers.
    x, y = (args[key] * 767 / 1000 for key in ("x", "y"))
    if not (left <= x <= left + width - 1 and top <= y <= top + height - 1):
        return None
    return {**args, "x": (x-left)*1000/max(1, width-1), "y": (y-top)*1000/max(1, height-1)}


def eligible_frames(rings: FactRings, *, start: float, end: float, now: float, limit: int = 2,
                    max_age: float = 3.0) -> tuple[Frame, ...]:
    """Frames captured in [start, end]; else the newest fresh one."""
    frames = [f for f in rings.all("frame") if start <= (f.captured_at or f.received_at) <= end]
    if not frames:
        newest = rings.latest("frame", lambda f: now - (f.captured_at or f.received_at) <= max_age)
        frames = [newest] if newest is not None else []
    return tuple(frames[-limit:])


def superseded(request: ErRequest, rings: FactRings, *, now: float) -> str | None:
    """Why the bundle's evidence no longer holds, or None."""
    if now >= request.valid_until:
        return "expired"
    if request.utterance is not None and request.transcript_version is not None:
        newer = rings.latest("transcript", lambda t: t.utterance == request.utterance
                             and t.version > request.transcript_version)
        if newer is not None:
            base = rings.latest("transcript", lambda t: t.utterance == request.utterance
                                and t.version == request.transcript_version)
            if base is None or normalize_text(newer.text) != normalize_text(base.text):
                return "transcript_corrected"
    return None


def normalize_text(text: str) -> str:
    return " ".join("".join(c.lower() if c.isalnum() else " " for c in text).split())
