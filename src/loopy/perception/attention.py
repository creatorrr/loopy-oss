"""Local visual facts and target continuity. No conversation state or motor I/O."""

from __future__ import annotations

import asyncio
import json
import math
import os
import struct
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from loopy.paths import CHECKOUT_ROOT


@dataclass(frozen=True, slots=True)
class Face:
    yaw: float
    pitch: float
    seen: float


@dataclass(frozen=True, slots=True)
class Candidate:
    # Normalized image box, confidence, and approximate calibrated gaze angles.
    x: float
    y: float
    width: float
    height: float
    confidence: float
    yaw: float
    pitch: float
    tilt: float | None = None

    def distance(self, other: Candidate) -> float:
        return math.hypot(
            self.x + self.width / 2 - other.x - other.width / 2,
            self.y + self.height / 2 - other.y - other.height / 2,
        )

    def matches(self, other: Candidate) -> bool:
        # Spatial continuity only; this does not recognize a person.
        return self.distance(other) < max(0.10, 0.7 * max(self.width, other.width))

    def continues_upward(self, other: Candidate) -> bool:
        dy = self.y + self.height / 2 - other.y - other.height / 2
        dx = self.x + self.width / 2 - other.x - other.width / 2
        return (0 < dy <= .18 and abs(dx) <= .04 and other.y + other.height / 2 < .40
                and other.pitch <= self.pitch - 2. and min(self.confidence, other.confidence) >= .8
                and 0 < .8 * self.width <= other.width <= 1.25 * self.width
                and 0 < .8 * self.height <= other.height <= 1.25 * self.height)


@dataclass(frozen=True, slots=True)
class Observation:
    sequence: int
    received_at: float
    candidates: tuple[Candidate, ...]
    # Hardware-only pair sampled at frame receipt, before landmark inference.
    commanded_yaw: float | None = None
    measured_yaw: float | None = None
    # SDK frames have no exposure-time pose. Angles are usable only after quiet
    # head motion and a fresh frame, never as accurate self-motion compensation.


class Visibility(StrEnum):
    VISIBLE = "visible"
    MISSING = "briefly_missing"
    ABSENT = "absent"


class FaceYawFeedback:
    """Remove residual image error when the physical head settles short of its target."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.trim = 0.
        self.previous = None
        self.error = None

    def adjust(self, face, observation, now, *, allowed, candidate):
        commanded, measured = observation.commanded_yaw, observation.measured_yaw
        if (not allowed or face is None or commanded is None or measured is None
                or now - face.seen > Attention.FRESH_S):
            self.reset()
            return face
        if candidate is None:
            self.previous = self.error = None
        else:
            stamp = observation.received_at
            error = candidate.yaw - measured
            if self.previous is not None:
                last_time, last_command, last_measured, last_bearing = self.previous
                dt = stamp - last_time
                if abs(candidate.yaw - last_bearing) > 7.:
                    self.trim = 0.
                # Integrate only fresh exposures while both command and head
                # are settling. A clipped target cannot wind up the correction.
                at_target = abs(commanded - (face.yaw + self.trim)) <= 1.8
                steady = max(abs(commanded - last_command), abs(measured - last_measured)) <= 8. * dt
                if 0. < dt <= .3 and steady and at_target and abs(error) > 1.4:
                    rate = math.copysign(min(5., 1.5 * (abs(error) - 1.)), error)
                    self.trim = max(-12., min(12., self.trim + rate * dt))
            self.previous = (stamp, commanded, measured, candidate.yaw)
            self.error = error
        return Face(face.yaw + self.trim, face.pitch, face.seen)


class GazeFollower:
    """Damp visual attention while it exclusively owns the head."""

    MAX_SPEED = 18.0
    MAX_ACCELERATION = 60.0

    def __init__(self, *, max_speed=None, responsive=False):
        self.max_speed = self.MAX_SPEED if max_speed is None else max_speed
        if not math.isfinite(self.max_speed) or not 1 <= self.max_speed <= 45:
            raise ValueError("Tracking speed must be between 1 and 45 deg/s")
        self.position = None
        self.velocity = (0.0, 0.0)
        self.acceleration = 112. if responsive else 155. if self.max_speed > 30 else self.MAX_ACCELERATION
        self.frequency = 6.5 if responsive else 6.
        self.active = False

    def step(self, face, dt, origin, velocity, *, active):
        if face is None:
            self.active = False
            return None
        if active and not self.active:
            self.position = origin
            self.velocity = tuple(max(-self.max_speed, min(self.max_speed, v)) for v in velocity)
        self.active = active
        if self.position is None:
            self.position = origin
        if active:
            dt = min(max(dt, 0), 0.04)
            positions, velocities = [], []
            for position, speed, target in zip(
                self.position, self.velocity, (face.yaw, face.pitch), strict=True
            ):
                # Critically damped pursuit with bounded acceleration/speed.
                # Staying below the quiet-motion threshold avoids stop/start
                # corrections; frame-age and authored-motion gates still apply.
                acceleration = max(-self.acceleration, min(
                    self.acceleration, self.frequency ** 2 * (target - position) - 2 * self.frequency * speed,
                ))
                speed = max(-self.max_speed, min(self.max_speed, speed + acceleration * dt))
                positions.append(position + speed * dt)
                velocities.append(speed)
            self.position, self.velocity = tuple(positions), tuple(velocities)
        return Face(*self.position, face.seen)


class Attention:
    """Prefer the current plausible box; require dwell before adopting another."""

    FRESH_S = 0.45
    MISSING_S = 0.9
    ACQUIRE_S = 0.25
    SETTLE_S = 0.15
    COMFORT_DEG = 4.0
    RETURN_MARGIN_DEG = 2.0
    DRIFT_S = 0.15
    FAST_DRIFT_DEG = 10.0

    def __init__(self, *, yaw_band=None, responsive=False, fixed_camera=False, conversational=False):
        self.fixed_camera = fixed_camera
        self.responsive = responsive
        self.conversational = conversational
        self.yaw_band = yaw_band or (self.COMFORT_DEG, self.RETURN_MARGIN_DEG)
        self.acquire_s = .13 if responsive else self.ACQUIRE_S
        self.settle_s = .07 if responsive else self.SETTLE_S
        self.drift_s = .075 if responsive else self.DRIFT_S
        self.missing_s = .50 if responsive else self.MISSING_S
        self.aim_period = .09 if responsive else .25
        if conversational:
            # Let a person shift in their chair. A different face must stay
            # present beyond a brief occlusion before it can claim the gaze.
            self.yaw_band = (5.5, 2.25)
            self.acquire_s = .24
            self.drift_s = .18
            self.missing_s = .80
            self.aim_period = .16
        self.visibility = Visibility.ABSENT
        self.selected: Candidate | None = None
        self.face: Face | None = None
        self.last_seen = -math.inf
        self._upper_face: Face | None = None
        self._upper_since = -math.inf
        self._previous_single = False
        self._sequence = -1
        self._pending: Candidate | None = None
        self._pending_since = 0.0
        self._quiet_since = math.inf
        self._gaze_sequence = -1
        self._selected_sequence = -1
        self._last_correction = -math.inf
        self.last_aim = -math.inf
        self._drift_direction = [0, 0]
        self._drift_since = [0.0, 0.0]
        self.ready = False
        self._search_armed = False
        self._visible_since = math.inf

    def upper_face_target(self, observation, now):
        """Hold the last observed high bearing briefly through empty, fresh camera frames."""
        face = self._upper_face
        if (face is not None and observation is not None
                and (not observation.candidates or observation.sequence == self._selected_sequence)
                and 0 <= now - observation.received_at <= self.FRESH_S
                and 0 <= now - face.seen <= .85):
            return face
        return None

    def reacquiring_upper_face(self, observation, now):
        return now - self._upper_since <= 2.0 and self.upper_face_target(observation, now) is not None

    def search_direction(self, now: float, *, allowed: bool) -> float | None:
        """Consume one glance per loss, armed by a second of ordinary attention."""
        if not allowed:
            # Self-induced loss during a look/gesture never schedules a search
            # when that gesture finishes. A fresh stable face must re-arm it.
            self._search_armed = False
            self._visible_since = math.inf
        elif self.visibility == Visibility.VISIBLE:
            if self._visible_since == math.inf:
                self._visible_since = now
            if now - self._visible_since >= 1.0:
                self._search_armed = True
        else:
            self._visible_since = math.inf
            if self._search_armed and now - self.last_seen >= 1.2:
                self._search_armed = False
                # No directional evidence from a centered face: keep still.
                center = self.selected.x + self.selected.width / 2
                if abs(center - 0.5) > 0.05:
                    return -1.0 if center > 0.5 else 1.0
        return None

    def _comfortable_angles(self, candidate: Candidate, observed_at: float):
        if self.face is None:
            return candidate.yaw, candidate.pitch
        angles = []
        for axis, (target, held) in enumerate(zip(
            (candidate.yaw, candidate.pitch), (self.face.yaw, self.face.pitch), strict=True,
        )):
            delta = target - held
            sign = 1 if delta > 0 else -1
            comfort, margin = self.yaw_band if axis == 0 else (self.COMFORT_DEG, self.RETURN_MARGIN_DEG)
            continuing = (self._drift_direction[axis] == sign
                          and abs(delta) > margin)
            direction = sign if abs(delta) > comfort or continuing else 0
            if direction != self._drift_direction[axis]:
                self._drift_direction[axis] = direction
                self._drift_since[axis] = observed_at
            persistent = observed_at - self._drift_since[axis] >= self.drift_s
            if direction and (persistent or abs(delta) >= self.FAST_DRIFT_DEG):
                # Bring the face comfortably inside the zone, not exactly center.
                held = target - direction * margin
            angles.append(held)
        return tuple(angles)

    def step(
        self, observation: Observation, now: float, *, can_correct: bool, searching: bool = False
    ) -> Face | None:
        fresh = 0 <= now - observation.received_at <= self.FRESH_S
        if not can_correct:
            self._quiet_since = math.inf
            self._drift_direction = [0, 0]
        elif self._quiet_since == math.inf:
            self._quiet_since = now

        if observation.sequence > self._sequence:
            self._sequence = observation.sequence
            candidates = observation.candidates if fresh else ()
            match = (
                min(candidates, key=self.selected.distance)
                if candidates and self.selected
                else None
            )
            rising = (self.responsive and self._previous_single and len(candidates) == 1
                      and match is not None and 0 < observation.received_at - self.last_seen <= .26
                      and self.selected.continues_upward(match))
            if match is not None and (self.selected.matches(match) or rising):
                self.selected = match
                self.last_seen = observation.received_at
                self._selected_sequence = observation.sequence
                self._pending = None
            elif (
                candidates
                and (can_correct or searching or self.selected is None)
                and (self.selected is None or now - self.last_seen > self.missing_s)
            ):
                candidate = max(
                    candidates, key=lambda c: c.width * c.height * c.confidence
                )
                if self._pending is None or not self._pending.matches(candidate):
                    self._pending_since = observation.received_at
                self._pending = candidate
                if observation.received_at - self._pending_since >= self.acquire_s:
                    if self.fixed_camera:
                        self.face = None
                    self.selected = candidate
                    self.last_seen = observation.received_at
                    self._selected_sequence = observation.sequence
                    self._pending = None
            else:
                self._pending = None
            self._previous_single = len(candidates) == 1 and self._selected_sequence == observation.sequence
            if candidates:
                selected = self.selected
                previous = self._upper_face
                continuous = previous is not None and self.last_seen - previous.seen <= .85
                if (len(candidates) == 1 and self._selected_sequence == observation.sequence
                        and selected.y + selected.height / 2 < (.48 if continuous else .40)):
                    if not continuous:
                        self._upper_since = self.last_seen
                    self._upper_face = Face(selected.yaw, selected.pitch, self.last_seen)
                else:
                    self._upper_face = None

        visible = fresh and self._selected_sequence == observation.sequence
        age = now - self.last_seen
        self.visibility = (
            Visibility.VISIBLE
            if visible
            else Visibility.MISSING
            if age <= self.missing_s
            else Visibility.ABSENT
        )
        can_aim = (
            visible
            and can_correct
            and self.selected is not None
            and observation.received_at >= self._quiet_since + self.settle_s
        )
        self.ready = can_aim
        # Debounce uses fresh frame timestamps, independently of the 4 Hz
        # correction cadence. Repeated frames cannot mature a pending drift.
        if can_aim:
            angles = ((self.face.yaw, self.face.pitch) if self.fixed_camera and self.face is not None
                      else self._comfortable_angles(self.selected, observation.received_at))
            self.last_aim = observation.received_at
        else:
            self._drift_direction = [0, 0]
        if (
            can_aim
            and self._gaze_sequence != observation.sequence
            and now - self._last_correction >= self.aim_period
        ):
            changed = self.face is None or angles != (self.face.yaw, self.face.pitch)
            self.face = Face(*angles, self.last_seen)
            if changed:
                self._last_correction = now
            self._gaze_sequence = observation.sequence
        elif self.face is not None and visible:
            self.face = Face(self.face.yaw, self.face.pitch, self.last_seen)

        if age > self.missing_s:
            self.face = None
        return self.face


class FaceDetector:
    """One bounded local worker isolates MediaPipe's NumPy 1 requirement."""

    SIZE = (320, 240)

    def __init__(self, python: str | None = None, *, eye_landmarks=False, pose_landmarks=False):
        self.eye_landmarks = eye_landmarks
        self.pose_landmarks = pose_landmarks
        root = CHECKOUT_ROOT
        self.python = python or os.environ.get(
            "REACHY_FACE_PYTHON", str(root / ".venv-face/bin/python")
        )
        self.worker = root / "src/loopy/perception/face_worker.py"
        self.process = None

    async def start(self):
        if self.process is not None:
            return
        if not Path(self.python).is_file():
            raise RuntimeError(
                "Set up .venv-face with tools/dev/face-requirements.txt before face tracking."
            )
        self.process = await asyncio.create_subprocess_exec(
            self.python,
            "-I",  # Keep SDK/GStreamer PYTHONPATH out of the NumPy 1 worker.
            "-u",
            str(self.worker),
            *(["--pose-landmarks"] if self.pose_landmarks else ["--eye-landmarks"] if self.eye_landmarks else []),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            limit=16384,
        )
        try:
            ready = await asyncio.wait_for(self.process.stdout.readline(), 15)
            if json.loads(ready) != {"ready": "0.10.18"}:
                raise RuntimeError("Unexpected face detector worker version")
        except BaseException:
            await self.close()
            raise

    async def detect(self, frame, received_at: float | None = None):
        import cv2

        if self.process is None:
            raise RuntimeError("Face detector worker is not started")
        try:
            async with asyncio.timeout(1):
                # Exactly one 320x240 BGR frame in flight; no historical queue.
                stamp = time.monotonic() if received_at is None else received_at
                self.process.stdin.write(
                    struct.pack("<d", stamp) + cv2.resize(frame, self.SIZE).tobytes()
                )
                await self.process.stdin.drain()
                result = await self.process.stdout.readline()
                if not result:
                    raise RuntimeError("Face detector worker stopped")
                return json.loads(result)
        except BaseException:
            await self.close()
            raise

    async def close(self):
        process, self.process = self.process, None
        if process is None:
            return
        if process.returncode is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass
        try:
            await asyncio.wait_for(process.wait(), 2)
        except TimeoutError:
            process.kill()
            await process.wait()
