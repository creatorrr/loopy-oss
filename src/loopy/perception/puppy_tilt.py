"""Observe one sustained face tilt and answer once, until the person straightens."""

import asyncio
import math
from collections import deque
from dataclasses import replace
from statistics import median

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


class SDKFaceDetector:
    """YuNet on the camera reader's frames. The SDK's daemon tracking stays independent."""

    SIZE = (320, 240)  # Coordinates shared with the existing face tracker.
    threshold = 0.75

    @staticmethod
    def model_file(*, download=False):
        """Its model in the Hugging Face cache, or None. The SDK fetches it at the first use, but Play has no access to the Hub."""
        from huggingface_hub import hf_hub_download, try_to_load_from_cache
        from reachy_mini.vision import face_detector as sdk

        where = dict(repo_id=sdk._MODEL_REPO, filename=sdk._MODEL_FILE, revision=sdk._MODEL_REVISION)
        found = hf_hub_download(**where) if download else try_to_load_from_cache(**where)
        return found if isinstance(found, str) else None

    async def start(self):
        from reachy_mini.vision.face_detector import FaceDetector

        from loopy.perception.attention import FaceDetector as LandmarkWorker

        self.model = await asyncio.to_thread(FaceDetector, score_threshold=self.threshold)
        self.landmarks = LandmarkWorker(eye_landmarks=True)
        await self.landmarks.start()

    async def detect(self, frame, received_at):
        boxes = await asyncio.to_thread(self._detect, frame)
        height, width = frame.shape[:2]
        detections = []
        for x, y, w, h in boxes:
            # Give Face Mesh the face at a useful scale, with room for tilted temples.
            x0, x1 = max(0, int((x-.35*w)*width)), min(width, math.ceil((x+1.35*w)*width))
            y0, y1 = max(0, int((y-.25*h)*height)), min(height, math.ceil((y+1.25*h)*height))
            eyes = []
            if x1 > x0 and y1 > y0:
                crop = frame[y0:y1, x0:x1]
                scale = min(self.SIZE[0]/crop.shape[1], self.SIZE[1]/crop.shape[0])
                cw, ch = max(1, round(scale*crop.shape[1])), max(1, round(scale*crop.shape[0]))
                left, top = (self.SIZE[0]-cw)//2, (self.SIZE[1]-ch)//2
                canvas = np.zeros((self.SIZE[1], self.SIZE[0], 3), dtype=np.uint8)
                canvas[top:top+ch, left:left+cw] = cv2.resize(crop, (cw, ch))
                crop_eyes = await self.landmarks.detect(canvas, received_at)
                eyes = [((x0+(u*self.SIZE[0]-left)*crop.shape[1]/cw)/width,
                         (y0+(v*self.SIZE[1]-top)*crop.shape[0]/ch)/height) for u, v in crop_eyes]
            box = (x*self.SIZE[0], y*self.SIZE[1], w*self.SIZE[0], h*self.SIZE[1], self.threshold)
            detections.append((*box, eyes) if eyes else box)
        return detections

    def _detect(self, frame):
        height, width = frame.shape[:2]
        size = (min(width, 480), max(1, round(height * min(width, 480) / width)))
        image = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        faces = self.model.detect(image)
        return [(x/size[0], y/size[1], w/size[0], h/size[1]) for x, y, w, h in (f.bbox for f in faces)]

    async def close(self):
        if hasattr(self, "landmarks"):
            await self.landmarks.close()
        self.model = None


def eye_line_tilt(eyes, pose, calibration):
    """Measure eye-line roll against gravity at the face's bearing."""
    pixels = np.asarray(eyes, dtype=float) * (calibration.width, calibration.height)
    if pixels.shape != (2, 2) or not np.isfinite(pixels).all():
        return None
    points = cv2.undistortPoints(pixels.reshape(-1, 1, 2), calibration.K, calibration.D).reshape(2, 2)
    rotation = Rotation.from_euler("xyz", pose[:3], degrees=True).as_matrix() @ calibration.T_head_cam[:3, :3]
    rays = np.column_stack((points, np.ones(2))) @ rotation.T
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    line = rays[1] - rays[0]
    if np.linalg.norm(line) < .025:
        return None
    forward = rays[0] + rays[1]
    forward /= np.linalg.norm(forward)
    left = np.cross((0., 0., 1.), forward)
    length = np.linalg.norm(left)
    if length < .4:
        return None
    left /= length
    up = np.cross(forward, left)
    angle = math.degrees(math.atan2(line @ up, line @ left))
    angle = (angle + 90) % 180 - 90  # Either ordering of the eyes gives the same slope.
    return angle if math.isfinite(angle) and abs(angle) <= 55 else None


def ease(age, duration):
    u = min(1., max(0., age / duration))
    return u * u * (3 - 2 * u)


class PuppyTilt:
    max_roll = 15.0
    trigger_deg = 13.
    # Includes the ear lead and head travel, then a beat at the apex.
    gesture_seconds = 1.15

    def __init__(self, direction):
        self.direction = direction
        self.responses = 0
        self.limited = 0
        self.angle = self.raw_angle = None
        self.angles = deque(maxlen=3)
        self.neutral = None
        self.last_side = 0.
        self.reference = None
        self.last_seen = -math.inf
        self.reset()

    def reset(self):
        self.angles.clear()
        self.phase = "waiting"
        self.armed = False
        self.pending = None
        self.since = 0.
        self.roll = self.requested = self.pitch_change = 0.
        self.owns_ear = False

    def _dwell(self, label, stamp, seconds):
        if label != self.pending:
            self.pending, self.since = label, stamp
        return stamp - self.since >= seconds

    def _answer(self, angle, stamp):
        return self._dwell("right" if angle > 0 else "left", stamp, .20)

    def _lost(self, gap):
        self.armed = False
        # The first tilt can briefly crop the other person's eyes out of
        # the image. Keep their upright reference through that beat only.
        # The opposite tilt still requires three fresh readings and dwell.
        if not self.last_side or gap > 2.:
            self.neutral = None
            self.last_side = 0.

    def _magnitude(self, angle):
        return min(self.max_roll, .75 * abs(angle))

    def _pose(self, pose, roll, pitch, ear):
        changes = {self.ear: getattr(self.base, self.ear) + self.ear_offset * ear} if self.owns_ear else {}
        return replace(pose, roll=self.base.roll + (self.roll - self.base.roll) * roll,
                       pitch=self.base.pitch + self.pitch_change * pitch, **changes)

    def step(self, now, pose, candidate, stamp, *, allowed, ears_free=True, fit_tilt=None):
        angle = candidate.tilt if candidate is not None and 0 <= now - stamp <= .4 else None
        self.raw_angle = angle
        if not allowed:
            self.reset()
            return pose
        if angle is not None:
            gap = stamp - self.last_seen
            if gap > .3:
                self.angles.clear()
                self.pending = None
            if gap > .4 and self.phase == "waiting":
                self._lost(gap)
            if gap > 0 or not self.angles:
                self.angles.append(angle)
            self.last_seen = stamp
            angle = median(self.angles)
        self.angle = angle
        if self.neutral is None and angle is not None:
            # Calibrating on a 13° lean made straightening up look like
            # an invitation to tilt the other way.
            if abs(angle) > 8:
                self.pending = None
            else:
                if self.pending != "calibrating" or abs(angle - self.reference) > 3:
                    self.reference, self.pending, self.since = angle, "calibrating", stamp
                if stamp - self.since >= .16:
                    self.neutral = (self.reference + angle) / 2
                    self.armed, self.pending = True, None
            return pose
        if angle is not None:
            angle -= self.neutral
        # A simultaneous ear-only performance can take the accent away,
        # without ending the head gesture or restarting the ear mid-beat.
        self.owns_ear &= ears_free
        if self.phase == "return":
            age = now - self.start
            result = self._pose(pose, self.head * (1 - ease(age, .39)),
                                self.pitch * (1 - ease(age - .18, .27)),
                                self.accent * (1 - ease(age, .45)))
            if age >= .45:
                self.reset()
            return result
        if self.phase == "tilted":
            age = now - self.start
            released = angle is not None and angle * self.observed_sign <= 6
            if released:
                released = self._dwell("released", stamp, .20)
            else:
                self.pending = None
            if age >= self.gesture_seconds or now - self.last_seen > .4 or released:
                self.phase, self.start = "return", now
            else:
                # Give pitch a short lead, then bring the roll back first.
                self.pitch = ease(age, .24)
                self.head = ease(age - .07, .39)
                self.accent = ease(age, .16)
            return self._pose(pose, self.head, self.pitch, self.accent)
        if angle is None:
            self.pending = None
            if now - self.last_seen > .4:
                self._lost(now - self.last_seen)
        elif abs(angle) <= 6 or abs(self.angle) <= 5:
            if self._dwell("neutral", stamp, .14):
                self.armed = True
                if abs(self.angle) < abs(self.neutral):
                    self.neutral = self.angle
        elif (self.armed or self.last_side * angle < 0) and abs(angle) >= self.trigger_deg:
            if self._answer(angle, stamp) and len(self.angles) == 3:
                sign = 1 if self.direction == "mirror" else -1
                requested = sign * math.copysign(self._magnitude(angle), angle)
                roll, pitch = fit_tilt(pose, requested) if fit_tilt else (requested, pose.pitch)
                # Let the torso unwind while the person is still asking.
                # Do not consume the one reply on a motionless endpoint.
                if fit_tilt and (roll - pose.roll) * math.copysign(1., requested) < 5:
                    return pose
                self.armed, self.phase, self.start = False, "tilted", now
                self.observed_sign = self.last_side = math.copysign(1., angle)
                self.requested, self.roll = requested, roll
                self.ear = "right" if self.requested > 0 else "left"
                self.owns_ear = ears_free
                self.base = pose
                self.pitch_change = pitch - pose.pitch
                self.limited += abs(self.roll - self.requested) > .01
                self.head = self.pitch = self.accent = 0.
                self.ear_offset = -20. if self.ear == "right" else 20.
                self.responses += 1
                self.pending = None
        else:
            self.pending = None
        return pose

    def status(self):
        return dict(direction=self.direction, phase=self.phase, armed=self.armed, eye_tilt_deg=self.angle,
                    raw_eye_tilt_deg=self.raw_angle,
                    neutral_deg=self.neutral, trigger_deg=self.trigger_deg, max_roll_deg=self.max_roll,
                    requested_roll_deg=self.requested, target_roll_deg=self.roll,
                    pitch_change_deg=self.pitch_change, limited=self.limited, responses=self.responses)
