"""Optional learned initiation with the existing geometric executors."""

import math
from statistics import median

from loopy.perception.mirror_policy import MirrorPolicy, Offer, Sample
from loopy.perception.puppy_tilt import PuppyTilt


def observation(face, stamp, tilt, movement, listening, talking):
    angle = None
    if tilt is not None and tilt.neutral is not None and face.tilt is not None:
        angle = face.tilt - tilt.neutral
    w = h = None
    if (
        movement is not None
        and movement.reference is not None
        and face.x > 0.02
        and face.y > 0.02
        and face.x + face.width < 0.98
        and face.y + face.height < 0.98
        and face.width > 0.04
        and face.height > 0.06
    ):
        w = math.log(face.width / movement.reference[0])
        h = math.log(face.height / movement.reference[1])
    return Sample(stamp, angle, w, h, face.confidence, listening, talking)


class ResponsiveTilt(PuppyTilt):
    # The upright rearm region ends at six degrees. Magnitudes beyond this
    # still require two agreeing exposures and a positive learned decision.
    trigger_deg = 7.0

    def __init__(self, direction):
        super().__init__(direction)
        self.gain = 0.0
        self.permit = False
        self.permit_stamp = -math.inf
        self.upright = None

    def _magnitude(self, angle):
        # Fast starts can catch a rising tilt. On confident detections use
        # more of the current angle. Retain the same sign, limits and fit.
        median_size = super()._magnitude(angle)
        latest = super()._magnitude(self.raw_angle - self.neutral)
        return median_size + self.gain * max(0.0, latest - median_size)

    def _answer(self, angle, stamp):
        return bool(
            self.permit
            and self.permit_stamp == stamp
            and self.raw_angle is not None
            and self.neutral is not None
            and (self.raw_angle - self.neutral) * angle > 0
            and self.upright is not None
            and (angle + self.neutral - self.upright) * math.copysign(1.0, angle) > 6.0
        )


class MirrorSession:
    def __init__(self, policy):
        self.policy = policy
        self.frames = 0
        self.reset()

    @classmethod
    def load(cls, path):
        return cls(MirrorPolicy(path))

    def reset(self):
        self.last = -math.inf
        self.previous = None
        self.upright = None
        self.early = []
        self.rest_size = None
        self.offer = Offer()
        self.lean = 0
        self.policy.reset()

    def update(
        self, now, face, stamp, tilt, movement, *, listening=False, talking=False
    ):
        """Call between face observation and the tracker's step in a free slot."""
        if tilt is not None:
            tilt.permit = False
        if face is None or not 0 <= now - stamp <= 0.35:
            self.lean = 0
            if now - self.last > 1.0:
                self.reset()
            elif now - self.last > 0.4:
                self.policy.reset()
            return
        if stamp <= self.last:
            return
        if stamp - self.last > 1.0 or (
            self.previous is not None and not self.previous.matches(face)
        ):
            self.reset()
        self.previous = face
        self.last = stamp
        self.frames += 1
        sample = observation(face, stamp, tilt, movement, listening, talking)
        self.offer = self.policy.observe(sample)
        # For a short camera dropout, remember where the face rested. The
        # tracker can reacquire mid-gesture and mistake the return for a fresh
        # invitation in the other direction. This veto cannot initiate motion.
        if tilt is not None:
            if (
                self.upright is None
                and face.tilt is not None
                and math.isfinite(face.tilt)
            ):
                self.early.append(face.tilt)
                if len(self.early) >= 3:
                    self.upright = median(self.early)
                elif tilt.neutral is not None:
                    self.upright = tilt.neutral
            tilt.permit = bool(
                self.offer.tilt
                and self.upright is not None
                and sample.angle is not None
                and (face.tilt - self.upright) * sample.angle > 0
                and abs(face.tilt - self.upright) > 6.0
            )
            tilt.gain = self.policy.gain(self.offer.tilt_score)
            tilt.permit_stamp = stamp
            tilt.upright = self.upright
        if movement is not None and self.rest_size is None:
            self.rest_size = movement.reference
        # Hysteresis applies only after the model initiated a lean. Release on
        # return, disagreement, lost geometry or a competing tilt.
        value = sample.movement()
        if value is None or not math.isfinite(value) or self.offer.tilt:
            self.lean = 0
        elif self.offer.lean and self.rest_size:
            size = min(
                math.log(face.width / self.rest_size[0]) * self.offer.lean,
                math.log(face.height / self.rest_size[1]) * self.offer.lean,
            )
            self.lean = self.offer.lean if size > math.log(1.08) else 0
        elif self.lean * value < math.log(1.08):
            self.lean = 0

    def frame(self, now, motion):
        from loopy.perception.attention import Visibility

        single = (
            motion.observation is not None
            and len(motion.observation.candidates) == 1
            and motion.attention.visibility == Visibility.VISIBLE
        )
        face = motion.attention.selected if single else None
        stamp = motion.attention.last_seen
        policy = motion.body_policy
        fresh = face is not None and stamp > self.last
        voice = getattr(policy, "last_room_voice", None)
        clock = getattr(policy, "marked_playback", None)
        self.update(
            now,
            face,
            stamp,
            motion.puppy_tilt,
            motion.face_movement,
            listening=voice is not None and 0 <= now - voice[1] < 0.32,
            talking=bool(
                fresh
                and clock is not None
                and clock.observation(now).get("playback_turn")
            ),
        )

    def status(self):
        return dict(
            frames=self.frames,
            lean=self.lean,
            tilt=self.offer.tilt,
            tilt_score=self.offer.tilt_score,
            lean_score=self.offer.lean_score,
        )
