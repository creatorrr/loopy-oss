"""Summarize motion of one tracked face and optionally mirror a change in distance."""

import math
from collections import deque
from dataclasses import replace
from statistics import median

from loopy.motion.expression import CLAMP


class FaceMovement:
    def __init__(self, *, mirror_distance=False):
        self.mirror_distance = mirror_distance
        self.reset()

    def reset(self):
        self.frames = deque(maxlen=3)
        self.previous = self.reference = self.heading = None
        self.stamp = self.note_at = -math.inf
        self.note = None
        self.distance = self.pending = 0
        self.pending_at = 0.
        self.release()

    def release(self):
        self.origin = None
        self.offset = 0.

    def observe(self, face, stamp):
        """Use unique camera exposures, a base-relative bearing and relative face size."""
        if face is None or stamp <= self.stamp:
            return False
        if self.previous is None or stamp - self.stamp > .45 or not self.previous.matches(face):
            self.frames.clear()
            self.reference = self.heading = self.note = None
            self.distance = self.pending = 0
        self.stamp, self.previous = stamp, face
        self.frames.append((face.yaw, face.width, face.height))
        if len(self.frames) < 3:
            return False
        yaw, width, height = map(median, zip(*self.frames, strict=True))
        if self.heading is None:
            self.heading = yaw
        changes = []
        if abs(yaw - self.heading) >= 6 and stamp - self.note_at >= .45:
            changes.append("moved to Loopy's left" if yaw > self.heading else "moved to Loopy's right")
            self.heading = yaw
        # A clipped or turned face can appear smaller without moving away.
        inside = (face.x > .02 and face.y > .02 and face.x + face.width < .98
                  and face.y + face.height < .98 and width > .04 and height > .06)
        if inside:
            if self.reference is None:
                self.reference = width, height
            wr, hr = width / self.reference[0], height / self.reference[1]
            next_distance = self.distance
            if min(wr, hr) >= 1.18:
                next_distance = 1
            elif max(wr, hr) <= 1 / 1.18:
                next_distance = -1
            elif max(abs(math.log(wr)), abs(math.log(hr))) <= math.log(1.08):
                next_distance = 0
            if next_distance != self.pending:
                self.pending, self.pending_at = next_distance, stamp
            if self.distance != self.pending and stamp - self.pending_at >= .18:
                self.distance = self.pending
                changes.append({1: "appears closer", -1: "appears farther away",
                                0: "returned to its earlier apparent distance"}[self.distance])
        else:
            self.pending = self.distance
            self.pending_at = stamp
        if changes:
            self.note = "The tracked face " + " and ".join(changes) + "."
            self.note_at = stamp
        return bool(changes)

    def lean(self, now, dt, pose, *, visible, direction=None):
        if not self.mirror_distance:
            return pose
        if direction is None:
            direction = self.distance
        if direction not in (-1, 0, 1):
            raise ValueError("Unknown lean direction")
        target = .007 * direction if visible and 0 <= now - self.stamp < .35 else 0.
        if not target and abs(self.offset) < .00005:
            if self.origin is None:
                return pose
            x, y, _ = self.origin
            self.release()
            return replace(pose, x=x, y=y)
        if self.origin is None:
            self.origin = pose.x, pose.y, math.radians(pose.yaw)
        # Anchor at gesture entry, even when the policy holds the previous output.
        self.offset += (target - self.offset) * -math.expm1(-min(.04, max(0., dt)) / .24)
        x, y, yaw = self.origin
        return replace(pose, x=max(-CLAMP["x"], min(CLAMP["x"], x + self.offset * math.cos(yaw))),
                       y=max(-CLAMP["y"], min(CLAMP["y"], y + self.offset * math.sin(yaw))))
