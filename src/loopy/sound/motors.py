"""How loud Loopy's own motors are at its microphone, by how fast they are sent about.

Its ears have to expect that, or a dance goes on to its own noise after the song has been cut. Measured on 25 December 2026 in 40 s of
dancing without any other sound, one dance that was asked for without music and one that went on after its song. It is 7 dB louder or
quieter than this from one tenth of a second to the next. ``body_gym.v70.whirr`` makes the sound itself.
"""

from __future__ import annotations

import math

import numpy as np

HEAD, EAR = -41.0, -46.0  # dBFS at 100 degrees or millimetres a second, the first for head and torso together, the other for each ear
RISES = 1.5  # the power goes with this power of the speed
LAG_S = 0.1  # the head follows what it is sent like this, and an ear at once
SOUNDS_S = 0.05  # and they are heard so long after it was sent, before all that the microphone adds


def speeds(before, after, seconds):
    """(head with torso, right ear, left ear) between two poses in ``FIELDS`` order."""
    v = (np.asarray(after, float) - np.asarray(before, float)) / seconds
    head = v[0], v[1], v[2] - v[3], v[3], *(1000 * v[6:9])
    return math.sqrt(sum(x * x for x in head)), abs(v[4]), abs(v[5])


class Expected:
    """How strong their sound should be, from the poses that are sent one after the other."""

    def __init__(self):
        self.at, self.sent, self.follows = -math.inf, None, None

    def __call__(self, at, pose) -> float:
        """The power to be heard ``SOUNDS_S`` later. A full tone is 1."""
        pose, seconds = np.array(pose, float), at - self.at
        if not 0 < seconds < 0.5:
            self.at, self.sent, self.follows = at, pose, pose
            return 0.0
        follows = self.follows + (1 - math.exp(-seconds / LAG_S)) * (pose - self.follows)
        head, ears = speeds(self.follows, follows, seconds)[0], speeds(self.sent, pose, seconds)[1:]
        self.at, self.sent, self.follows = at, pose, follows
        return sum(10 ** (loud / 10) * (v / 100) ** RISES for loud, v in zip((HEAD, EAR, EAR), (head, *ears), strict=True))
