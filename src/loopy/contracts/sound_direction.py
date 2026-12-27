"""The microphone array's answers about where sounds come from, relative to the head and the same for front and back.

``judgment.whence`` makes a place in the room of them."""

import math

MAX_DIRECTION_AGE_S = 0.4


def direction_features(bearing_deg, speech, age_s):
    """Valid reading, speech detected, lateral component (+left), age fraction."""
    if (
        bearing_deg is None
        or type(speech) is not bool
        or not math.isfinite(bearing_deg)
        or not -90 <= bearing_deg <= 90
        or not 0 <= age_s <= MAX_DIRECTION_AGE_S
    ):
        return [0.0] * 4
    lateral = math.sin(math.radians(bearing_deg)) if speech else 0.0
    return [1.0, float(speech), lateral, age_s / MAX_DIRECTION_AGE_S]


# What the robot's own array really answers, from three recorded sessions on 25 December 2026 and the calibration of 11 October.
# It is made for voices. Of loud noises shorter than 0.2 s it answers four in ten, claps among them, and of longer ones three in four.
LATE_S = 0.19  # an answer comes this long after the sound, and hardly ever later than HEARD_S
HEARD_S = 0.55
SAME_DEG = 24.0  # as far apart as two answers about one sound may be


class Fresh:
    """Whether an answer of the array is about something it has only just heard.

    Asked ten times a second, it repeats its last angle until it hears something else, four times in five. So what it says
    after a noise may well be where somebody spoke before it. The flag is called speech, and marks whatever is new: a bang or a
    rustle has it as well as a voice. It may be gone again before anybody asks, but then the angle has changed.
    """

    CHANGED_DEG = 3.0

    def __init__(self):
        self.last = None

    def __call__(self, bearing, flag) -> bool:
        before, self.last = self.last, bearing
        return bearing is not None and (flag or before is not None and abs(bearing - before) > self.CHANGED_DEG)
