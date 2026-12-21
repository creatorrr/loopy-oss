"""Head-frame, front/back-ambiguous speech direction for the body policy."""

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
