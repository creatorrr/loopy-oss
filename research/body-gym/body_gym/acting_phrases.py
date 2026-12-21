"""Timed expressive demonstrations for a stationary, voice-led tabletop robot."""


def phrased_goals(label, style, side, arousal, valence, amount=1.0):
    """Shape the body and both ears while preserving the current speaker heading."""
    congruence = -valence if label == "disappointment" else valence
    size = amount * (0.78 + 0.28 * arousal + 0.07 * congruence)
    size *= 0.56 + 0.44 * style.amplitude
    tempo = (0.70 + 0.30 * style.tempo) * (1.09 - 0.21 * arousal)
    asymmetry = (style.ears[0] - style.ears[1]) * 0.13

    # Pitch is positive down. Ear excursions are anatomical, positive out.
    # Each entry is travel, dwell, pitch, roll, forward, height, right and left.
    if label == "delight":
        # Spring up, rebound, then rise a second time with a lighter ear flick.
        beats = (
            (0.23, 0, 3, 0, -0.6, -2.4, 1, 2),
            (0.46, 0.04, -9, 1.4, 2.0, 5.9, 29 + asymmetry, 25),
            (0.36, 0, 1, -1.2, 0.4, -0.9, 3, 2),
            (0.38, 0.12, -7, 0.8, 1.7, 4.2, 17, 20 - asymmetry),
        )
    elif label == "curiosity":
        # A single ear notices first, then the muzzle reaches and the tilted
        # head holds on the subject. Keep the two ears clearly asymmetric.
        beats = (
            (0.24, 0.06, 0, 1.2, 0.3, 0, -6, 19),
            (0.55, 0.25, -2.8, 11.8 + abs(style.posture[0]) * 0.18, 5.0, 1.8, -8, 37),
            (0.39, 0.19, -1.4, 9.5, 3.9, 1.0, -5, 27),
        )
    else:
        # Lose height, withdraw, and sustain a downward gaze. Both ears settle
        # out to the sides over a slower final beat.
        beats = (
            (0.28, 0.02, 2.8, 0, -0.7, -0.9, 6, 5),
            (0.61, 0.08, 13.4, 0.6, -3.7, -5.2, 45 + asymmetry, 46),
            (0.45, 0.32, 13.2, 0.45, -3.3, -4.8, 54, 53 - asymmetry),
        )
    result = []
    for travel, dwell, pitch, roll, forward, height, right, left in beats:
        if label == "curiosity" and side < 0:
            right, left = left, right
        axes = dict(
            pitch_deg=pitch * size,
            roll_deg=side * roll * size,
            forward_mm=forward * size,
            height_mm=height * size,
            right_antenna_deg=-10 - right * size,
            left_antenna_deg=10 + left * size,
        )
        result.append((axes, travel * tempo, dwell * tempo))
    return result
