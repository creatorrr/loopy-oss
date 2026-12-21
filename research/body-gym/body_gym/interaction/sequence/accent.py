"""Style an approved positive gesture, with no power to start or suppress one."""

from functools import lru_cache

import numpy as np

from .repertoire import archive
from .variety import Reader

STYLES = {
    "success1": "achievement",
    "success2": "achievement",
    "amazed1": "wonder",
    "surprised1": "wonder",
    "grateful1": "gratitude",
    "loving1": "fondness",
    "relief1": "relief",
    "laughing2": "amusement",
}


@lru_cache(maxsize=1)
def load(folder):
    return Reader(folder / "model"), archive(folder)


def select(
    reader,
    obs,
    act,
    action,
    evidence=None,
    *,
    context=False,
    threshold=0.80,
    focus=False,
):
    words = obs.get("playback_words", "").strip()
    if (
        act != "delivery-delight"
        or action.get("playback_gesture")
        not in ("delivery-delight", "delivery-pleased")
        or not words
        or not obs.get("playback_turn")
        or action.get("playback_turn") != obs.get("playback_turn")
        or action.get("playback_phrase") != obs.get("playback_phrase")
        or obs.get("playback_words_tail")
        or obs.get("playback_gesture_done")
        or obs.get("system2_directed")
    ):
        return None
    if context:
        words = (obs.get("playback_prior_words", "") + obs["playback_words"]).strip()
    if reader is not None:
        if focus:
            from .focus import opening

            words = opening(obs) or words
        label, p, _ = reader.read(words)
    else:
        if (
            not evidence
            or evidence.get("turn") != obs.get("playback_turn")
            or evidence.get("phrase") != obs.get("playback_phrase")
            or evidence.get("words", "").strip() != words
        ):
            return None
        label, p = evidence["label"], evidence["probability"]
    if not (0.0 <= p <= 1.0):
        raise ValueError("Invalid style probability")
    return dict(
        label=label, probability=p, accent=STYLES.get(label) if p >= threshold else None
    )


def movement(kind, source, old):
    """Deltas use the established roll, pitch and antenna axes only.

    Preserve a single trajectory for each accepted cue. All angles are degrees.
    Source rows follow the per-clip 50 Hz resampling in prepare_motion.
    """

    def clip(name, *points):
        bank = source if name in source else old
        return bank[name][list(points)].copy()

    t = [0.44, 0.56, 0.56, 0.36]
    h = [0, 0.08, 0, 0]
    y = np.zeros((4, 9))
    if kind == "achievement":
        # Swing across and rise out of the dip, as the antennas open wide.
        hoop = clip("success2", 64, 74, 103, 108)
        clap = clip("success1", 49, 57, 78, 93)
        y[:, :2] = hoop[:, :2] * [0.54, 0.68] + clap[:, :2] * 0.36
        y[:, 4:6] = clap[:, 4:6] * 0.72
        y[3] *= 0.44
    elif kind == "wonder":
        # The asymmetric antenna follows the movement of the head.
        a = clip("amazed1", 36, 81, 104, 69)
        b = clip("surprise", 46, 61, 53, 42)
        y[:, :2] = a[:, :2] * [0.36, 0.64] + b[:, :2] * [0.15, 0.25]
        y[:, 4:6] = a[:, 4:6] * 0.30 + b[:, 4:6] * 0.62
        y[:, 4] += clip("discovering", 10, 26, 48, 88)[:, 4] * 0.60
        y[3] *= 0.48
    elif kind == "fondness":
        # Map the broad recorded turn into a head tip. Heading stays free.
        a = clip("loving1", 33, 53, 68, 86)
        y[:, 0] = a[:, 3] * 0.30
        y[:, 1] = a[:, 1] + clip("nodding", 20, 35, 46, 73)[:, 1] * 0.20
        y[:, 4:6] = a[:, 4:6] * 1.5 - clip("inquiring1", 43, 47, 53, 73)[:, 4:6] * 0.36
        t, h = [0.44, 0.56, 0.44, 0.32], [0, 0, 0.24, 0]
    elif kind == "gratitude":
        a = clip("grateful1", 14, 43, 76, 103)
        y[:, 0] = a[:, 0] + a[:, 3] * 0.23
        y[:, 1] = a[:, 1] + clip("nodding", 24, 35, 48, 73)[:, 1] * 0.46
        y[:, 4:6] = clip("inquiring1", 43, 47, 52, 73)[:, 4:6] * 0.52
        y[3] *= 0.40
        t, h = [0.44, 0.48, 0.48, 0.40], [0, 0.20, 0, 0]
    elif kind == "relief":
        a = clip("relief1", 41, 62, 85, 105)
        y[:, :2] = a[:, :2] * [1.7, 1.35]
        y[:, 4:6] = a[:, 4:6] * 0.28
        y[3] *= 0.36
    elif kind == "amusement":
        a = clip("laughing2", 19, 38, 72, 105)
        b = clip("surprise", 45, 55, 45, 55)
        y[:, :2] = a[:, :2] * 0.86
        y[1::2, 1] = -y[1::2, 1] * 0.74
        y[2:, 0] *= -1
        y[:, 4:6] = a[:, 4:6] * 1.6 + b[:, 4:6] * 0.36
        t, h = [0.40, 0.48, 0.44, 0.48], [0, 0.04, 0, 0.08]
    else:
        raise ValueError("Unregistered accent")
    return y, t, h
