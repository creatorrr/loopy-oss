"""Causal speech choice. The simulator and live actor use the same decoder."""

from dataclasses import dataclass

import numpy as np

from .scripts import ACTIONS, role


@dataclass(frozen=True)
class Decision:
    action: str
    intent: str
    probability: float
    reason: str


def context(obs):
    value = obs.get("playback_previous_gesture")
    if value == "delivery-delight":
        value = "delivery-pleased"
    return ACTIONS.index(value) if value in ACTIONS else 0


def eligible(obs):
    return bool(
        obs.get("playback_turn")
        and obs.get("playback_phrase") is not None
        and not obs.get("playback_words_tail")
        and obs.get("playback_words", "").strip()
        and not obs.get("playback_gesture_done")
        and obs.get("remaining", [0.0])[0] <= 0.06
        and "celebration_phase" not in obs
    )


def choose(obs, prob):
    scores, roles, changes = prob
    y = int(np.argmax(scores))
    act = ACTIONS[y]
    p = float(scores[y])

    def result(reason):
        return Decision(act if reason == "start" else "wait", act, p, reason)

    if not eligible(obs) or not y:
        return result("defer")
    if p < 0.65 or int(np.argmax(roles)) != role(y):
        return result("ambiguous")
    if int(np.argmax(changes)) not in (1, 3):
        return result("sustain")
    words = obs["playback_words"].strip()
    if act == "double-take" and not obs.get("playback_prior_words", "").strip():
        return result("no-prior-clause")
    if len(words.split()) < 2 and (
        act == "quotation" or not words.endswith((".", "!", "?"))
    ):
        return result("short")
    return result("start")


def packet(name, origin):
    from loopy.motion.speech_motion import _BEATS, _packet, narration_plan

    if name in ("quotation", "double-take"):
        return narration_plan(name, origin)
    if name == "uncertain":
        return _packet(
            ((8, 0), (11, 2), (10, 0), (8, 0)),
            dict(
                roll=(-7, 8, 4, 0),
                pitch=(1, 4, 2, 0),
                right=(-8, -43, -31, -10),
                left=(39, 9, 33, 11),
            ),
            origin,
        )
    timing, axes = _BEATS[name]
    if name == "nod":
        axes = dict(axes, right=(-18, -33, -19, -27), left=(23, 38, 25, 32))
    return _packet(timing, axes, origin)
