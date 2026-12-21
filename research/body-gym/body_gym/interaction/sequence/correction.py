"""Independent reading of new speech while a gesture crosses punctuation.

The regular worker sees the original observation first. Only a silent response
to a still-carried, owned phase-3 gesture can be replaced. This code has no
access to the script, requested emotion, audio schedule or future markers.
"""

import re

OPPOSITE = {
    "nod": "shake",
    "shake": "nod",
    "delivery-delight": "delivery-disappointment",
    "delivery-disappointment": "delivery-delight",
}


def eligible(p, driver, obs):
    body, now = driver.body, driver.now()
    turn = obs.get("playback_turn")
    phrase = obs.get("playback_phrase")
    words = (obs.get("playback_words") or "").strip()
    return bool(
        p.carrying
        and turn
        and phrase
        and words
        and len(words.split()) <= 8
        and turn != p.revised
        and p.last_phrase == (turn, phrase)
        and p.kind in OPPOSITE
        and obs.get("playback_previous_gesture") == p.kind
        and p.yielded != p.last_phrase
        and p.last_interruption < p.started
        and p.started <= now < p.end
        and now - p.hearing.last_room >= 0.32
        and not obs.get("playback_words_tail")
        and not obs.get("playback_gesture_done")
        and not obs.get("system2_directed")
        and not obs.get("system2_first_observation")
        and not obs.get("new_tracker_update")
        and not driver.hold
        and body.hold_until <= now
        and body.effect is None
        and body.precise_request is None
        and body.active_cue is None
        and body.pending_cue is None
        and body.directive_token is None
        and body.speech_performance == (turn, phrase, 3)
    )


def request(p, driver, obs):
    if obs.get("celebration_phase") != 3 or not eligible(p, driver, obs):
        return False
    reading = (*p.last_phrase, obs["playback_words"].strip())
    if p.reading == reading:
        return False
    p.reading = reading
    return True


def same_evidence(before, current):
    prefix = before["playback_words"].strip()
    heard = current.get("playback_words", "").strip()
    if not heard.startswith(prefix):
        return False
    # Resolve a bare single word only when we hear a boundary after it.
    if re.fullmatch(r"[\w'’\-]+", prefix):
        return heard[len(prefix) : len(prefix) + 1] in (",", ";", ":", ".", "!", "?")
    return True


def reconsider(original, policy, obs, mark):
    """Keep priority and the original worker's directional and overlap checks."""
    if (
        not obs.get("sequence_recheck")
        or obs.get("celebration_phase") != 3
        or original.get("count")
        or original.get("celebration_yield")
        or policy.style_bank.request(obs["instruction"]) != "release"
    ):
        return original
    overlap = getattr(policy.style_bank, "speaker_overlap", None)
    motor = getattr(policy, "speech_motor", None)
    if motor is None or (overlap is not None and overlap.present(obs)):
        return original
    result = motor.propose(
        policy, dict(obs, playback_prior_words="", playback_previous_gesture="")
    )
    if result is None:
        return original
    plan, gesture = result
    if gesture == "delivery-pleased":
        gesture = "delivery-delight"
    if not plan["count"] or gesture != OPPOSITE.get(
        obs.get("playback_previous_gesture")
    ):
        return original
    return mark(plan, obs["playback_turn"], obs, gesture)


def refresh(action, origin, pose, previous, owned):
    """Update a contrary speech motion using only the pose available at handoff."""
    import numpy as np

    from body_gym.conversation_contract import FACTOR, FIELD

    from ..runtime import LIMIT
    from .brake import constrained
    from .repertoire import packet

    n = action["count"]
    axes = np.asarray(action["axes"][:n], bool)
    if n < 1 or not np.all(axes == axes[:1]):
        raise ValueError("Expected one ownership mask per correction")
    used = set(np.asarray(FIELD)[axes[0]])
    target = np.zeros((n, 9))
    target[:, FIELD] = np.asarray(action["target"][:n]) * LIMIT / FACTOR
    if previous == "shake" and action.get("playback_gesture") == "nod" and 2 in owned:
        used.add(2)
        target[:, 2] = origin[2]
    times, holds = np.asarray(action["seconds"][:n]).T
    projected = constrained(target, times, pose, used)
    new = packet(projected, times, holds, tuple(sorted(used)), pose)
    if new is not None:
        new.update(
            {
                k: action[k]
                for k in ("playback_turn", "playback_phrase", "playback_gesture")
            }
        )
    return new
