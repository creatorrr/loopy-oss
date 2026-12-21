"""One fresh decision as a short completed opening gives way to the next phrase."""

import numpy as np

from .focus import opening

POSITIVE = ("delivery-delight", "delivery-pleased")


def eligible(driver, obs):
    b, p, t = driver.body, driver.extra, driver.now()
    age = obs.get("playback_turn_age", 0)
    return bool(
        p.pickup
        and obs.get("playback_turn")
        and obs.get("playback_phrase")
        and 0.38 <= age <= 4.0
        and 0 <= obs.get("playback_phrase_age", 1) < 0.44
        and len(obs.get("playback_words", "").split()) == 1
        and opening(obs)
        and not driver.hold
        and t >= b.hold_until
        and p.end <= t + 0.03
        and t - p.hearing.last_room >= 0.32
        and t - p.last_interruption >= age
        and not obs.get("system2_first_observation")
        and b.precise_request is None
        and b.effect is None
        and b.active_cue is None
        and b.pending_cue is None
        and b.directive_token is None
        and b.speech_performance is None
    )


def wake(driver):
    current = driver.body.marked_playback.observation(driver.now())
    return current.get("playback_turn") not in driver.pickups and eligible(
        driver, current
    )


def request(driver, obs):
    if (
        obs.get("playback_turn") in driver.pickups
        or not eligible(driver, obs)
        or obs["remaining"][0] > 0.03
    ):
        return False
    driver.pickups.add(obs["playback_turn"])
    return True


def proposal(words, policy, obs, original):
    """A first gesture can be offered before the usual pause between two gestures."""
    from body_gym.streaming_speech import audible_prefix

    if (
        original is None
        or original.get("count")
        or not obs.get("sequence_pickup")
        or obs.get("playback_phrase_age", 1) >= 0.20
        or obs["remaining"][0] > 0.03
        or not opening(obs)
        or not obs.get("playback_turn")
        or not obs.get("playback_phrase")
        or obs.get("system2_first_observation")
        or policy.style_bank.request(obs["instruction"]) != "release"
    ):
        return original
    motor = getattr(policy, "speech_motor", None)
    overlap = getattr(policy.style_bank, "speaker_overlap", None)
    if (
        motor is None
        or (overlap is not None and overlap.present(obs))
        or np.max(abs(audible_prefix(obs)[-3200:]), initial=0) <= 0.008
    ):
        return original
    result = motor.propose(policy, obs)
    if result and result[0].get("count") and result[1] in POSITIVE:
        plan, gesture = result
        return words.mark(plan, obs["playback_turn"], obs, gesture)
    return original


def current(driver, obs, heard):
    return eligible(driver, heard) and all(
        obs.get(k) == heard.get(k)
        for k in (
            "playback_turn",
            "playback_phrase",
            "playback_prior_words",
            "playback_words",
        )
    )
