"""Replay role-specific worker measurements on the gym's 50 Hz clock."""

import json
import math


def worker_timings(path):
    if path is None:
        return None
    rows = json.loads(path.read_bytes())["role_timings"]
    required = ("self", "room", "hold-self", "hold-room")
    if any(
        r not in rows or rows[r]["samples"] < 3 or not 0 < rows[r]["p50"] < 10
        for r in required
    ):
        raise ValueError("need measured role timings including held-head trials")
    return {k: rows[k]["p50"] for k in required}


def apply_timing(env, policy, observation, timings):
    if timings is None:
        return
    from .expressive_policy import audible_playback

    request = (
        policy.style_bank.request(observation["instruction"])
        if getattr(policy, "style_bank", None) is not None
        else None
    )
    tail = getattr(policy, "playback_words", None) is not None and observation.get(
        "playback_words_tail"
    )
    role = "self" if audible_playback(observation) and not tail else "room"
    if request == "hold":
        role = "hold-" + role
    elif request not in (None, "release"):
        role = "room"
    env.delay = math.ceil(50 * timings[role])
