"""Pinned fictional Gemini responses. No listening or recorded session inputs."""

import hashlib
import json
import re

from .scenes import V13, V14, playback, scene

FILES = {
    "generated-test": (
        V13,
        "test",
        60,
        "698db7f7cdcbbea7bd75b698f3a5d09f3b7dc0fe8ccfb39e53a1d5967a18b5af",
    ),
    "generated-prospective": (
        V14,
        "prospective",
        24,
        "33776843ebef4cacc54212acca406f6d18dbb25bd8f65153c9a6636077c9cf3a",
    ),
}


def check(root, split, expected, digest):
    fingerprint = hashlib.sha256()
    count = 0
    for doc in sorted((root / split).glob("*/clips.json")):
        if doc.resolve() != doc.absolute():
            raise ValueError("Aliased playback")
        raw = doc.read_bytes()
        item = json.loads(raw)
        if item["model"] != "gemini-3.8-live" or item["voice"] not in (
            "Aoede",
            "Kore",
            "Charon",
            "Puck",
        ):
            raise ValueError("Unexpected source")
        fingerprint.update(doc.parent.name.encode())
        fingerprint.update(hashlib.sha256(raw).digest())
        for row in item["clips"]:
            if not re.fullmatch("[a-z-]+", row["act"]):
                raise ValueError("Unexpected clip")
            wave = doc.with_name(row["act"] + ".wav")
            if wave.resolve() != wave.absolute():
                raise ValueError("Aliased audio")
            fingerprint.update(hashlib.sha256(wave.read_bytes()).digest())
            count += 1
    if count != expected or fingerprint.hexdigest() != digest:
        raise ValueError("Generated playback archive differs")


def catalog(name):
    from numpy import any as nonzero

    source = FILES[name]
    # Materialize all scenes locally, before sending any observation.
    check(*source)
    group = [scene(row) for row in playback(source[1])]
    if (
        len({s.key for s in group}) != len(group)
        or len(group) != source[2]
        or any(
            s.role != "own" or nonzero(s.pair[:, 0]) or s.direct_marks for s in group
        )
    ):
        raise ValueError("Expected only generated speech with the provider clock")
    return group
