"""A locked lexical holdout and independent timed interruptions with two new voices."""

import json

import numpy as np

from ..evaluate import TAGS
from ..panel import audio
from .scenes import Scene, place


def generate(root, panel):
    folder = root / "heldout"
    items = json.loads((folder / "catalog.json").read_bytes())
    if len(items) != 48:
        raise ValueError("Incomplete lexical holdout")

    def clip(n):
        key = items[n]["id"]
        return audio(dict(path=folder / (key + ".wav"), id=key))

    def compose(i, mode, reply=None, onset=0):
        data = items[i]
        wave = clip(i)
        end = max(len(wave), 0 if reply is None else onset * 320 + len(reply))
        pair = np.zeros((((end + 319) // 320 + 130) * 320, 2), np.float32)
        place(pair, wave, 0, 1)
        if reply is not None:
            place(pair, reply, onset, 0)
        key = data["id"] if mode == "own" else mode + "-" + data["id"]
        return Scene(
            key,
            pair,
            [(0, len(wave), data["marks"])],
            mode,
            TAGS.get(data["goal"], data["goal"]),
            direct_marks=True,
            cue=data["cue"],
            onset=None if reply is None else onset,
        )

    if panel == "heldout":
        for i in range(len(items)):
            yield compose(i, "own")
        return
    if panel != "duet":
        raise ValueError(panel)
    for g in range(12):
        i = g * 4
        # Each room line is an unrelated statement spoken by the other voice.
        j = 4 * ((g + 2) % 12) + 3
        if items[j]["voice"] == items[i]["voice"]:
            raise ValueError("Expected two voices")
        answer = clip(j)
        active = (
            np.sqrt(
                np.mean(
                    answer[: (len(answer) // 320) * 320].reshape(-1, 320) ** 2, axis=-1
                )
            )
            > 0.006
        )
        answer = answer[np.flatnonzero(active)[0] * 320 :]
        cue = round(items[i]["cue"] * 50)
        for mode, lead in (("early", 14), ("close", 0)):
            yield compose(i, mode, answer, max(0, cue - lead))
        yield compose(
            i, "copy", clip(i) * (0.13 + 0.06 * (g % 4)), (3, 7, 12, 17)[g % 4]
        )
