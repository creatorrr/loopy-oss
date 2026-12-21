"""List every *audible* prefix in a synthetic performance panel.

There is no speaker audio, reference label, timestamp, next word, or recording
from a person in the export. The key is the words alone.
"""

import argparse
import hashlib
import json
from pathlib import Path

from loopy.contracts.playback_words import MarkedPlayback

from ..sequence.scenes import catalog
from ..sequence.verify import fixtures
from . import answer, curtain, finals, forks, fresh, second

PANELS = (
    "generated-test",
    "generated-prospective",
    "extras",
    "prefix",
    "brief",
    "clauses",
    "story-120",
)
REVIEW = (
    "change-02-0",
    "own-28-0-adopt-delight",
    "own-02-0-report-curiosity",
    "own-02-0-report-yes",
)


def words(obs):
    return (obs.get("playback_prior_words", "") + obs.get("playback_words", "")).strip()


def panels(root, previous, requested):
    for name in requested:
        if name in ("audition", "encore", "answer", "forks", "finals", "curtain"):
            module = {
                "audition": fresh,
                "encore": second,
                "answer": answer,
                "forks": forks,
                "finals": finals,
                "curtain": curtain,
            }[name]
            folder = root / name
            manifest = json.loads((folder / "catalog.json").read_bytes())
            for scene, r in zip(module.scenes(root), manifest, strict=True):
                CASES, VOICES = module.CASES, module.VOICES
                k, j = map(int, scene.key.split("-")[1:])
                clean = CASES[k][1].replace("|", "")
                text = "".join(m["text"] for m in r["marks"])
                wave = folder / (scene.key + ".wav")
                if (
                    r["id"] != scene.key
                    or VOICES[j] != r["voice"]
                    or text.strip() != clean.strip()
                    or hashlib.sha256(wave.read_bytes()).hexdigest() != r["sha256"]
                ):
                    raise ValueError("Invalid synthetic audition")
                yield name, scene
        elif name in PANELS and previous.parent.name == "synthetic":
            fixtures(previous, extras=name == "extras")
            yield from ((name, s) for s in catalog(name, previous, "v62"))
        else:
            raise ValueError("Synthetic panels only")


def prefixes(scene):
    from ..sequence.rollout import MAC

    timing = (
        None
        if scene.direct_marks
        else json.loads((MAC / "speech-clock.json").read_bytes())
    )
    clock = MarkedPlayback(phrases=True, timing=timing)
    schedule = []
    for i, (first, n, events) in enumerate(scene.speaker):
        key = scene.key + "-" + str(i)
        clock.schedule(key, 1 + first / 50, round(n * clock.rate / 16000))
        last = 0
        text = ""
        for item in events:
            from math import ceil

            t = first + ceil(50 * item["since_first_audio_s"])
            samples = round(item["audio_received_s"] * clock.rate)
            text += item["text"]
            schedule.append((t, key, 2 * (samples - last), text))
            last = samples
    schedule.sort(key=lambda r: r[0])
    for tick in range(len(scene.pair) // 320):
        if scene.cut == tick:
            clock.interrupt(1 + tick / 50)
        while schedule and schedule[0][0] <= tick:
            _, key, n, text = schedule.pop(0)
            if scene.cut is None or tick < scene.cut:
                clock.receive(key, n)
                clock.words(key, text)
        obs = clock.observation(1 + tick / 50)
        if words(obs):
            yield tick, obs


def export(root, previous, requested, name):
    mapping = {}
    for panel, scene in panels(root, previous, requested):
        frames = dict()
        for t, obs in prefixes(scene):
            text = words(obs)
            frames.setdefault(text, t)
        mapping[panel + "/" + scene.key] = frames
    texts = sorted({s for a in mapping.values() for s in a})
    (root / (name + "-index.json")).write_text(json.dumps(mapping, indent=2))
    (root / (name + ".json")).write_text(json.dumps(texts))
    print("scenes", len(mapping), "unique", len(texts), "longest", max(map(len, texts)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("--requested", nargs="+", default=PANELS)
    p.add_argument("--name", default="prefixes")
    export(**vars(p.parse_args()))
