"""Local-only scene catalog with sample-accurate playback marks and quiet controls."""

import json
from dataclasses import dataclass

import numpy as np

from ..evaluate import TAGS
from ..panel import BASE, audio, cases
from ..probes import BRANCH, JOKE
from ..reel import SCENES

PRIOR = BASE / "loopy-ab-20261221"
V13 = BASE / "loopy-speech-commit-v13"
V14 = BASE / "loopy-speech-preferences-v14"


@dataclass
class Scene:
    key: str
    pair: np.ndarray
    speaker: list
    role: str
    target: str
    cut: int | None = None
    hold: tuple | None = None
    subtitle: str = ""
    direct_marks: bool = False
    cue: float | None = None
    onset: int | None = None
    # Display-only transcript of the synthetic partner, never in an observation.
    room_text: tuple = ()


def playback(split):
    if split == "prospective":
        root = V14
        labels = {
            r["key"]: r["label"]
            for p in (root / "new-labels").glob("*.json")
            for r in json.loads(p.read_bytes())["rows"]
        }
    else:
        root = V13
        labels = {
            r["text"].strip(): r["label"]
            for p in (root / "prefix" / split).glob("*.json")
            for r in json.loads(p.read_bytes())["rows"]
        }
    for f in sorted((root / split).glob("*/clips.json")):
        for c in json.loads(f.read_bytes())["clips"]:
            act = c["act"]
            key = f.parent.name + "/" + act if root == V14 else c["heard"].strip()
            label = labels.get(key)
            if label is None and split != "train":
                raise ValueError(f"Missing label {key}")
            yield dict(
                id=f"own-{f.parent.name}-{act}",
                role="own",
                path=f.with_name(act + ".wav"),
                events=c["transcript_events"],
                label=label or "unknown",
            )


def place(pair, x, tick, channel):
    start = tick * 320
    pair[start : start + len(x), channel] = x


def scene(s, *, name=None, room=None, room_tick=0, cut=None, hold=None, pad=125):
    x = audio(s)
    own = s["role"] == "own"
    if not own and room is not None:
        raise ValueError("room already in use")
    n = (
        round(
            np.ceil(
                max(len(x), room_tick * 320 + (len(room) if room is not None else 0))
                / 320
            )
        )
        + pad
    )
    pair = np.zeros((n * 320, 2), np.float32)
    place(pair, x, 0, int(own))
    if room is not None:
        place(pair, room, room_tick, 0)
    if cut is not None:
        pair[cut * 320 :, 1] = 0
    speaker = [(0, len(x), s["events"])] if own else []
    return Scene(
        name or s["id"],
        pair,
        speaker,
        s["role"],
        TAGS.get(s["label"], s["label"]),
        cut,
        hold,
    )


def catalog(panel, root=None, arm=None):
    if panel == "curtain":
        from ..acting.curtain import scenes

        yield from scenes(root)
        return
    if panel == "finals":
        from ..acting.finals import scenes

        yield from scenes(root)
        return
    if panel == "forks":
        from ..acting.forks import scenes

        yield from scenes(root)
        return
    if panel == "answer":
        from ..acting.answer import scenes

        yield from scenes(root)
        return
    if panel == "encore":
        from ..acting.second import scenes

        yield from scenes(root)
        return
    if panel == "audition":
        from ..acting.fresh import scenes

        yield from scenes(root)
        return
    if panel in ("revision-stops", "style-stops"):
        from .brief import stop_cases

        source, flag = (
            ("extras", "revision_of")
            if panel == "revision-stops"
            else ("palette", "accent")
        )
        if not arm:
            raise ValueError("Stop tests require the reference arm")
        yield from stop_cases(root, arm, source, catalog(source, root), flag)
        return
    if panel in ("palette", "registers"):
        from .palette import scenes

        yield from scenes(root, panel)
        return
    if panel in ("generated-test", "generated-prospective"):
        from .generated import catalog as generated

        yield from generated(panel)
        return
    if panel in ("story-quarter", "story-120", "story-200", "story-360"):
        from .conversation import scenes as story

        yield from story(root)
        return
    if panel == "extras":
        from .extras import panel as additional

        yield from additional(root)
        return
    if panel == "story-stops":
        from .interruption import scenes as interrupted_stories

        yield from interrupted_stories(root, arm or "phrase")
        return
    if panel in ("brief", "brief-200", "brief-360"):
        from .brief import catalog as short_answers

        yield from short_answers(root)
        return
    if panel == "word-stops":
        from .brief import word_stops

        yield from word_stops(root, arm or "word")
        return
    if panel == "brief-stops":
        from .brief import interrupted

        yield from interrupted(root)
        return
    if panel == "pauses":
        from .release import scenes

        yield from scenes(root)
        return
    if panel == "prefix":
        from .prefix import catalog as contrasts

        yield from contrasts(root)
        return
    if panel == "clauses":
        from .clauses import catalog as transitions

        yield from transitions(root)
        return
    if panel.startswith("moving"):
        from .moving import scenes

        yield from scenes(root, arm, panel)
        return
    if panel in ("heldout", "duet"):
        from .duet import generate

        yield from generate(root, panel)
        return
    if panel in ("fresh", "turns", "stress", "chain"):
        if root is None:
            raise ValueError("Missing local stimulus folder")
        yield from authored(root, panel)
        return
    if panel in ("train", "validation", "prospective", "test"):
        for c in playback(panel):
            yield scene(c)
        if panel == "test":
            for c in cases():
                if c["role"] == "room":
                    yield scene(c)
        return
    if panel == "review":
        clips = {s["id"]: s for s in playback("test")}
        clips.update({s["id"]: s for s in cases() if s["role"] == "room"})
        target = audio(clips["listen-4"])[round(clips["listen-4"]["on"] * 16000) :]
        laughter = audio(dict(id="laughter", path=PRIOR / "laughter.wav"))[
            :43200
        ].copy()
        laughter[-1200:] *= np.linspace(1, 0, 1200)
        for i, (k, subject, mode) in enumerate(SCENES, start=1):
            c = clips[k]
            opts = {}
            if k == JOKE:
                opts.update(
                    room=laughter if mode == "laughter" else np.zeros_like(laughter),
                    room_tick=round(BRANCH * 50),
                    pad=100,
                )
            if mode == "overlap":
                opts.update(room=target, room_tick=138, pad=80)
            if mode == "cancel":
                opts.update(room=target, room_tick=216, cut=216, pad=80)
            s = scene(c, name=f"scene-{i:02d}", **opts)
            s.subtitle = subject
            yield s
        return
    raise ValueError(panel)


def authored(root, panel):
    from .dialogue import build

    yield from build(root, panel)
