"""Causal contrasts for committing to an expressive gesture on a short phrase."""

import hashlib
import json
import sys
from pathlib import Path

from .challenge import synthesize
from .clauses import speech_scenes

# Two takes of every line. The bar is an evaluation landmark only.
# A bare emphatic opening does not determine the polarity of its continuation.
LINES = {
    "negation": [
        ("yes", "Definitely.| I would enjoy another round of that game."),
        ("no", "Definitely not.| I refuse to play in those conditions."),
        ("yes", "Certainly,| I agree that we can spare a cup of sugar."),
        ("no", "Certainly not.| That would spoil our whole surprise."),
        ("yes", "Of course.| The striped one is my choice too."),
        ("no", "Of course not.| I would never leave the dog behind."),
        ("yes", "For sure.| The red chair should go by the window."),
        ("no", "For sure not.| The red chair would block the stairs."),
    ],
    "opening": [
        ("curiosity", "What did| you hide in the bottom of that basket?"),
        ("delight", "What a treat| to find strawberries in December!"),
        ("disappointment", "What a pity| we missed the last afternoon show."),
        ("curiosity", "How can| a seed travel all the way across the ocean?"),
        ("delight", "How wonderful| to hear the bells again!"),
        ("disappointment", "How sad| to see the tree like that."),
    ],
    "simple": [
        ("yes", "Yes.|"),
        ("no", "No.|"),
        ("yes", "Yes,| I will take the path by the stream."),
        ("no", "No,| I do not think it belongs here."),
        ("unsure", "Maybe.| I have no idea when the tide comes in."),
        ("curiosity", "Why?| What happened to your other bicycle?"),
    ],
    "report": [
        ("wait", "The email said certainly not in very large letters."),
        ("wait", "He told me the first answer was definitely yes."),
        ("wait", "The first question was how a seed would get there."),
        ("wait", "The sign shows what to do with your ticket."),
        ("wait", "Her name is on the chair beside the window."),
        ("wait", "There is a blue mark at the top of the carton."),
    ],
}
VOICES = ("af_bella", "am_fenrir")


def scripts():
    for group, lines in LINES.items():
        for i, (goal, line) in enumerate(lines):
            for j, voice in enumerate(VOICES):
                yield f"{group}-{i:02d}-{j}", line, voice, goal, group


def build(root, folder_name="prefix", source=scripts):
    from kokoro import KPipeline

    p = KPipeline(lang_code="a", device="cpu", repo_id="hexgrad/Kokoro-82M")
    folder = root / folder_name
    folder.mkdir(exist_ok=True)
    log = folder / "progress.json"
    rows = json.loads(log.read_bytes()) if log.exists() else []
    for i, (key, line, voice, goal, group) in enumerate(source()):
        if i < len(rows):
            row = rows[i]
            if (row["id"], row["goal"], row["voice"], row["line"]) != (
                key,
                goal,
                voice,
                line,
            ) or (
                hashlib.sha256((folder / (key + ".wav")).read_bytes()).hexdigest()
                != row["sha256"]
            ):
                raise ValueError("Changed prefix fixture")
            continue
        item = synthesize(p, folder, key, line, voice, goal, group)
        rows.append(dict(item, line=line))
        print(key, item["cue"], flush=True)
        log.write_text(json.dumps(rows, indent=2))
    (folder / "catalog.json").write_text(json.dumps(rows, indent=2))


def catalog(root):
    yield from speech_scenes(root / "prefix", sum(1 for _ in scripts()))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
