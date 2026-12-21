"""Independent clause transitions. Use new sentences; keep repeated stems in one group."""

import json
import sys
from pathlib import Path

import numpy as np

from ..evaluate import TAGS
from ..panel import audio
from .challenge import synthesize
from .scenes import Scene, place

# In each group Loopy owns the first clause in both of the first two lines.
# Only the first continues the same sentiment. The third is a report.
GROUPS = (
    (
        "disappointment",
        "Oh no.",
        "I am so disappointed that the ice cream melted.",
        "Actually, the box was empty to begin with.",
        "Nora said the melted ice cream was a disappointment.",
    ),
    (
        "disappointment",
        "What a shame.",
        "I feel awful about losing that photograph.",
        "There is another copy in the album.",
        "The note says someone lost a photograph.",
    ),
    (
        "unsure",
        "I am not sure.",
        "I have no idea if the ferry runs on Sundays.",
        "The timetable is on the back of the ticket.",
        "Sam was unsure which ferry to take.",
    ),
    (
        "unsure",
        "I have doubts.",
        "I am uncertain whether the vase will fit.",
        "The dimensions are written on the crate.",
        "The movers doubted the vase would fit.",
    ),
    (
        "delight",
        "Wonderful!",
        "I am delighted that the roses have opened.",
        "The garden opens at nine tomorrow.",
        "The guide called the roses wonderful.",
    ),
    (
        "delight",
        "I love it!",
        "It is fantastic to hear the orchestra again.",
        "The concert ends at half past seven.",
        "The review said the orchestra was fantastic.",
    ),
    (
        "yes",
        "I agree.",
        "Yes, let us order the smaller size.",
        "The price is printed on the label.",
        "Mira agreed to order the smaller size.",
    ),
    (
        "yes",
        "Exactly.",
        "You are right about the missing number.",
        "The last digit is a four.",
        "She told him he was right about the number.",
    ),
    (
        "no",
        "No.",
        "I disagree with putting the tent by the road.",
        "The campsite has two entrances.",
        "The campers disagreed about the tent.",
    ),
    (
        "no",
        "Absolutely not.",
        "I refuse to put the book in the rain.",
        "The book is in the bag.",
        "Ted refused to leave the book outside.",
    ),
    (
        "curiosity",
        "How strange!",
        "Why do the bubbles drift sideways?",
        "The bubbles move toward the window.",
        "Jim wondered why the bubbles moved sideways.",
    ),
    (
        "curiosity",
        "I wonder.",
        "How did the snail reach the attic?",
        "There is a narrow gap by the door.",
        "Mina asked how the snail reached the attic.",
    ),
)


def build(root):
    from kokoro import KPipeline

    p = KPipeline(lang_code="a", device="cpu", repo_id="hexgrad/Kokoro-82M")
    folder = root / "clauses"
    folder.mkdir(exist_ok=True)
    log = folder / "progress.json"
    rows = json.loads(log.read_bytes()) if log.exists() else []
    for i, (act, stem, same, changed, report) in enumerate(GROUPS):
        for j, line in enumerate((stem + "| " + same, stem + "| " + changed, report)):
            key = 3 * i + j
            if key < len(rows):
                continue
            item = synthesize(
                p,
                folder,
                f"clause-{key:02d}",
                line,
                ("af_bella", "am_michael", "af_heart", "am_fenrir")[i % 4],
                act if j < 2 else "wait",
                i,
            )
            item["continuation"] = ("same", "plain", "report")[j]
            rows.append(item)
            print(key, item["cue"], flush=True)
            log.write_text(json.dumps(rows, indent=2))
    (folder / "catalog.json").write_text(json.dumps(rows, indent=2))


def catalog(root):
    yield from speech_scenes(root / "clauses", 3 * len(GROUPS))


def speech_scenes(folder, expected):
    items = json.loads((folder / "catalog.json").read_bytes())
    if len(items) != expected or len({r["id"] for r in items}) != expected:
        raise ValueError(f"Incomplete or duplicate scenes in {folder}")
    for r in items:
        k = r["id"]
        wave = audio(dict(id=k, path=folder / (k + ".wav")))
        pair = np.zeros((((len(wave) + 319) // 320 + 130) * 320, 2), np.float32)
        place(pair, wave, 0, 1)
        yield Scene(
            k,
            pair,
            [(0, len(wave), r["marks"])],
            "own",
            TAGS.get(r["goal"], r["goal"]),
            direct_marks=True,
            cue=r["cue"],
        )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
