"""Paired possible endings, for a readout that can withhold a commitment."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

from .scripts import BLOCK, canonical

# Sentences are constructed after observing the premature reply error. There is
# no training on the shared partial wording, endings or audio of a test item.
GROUPS = (
    # prefix choices, positive and negative continuations, possible modifiers
    (
        (
            "I was",
            "It made me feel",
            "You could tell I was",
            "I have been",
            "That all makes me",
            "I had to admit I felt",
            "I must say I was",
            "For a minute I felt",
            "We were",
            "The entire family felt",
            "I am",
            "I think they were",
            "It made me",
            "Everyone there felt",
            "I suddenly felt",
            "Reading this left us",
            "We could see he was",
            "I will be",
            "Hearing that made us",
            "I feel",
            "That means I am",
            "I would have been",
            "Knowing that made me",
            "We ended up feeling",
        ),
        (
            "delighted",
            "jubilant",
            "glad",
            "ecstatic",
            "happy",
            "elated",
            "thrilled",
            "overjoyed",
            "excited",
            "pleased",
        ),
        (
            "sad",
            "gutted",
            "dejected",
            "crestfallen",
            "disappointed",
            "heartbroken",
            "unhappy",
            "upset",
            "miserable",
            "devastated",
        ),
        (
            "",
            "really",
            "extremely",
            "very",
            "deeply",
            "so",
            "rather",
            "a little",
            "incredibly",
        ),
    ),
    (
        (
            "This is",
            "That would be",
            "I found the result",
            "The whole thing was",
            "I thought the outcome was",
            "That sounds",
            "The announcement was",
            "I would call this",
            "Having them there was",
            "I find this",
        ),
        (
            "fantastic",
            "wonderful",
            "brilliant",
            "marvelous",
            "exciting",
            "amazing",
            "beautiful",
            "great",
            "delightful",
        ),
        (
            "terrible",
            "dreadful",
            "disappointing",
            "heartbreaking",
            "awful",
            "tragic",
            "horrible",
            "sad",
            "upsetting",
        ),
        ("", "absolutely", "so", "truly", "quite", "really", "just", "rather"),
    ),
)
DEV = (
    (
        (
            "Our friends seemed",
            "By then we felt",
            "That left me",
            "I remember feeling",
            "I suspect she was",
            "It sounds like you were",
        ),
        ("cheerful", "happy", "delighted", "elated"),
        ("sorry", "sad", "unhappy", "hurt"),
        ("", "particularly", "very", "terribly"),
    ),
    (
        ("It struck me as", "I thought that sounded", "Getting the result was"),
        ("lovely", "beautiful", "superb"),
        ("depressing", "distressing", "terrible"),
        ("", "very", "decidedly"),
    ),
)
ACTORS = (
    ("I agree with you.", 1),
    ("Yes, that sounds right.", 1),
    ("I say yes to that.", 1),
    ("No, I do not agree.", 2),
    ("Absolutely not this time.", 2),
    ("No thanks, I had better not.", 2),
    ("I am undecided about it.", 3),
    ("I might be wrong.", 3),
    ("I'm not convinced at all.", 3),
    ("I am not sure yet.", 3),
    ("I want to know why.", 4),
    ("What did he mean?", 4),
    ("How was that possible?", 4),
    ("What a wonderful surprise!", 5),
    ("That is great news!", 5),
    ("What a shame that is.", 6),
    ("What a disappointment!", 6),
    ("What a pity they missed it.", 6),
    ("Speaking of which, the report is on the desk.", 0),
    ("She was on her way out.", 0),
    ("It happened on Monday.", 0),
    ("The package was already there.", 0),
)


def candidates():
    for split, source in (("train", GROUPS), ("dev", DEV)):
        for g, (stems, up, down, mods) in enumerate(source):
            for j, stem in enumerate(stems):
                for k, modifier in enumerate(mods):
                    prefix = " ".join((stem, modifier)).strip()
                    for stop in range(2, len(prefix.split()) + 1):
                        yield split, " ".join(prefix.split()[:stop]), 0, "unknown"
                    for y, ends in ((5, up), (6, down)):
                        e = ends[(j * 3 + k * 5 + k // 2) % len(ends)]
                        spoken = prefix + " " + e
                        yield split, spoken, y, "revealed"
                        yield (
                            split,
                            spoken + ("!" if (j + k + g) % 2 else "."),
                            y,
                            "revealed",
                        )
                        yield (
                            split,
                            spoken + (" about that." if not g else " for everyone."),
                            y,
                            "revealed",
                        )
    for line, y in ACTORS:
        yield "train", line, y, "clear"


def reserved():
    from .answer import CASES as THIRD
    from .forks import CASES as NEW
    from .fresh import CASES as OLD
    from .second import CASES as MORE

    avoid = set()
    for _, words, _ in (*OLD, *MORE, *THIRD, *NEW):
        clean = words.replace("|", "")
        for part in (clean, *re.split('["“”]', clean)):
            tokens = canonical(part).split()
            for stop in range(2, len(tokens) + 1):
                avoid.add(" ".join(tokens[:stop]))
    return avoid


def prepare(root):
    blocked = reserved()
    existing = json.loads((root / "response-labels.json").read_bytes())
    blocked.update(canonical(d["text"]) for d in existing if d["split"] == "dev")
    held = {canonical(t) for split, t, y, s in candidates() if split == "dev"}
    labels = {}
    for split, t, y, kind in candidates():
        if (
            BLOCK.search(t)
            or canonical(t) in blocked
            or (split == "train" and canonical(t) in held)
        ):
            continue
        key = t.casefold()
        if key in labels and labels[key]["y"] != y:
            raise ValueError(t)
        labels[key] = dict(split=split, text=t, y=y, source=kind)
    data = list(labels.values())
    if not data:
        raise ValueError("No contrast examples")
    print(Counter((v["split"], v["source"]) for v in data))
    (root / "contrast-labels.json").write_text(json.dumps(data, indent=2))
    (root / "contrast.json").write_text(json.dumps(sorted(v["text"] for v in data)))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
