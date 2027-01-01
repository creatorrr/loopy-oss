"""The written lines that ``dream`` has people and Loopy say, and what the line reader of Play makes of each while it unfolds.

    python -m body_gym.v70.dream_book LINES.json VOICES.json READER_FOLDER OUT.json     # needs torch, and takes a minute

``LINES`` is the book that the reader was taught with (``lines.py``), ``VOICES`` the table of the spoken ones, of which the sealed are left out. None of
the three is in the repository. Without the voices every line is a written one, and without the reader she takes each of them for plain talk.
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ORDERS = dict(
    stop=("Stop.", "stop", "No, wait", "That's enough, thank you.", "Loopy, stop dancing", "Hold on a second", "Stop! You're making me dizzy.", "Hold still.", "Loopy, freeze!", "Okay, don't move",
          "please stay completely still for a second", "Ruko!", "Bas, bas.", "Loopy, stop.", "Stop it, please."),
    play=("Dance!", "Loopy, dance!", "Go!", "Go on.", "Keep dancing!", "Again!", "Dance with me, Loopy.", "Chalo, phir se!"),
    call=("Loopy!", "Loopy, over here!", "Hey Loopy, I'm behind you.", "Loopy, look at me.", "Hey, Loopy?"))
EACH = 60  # written lines of every kind


def rows(book, voices):
    rng, by = random.Random(5), defaultdict(list)
    for r in book:
        if len(r["text"].split()) <= 24:
            by[r["who"], r["act"]].append(r["text"])
    out = [dict(who=who, act=act, text=text) for (who, act), texts in by.items() for text in rng.sample(texts, min(EACH, len(texts)))]
    out += [dict(who="room", act=act, text=text, order=True) for act, texts in ORDERS.items() for text in texts]
    return out + [{k: r[k] for k in ("who", "act", "text", "id", "split", "words")} for r in voices if r["split"] in ("train", "dev") and r["usable"] and r["words"] and r["seconds"] < 9]


def unfolding(r):
    """What the reader is asked about this line: all of it, and of somebody else's also each beginning."""
    words = [w for w, _, _ in r["words"]] if "id" in r else r["text"].split()
    yield f"{r['who']}: {' '.join(words)}"
    yield f"{r['who']}: {r['text']}"
    if r["who"] == "room":
        yield from (f"room: {' '.join(words[:i])} ..." for i in range(1, len(words) + 1))


def main():
    book, voices, folder, out = map(Path, sys.argv[1:])
    if not voices.is_file():
        print(f"No {voices}: every line is a written one, and no evening has real ears")
    lines, table, read = rows(json.loads(book.read_text()), json.loads(voices.read_text()) if voices.is_file() else []), {}, None
    if folder.is_dir():
        from loopy.judgment.lines_worker import Lines

        read = Lines(folder)
    else:
        print(f"No line reader in {folder}: she takes every line for plain talk")
    texts = sorted({t for r in lines for t in unfolding(r)}, key=len) if read else []
    for i in range(0, len(texts), 256):
        for text, chances in zip(texts[i:i + 256], read(texts[i:i + 256]), strict=True):
            best = sorted(range(len(chances)), key=lambda k: -chances[k])[:3]
            table[text] = [[read.names[k][1], round(chances[k], 3)] for k in best]
    out.write_text(json.dumps(dict(rows=lines, read=table)))
    print(len(lines), "lines read at", len(table), "places")


if __name__ == "__main__":
    main()
