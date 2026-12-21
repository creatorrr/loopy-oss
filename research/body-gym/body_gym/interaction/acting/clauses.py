"""Subclauses spoken after a quotation. Synthetic v13 only for text export."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

from .handoff import after_quote
from .mix import local
from .scripts import ATTRIB, BLOCK, LINES, NAMES, TOPICS, canonical


def synthetic(base):
    path = base / "loopy-speech-commit-v13"
    for split in ("train", "validation"):
        files = list((path / split).glob("*/clips.json"))
        if not files:
            raise ValueError("Missing synthetic v13 corpus")
        for f in files:
            if json.loads(f.read_bytes())["model"] != "gemini-3.8-live":
                raise ValueError("not a generated training fixture")
    for split, text, y in local(base, False):
        if not after_quote(text) or BLOCK.search(text.replace("’", "'")):
            continue
        clause = re.split('["“”]', text)[-1].strip()
        if len(clause.split()) >= 2:
            yield "train" if split == "train" else "dev", clause, y, "v13"


def scripted():
    for i, split in enumerate(("train", "dev")):
        for x in TOPICS[i]:
            for label, items in enumerate(LINES[i]):
                for template in items:
                    line = template.format(x=x)
                    tokens = line.split()
                    for n in range(2, min(7, len(tokens) + 1)):
                        yield split, " ".join(tokens[:n]), label, "direct"
            for j in range(4):
                verb = ATTRIB[i][j % len(ATTRIB[i])]
                name = NAMES[i][j % len(NAMES[i])]
                for fragment in (
                    f"{verb} a visitor at the {x}.",
                    f"{name} {verb} quietly.",
                    f"{verb} the host of the {x}.",
                    f"the organizer of the {x} {verb}.",
                ):
                    for n in range(2, len(fragment.split()) + 1):
                        yield split, " ".join(fragment.split()[:n]), 0, "attribution"


def prepare(root):
    from .answer import CASES as THIRD
    from .fresh import CASES as FIRST
    from .second import CASES as SECOND

    reserved = set()
    for _, line, _ in (*FIRST, *SECOND, *THIRD):
        for part in line.split("|"):
            reserved.add(canonical(part))
    for k in ("prefixes", "fresh", "encore"):
        reserved.update(
            canonical(w) for w in json.loads((root / (k + ".json")).read_bytes())
        )
    rows = list(synthetic(root.parent)) + list(scripted())
    dev = {canonical(t) for split, t, *_ in rows if split == "dev"}
    unique = {}
    for _, text, label, _ in rows:
        unique.setdefault(canonical(text), set()).add(label)
    entries = {}
    for split, text, label, src in rows:
        key = canonical(text)
        if (
            not key
            or len(unique[key]) > 1
            or key in entries
            or key in reserved
            or split == "train"
            and key in dev
            or BLOCK.search(text.replace("’", "'"))
            or not text.isprintable()
            or "@" in text
        ):
            continue
        entries[key] = dict(split=split, text=text, y=label, source=src)
    items = list(entries.values())
    print("clauses", Counter((r["source"], r["split"]) for r in items))
    (root / "responses.json").write_text(json.dumps(sorted(r["text"] for r in items)))
    (root / "response-labels.json").write_text(json.dumps(items))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
