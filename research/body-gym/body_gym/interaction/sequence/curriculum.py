"""Assemble the local v5 teacher archive without touching training or test media."""

import hashlib
import json
import re
from collections import Counter

if __package__:
    from .challenge import DIALOGUE, TRIPLES
    from .holdout import PAIRS
else:
    from challenge import DIALOGUE, TRIPLES
    from holdout import PAIRS


def standard(s):
    return " ".join(re.findall(r"[\w']+", s.replace("’", "'").casefold()))


def fingerprint(s):
    return hashlib.sha256(s.encode()).hexdigest()


def groups(base, labels):
    v13 = base / "loopy-speech-commit-v13" / "prefix"
    v14 = base / "loopy-speech-preferences-v14" / "prospective"
    excluded = {
        standard(r["text"])
        for path in v13.glob("*/*.json")
        for r in json.loads(path.read_bytes())["rows"]
    }
    unseen = [
        c["heard"]
        for file in v14.glob("*/clips.json")
        for c in json.loads(file.read_bytes())["clips"]
    ]
    unseen.extend(s for group in (PAIRS + TRIPLES) for s in group[1:])
    unseen.extend(DIALOGUE)
    if not excluded or not list(v14.glob("*/clips.json")):
        raise FileNotFoundError("Missing v13 or v14 controls")
    for line in unseen:
        words = standard(line).split()
        excluded.update(" ".join(words[:i]) for i in range(1, len(words) + 1))
    source = base / "loopy-speech-phrases-v5" / "teacher"
    original = [
        r
        for p in sorted(source.glob("*.json"))
        for r in json.loads(p.read_bytes())["rows"]
    ]
    if len(original) != 6463:
        raise ValueError("Incomplete v5 training labels")
    used = set()
    rows = []
    for item in original:
        text = item["text"].strip()
        name = standard(text)
        if not name or name in excluded or name in used:
            continue
        used.add(name)
        label = item["act"]
        if label in ("pending", "plain", "reported"):
            label = "wait"
        topic = " ".join(name.split()[:3])
        split = "validation" if int(fingerprint(topic)[:8], 16) % 6 == 0 else "train"
        rows.append((split, text, labels.index(label)))
    return rows


def describe(rows):
    distribution = {}
    for split in ("train", "validation"):
        distribution[split] = dict(
            Counter(label for group, text, label in rows if group == split)
        )
    return dict(
        total=len(rows), distribution=distribution, digest=fingerprint(json.dumps(rows))
    )
