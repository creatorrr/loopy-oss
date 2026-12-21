"""Audit independently decoded words, split identity and timing coverage before SFT."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .review_speech import valid_class
from .speech_alignment import tokens
from .speech_bank import ACTS


def audit(voices, *, variations=False):
    rows = json.loads((voices / "alignments.json").read_text())
    bad, ids, texts = [], defaultdict(set), defaultdict(set)
    counts, timed = Counter(), Counter()
    for key, r in rows.items():
        if not (r.get("model") == "gpt-4o-mini-tts" if variations else "session" in r):
            continue
        split = key.split("/")[0]
        counts[split, r["act"]] += 1
        ids[r["sha256"]].add(key)
        texts[tuple(tokens(r["whisper"]))].add(split)
        if not (valid_class(r["act"], r["whisper"]) or valid_class(r["act"], r["ctc"])):
            bad.append(key)
        if r["word_end"] is not None:
            timed[split, r["act"]] += 1
    quotas = (
        (("train", 24), ("test", 8))
        if variations
        else (("train", 24), ("validation", 8), ("test", 16))
    )
    for split, n in quotas:
        if any(counts[split, act] != n for act in ACTS):
            raise ValueError(f"incomplete recording split {split}")
    if any(len(v) > 1 for v in [*ids.values(), *texts.values()]):
        raise ValueError("repeated PCM or transcribed wording across splits")
    return dict(
        exclude=bad,
        recorded={
            s: sum(counts[s, a] for a in ACTS) for s in ("train", "validation", "test")
        },
        timed={
            s: {a: timed[s, a] for a in ACTS} for s in ("train", "validation", "test")
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("voices", type=Path)
    p.add_argument("--variations", action="store_true")
    args = p.parse_args()
    voices = args.voices
    report = audit(voices, variations=args.variations)
    (voices / "speech-audit.json").write_text(json.dumps(report, indent=2))
    print(report)
