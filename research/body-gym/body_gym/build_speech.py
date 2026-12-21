"""Build aligned speech demonstrations alongside the original fixed-room releases."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scipy.io import wavfile

from .conversation import specification
from .conversation_corpus import build
from .personas import PROFILES, name, worlds


def live_specs(voices, *, variations=False):
    index = json.loads((voices / "alignments.json").read_text())
    excluded = set(json.loads((voices / "speech-audit.json").read_text())["exclude"])
    for i, (clip, row) in enumerate(sorted(index.items())):
        if clip in excluded:
            continue
        if variations:
            if row.get("model") != "gpt-4o-mini-tts" or not clip.startswith("test/"):
                continue
        elif "session" not in row:
            continue
        split = clip.split("/")[0]
        base = specification(
            8 * (i % 12) + {"train": i % 6, "validation": 6, "test": 7}[split], 0
        )
        rate, pcm = wavfile.read(voices / clip, mmap=True)
        conditions = ["own", "room", "held"]
        if row["word_end"] is not None:
            conditions += ["before", "after"]
        if row["act"] in ("yes", "no", "unsure"):
            conditions += ["interrupt"]
        for condition in conditions:
            spec = dict(
                base,
                family="live",
                clip=clip,
                condition=condition,
                duration=math.ceil(len(pcm) / rate) + 8,
                aligned=True,
            )
            if i % 3:
                spec["profile"] = tuple(PROFILES)[i % len(PROFILES)]
            yield spec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("bakes", "voices", "candidates", "output"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--source", choices=["base", "personas", "live", "variations"], required=True
    )
    p.add_argument("--original", type=Path)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    specs = (
        live_specs(a.voices, variations=a.source == "variations")
        if a.source in ("live", "variations")
        else worlds()
        if a.source == "personas"
        else (specification(g, v) for g in range(192) for v in range(4))
    )
    jobs = []
    for spec in specs:
        dest = a.output / spec["split"] / name(spec)
        if a.original and spec["family"] != "speech":
            src = a.original / spec["split"] / name(spec)
            if not (src / "episode.json").is_file():
                raise FileNotFoundError(src)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.symlink_to(src.resolve(), target_is_directory=True)
        else:
            jobs.append(
                (dict(spec, aligned=True), a.bakes, a.voices, a.candidates, a.output)
            )
    with ProcessPoolExecutor(a.workers) as pool:
        for i, _ in enumerate(pool.map(build, jobs), 1):
            if i % 64 == 0 or i == len(jobs):
                print(i, len(jobs), flush=True)


if __name__ == "__main__":
    main()
