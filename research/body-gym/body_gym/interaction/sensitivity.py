"""Exploratory overlap sensitivity. Inject room audio before a fixed proposal."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .evaluate import step, stream
from .panel import audio, cases
from .runtime import Trial


def sweep(out):
    torch.set_num_threads(1)
    trial = Trial(out / "trial", "A")
    catalog = list(cases())
    rows = json.loads((out / "audit.json").read_text())
    decisions = {
        r["id"]: r["history"][-1]["action"]
        for r in map(json.loads, (out / "worker.jsonl").read_text().splitlines())
        if r["history"]
    }
    # Several recordings are variants with identical room audio. Deduplicate their first 600 ms.
    clips = {}
    for c in catalog:
        if c["role"] != "room":
            continue
        i = round(c["on"] * 16000)
        sample = audio(c)[i : i + 9600]
        clips.setdefault(sample.tobytes(), sample)
    totals = {}
    for gap in (0, 0.24, 0.6, 1.2):
        count = Counter()
        for r, c in zip(rows, catalog, strict=True):
            if r["role"] != "own" or not r["arms"]["v62"]["started"]:
                continue
            end = round(r["start"] * 16000)
            x = audio(c)[:end]
            for sample in clips.values():
                pair = stream(c, x)
                stop = end - round(gap * 16000)
                if stop < 0:
                    continue
                n = min(stop, len(sample))
                if n < 3200:
                    continue
                pair[stop - n : stop, 0] = sample[-n:]
                count["total"] += 1
                count["deferred"] += int(
                    step(trial, pair, end, decisions[r["id"]]) == "defer"
                )
                for ms in (240, 600):
                    count[f"energy_{ms}ms"] += int(
                        np.sqrt(np.mean(pair[max(0, end - 16 * ms) : end, 0] ** 2))
                        > 0.006
                    )
        totals[str(gap)] = dict(count)
    answer = dict(clips=len(clips), by_gap=totals)
    print(answer)
    (out / "sensitivity.json").write_text(json.dumps(answer, indent=2))


if __name__ == "__main__":
    sweep(Path(sys.argv[1]))
