"""Audit split boundaries, causal branch prefixes, demonstration coverage and safety receipts."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .conversation import PACKET
from .conversation_sources import LINES, phrases


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    episode = json.loads(path.read_bytes())
    base = path.parent
    steps = episode.pop("steps")
    assert all(
        set(row["observation"]).isdisjoint(
            {"group", "variant", "act", "role", "beat", "answer", "source"}
        )
        for row in steps
    )
    pixels = {int(p.stem): digest(p) for p in base.glob("*.png")}
    audio = [wavfile.read(base / name)[1] for name in ("audio.wav", "own_audio.wav")]
    assert all(np.isfinite(signal).all() for signal in audio)
    trace = np.load(base / "measured.npy")
    assert np.isfinite(trace).all() and len(trace) == 50 * episode["duration"]
    teacher = json.loads((base / "teacher.json").read_bytes())
    return episode, steps, pixels, audio, teacher


def compare(a, b):
    left, right = a[1], b[1]
    first_change = []
    for x, y in zip(a[3], b[3], strict=True):
        delta = np.flatnonzero(x != y)
        first_change.append(int(delta[0]) if len(delta) else len(x))
    prefix = 0
    for x, y in zip(left, right, strict=True):
        tick = x["tick"]
        o = x["observation"]
        end = [tick * PACKET, (tick + round(o["preview"] * 50)) * PACKET]
        if o != y["observation"] or any(
            t > cutoff for t, cutoff in zip(end, first_change, strict=True)
        ):
            break
        if any(
            a[2][round(s * 50)] != b[2][round(s * 50)] for s in o["exposure"] if s >= 0
        ):
            break
        if x["action"] != y["action"]:
            raise ValueError(
                f"inconsistent labels on identical observations at {a[0]} tick {tick}"
            )
        prefix += 1
    return prefix


def audit(root, voices):
    coverage, accepted, reasons, rooms, groups = (
        Counter(),
        Counter(),
        Counter(),
        defaultdict(set),
        defaultdict(set),
    )
    prefixes, nuisance, rows, active = [], 0, 0, 0
    for g in range(192):
        paths = sorted(root.glob(f"*/{g:03}-*/episode.json"))
        if len(paths) != 4:
            raise ValueError(f"incomplete group {g}")
        episodes = [load(path) for path in paths]
        for spec, steps, _, _, teacher in episodes:
            split = spec["split"]
            coverage[(split, spec["family"])] += 1
            rooms[split].add(spec["room"])
            groups[split].add(g)
            rows += len(steps)
            active += sum(bool(s["action"]["count"]) for s in steps)
            for event in teacher["decisions"]:
                accepted[(event["kind"], event["source"])] += 1
                reasons.update(reason for _, reason in event["rejections"])
        prefixes.extend(compare(a, b) for a, b in combinations(episodes, 2))
        if g < 96 and g // 8 % 3 == 2:
            for a, b in zip(episodes[:2], episodes[2:], strict=True):
                assert [s["action"] for s in a[1]] == [s["action"] for s in b[1]]
                assert not np.array_equal(a[3][0], b[3][0])
                nuisance += 1
    for a, b in combinations(groups, 2):
        assert rooms[a].isdisjoint(rooms[b]) and groups[a].isdisjoint(groups[b])
        assert {digest(p) for p in (voices / a).glob("*.wav")}.isdisjoint(
            {digest(p) for p in (voices / b).glob("*.wav")}
        )
        assert {p for act in LINES for p in phrases(a, act)}.isdisjoint(
            {p for act in LINES for p in phrases(b, act)}
        )
    return dict(
        episodes=sum(coverage.values()),
        decision_rows=rows,
        nonempty_labels=active,
        episodes_by_split_family={"/".join(k): v for k, v in coverage.items()},
        rooms={k: sorted(v) for k, v in rooms.items()},
        groups={k: len(v) for k, v in groups.items()},
        identical_prefix_decisions=sum(prefixes),
        pairs=len(prefixes),
        nuisance_pairs=nuisance,
        teacher_sources={"/".join(k): v for k, v in accepted.items()},
        rejected_candidates=reasons,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "voices", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(audit(args.root, args.voices), indent=2))
