"""Compare warm Play path checking on the same recorded speech packets."""

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

if sdk := os.environ.get("LOOPY_SDK_PACKAGES"):
    sys.path.append(sdk)

from loopy.motion.body import Pose
from loopy.motion.body_policy import checked_performance, decode_plan
from loopy.motion.generated import rehearsal_check
from loopy.motion.pose_goals import ConversationalGoals
from loopy.motion.reach import WriterCheck
from loopy.motion.speech_motion import cache_rehearsal_boxes

from .stream_codec import stats


def cases(root):
    for panel in (
        "brief",
        "clauses",
        "extras",
        "prefix",
        "generated-test",
        "generated-prospective",
        "story-120",
    ):
        for path in sorted((root / panel / "final-original").glob("*.json")):
            data = json.loads(path.read_bytes())
            for e in data["events"]:
                if e["status"] not in ("admitted", "rejected"):
                    continue
                label = e["action"].get("playback_gesture")
                if label not in (
                    "nod",
                    "shake",
                    "delivery-disappointment",
                    "delivery-curiosity",
                    "delivery-pleased",
                ):
                    continue
                plan = {
                    k: e["action"][k] for k in ("count", "axes", "seconds", "target")
                }
                with np.load(path.with_suffix(".npz")) as f:
                    cmd, seen = [
                        Pose(*f[k][e["start"]]) for k in ("commands", "measured")
                    ]
                yield f"{panel}/{path.stem}/{e['t']}", label, plan, cmd, seen


def run(root):
    panels = root / "synthetic" / root.name
    packet = list(cases(panels))
    assert len(packet) > 100
    samples = []
    rng = np.random.default_rng(9305)
    check = WriterCheck("refined")
    for i, (key, kind, p, cmd, seen) in enumerate(packet[:12] + packet):
        row = dict(id=key, gesture=kind)
        outcomes = {}
        for k in rng.permutation(["original", "playful", "cached"]):
            start = perf_counter()
            try:
                decoded = decode_plan(
                    p, seen, cmd, ConversationalGoals, writer_origin=True
                )
                reach = rehearsal_check(check)
                if k == "cached":
                    reach = cache_rehearsal_boxes(reach)
                (path, wire), played = checked_performance(
                    decoded, seen, cmd, reach, None if k == "original" else kind, accompany=True
                )
                outcomes[k] = (path, wire, played)
            except ValueError as ex:
                outcomes[k] = (None, str(ex), False)
            row[k] = 1000 * (perf_counter() - start)
        assert outcomes["cached"] == outcomes["playful"]
        assert (outcomes["original"][0] is None) == (outcomes["playful"][0] is None)
        row["played"] = outcomes["playful"][2]
        if i >= 12:
            samples.append(row)
    times = {
        k: stats([s[k] for s in samples]) for k in ("original", "playful", "cached")
    }
    for k in ("playful", "cached"):
        times[k + "_delta"] = stats([s[k] - s["original"] for s in samples])
    info = dict(
        n=len(samples), played=sum(s["played"] for s in samples), timing_ms=times
    )
    print(info)
    return dict(**info, rows=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--tag", default="mac")
    args = parser.parse_args()
    out = run(args.root)
    (args.root / f"play-timing-{args.tag}.json").write_text(
        json.dumps(out, indent=2, allow_nan=False)
    )
