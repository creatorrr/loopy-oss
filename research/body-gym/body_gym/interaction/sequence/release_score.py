"""Measure the first admitted return after turning toward the listener."""

import json
import sys
from pathlib import Path

import numpy as np

from .release import scenes


def first(row, last):
    start = row["onset"]
    resume = row["cue"]
    heard = [e for e in row["events"] if e["t"] >= start]
    admits = [e for e in heard if e["status"] == "admitted"]
    orient = next((e["start"] for e in admits if e["decision"] == "orient"), None)
    returns = [
        e
        for e in admits
        if e["decision"] == "return" and orient is not None and e["start"] > orient
    ]
    when = returns[0]["start"] / 50 if returns else None
    estimates = {}
    for e in heard:
        p = e.get("pause")
        if p:
            # Clock timestamps are absolute. Worker logs and cues are scene-relative.
            at = round(p["quiet_at"] - 1, 6)
            if at > e["t"] / 50 + 1e-6:
                raise ValueError("Estimate from the future")
            estimates[at] = dict(at=at, prob=p["prob"], wait_ms=p["wait_ms"])
    return dict(
        id=row["id"],
        resume=resume,
        orient=None if orient is None else orient / 50,
        first=when,
        early=when is not None and resume is not None and when < resume,
        after_end_ms=round(1000 * (when - last)) if when is not None else None,
        return_count=len(returns),
        pauses=list(estimates.values()),
        yielded=sum(
            e["decision"] == "in-flight-yield" and bool(e.get("release_check"))
            for e in heard
        ),
        other=[
            (e["start"] / 50, e["decision"])
            for e in admits
            if e["decision"] not in ("return", "orient")
        ],
        rejected=sum(e["status"] == "rejected" for e in heard),
    )


def summary(rows):
    end = [
        d["after_end_ms"]
        for d in rows
        if d["resume"] is None and d["first"] is not None
    ]
    return dict(
        scenes=len(rows),
        turns=sum(d["orient"] is not None for d in rows),
        returns=sum(d["first"] is not None for d in rows),
        resumptions=sum(d["resume"] is not None for d in rows),
        early=sum(d["early"] for d in rows),
        end_delay_ms=end,
        estimates=sum(len(d["pauses"]) for d in rows),
        yielded=sum(d["yielded"] for d in rows),
        rejected=sum(d["rejected"] for d in rows),
        other=sum(bool(d["other"]) for d in rows),
    )


def compare(root):
    comparisons = {}
    for s in scenes(root):
        last = (int(np.flatnonzero(abs(s.pair[:, 0]) > 0.015)[-1]) + 1) / 16000
        pair = {}
        for arm in ("fixed", "adaptive", "trained", "short", "long"):
            path = root / "pauses" / ("hold-" + arm) / s.key
            row = json.loads(path.with_suffix(".json").read_bytes())
            if (row["id"], row["onset"], row["cue"]) != (s.key, s.onset, s.cue):
                raise ValueError("Scene mismatch")
            pair[arm] = first(row, last)
        comparisons[s.key] = pair
    changes = {
        arm: [
            k for k, p in comparisons.items() if p["fixed"]["first"] != p[arm]["first"]
        ]
        for arm in ("adaptive", "trained", "short", "long")
    }
    return dict(
        summary={
            arm: summary([p[arm] for p in comparisons.values()])
            for arm in ("fixed", "adaptive", "trained", "short", "long")
        },
        changed=changes,
        rows=comparisons,
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    results = compare(folder)
    (folder / "release.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    print(results["summary"], results["changed"])
