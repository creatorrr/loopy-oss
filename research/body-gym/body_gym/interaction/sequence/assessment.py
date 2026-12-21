"""Paired changes in decisions, recorded worker cost, and full-rollout MuJoCo motion."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ..runtime import jerk
from ..shape import SCALE
from .dynamics import Physics, angles
from .score import quantile


def correct(row):
    return not row["first"] if row["quiet"] else row["first"] == row["target"]


def pairs(first, second):
    ref = {r["id"]: r for r in first}
    if (
        len(ref) != len(first)
        or len(first) != len(second)
        or ref.keys() != {r["id"] for r in second}
    ):
        raise ValueError("Missing or repeated case")
    for y in second:
        x = ref[y["id"]]
        if any(x[k] != y[k] for k in ("role", "target", "quiet")):
            raise ValueError("Mismatched targets")
        yield x, y


def difference(first, second):
    """Changes from a reference, counting scores only on labeled scenes."""
    tally = Counter()
    changed = []
    for x, y in pairs(first, second):
        tally["cases"] += 1
        scored = x["role"] in ("own", "room")
        flips = []
        if scored:
            if correct(x) != correct(y):
                flips.append("gain" if correct(y) else "loss")
            if x["quiet"] and (x["amplitude"] > 1e-6) != (y["amplitude"] > 1e-6):
                flips.append("quiet_movement_changed")
        if x["first"] != y["first"]:
            flips.append("first")
        if x["labels"] != y["labels"]:
            flips.append("sequence")
        if x["setup"] != y["setup"]:
            flips.append("plans")
        if x["start"] != y["start"]:
            flips.append("onset_or_availability")
            if x["first"] and x["first"] == y["first"]:
                flips.append("earlier" if y["start"] < x["start"] else "later")
        if flips:
            tally.update(flips)
            changed.append(dict(id=x["id"], changes=flips))
    return dict(counts=dict(tally), changes=changed)


def duration_stats(values):
    if not values:
        return {"n": 0}
    return dict(
        n=len(values),
        p50_p95_p99_max=np.round(np.percentile(values, [50, 95, 99, 100]), 3).tolist(),
        over_120ms=int(np.count_nonzero(np.array(values) > 120)),
    )


def timing(root, by_panel, arm):
    # Includes serialization and transport.  These timings are diagnostic.
    raw = []
    total = []
    starts = []
    for panel, arms in by_panel.items():
        for r in arms.get(arm, []):
            path = root / panel / arm / (r["id"] + ".json")
            log = json.loads(path.read_bytes())
            for e in log["events"]:
                raw.append(e["ms"])
                elapsed = e["ms"] + e.get("extra_ms", 0) + e.get("shape_ms", 0)
                total.append(elapsed)
                if e["status"] == "admitted":
                    starts.append(elapsed)
    return dict(
        worker=duration_stats(raw),
        plus_local=duration_stats(total),
        on_admission=duration_stats(starts),
    )


def simulate(sim, data):
    with np.load(data) as f:
        path = sim.run(f["controls"], warmup=1500)
    return dict(
        jerk=jerk(path),
        amplitude=float(np.linalg.norm((path - path[:1]) / SCALE, axis=1).max()),
        head_deg=float(angles(path, path[0]).max()),
        antenna_deg=float(np.max(abs(path[:, 4:6] - path[0, 4:6]))),
    )


def motion(sim, root, panel, arms, prior, candidate):
    # This population follows score.compare exactly. Do not make silence a
    # low-jerk win and do not penalize the new arm for a recovered gesture.
    rows = []
    for x, y in pairs(arms[prior], arms[candidate]):
        if (
            x["role"] not in ("own", "room")
            or not y["first"]
            or y["first"] != y["target"]
            or y["first"] != x["first"]
            or x["amplitude"] <= 1e-6
        ):
            continue
        a, b = (
            simulate(sim, root / panel / arm / (x["id"] + ".npz"))
            for arm in (prior, candidate)
        )
        ratios = {k: b[k] / a[k] for k in ("jerk", "amplitude") if a[k] > 1e-7}
        rows.append(
            dict(
                id=x["id"], target=y["target"], reference=a, comparison=b, ratio=ratios
            )
        )
    report = {
        k: quantile([r["ratio"][k] for r in rows if k in r["ratio"]])
        for k in ("jerk", "amplitude")
    }
    return dict(
        n=len(rows),
        quantiles=report,
        jerk_increased=sum(r["ratio"].get("jerk", 0) > 1 for r in rows),
        rows=rows,
    )


def run(root, score, baseline, candidate, controls, panels):
    scores = json.loads((root / (score + ".json")).read_bytes())
    data = scores["rows"]
    result = dict(
        reference=baseline,
        candidate=candidate,
        runtime={a: timing(root, data, a) for a in (baseline, candidate)},
        differences={},
        simulation={},
    )
    for other in (baseline, *controls):
        result["differences"][other] = {
            name: difference(arms[other], arms[candidate])
            for name, arms in data.items()
            if other in arms and candidate in arms
        }
    sim = Physics()
    for name in panels:
        info = motion(sim, root, name, data[name], baseline, candidate)
        expected = scores["summary"][name][candidate].get("paired")
        if baseline == "v62" and expected and expected["matched_correct"] != info["n"]:
            raise ValueError("Mismatched common population")
        result["simulation"][name] = info
        print(name, info["n"], info["quantiles"], info["jerk_increased"], flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--score", default="scores")
    p.add_argument("--baseline", default="v62")
    p.add_argument("--candidate", default="inflection")
    p.add_argument("--controls", nargs="*", default=["webrtc", "inflection-pause"])
    p.add_argument(
        "--panels",
        nargs="*",
        default=["test", "prospective", "fresh", "heldout", "clauses"],
    )
    p.add_argument("--out", default="assessment")
    args = p.parse_args()
    out = run(
        args.root, args.score, args.baseline, args.candidate, args.controls, args.panels
    )
    (args.root / (args.out + ".json")).write_text(
        json.dumps(out, indent=2, allow_nan=False)
    )
