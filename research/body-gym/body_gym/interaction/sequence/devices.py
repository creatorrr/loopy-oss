"""Measure agreement across the two isolated inference backends on shared scenes."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..evaluate import label
from .score import measure


def compare(root, cloud, panel, arm):
    generated = panel in ("generated-test", "generated-prospective")
    d = root / (panel.removeprefix("generated-") if generated else panel) / arm
    other = cloud / panel / arm
    local = sorted(d.glob("own-*.json" if generated else "*.json"))
    paths = sorted(other.glob("*.json"))
    if not local or [p.name for p in local] != [p.name for p in paths]:
        raise ValueError("Missing device comparison")

    def events(path, expected):
        row = json.loads(path.read_bytes())
        if row.get("forward", "mac") != expected or row["delay"] != 6:
            raise ValueError("Unmatched device or decision clock")
        return [
            (e["start"], label(e["action"]), e.get("decision"))
            for e in row["events"]
            if e["status"] == "admitted"
        ]

    rows = []
    for x, y in zip(local, paths, strict=True):
        a, b = measure(x), measure(y)
        if any(a[k] != b[k] for k in ("id", "role", "target", "cue")):
            raise ValueError("Different cases")
        with np.load(x.with_suffix(".npz")) as j, np.load(y.with_suffix(".npz")) as k:
            delta = abs(j["commands"] - k["commands"])
            diff = abs(j["controls"] - k["controls"])
        rows.append(
            dict(
                id=x.stem,
                first=[a["first"], b["first"]],
                start=[a["start"], b["start"]],
                events=[events(x, "mac"), events(y, "cuda")],
                peak_command=float(delta.max()),
                peak_control_rad=float(diff.max()),
            )
        )

    def same(row, k):
        return row[k][0] == row[k][1]

    return dict(
        summary=dict(
            total=len(rows),
            labels=sum(same(r, "first") for r in rows),
            first_and_time=sum(same(r, "first") and same(r, "start") for r in rows),
            sequence=sum(same(r, "events") for r in rows),
            equal_commands=sum(r["peak_command"] == 0 for r in rows),
            peak_command=max(r["peak_command"] for r in rows),
            peak_control_rad=max(r["peak_control_rad"] for r in rows),
        ),
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cloud", type=Path)
    p.add_argument("panel")
    p.add_argument("arms", nargs="+")
    args = p.parse_args()
    out = {}
    for arm in args.arms:
        out[arm] = compare(args.root, args.cloud, args.panel, arm)
        print(arm, out[arm]["summary"])
    (args.cloud / ("devices-" + args.panel + ".json")).write_text(
        json.dumps(out, indent=2, allow_nan=False)
    )
