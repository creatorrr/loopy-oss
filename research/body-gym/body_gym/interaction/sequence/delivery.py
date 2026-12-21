"""Measure simulated movement relative to the audible speech track."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..evaluate import label
from .articulation import detected
from .dynamics import Physics
from .scenes import catalog
from .score import measure, quantile, statistics


def visible(track, start, stop):
    x = track[start:stop]
    if len(x) < 3:
        return None
    delta = abs(x - x[0])
    active = (delta[:, :3].max(-1) >= 3) | (delta[:, 4:6].max(-1) >= 10)
    ticks = np.flatnonzero(active[:-2] & active[1:-1] & active[2:])
    return start + int(ticks[0]) if len(ticks) else None


def describe(scene, path, solver):
    data = json.loads(path.read_bytes())
    row = measure(path)
    selected = [e for e in data["events"] if e["status"] == "admitted"]
    first = next((e for e in selected if label(e["action"])), None)
    actual = None
    when = None
    end = np.flatnonzero(abs(scene.pair[:, 1]) > 0.005)
    if not len(end):
        raise ValueError("Missing simulated voice")
    last = (int(end[-1]) + 1) / 16000
    if first or row["target"] in ("nod", "shake"):
        with np.load(path.with_suffix(".npz")) as traces:
            actual = solver.run(traces["controls"], warmup=1500)
        if first:
            start = first["start"]
            stop = min(
                [len(actual), *[e["start"] for e in selected if e["start"] > start]]
            )
            when = visible(actual, start, stop)
    obs = when / 50 if when is not None else None
    cue = row["cue"]
    begin = row["start"]

    def delta(t, reference):
        return (
            round(t - reference, 5) if t is not None and reference is not None else None
        )

    return dict(
        id=path.stem,
        target=row["target"],
        label=row["first"],
        correct=row["first"] == row["target"] and not row["quiet"],
        word=cue,
        end_s=round(last, 5),
        start=begin,
        motion=obs,
        style=first.get("accent") if first else None,
        landmark_to_start=delta(begin, cue),
        landmark_to_motion=delta(obs, cue),
        start_to_motion=delta(obs, begin),
        end_to_motion=delta(obs, last),
        directions=detected(actual) if row["target"] in ("nod", "shake") else [],
    ), row


def summary(rows):
    wins = [r for r in rows if r["correct"]]
    visible = [r for r in wins if r["motion"] is not None]
    directions = [r for r in rows if r["target"] in ("nod", "shake")]
    return dict(
        correct=len(wins),
        visible=len(visible),
        after=sum(r["end_to_motion"] > 0 for r in visible),
        directions=len(directions),
        right_first=sum(
            bool(r["directions"]) and r["directions"][0][0] == r["target"]
            for r in directions
        ),
        wrong_first=sum(
            bool(r["directions"]) and r["directions"][0][0] != r["target"]
            for r in directions
        ),
        **{
            key: quantile([r[key] for r in wins if r[key] is not None])
            for key in (
                "start",
                "motion",
                "landmark_to_start",
                "landmark_to_motion",
                "start_to_motion",
                "end_to_motion",
            )
        },
    )


def compare(root, panel, arms):
    solver = Physics()
    results = {}
    scenes = list(catalog(panel, root))
    for arm in arms:
        rows = []
        items = []
        for scene in scenes:
            details, metrics = describe(
                scene, root / panel / arm / (scene.key + ".json"), solver
            )
            rows.append(details)
            items.append(metrics)
        results[arm] = dict(
            summary=summary(rows), decisions=statistics(items), rows=rows
        )
        print(panel, arm, results[arm]["summary"], flush=True)
    return results


def run():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("panel")
    p.add_argument("arms", nargs="+")
    args = p.parse_args()
    result = compare(args.root, args.panel, args.arms)
    (args.root / ("delivery-" + args.panel + ".json")).write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    run()
