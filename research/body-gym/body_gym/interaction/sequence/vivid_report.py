"""Match movement at identical semantic admissions. Expose all unmatched cases."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..evaluate import label
from ..runtime import jerk
from ..shape import SCALE
from .dynamics import Physics, angles
from .scenes import catalog
from .score import QUIET
from .verify import check, read

ARMS = ("expressive", "vivid")
SINGLE = (
    "extras",
    "palette",
    "registers",
    "generated-test",
    "generated-prospective",
    "brief",
    "clauses",
)
STORIES = ("story-120", "story-200", "story-360", "story-quarter")


def excursion(track):
    """Motion within a common observation window, starting at handover."""
    delta = np.ptp(track, axis=0)
    return dict(
        roll=float(delta[0]),
        pitch=float(delta[1]),
        yaw=float(delta[2]),
        antenna=float(max(delta[4:6])),
        head=float(angles(track, track[0]).max()),
        early=float(angles(track[:31], track[0]).max()),
        size=float(np.max(np.linalg.norm((track - track[:1]) / SCALE, axis=1))),
        jerk=jerk(track),
    )


def events(record):
    admitted = [e for e in record["events"] if e["status"] == "admitted"]
    for i, e in enumerate(admitted):
        name = label(e["action"])
        if not name:
            continue
        stop = admitted[i + 1]["start"] if i + 1 < len(admitted) else record["frames"]
        yield (
            (e["start"], name, e.get("accent") or e.get("decision") or name),
            min(e["start"] + 100, stop, record["frames"]),
        )


def pair(root, panel, scene, sim, *, arms=ARMS, forward="cuda"):
    logs = {}
    marks = {}
    commands = {}
    controls = {}
    for arm in arms:
        stem = root / panel / arm / scene.key
        log = logs[arm] = read(stem.with_suffix(".json"))
        check(
            log["id"] == scene.key
            and log["forward"] == forward
            and log["target"] == scene.target
            and log["frames"] * 320 == len(scene.pair),
            f"Different scene {stem}",
        )
        marks[arm] = dict(events(log))
        with np.load(stem.with_suffix(".npz")) as z:
            commands[arm], controls[arm] = z["commands"], z["controls"]
            for track in (commands[arm], controls[arm]):
                check(
                    track.shape == (log["frames"] + 1, 9) and np.isfinite(track).all(),
                    f"Bad path {stem}",
                )
    a, b = arms
    check(
        all(logs[a][k] == logs[b][k] for k in ("cadence_ms", "delay", "readout")),
        "Different backend or timing",
    )
    same = list(marks[a]) == list(marks[b])
    row = dict(
        id=scene.key,
        same=same,
        quiet=scene.target in QUIET,
        unchanged=bool(np.array_equal(commands[a], commands[b])),
        tracks={arm: list(marks[arm]) for arm in arms},
        rejected={
            arm: sum(e["status"] == "rejected" for e in logs[arm]["events"])
            for arm in arms
        },
        unavailable={
            arm: sum(
                "unavailable" in e.get("decision", "") for e in logs[arm]["events"]
            )
            for arm in arms
        },
    )
    matched = []
    common = [m for m in marks[a] if m in marks[b]]
    if common:
        trajectories = {arm: sim.run(controls[arm], warmup=1500) for arm in arms}
        for key in common:
            start, name, kind = key
            stop = min(marks[a][key], marks[b][key])
            if stop - start < 3:
                continue
            window = slice(start, stop + 1)
            matched.append(
                dict(
                    id=scene.key,
                    panel=panel,
                    start=start,
                    end=stop,
                    kind=kind,
                    name=name,
                    **{arm: excursion(trajectories[arm][window]) for arm in arms},
                )
            )
    return row, matched


def summarize(items, arms=ARMS):
    def middle(xs):
        return round(float(np.median(xs)), 3)

    first, second = arms
    out = dict(n=len(items))
    for name in items[0][first]:
        x = [q[first][name] for q in items]
        y = [q[second][name] for q in items]
        out[name] = [middle(x), middle(y)]
        if name in ("size", "jerk"):
            ratios = [j / i for i, j in zip(x, y, strict=True) if i > 1e-6]
            out[name + "_ratio"] = middle(ratios) if ratios else None
    return out


def compare(root, panels, *, arms=ARMS, forward="cuda"):
    sim = Physics()
    panels_out = {}
    moves = []
    for panel in panels:
        rows = []
        for scene in catalog(panel, root):
            row, samples = pair(root, panel, scene, sim, arms=arms, forward=forward)
            rows.append(row)
            moves.extend(samples)
        quality = dict(
            n=len(rows),
            same=sum(r["same"] for r in rows),
            quiet=sum(r["quiet"] for r in rows),
            quiet_changed=sum(r["quiet"] and not r["unchanged"] for r in rows),
            changed=sum(not r["unchanged"] for r in rows),
            **{
                k: [sum(r[k][arm] for r in rows) for arm in arms]
                for k in ("rejected", "unavailable")
            },
        )
        print(panel, quality, flush=True)
        panels_out[panel] = dict(quality=quality, rows=rows)
    groups = defaultdict(list)
    for item in moves:
        groups[item["kind"]].append(item)
        groups["all"].append(item)
    summary = {k: summarize(v, arms) for k, v in groups.items()}
    return dict(arms=arms, panels=panels_out, matched=summary, movements=moves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--panels", nargs="+", default=SINGLE + STORIES)
    parser.add_argument("--out", default="vivid-motion")
    args = parser.parse_args()
    out = compare(args.root, args.panels)
    (args.root / (args.out + ".json")).write_text(
        json.dumps(out, indent=2, allow_nan=False)
    )
    print(out["matched"].get("all"))
