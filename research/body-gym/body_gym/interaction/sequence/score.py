"""Summaries of complete conversations, separate from the fixed-reference smoothing test."""

import argparse
import json
from collections import Counter
from dataclasses import astuple
from pathlib import Path

import numpy as np

from loopy.motion.body import Pose
from loopy.motion.body_policy import decode_plan
from loopy.motion.pose_goals import ConversationalGoals

from ..evaluate import label
from ..runtime import PACKET, jerk
from ..shape import SCALE
from .linkage import motor_jerk
from .scenes import catalog

QUIET = ("wait", "quiet")
PANELS = (
    "validation",
    "test",
    "prospective",
    "fresh",
    "heldout",
    "duet",
    "turns",
    "chain",
    "stress",
    "review",
)


def quantile(values):
    return (
        np.round(np.percentile(values, [10, 50, 90]), 5).tolist() if len(values) else []
    )


def excursion(row, allowed, x, y):
    # Project actual travel onto the direction of the largest planned displacement.
    # Stop credit at the next admission so another gesture cannot finish this one.
    start = row["start"]
    packet = {k: row["action"][k] for k in PACKET}
    planned, _ = decode_plan(
        packet, Pose(*y[start]), Pose(*x[start]), ConversationalGoals
    )
    if len(planned) != row["duration"] + 1:
        raise ValueError("Changed policy timing")
    path = np.asarray([astuple(q) for q in planned])
    offsets = (path - path[0]) / SCALE
    axis = offsets[np.argmax(np.linalg.norm(offsets, axis=1))]
    size = np.linalg.norm(axis)
    end = min(
        [
            start + len(planned),
            len(x),
            *[e["start"] + 1 for e in allowed if e["start"] > start],
        ]
    )

    def ratio(z):
        return float(
            np.max((z[start:end] - z[start]) / SCALE @ axis) / max(size**2, 1.0e-12)
        )

    return dict(
        expected_peak=float(size), command_fraction=ratio(x), measured_fraction=ratio(y)
    )


def measure(path):
    r = json.loads(path.read_bytes())
    with np.load(path.with_suffix(".npz")) as data:
        x, y, c = [data[k] for k in ("commands", "measured", "controls")]
    for z in (x, y, c):
        if z.shape != (r["frames"] + 1, 9) or not np.isfinite(z).all():
            raise ValueError(path)
    allowed = [e for e in r["events"] if e["status"] == "admitted"]
    semantic = [e for e in allowed if label(e["action"])]
    first = semantic[0] if semantic else None
    target = r["target"]
    act = label(first["action"]) if first else None
    out = dict(
        id=path.stem,
        role=r["role"],
        target=target,
        first=act,
        quiet=target in QUIET,
        start=first["start"] / 50 if first else None,
        decision=first["t"] / 50 if first else None,
        cue=r.get("cue"),
        count=len(allowed),
        semantic=len(semantic),
        different=sum(label(e["action"]) != act for e in semantic[1:]),
        labels=[label(e["action"]) for e in semantic],
        setup=[e.get("decision", e.get("source")) for e in allowed],
        renewed=sum(bool(e.get("reconfirmed")) for e in allowed),
        after_handover=r.get("extra", {}).get("decisions", {}).get("early-stop", 0),
        shapes=[e["shape"] for e in allowed if "shape" in e],
        failures=[e["reason"] for e in r["events"] if e["status"] == "rejected"],
        scales=[e["amplitude"] for e in allowed if "amplitude" in e],
        amplitude=float(np.linalg.norm((x - x[:1]) / SCALE, axis=1).max()),
        command=jerk(x),
        measured=jerk(y),
        servo=float(motor_jerk(c)),
    )
    if first:
        out.update(excursion(first, allowed, x, y))
        out["best_fraction"] = max(
            excursion(e, allowed, x, y)["command_fraction"]
            for e in semantic
            if label(e["action"]) == act
        )
    if r.get("cut") is not None or r.get("hold"):
        a, b = (r["cut"], len(x)) if r["cut"] is not None else r["hold"]
        out.update(
            interrupted=any(
                e["start"] < a and e["start"] + e["duration"] >= a for e in allowed
            ),
            drift=float(abs(x[a:b] - x[a - 1]).max()),
            stale=sum(e["status"] == "stale" for e in r["events"]),
        )
    return out


def statistics(items):
    quiet = [r for r in items if r["quiet"]]
    pos = [r for r in items if not r["quiet"]]
    correct = [r for r in pos if r["first"] == r["target"]]
    timed = [r for r in correct if r["cue"] is not None]
    seq = [r for r in pos if r["first"]]
    return dict(
        n=len(items),
        positives=len(pos),
        correct=len(correct),
        started=len(seq),
        wrong=len(seq) - len(correct),
        quiet=len(quiet),
        false=sum(bool(r["first"]) for r in quiet),
        quiet_moved=sum(r["amplitude"] > 1e-6 for r in quiet),
        extra_labels=sum(r["semantic"] > 1 for r in items),
        switch=sum(r["different"] > 0 for r in items),
        rejected_cases=sum(bool(r["failures"]) for r in items),
        rejected_proposals=sum(len(r["failures"]) for r in items),
        half_reached=sum(r["command_fraction"] >= 0.5 for r in correct),
        eventually_half=sum(r["best_fraction"] >= 0.5 for r in correct),
        renewed=sum(r["renewed"] for r in correct),
        reached=quantile([r["command_fraction"] for r in correct]),
        early_decision=sum(r["decision"] < r["cue"] - 0.02 for r in timed),
        early_start=sum(r["start"] < r["cue"] - 0.02 for r in timed),
        lag_s=quantile([r["start"] - r["cue"] for r in timed]),
        shapes=dict(Counter(k for r in items for k in r["shapes"])),
        scales=dict(Counter(str(k) for r in items for k in r["scales"])),
    )


def stress(rows, scenes):
    pauses = [r for r in rows if r["role"] in ("hold", "cut")]
    echoes = [r for r in rows if r["role"] == "echo"]
    talk = [r for r in rows if r["role"] == "overlap"]

    def active(r):
        pcm = scenes[r["id"]].pair[:, 0].reshape(-1, 320)
        ticks = np.flatnonzero(np.sqrt(np.mean(pcm**2, axis=1)) > 0.006)
        return bool(r["first"] and ticks[0] <= round(r["start"] * 50) <= ticks[-1])

    return dict(
        cuts_or_holds=len(pauses),
        active=sum(r["interrupted"] for r in pauses),
        drift=sum(r["drift"] > 1e-7 for r in pauses),
        echoes=len(echoes),
        echo_preserved=sum(bool(r["first"]) for r in echoes),
        echo_listener_errors=sum(r["first"] in ("warm", "downcast") for r in echoes),
        overlaps=len(talk),
        expressive_during_overlap=sum(active(r) for r in talk),
        overlap_any_motion=sum(r["amplitude"] > 1e-6 for r in talk),
    )


def duet(rows, scenes):
    copies = [r for r in rows if r["role"] == "copy"]
    trials = [r for r in rows if r["role"] != "copy"]
    during = before = after = simultaneous = 0
    for r in trials:
        if r["start"] is None:
            continue
        pcm = scenes[r["id"]].pair[:, 0].reshape(-1, 320)
        voice = np.flatnonzero(np.sqrt(np.mean(pcm**2, axis=1)) > 0.006)
        tick = round(r["start"] * 50)
        simultaneous += int(tick == voice[0])
        during += int(voice[0] <= tick <= voice[-1])
        before += int(tick < voice[0])
        after += int(tick > voice[-1])
    return dict(
        interruptions=len(trials),
        paired_speech_starts=during,
        simultaneous=simultaneous,
        before=before,
        after=after,
        withdrawn=sum(r["after_handover"] for r in trials),
        orientations=sum("orient" in r["setup"] for r in trials),
        copies=len(copies),
        correct_on_copy=sum(r["first"] == r["target"] for r in copies),
        mistaken_orientations=sum("orient" in r["setup"] for r in copies),
    )


def compare(a, b):
    prior = {r["id"]: r for r in a}
    if set(prior) != {r["id"] for r in b}:
        raise ValueError("Unpaired data")
    matched = [
        (prior[r["id"]], r)
        for r in b
        if r["first"]
        and r["first"] == r["target"] == prior[r["id"]]["first"]
        and prior[r["id"]]["amplitude"] > 1e-6
    ]

    def ok(r):
        return not r["first"] if r["quiet"] else r["first"] == r["target"]

    return dict(
        matched_correct=len(matched),
        gained=sum(ok(r) and not ok(prior[r["id"]]) for r in b),
        lost=sum(not ok(r) and ok(prior[r["id"]]) for r in b),
        ratios={
            k: quantile([v[k] / u[k] for u, v in matched if u[k] > 1e-7])
            for k in ("amplitude", "command", "measured", "servo")
        },
    )


def evaluate(root, arms, panels):
    summaries = {}
    rows = {}
    for panel in panels:
        scenes = {s.key: s for s in catalog(panel, root)}
        summaries[panel] = {}
        rows[panel] = {}
        for arm in arms:
            paths = sorted((root / panel / arm).glob("*.json"))
            if {p.stem for p in paths} != set(scenes):
                continue
            items = [measure(p) for p in paths]
            rows[panel][arm] = items
            if panel == "duet":
                info = duet(items, scenes)
            elif panel == "stress":
                info = stress(items, scenes)
            elif panel in ("chain", "review"):
                info = dict(n=len(items), labels={r["id"]: r["labels"] for r in items})
            else:
                scored = [r for r in items if r["role"] in ("own", "room")]
                info = statistics(scored)
                if arm != "v62" and "v62" in rows[panel]:
                    info["paired"] = compare(
                        [r for r in rows[panel]["v62"] if r["role"] in ("own", "room")],
                        scored,
                    )
                if panel == "test":
                    info["by_role"] = {
                        k: statistics([r for r in scored if r["role"] == k])
                        for k in ("own", "room")
                    }
            summaries[panel][arm] = info
            print(
                panel,
                arm,
                {k: v for k, v in info.items() if not isinstance(v, (list, dict))},
            )
    return dict(summary=summaries, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arms", nargs="+")
    p.add_argument("--panels", nargs="+", default=PANELS)
    p.add_argument("--name", default="scores")
    args = p.parse_args()
    out = evaluate(args.root, args.arms, args.panels)
    (args.root / (args.name + ".json")).write_text(
        json.dumps(out, indent=2, allow_nan=False)
    )
