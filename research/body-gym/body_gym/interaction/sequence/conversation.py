"""Continuous two-voice story with independent timing controls."""

import json
import sys
from pathlib import Path

import numpy as np

from ..evaluate import TAGS, label
from ..panel import audio
from .prefix import build
from .scenes import Scene, place

# Targets are diagnostic annotations. Neither the words nor the clock contain them.
LINES = [
    ("room", "I found a little envelope under your chair."),
    ("curiosity", "What's inside the envelope?"),
    ("room", "One tiny seed. You think we can grow a tree?"),
    ("unsure", "I'm not sure. It might be a sunflower."),
    ("room", "Should I try planting it in the sugar bowl?"),
    ("no", "Certainly not. We need that for the ants."),
    ("room", "The ants?"),
    ("wait", "They come by every Thursday."),
    ("room", "Well, the little clay pot cracked this morning."),
    ("disappointment", "Oh no. That's a shame. I liked that pot."),
    ("room", "Hang on. I found a blue one in the cupboard."),
    ("delight", "That's wonderful! It'll match the windowsill."),
    ("room", "So, this one?"),
    ("yes", "Yes, that's the one. You get the dirt. I'll supervise."),
]


def scripts():
    for i, (goal, text) in enumerate(LINES):
        yield (
            f"line-{i:02d}",
            text,
            "af_bella" if goal == "room" else "am_michael",
            goal,
            "story",
        )


def schedule(root, interrupted):
    folder = root / "story"
    rows = json.loads((folder / "catalog.json").read_bytes())
    expected = list(scripts())
    t = 23
    for row, (key, text, _, goal, _) in zip(rows, expected, strict=True):
        if (row["id"], row["line"], row["goal"]) != (key, text, goal):
            raise ValueError("Changed story")
        x = audio(dict(id=key, path=folder / (key + ".wav")))
        end = t + (len(x) + 319) // 320
        yield row, x, t, end
        t = end + (9 if goal == "room" else 16)
        if interrupted:
            if key == "line-05":
                t = end - 70
            elif key == "line-07":
                t = end + 137


def scenes(root):
    for interrupted in (False, True):
        segments = list(schedule(root, interrupted))
        pair = np.zeros(((segments[-1][3] + 160) * 320, 2), np.float32)
        speaker = []
        for row, x, t, _end in segments:
            own = row["goal"] != "room"
            if own:
                speaker.append((t, len(x), row["marks"]))
            place(pair, x, t, int(own))
        yield Scene(
            "overlap" if interrupted else "orderly",
            pair,
            speaker,
            "story",
            "observe",
            room_text=tuple(
                (t, len(x), r["line"]) for r, x, t, _ in segments if r["goal"] == "room"
            ),
            direct_marks=True,
            subtitle="A question cuts in" if interrupted else "The seed",
        )


def inspect(root, arm, scene, panel, delay, simulator):
    from ..runtime import jerk
    from .articulation import detected
    from .dynamics import angles

    data = json.loads((root / panel / arm / (scene.key + ".json")).read_bytes())
    if data["delay"] != delay or data["cadence_ms"] != (
        250 if panel == "story-quarter" else 240
    ):
        raise ValueError("Mismatched clock")
    admitted = [e for e in data["events"] if e["status"] == "admitted"]
    with np.load(root / panel / arm / (scene.key + ".npz")) as saved:
        track = simulator.run(saved["controls"], warmup=1500)
    returns = []
    for i, e in enumerate(admitted):
        if e.get("decision") != "orient":
            continue
        start = e["start"]
        end = min(
            start + 60,
            admitted[i + 1]["start"] if i + 1 < len(admitted) else len(track),
        )
        where = track[start:end]
        returns.append(
            dict(
                time=start / 50,
                small=bool(e.get("small_orientation")),
                head_deg=float(angles(where, where[0]).max()),
                ear_deg=float(abs(where[:, 4:6] - where[0, 4:6]).max()),
            )
        )
    lines = []
    for r, _x, t, end in schedule(root, scene.key == "overlap"):
        if r["goal"] == "room":
            continue
        goal = TAGS.get(r["goal"], r["goal"])
        moves = [
            (e["start"], label(e["action"]))
            for e in admitted
            if t <= e["t"] < end and e["action"].get("playback_gesture")
        ]
        directions = []
        excursion = []
        return_ms = None
        lift_ms = peak_ms = None
        if moves:
            start = moves[0][0]
            part = track[start : min(start + 125, end)]
            if len(part):
                if goal == "delivery-delight":
                    rise = part[0, 1] - part[:, 1]
                    at = np.flatnonzero(rise >= 3.0)
                    if len(at):
                        lift_ms = int(at[0]) * 20
                    peak_ms = int(np.argmax(rise)) * 20
                excursion = (
                    np.max(abs(part[:, :6] - part[0, :6]), axis=0).round(2).tolist()
                )
        if moves and goal in ("nod", "shake"):
            start = moves[0][0]
            part = track[start : start + 125]
            directions = detected(part)
            if goal == "nod" and len(part):
                dev = np.abs(part[:, 1] - part[0, 1])
                back = np.flatnonzero((np.maximum.accumulate(dev) >= 3) & (dev <= 1.3))
                if len(back):
                    return_ms = int(back[0]) * 20
        lines.append(
            dict(
                id=r["id"],
                at=t / 50,
                goal=goal,
                moves=moves,
                directions=directions,
                excursion_deg=excursion,
                return_ms=return_ms,
                lift_ms=lift_ms,
                peak_ms=peak_ms,
                ok=bool(
                    (moves and moves[0][1] == goal) or (not moves and goal == "wait")
                ),
            )
        )
    return dict(
        orient=returns,
        jerk=float(jerk(track)),
        lines=lines,
        hits=sum(d["ok"] and d["goal"] != "wait" for d in lines),
        plain=sum(not d["ok"] for d in lines if d["goal"] == "wait"),
        admissions=[
            (e["start"] / 50, label(e["action"]) or e.get("decision", "unlabelled"))
            for e in admitted
        ],
        rejected=sum(e["status"] == "rejected" for e in data["events"]),
        stale=sum(e["status"] == "stale" for e in data["events"]),
    )


def results_by_clock(root):
    from .dynamics import Physics

    simulator = Physics()
    results = {}
    for panel, delay in (
        ("story-120", 6),
        ("story-200", 10),
        ("story-360", 18),
        ("story-quarter", 6),
    ):
        for scene in scenes(root):
            results[panel + "/" + scene.key] = {
                a: inspect(root, a, scene, panel, delay, simulator)
                for a in (
                    "v62",
                    "resolved",
                    "settle",
                    "phrase",
                    "tempo",
                    "repair",
                    "revise",
                    "expressive",
                    "pickup",
                    "boundary",
                )
                if (root / panel / a / (scene.key + ".json")).exists()
            }
    return results


def report(root):
    (root / "story.json").write_text(json.dumps(results_by_clock(root), indent=2))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if len(sys.argv) == 2:
        build(root, "story", scripts)
    else:
        report(root)
