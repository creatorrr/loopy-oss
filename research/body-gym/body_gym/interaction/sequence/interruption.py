"""Matched replays of a cut, freeze, barge-in or echo during a carried gesture."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from .conversation import scenes as stories
from .conversation import schedule


def scenes(root, arm="phrase"):
    story = next(s for s in stories(root) if s.key == "overlap")
    expected = {"uncertain", "delivery-disappointment", "delivery-delight", "nod"}
    source = "phrase" if arm == "reflection" else arm
    path = root / "story-120" / source / "overlap.json"
    original = json.loads(path.read_bytes())
    room = next(schedule(root, True))[1]
    room = room[np.flatnonzero(np.abs(room) > 0.02)[0] :]
    for move in original["events"]:
        kind = move["decision"]
        if move["status"] != "admitted" or kind not in expected:
            continue
        expected.remove(kind)
        start = move["start"]
        change = next(
            (
                e["t"]
                for e in original["events"]
                if start <= e["t"] < start + move["duration"]
                and e.get("phrase")
                and e["phrase"] > move["phrase"]
                and e["remaining"] > 0
            ),
            None,
        )
        if change is None and arm in (
            "tempo",
            "repair",
            "revise",
            "expressive",
            "pickup",
            "vivid",
        ):
            continue
        if change is None:
            raise ValueError("Expected carried movement")
        at = max(start + 25, change + 8)
        assert at + 15 < start + move["duration"]
        end = at + 55
        for label in ("cut", "hold", "voice", "echo"):
            pair = story.pair[: 320 * end].copy()
            j = at * 320
            if label == "cut":
                pair[j:, 1] = 0
            if label == "voice":
                pair[j:, 0] = room[: len(pair) - j]
            if label == "echo":
                pair[j:, 0] = 0.42 * pair[j - 960 : -960, 1]
            yield replace(
                story,
                key=kind + "-" + label,
                pair=pair,
                role=label,
                onset=at,
                target=kind,
                cut=at if label == "cut" else None,
                hold=(at, end + 1) if label == "hold" else None,
            )
    if expected and arm not in (
        "tempo",
        "repair",
        "revise",
        "expressive",
        "pickup",
        "vivid",
    ):
        raise ValueError("Missing carried performances")


def measure(root, arm="phrase"):
    from .dynamics import Physics, angles

    sim = Physics()
    path = root / "story-stops" / arm
    source = "phrase" if arm == "reflection" else arm
    with np.load(root / "story-120" / source / "overlap.npz") as archive:
        original = archive["commands"]
    results = []
    for scene in scenes(root, arm):
        item = json.loads((path / (scene.key + ".json")).read_bytes())
        at = scene.onset
        with np.load(path / (scene.key + ".npz")) as data:
            u = data["commands"]
            a = sim.run(data["controls"], warmup=1500)
        stops = item["extra"].get("carried_stops", [])
        stop = next((i for i in stops if i > at), None)
        window = slice(at, at + 50)
        results.append(
            dict(
                name=scene.key,
                at=at,
                matched=bool(np.array_equal(original[:at], u[:at])),
                stopped_ms=20 * (stop - at) if stop else None,
                head_deg=float(angles(a[window], a[at - 1]).max()),
                ear_deg=float(abs(a[window, 4:6] - a[at - 1, 4:6]).max()),
                change=float(abs(u[window] - u[at - 1]).max()),
                deviation=float(abs(original[window] - u[window]).max()),
                later=[
                    (e["start"] - at, e["decision"])
                    for e in item["events"]
                    if e["start"] >= at and e["status"] == "admitted"
                ],
                rejected=sum(e["status"] == "rejected" for e in item["events"]),
            )
        )
    return results


def report(root, arm="phrase"):
    results = measure(root, arm)
    report_name = "story-stops.json" if arm == "phrase" else f"story-stops-{arm}.json"
    (root / report_name).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    report(Path(sys.argv[1]), *sys.argv[2:])
