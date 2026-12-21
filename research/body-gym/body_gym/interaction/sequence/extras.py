"""A small transfer set and explicit change-of-mind contrasts in four voices."""

import json
import sys
from pathlib import Path

import numpy as np

from .clauses import speech_scenes
from .prefix import build

VOICES = ("af_nova", "am_puck", "af_sarah", "am_eric")
SETS = {
    "familiar": [
        ("yes", "Yes.|"),
        ("no", "No.|"),
        ("unsure", "Maybe.|"),
        ("curiosity", "Why?|"),
    ],
    "novel": [
        ("yes", "Absolutely!|"),
        ("no", "Never.|"),
        ("unsure", "Possibly.|"),
        ("curiosity", "How?|"),
        ("delight", "Marvelous!|"),
        ("disappointment", "Drat!|"),
    ],
    "wait": [
        ("wait", "Walnut."),
        ("wait", "Monday."),
        ("wait", "Nine."),
        ("wait", "Ink."),
    ],
    "finish": [
        ("no", "Absolutely not.| Those are my last two matches."),
        ("yes", "Absolutely.| You may borrow my red scarf."),
        ("unsure", "I'm not sure.| It sounds like something in the attic."),
        ("delight", "I love that!| A miniature staircase for the cat."),
    ],
    "change": [
        ("yes", "Yes.| No, wait, I meant the one with wheels."),
        ("no", "No.| Actually, yes, that would be lovely."),
        ("delight", "That's great!| Oh no, I read it upside down."),
        ("disappointment", "Oh no.| Wait, that's fantastic news!"),
    ],
}


def scripts():
    for group, items in SETS.items():
        for i, (goal, line) in enumerate(items):
            for j, voice in enumerate(VOICES):
                yield f"{group}-{i:02d}-{j}", line, voice, goal, group


def panel(root):
    yield from speech_scenes(
        root / "extras", sum(len(q) for q in SETS.values()) * len(VOICES)
    )


def other():
    for i, voice in enumerate(VOICES):
        yield (
            f"voice-{i}",
            "Hang on a minute, the box is still moving. Can I see what's underneath it?",
            voice,
            "room",
            "echo",
        )


def consequence(path, time, gesture):
    """Score motion relative to the handoff pose. No credit without a handoff."""
    from .articulation import detected

    if time is None:
        return None
    track = path[time:]
    if not len(track):
        raise ValueError("Handoff outside replay")
    delta = track[:, :3] - track[0, :3]
    if gesture in ("nod", "shake"):
        begins = [t for g, t in detected(track) if g == gesture]
    else:
        sign = 1 if gesture == "delivery-disappointment" else -1
        begins = np.flatnonzero(sign * delta[:, 1] >= 3).tolist()
    return dict(
        visible=bool(begins),
        onset_ms=20 * begins[0] if begins else None,
        pitch_min=round(float(delta[:, 1].min()), 2),
        pitch_max=round(float(delta[:, 1].max()), 2),
        yaw_width=round(float(np.ptp(delta[:, 2])), 2),
    )


def repair(row, log, path, commanded=None):
    """Score the second intent against the simulated trajectory. Offline only."""
    index = int(row["id"].split("-")[1])
    second = ("shake", "nod", "delivery-disappointment", "delivery-delight")[index]
    word = ("no", "yes", "no", "fantastic")[index]
    stamp = next(
        m["audio_received_s"]
        for m in row["marks"][2:]
        if m["text"].strip().lower() == word
    )
    tick = int(np.ceil(stamp * 50))
    admitted = [
        (e["start"], e["action"]["playback_gesture"])
        for e in log["events"]
        if e["status"] == "admitted" and e["action"].get("playback_gesture")
    ]
    prior = next((t for t, g in admitted if g == log["target"] and t < tick), None)
    later = next((t for t, g in admitted if g == second and t >= tick), None)
    # Pitch positive down, yaw unsigned for a shake. Restrict to the time
    # before an admitted correction and to the next 600 ms.
    gain = None
    if prior is not None:
        view = path[tick : min(tick + 31, later if later is not None else len(path))]
        if len(view):
            offset = view[:, :3] - path[prior, :3]
            direction = (
                abs(offset[:, 2])
                if index == 1
                else (-1 if index == 2 else 1) * offset[:, 1]
            )
            gain = round(float(np.max(direction) - direction[0]), 2)
    return dict(
        id=row["id"],
        second=second,
        second_s=stamp,
        before=prior,
        after=later,
        previous_late=any(t >= tick and g == log["target"] for t, g in admitted),
        gain_deg=gain,
        simulated=consequence(path, later, second),
        commanded=consequence(commanded, later, second)
        if commanded is not None
        else None,
        rejected=sum(e["status"] == "rejected" for e in log["events"]),
    )


def compare(root, arms):
    from .dynamics import Physics
    from .score import measure, statistics

    simulator = Physics()
    catalog = json.loads((root / "extras/catalog.json").read_bytes())
    report = {}
    for arm in arms:
        folder = root / "extras" / arm
        groups = {name: [] for name in SETS}
        examples = []
        for row in catalog:
            filename = folder / (row["id"] + ".json")
            log = json.loads(filename.read_bytes())
            groups[row["group"]].append(measure(filename))
            if row["group"] == "change":
                with np.load(filename.with_suffix(".npz")) as saved:
                    x = simulator.run(saved["controls"], warmup=1500)
                    examples.append(repair(row, log, x, saved["commands"]))
        report[arm] = dict(
            groups={k: statistics(group) for k, group in groups.items()},
            examples=examples,
            first_before=sum(x["before"] is not None for x in examples),
            corrected=sum(x["after"] is not None for x in examples),
            late=sum(x["previous_late"] for x in examples),
            visible=sum(
                bool(x["simulated"] and x["simulated"]["visible"]) for x in examples
            ),
            rejected=sum(x["rejected"] for x in examples),
            kept_going=sum((x["gain_deg"] or 0) >= 3 for x in examples),
        )
    return report


def transfer(root, arms):
    (root / "transfer.json").write_text(json.dumps(compare(root, arms), indent=2))


if __name__ == "__main__" and "--score" in sys.argv:
    transfer(Path(sys.argv[1]), sys.argv[3:])
elif __name__ == "__main__":
    root = Path(sys.argv[1])
    build(root, "other", other)
    build(root, "extras", scripts)
