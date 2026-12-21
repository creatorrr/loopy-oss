"""Build a portable, network-free comparison with timelines from the rendered controls."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from .dynamics import Physics, angles
from .showcase import chapters

LABELS = {
    "v62": "v62",
    "inflection": "Candidate",
    "try-recovery": "Retimed",
    "recovery": "Retimed",
    "deliberate": "With wait",
    "resolved": "Revised",
    "hold-fixed": "Fixed wait",
    "hold-long": "720 ms",
    "hold-short": "240 ms",
    "hold-adaptive": "Speech forecast",
    "hold-trained": "Learned wait",
    "late": "Extra time",
    "closed": "Confirmed",
    "word": "Word timing",
    "settle": "Return",
    "phrase": "Follow through",
    "tempo": "Timed cues",
    "repair": "Reconsider",
    "revise": "Reconsider",
    "style": "With style",
    "shared": "Shared head",
    "context": "Whole turn",
    "context40": "Whole turn",
    "focus": "Phrase style",
    "expressive": "Expressive",
    "pickup": "Early cue",
    "vivid": "Vivid",
    "final-brisk": "Playful",
    "final-original": "Original",
    "focus-public": "Public model",
    "boundary": "Phrase end",
}
DESCRIPTIONS = {
    "playful": "Four reactions · Vivid simulation and current Play",
    "play-session": "Full speech and movement · same recorded v62 decisions",
    "vivid-look": "Stronger beats · the same speech controller",
    "vivid-style": "Six styles with wider movement",
    "highlights": "Eight comparisons · gestures, changes of mind and two misses",
    "showcase": "Complete worker replays · the initial comparison",
    "recovery-look": "Shared speech proposals · movement timing only",
    "outcome": "Complete worker replays · follow-up",
    "prefix-look": "Complete worker replays · ambiguous openings",
    "pause-look": "Listening · when to return to rest",
    "story-look": "A complete conversation · two timings",
    "story-final": "The envelope · combined timing, style and correction",
    "story-best": "The envelope · two takes, with and without interruption",
    "story-pair": "The envelope · earlier preparation and varied listening",
    "short-look": "One-word answers · late word timing",
    "transfer-look": "Four more voices · short lines and changes of mind",
    "reconsider-look": "When the next clause changes the meaning",
    "timing-look": "The envelope · timing at the end of a phrase",
    "style-look": "Six kinds of positive delivery · two voices",
    "early-look": "Timing · moving as the first phrase ends",
    "why-wait": "An early reaction can miss a change of mind",
    "next-voices": "New phrases and two more voices",
    "style-transfer": "Longer replies · the original speech clock",
}
DISPLAY = {
    "delivery-curiosity": "curiosity",
    "delivery-delight": "delight",
    "delivery-disappointment": "disappointment",
    "delivery-pleased": "pleased",
    "uncertain": "uncertainty",
    "orient": "turn to listen",
    "return": "settle",
    "external": "unlabelled motion",
    "move": "unlabelled motion",
}


def read(path):
    return json.loads(path.read_bytes())


def events(row, lead, duration):
    out = []
    for e in row["events"]:
        if e["status"] != "admitted":
            continue
        start = e["start"] * 20 + lead
        if not 0 <= start < duration:
            continue
        a = e["action"]
        kind = (
            a.get("playback_gesture")
            or a.get("listener_tone")
            or e.get("decision", "move")
        )
        description = DISPLAY.get(kind, kind)
        if e.get("accent"):
            description = f"{description} ({e['accent']})"
        if e.get("revision_of"):
            description = "change to " + description
        out.append([start, description])
    return out


def simulate(sim, u):
    # Match render.py initialization, dwell and two control updates per video frame.
    x = sim.run(u)[1::2]
    head = angles(x, x[0])
    ear = np.max(abs(x[:, 4:6] - x[0, 4:6]), axis=1)
    return dict(head=np.round(head, 2).tolist(), ear=np.round(ear, 2).tolist())


def captions(scene, lead, duration):
    """Align the generated script to the edit, dropping any words after a cut."""
    rows = []

    def add(who, tick, n, text):
        begin = int(lead) + int(tick) * 20
        finish = begin + round(int(n) / 16)
        if text and min(finish, duration) > max(begin, 0):
            rows.append([max(begin, 0), min(finish, duration), who, text])

    for start, n, marks in scene.speaker:
        cut = scene.cut
        if cut is not None:
            n = min(n, (cut - start) * 320)
        text = "".join(
            m["text"]
            for m in marks
            if cut is None or m["since_first_audio_s"] <= n / 16000
        ).strip()
        add("Loopy", start, n, text)
    for start, n, text in scene.room_text:
        add("Room", start, n, text)
    return sorted(rows)


def comparison(root, name, sim):
    from .scenes import catalog

    scripts = {}
    folder = root / name
    key = read(folder / "key.json")
    arms = [key[0][side] for side in "XY"]
    times = chapters(folder, *arms)
    clips = []
    with np.load(folder / "scenes.npz") as scenes:
        for i, (scene, (a, b, title)) in enumerate(zip(key, times, strict=True)):
            traces = []
            panel = scene["panel"]
            if panel not in scripts:
                scripts[panel] = {s.key: s for s in catalog(panel, root)}
            for arm, controls in zip(arms, scenes["scene_" + str(i)], strict=True):
                stem = root / scene["panel"] / arm / scene["id"]
                log = read(stem.with_suffix(".json"))
                lead = round(scene["lead_s"] * 1000)
                values = simulate(sim, controls)
                if len(values["head"]) * 40 != b - a:
                    raise ValueError("Movement duration differs from frames")
                # Check the link from the logged motor trace to the padded movie.
                with np.load(stem.with_suffix(".npz")) as file:
                    track = file["controls"][1:]
                offsets = (np.arange(len(controls)) - lead // 20).clip(
                    max(0, 10 - lead // 20), len(track) - 1
                )
                if not np.array_equal(controls, track[offsets]):
                    raise ValueError("Controls do not match the logged replay")
                traces.append(
                    dict(arm=LABELS[arm], events=events(log, lead, b - a), **values)
                )
            clips.append(
                dict(
                    id=scene["id"],
                    title=title,
                    start=a,
                    end=b,
                    traces=traces,
                    captions=captions(scripts[panel][scene["id"]], lead, b - a),
                )
            )
    backend = (
        " · Lambda Gemma, local controller"
        if root.parent.name == "synthetic"
        else " · Mac Gemma"
    )
    if "final-brisk" in arms:
        backend = " · recorded Gemma decisions, local simulated writer"
    return dict(
        name=name,
        about=DESCRIPTIONS[name] + backend,
        clips=clips,
        labels=[LABELS[arm] for arm in arms],
        video=base64.b64encode((folder / "loopy.mp4").read_bytes()).decode("ascii"),
    )


def main(root, output, names, synthetic=()):
    sim = Physics()
    studies = [comparison(root, name, sim) for name in names]
    for name in synthetic:
        studies.append(
            comparison(root.parent.parent / "synthetic" / root.name, name, sim)
        )
    if len({x["name"] for x in studies}) != len(studies):
        raise ValueError("Duplicate comparison")
    data = json.dumps(studies, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    html = Path(__file__).with_suffix(".html").read_text()
    if html.count("STUDY_DATA") != 1:
        raise ValueError("Missing data placeholder")
    output.write_text(html.replace("STUDY_DATA", data))
    print(output, output.stat().st_size, [len(s["clips"]) for s in studies])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("names", nargs="+", choices=DESCRIPTIONS)
    p.add_argument("--synthetic", nargs="+", choices=DESCRIPTIONS, default=[])
    args = p.parse_args()
    main(args.root, args.output, args.names, args.synthetic)
