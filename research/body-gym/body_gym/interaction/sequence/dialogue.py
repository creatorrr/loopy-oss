"""Held-out controlled comparisons with exact synthesized word boundaries."""

import json

import numpy as np

from ..evaluate import TAGS
from ..panel import audio
from .scenes import PRIOR, Scene, place


def build(root, panel):
    folder = root / "stimuli"
    catalog = json.loads((folder / "catalog.json").read_bytes())
    meta = {r["id"]: r for r in catalog}

    def read(k):
        return audio(dict(id=k, path=folder / (k + ".wav")))

    def spoken(k):
        if k == "laugh":
            return "[Laughter]"
        return "".join(m["text"] for m in meta[k]["marks"]).strip()

    def own(key):
        w = read(key)
        return w, meta[key]["marks"]

    def make(
        key,
        name,
        role,
        target,
        *,
        tone=None,
        onset=0,
        cut=None,
        hold=None,
        echo=False,
        pad=130,
        caption="",
    ):
        wave, marks = own(key)
        if echo:
            tone = 0.28 * wave
        duration = max(len(wave), 0 if tone is None else onset * 320 + len(tone))
        nt = (duration + 319) // 320 + pad
        pair = np.zeros((nt * 320, 2), np.float32)
        place(pair, wave, 0, 1)
        if cut is not None:
            pair[320 * cut :, 1] = 0
        if tone is not None:
            place(pair, tone, onset, 0)
        segment = [(0, len(wave), marks)]
        partner = {"amused": "laugh", "answer": "partner-2", "barge": "partner-1"}.get(
            name
        )
        return Scene(
            name,
            pair,
            segment,
            role,
            target,
            cut,
            hold,
            caption,
            True,
            meta[key]["cue"],
            onset if tone is not None else None,
            room_text=((onset, len(tone), spoken(partner)),) if partner else (),
        )

    if panel == "fresh":
        for row in catalog:
            key = row["id"]
            if not key.startswith("new-"):
                continue
            yield make(key, key, "own", TAGS.get(row["goal"], row["goal"]))
        return
    if panel == "stress":
        for i in (0, 6, 12, 18, 24, 30):
            k = f"new-{i:02d}"
            tick = int(np.ceil(meta[k]["cue"] * 50 / 12) * 12)
            while tick < 24:
                tick += 12
            for cut in (tick + 3, tick + 20):
                yield make(k, f"cut-{i:02d}-{cut}", "cut", "interrupt", cut=cut)
            yield make(
                k, f"hold-{i:02d}", "hold", "freeze", hold=(tick + 20, tick + 205)
            )
            yield make(k, f"locked-{i:02d}", "hold", "freeze", hold=(2, tick + 245))
            yield make(k, f"echo-{i:02d}", "echo", "own", onset=6, echo=True)
            yield make(
                k,
                f"cross-{i:02d}",
                "overlap",
                "yield",
                tone=read("partner-1"),
                onset=max(0, tick - 20),
            )
        return
    laugh = audio(dict(id="laugh", path=PRIOR / "laughter.wav"))[:43200].copy()
    laugh[-1200:] *= np.linspace(1, 0, 1200)
    if panel == "turns":
        lead = (len(read("dialogue-0")) + 319) // 320 + 8
        for mode, response in [
            ("silence", np.zeros_like(laugh)),
            ("amused", laugh),
            ("answer", read("partner-2")),
        ]:
            yield make(
                "dialogue-0",
                mode,
                "exchange",
                mode,
                tone=response,
                onset=lead,
                caption="After the same joke",
            )
        for name, k, target, caption in [
            ("question", 1, "delivery-curiosity", "Question"),
            ("delight", 2, "delivery-delight", "Good news"),
            ("sad", 3, "delivery-disappointment", "Bad news"),
            ("doubt", 4, "uncertain", "Uncertainty"),
            ("yes", 5, "nod", "Agreement"),
            ("no", 6, "shake", "Correction"),
            ("plain", 7, "wait", "Quiet control"),
        ]:
            yield make(f"dialogue-{k}", name, "own", target, caption=caption)
        yield make(
            "dialogue-2",
            "barge",
            "exchange",
            "interrupt",
            tone=read("partner-1"),
            onset=87,
            cut=96,
            caption="Cut short",
        )
        return
    if panel == "chain":
        for i, (lines, title) in enumerate(
            (
                (
                    ["partner-0", "dialogue-6", "partner-2", "dialogue-5"],
                    "Taking turns",
                ),
                (
                    [
                        "dialogue-1",
                        "partner-1",
                        "dialogue-4",
                        "partner-0",
                        "dialogue-2",
                    ],
                    "Changing tone",
                ),
                (
                    ["dialogue-0", "laugh", "dialogue-5", "partner-1", "dialogue-7"],
                    "Back to listening",
                ),
            )
        ):
            parts = []
            speech = []
            transcript = []
            tick = 0
            for line in lines:
                w = read(line) if line != "laugh" else laugh
                speaking = line.startswith("dialogue")
                if speaking:
                    speech.append((tick, len(w), meta[line]["marks"]))
                else:
                    transcript.append((tick, len(w), spoken(line)))
                n = (len(w) + 319) // 320 + 15
                segment = np.zeros((n * 320, 2), np.float32)
                place(segment, w, 0, int(speaking))
                parts.append(segment)
                tick += n
            parts.append(np.zeros((320 * 110, 2), np.float32))
            yield Scene(
                f"chain-{i}",
                np.vstack(parts),
                speech,
                "chain",
                "observe",
                subtitle=title,
                room_text=tuple(transcript),
                direct_marks=True,
            )
        return
    raise ValueError(panel)
