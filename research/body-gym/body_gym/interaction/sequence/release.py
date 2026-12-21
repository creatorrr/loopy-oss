"""Speech-pause timing for the rest pose after orienting. No new expressive action."""

import json

import numpy as np
import torch

from .forecast import HISTORY


class Clock:
    def __init__(self, limits, *, adaptive, head=None, fixed_ms=480):
        self.lo, self.hi = limits
        if not 0 <= self.lo <= self.hi <= 1:
            raise ValueError("Bad development quartiles")
        self.adaptive = adaptive
        self.head = head
        if fixed_ms not in (240, 480, 720):
            raise ValueError("Bad delay")
        self.fixed_ms = fixed_ms
        if adaptive and head is not None:
            raise ValueError("Use a single release model")
        self.clear()

    @classmethod
    def load(cls, root, adaptive, *, trained=False, fixed_ms=480):
        v = json.loads((root / "gpu/expanded/hold/dev.json").read_bytes())
        head = None
        if trained:
            with np.load(root / "gpu/expanded/patience/both.npz") as data:
                head = dict(data)
        return cls(
            v["limits"]["student"], adaptive=adaptive, head=head, fixed_ms=fixed_ms
        )

    def clear(self):
        self.last = None

    @torch.inference_mode()
    def receive(self, history, new, now, tail, forecast):
        """Use full 100 ms blocks and only the prefix preceding the decision."""
        rows = [*history, *new]
        for i in range(len(history) + 1, len(rows) + 1):
            activity = rows[i - 1][:, :5].sum(-1) >= 3
            if activity.any():
                self.clear()
                continue
            if i < HISTORY:
                continue
            a = np.stack(rows[i - 5 : i])[..., :5].sum(-1) >= 3
            if not a[:3, 0].all() or a[3:, 0].any() or a[:, 1].any():
                continue
            # No new speech until the full forecast window was complete.
            at = now - tail / 16000 - (len(rows) - i) / 10
            x = torch.from_numpy(np.stack(rows[i - HISTORY : i]))[None]
            logits = forecast(x)[0, -1, 0]
            prob = float(logits[1, 0].sigmoid())
            if not np.isfinite(prob):
                raise ValueError("Nonfinite continuation probability")
            lag = self.fixed_ms
            if self.adaptive:
                lag = 240 if prob < self.lo else 720 if prob > self.hi else 480
            elif self.head is not None:
                from .patience import inputs, policy, probability

                activity = x[0, ..., :5].mean(-1).numpy()
                z = inputs(
                    activity,
                    np.array([2 * (HISTORY - 1)]),
                    logits.numpy().reshape(1, -1),
                )
                p = probability(z["both"], self.head)
                if not np.isfinite(p).all():
                    raise ValueError("Nonfinite delay distribution")
                lag = int(policy(p, self.head["price"])[0])
            self.last = dict(quiet_at=round(at, 6), prob=round(prob, 6), wait_ms=lag)

    def ready(self, now, last_room):
        if self.last is None or last_room > self.last["quiet_at"] + 1e-6:
            # New sound can be below the VAD cutoff. Its own quiet interval
            # replaces the old estimate, including when there is no new VAD edge.
            return now - last_room > 0.48
        return now - self.last["quiet_at"] >= self.last["wait_ms"] / 1000 - 1e-6


def scenes(root):
    """Matched continuations of existing Kokoro two-sentence lines."""
    from ..panel import audio
    from .scenes import Scene, place

    def read(folder):
        return {
            r["id"]: r
            for r in json.loads((root / folder / "catalog.json").read_bytes())
        }

    def pcm(key):
        folder = "clauses" if key.startswith("clause") else "stimuli"
        return audio(dict(id=key, path=root / folder / (key + ".wav")))

    meta = {**read("stimuli"), **read("clauses")}
    prior = pcm("dialogue-7")
    prefix = 220
    onset = prefix + (len(prior) + 319) // 320 + 10
    for i, key in enumerate(
        (
            "partner-0",
            "partner-2",
            "dialogue-2",
            "dialogue-5",
            "clause-06",
            "clause-13",
            "clause-18",
            "clause-21",
        )
    ):
        wave = pcm(key)
        mark = next(m for m in meta[key]["marks"] if m["text"].strip() in (".", "!"))
        at = round(mark["audio_received_s"] * 16000)
        marks = meta[key]["marks"]
        mid = marks.index(mark) + 1
        a, b = (
            "".join(m["text"] for m in items).strip()
            for items in (marks[:mid], marks[mid:])
        )
        # Cut in a local quiet interval, with a short fade on both edges.
        starts = np.arange(at - 2080, at + 2080, 32)
        edge = min(starts, key=lambda j: float(np.mean(wave[j - 160 : j + 160] ** 2)))
        left, right = wave[:edge].copy(), wave[edge:].copy()
        left[-160:] *= np.linspace(1, 0, 160)
        right[:160] *= np.linspace(0, 1, 160)
        first = int(np.flatnonzero(np.abs(right) > 0.015)[0])
        for gap in (0, 16, 32, None):
            room = (
                left
                if gap is None
                else np.concatenate([left, np.zeros(320 * gap, np.float32), right])
            )
            pair = np.zeros(
                ((onset + (len(room) + 319) // 320 + 140) * 320, 2), np.float32
            )
            place(pair, prior, prefix, 1)
            place(pair, room, onset, 0)
            resumes = None if gap is None else onset + gap + (edge + first) // 320
            spoken = [(onset, len(left), a)]
            if gap is not None:
                spoken.append((onset + gap + edge // 320, len(right), b))
            yield Scene(
                f"pause-{i:02d}-{gap if gap is not None else 'stop'}",
                pair,
                [(prefix, len(prior), meta["dialogue-7"]["marks"])],
                "pause",
                "observe",
                room_text=tuple(spoken),
                direct_marks=True,
                onset=onset,
                cue=None if resumes is None else resumes / 50,
                subtitle="Returning to rest" if gap is None else "A pause in the reply",
            )
