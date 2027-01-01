"""Who Loopy may know by the voice: put somebody into the gallery on this computer, see who is in it, take somebody out for good.

    voices.py list
    voices.py enrol NAME --consent "she said yes after the regatta, 1 May 2026" SOURCE@12-20,31.5-34 ...
    voices.py score SOURCE@12-20 ...
    voices.py remove NAME

A SOURCE is a recorded session (the folder with ``mic_16k.wav``), always with the seconds in which this person speaks and nobody else,
counted from the first line of its ``app_events.jsonl``. What Loopy herself says in between is left out. It has to come from her own microphones: a profile from
anywhere else is no profile. Two sessions of two days are better than one long one, and half a minute of speech is enough.
Ask first. Whoever has not said yes is not put in, and what they said is kept beside their name.

The gallery is one file, ~/.local/share/loopy/voices/voices.json or ``--gallery``: numbers, no sound. ``remove`` writes it anew without
them. ``enrol`` for somebody who is in it already takes the place of what was there. Nothing goes over the network. It runs in the
environment of the voice worker (``.venv-voice``, see research/voice-recognition.md).
"""

import argparse
import json
import os
import re
import sys
import wave
from datetime import date
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "src"), str(Path(__file__).resolve().parents[1] / "diagnostics")]
from loopy.perception.voice import (  # noqa: E402
    DEFAULT_MODEL,
    LIKE,
    MODEL_SHA,
    RATE,
    VoiceGallery,
    external,
    place,
    unit,
)

WINDOW_S, MOST, FEWEST, ALIKE = 2., 40, 6, .3  # of speech for one row of numbers, rows to keep, the fewest, and how much like the rest a row has to be
ECHO_S = .5  # so long after Loopy's last word it still sounds in the room


class Recording:
    """The conversation's microphone of a session, by its own clock, without what Loopy says."""

    def __init__(self, folder):
        self.folder = Path(folder).expanduser()
        with wave.open(str(self.folder / "mic_16k.wav")) as w:
            self.pcm = np.frombuffer(w.readframes(w.getnframes()), "<i2")
        rows = [json.loads(line) for line in open(self.folder / "mic_16k.jsonl")]
        self.at, self.offset = (np.array([r[k] for r in rows if "captured_at" in r]) for k in ("captured_at", "offset"))
        self.zero = json.loads((self.folder / "app_events.jsonl").open().readline())["t_ms"] / 1000
        said = [json.loads(line) for line in open(self.folder / "speaker.jsonl")] if (self.folder / "speaker.jsonl").exists() else []
        self.hers = [(d["t"] + d["lead_s"], d["t"] + d["lead_s"] + d["samples"] / d["rate"] + ECHO_S) for d in said if d["peak"] > .01]

    def speech(self, begin, end):
        """The samples from ``begin`` to ``end`` in seconds of the talk."""
        out, a = [], begin + self.zero
        while a < end + self.zero - .01:
            b = min(a + .1, end + self.zero)
            if not any(x < b and y > a for x, y in self.hers):
                i = max(0, int(np.searchsorted(self.at, a)) - 1)
                k = int(self.offset[i] + round((a - self.at[i]) * RATE))
                out.append(self.pcm[k:k + round((b - a) * RATE)])
            a = b
        return np.concatenate(out) if out else np.zeros(0, np.int16)


def rows(encoder, source):
    """Numbers of every two seconds of speech in one source."""
    path, _, parts = source.partition("@")
    if not re.fullmatch(r"[\d.]+-[\d.]+(,[\d.]+-[\d.]+)*", parts):
        raise ValueError(f"Say in which seconds they speak and nobody else: {path}@12-20,31.5-34")
    recording = Recording(path)
    sound = np.concatenate([recording.speech(*map(float, part.split("-"))) for part in parts.split(",")])
    n = int(WINDOW_S * RATE)
    found = [encoder.embed(sound[i:i + n].astype("<i2").tobytes()) for i in range(0, len(sound) - n + 1, n)]
    return [v for v in found if v is not None]


def profile(encoder, sources):
    """Rows of one person, from all sources alike. What does not sound like the rest is somebody else or a noise."""
    found = [rows(encoder, source) for source in sources]
    every = [v for mine in found for v in mine]
    if not every:
        return [], 0
    middle = unit(np.sum(every, 0))
    good = [[v for v in mine if v @ middle >= ALIKE] for mine in found]
    share = next((n for n in range(MOST, 0, -1) if sum(min(n, len(mine)) for mine in good) <= MOST), 1)  # what one source lacks the others give
    return [mine[int(i)] for mine in good if mine for i in np.linspace(0, len(mine) - 1, min(share, len(mine)))], len(every) - sum(map(len, good))


def enrol(people, encoder, name, consent, sources):
    """The people of the gallery with this one among them."""
    if not re.search(r"\d", consent) or len(consent.split()) < 3:
        raise ValueError("--consent has to say who said yes, how, and on which day")
    others = [p for p in people if p["name"].casefold() != name.casefold()]
    kept, odd = profile(encoder, sources)
    if len(kept) < FEWEST:
        raise ValueError(f"Only {len(kept) * WINDOW_S:.0f} s of clear speech, at least {FEWEST * WINDOW_S:.0f} are needed")
    middle = unit(np.sum(kept, 0))
    for p in others:
        if (alike := float(middle @ unit(np.sum([unit(v) for v in p["embeddings"]], 0)))) >= LIKE:
            raise ValueError(f"That is too much like {p['name']}, who is in the gallery already ({alike:.2f})")
    print(f"{len(kept)} times {WINDOW_S:.0f} s kept, {odd} left out because they are not like the rest")
    where = ", ".join(Path(s.partition("@")[0]).expanduser().resolve().parent.name for s in sources)
    return [*others, dict(name=name, consent=consent, source=where, added=date.today().isoformat(), embeddings=[np.round(v, 5).tolist() for v in kept])]


def save(path, people):
    """Replaces the file in one go. What was in it before is not kept anywhere."""
    path = external(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    data = dict(version=2, model_sha256=MODEL_SHA, profiles=people)
    if people:
        VoiceGallery(data)
    new = path.with_suffix(".new")
    with open(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        json.dump(data, f)
        f.flush()
        os.fsync(f.fileno())
    new.replace(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gallery", type=Path, default=place())
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    do = p.add_subparsers(dest="do", required=True)
    do.add_parser("list")
    new = do.add_parser("enrol")
    new.add_argument("name")
    new.add_argument("--consent", required=True)
    new.add_argument("source", nargs="+")
    do.add_parser("score").add_argument("source", nargs="+")
    do.add_parser("remove").add_argument("name")
    a = p.parse_args(argv)
    try:
        people = json.loads(a.gallery.read_text())["profiles"] if a.gallery.exists() else []
        if a.do in ("enrol", "score"):
            from loopy_voice_worker import Encoder
            encoder = Encoder(a.model)
        if a.do == "score":
            gallery = VoiceGallery.load(a.gallery)
            for source in a.source:
                scores = [gallery.scores(v) for v in rows(encoder, source)]
                print(source, *(f"{name} {min(s):.2f} to {max(s):.2f}, {np.median(s):.2f} in the middle" for name in gallery.profiles if (s := [x[name] for x in scores])), sep="\n  ")
            return 0
        if a.do == "enrol":
            people = enrol(people, encoder, a.name, a.consent, a.source)
            save(a.gallery, people)
        elif a.do == "remove":
            left = [q for q in people if q["name"].casefold() != a.name.casefold()]
            if len(left) == len(people):
                raise ValueError(f"Nobody here is called {a.name}")
            people = left
            save(a.gallery, people) if people else a.gallery.unlink()
            print(f"{a.name} is gone from the gallery. A Loopy that is awake has to be started anew")
    except ValueError as wrong:
        return str(wrong)
    for q in people:
        print(f"{q['name']}: {len(q['embeddings'])} times {WINDOW_S:.0f} s from {q.get('source', '?')}, put in on {q.get('added', '?')}. Consent: {q.get('consent', '?')}")
    if not people:
        print("Nobody is in the gallery")
    return 0


if __name__ == "__main__":
    sys.exit(main())
