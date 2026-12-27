"""Room audio for the gym: a licensed catalog of real sounds, and a mixer that hears like the robot.

The mixer places clips, speech and music around Loopy and returns 16 kHz microphone audio, Loopy's
own playback, and what the direction sensor would report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, lfilter, oaconvolve, sosfilt

from loopy.judgment.sounds import FAMILIES, KIND, LEVEL

from .contract import HZ, RATE, Situation, Speech, split_of
from .hearing import HOME, TICK
from .music import Song, compose, external, rhythm

VOICES = Path(os.environ.get("LOOPY_V70_VOICES", HOME.parent / "voices"))
# family -> kinds. A kind is the unit of splitting, so classes that sound alike share one and a
# sealed sound has no near twin in training. The first class names the kind and so decides its
# split. Where a kind has several classes, the name was picked to give families a held-out kind.
# Ancestors and catch-alls. They never decide a kind; a clip with nothing else is skipped.
BROAD = set("""Animal Domestic_animals_and_pets Wild_animals Livestock_and_farm_animals_and_working_animals Human_voice Human_group_actions
Hands Respiratory_sounds Domestic_sounds_and_home_sounds Mechanisms Tools Vehicle Motor_vehicle_(road) Liquid Water Wood Bell Crushing Music
Musical_instrument Percussion Plucked_string_instrument""".split())
COMPANY = frozenset({"Laughter", "Applause"})
# Loudest 100 ms at the microphone from one metre, dBFS. Speech measured -24 on the robot in September.
LICENCES = {"publicdomain/zero": "CC0", "licenses/by/": "CC-BY"}  # not by-nc, not sampling+


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-7))


def read_mono(path) -> np.ndarray:
    import soundfile
    import soxr

    x, rate = soundfile.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    return x if rate == RATE else soxr.resample(x, rate, RATE)


# Catalog -------------------------------------------------------------------------------------


def measure(x: np.ndarray) -> dict:
    """Where the event starts and ends, how sharply it rises, and how loud it is."""
    hop = RATE // 200
    x = np.pad(x, (0, -len(x) % hop))
    rms = np.sqrt(np.mean(x.reshape(-1, hop) ** 2, 1))
    smooth = np.sqrt(np.convolve(rms**2, np.ones(4) / 4)[: len(rms)])
    top = float(smooth.max())
    if top < 1e-4:
        return {}
    # Skip handling noise before the event: find the first burst near full level, then walk back to
    # where that burst began.
    floor = float(np.percentile(smooth, 10))
    peak = int(np.argmax(smooth > top * 0.4))
    back = rms[max(0, peak - 80) : peak + 1]
    low = np.flatnonzero(back < max(top * 0.08, min(floor * 2, top * 0.3)))
    start = peak + 1 - len(back) + (int(low[-1]) + 1 if len(low) else int(np.argmin(back)))
    loud = np.flatnonzero(smooth > top * 0.05)
    wide = np.sqrt(np.convolve(rms**2, np.ones(20) / 20)[: len(rms)])
    return dict(onset=round(start * hop / RATE, 3), attack=round((peak - start) * hop / RATE, 3),
                active=round(float(loud[-1] + 1 - start) * hop / RATE, 3), loud=round(float(db(wide.max())), 1),
                snr=round(float(db(top) - db(floor)), 1), clipped=round(float(np.mean(np.abs(x) > 0.99)), 4))


def _measure_file(path):
    try:
        x = read_mono(path)
        return dict(id=path.stem, file=str(path), seconds=round(len(x) / RATE, 3), **measure(x))
    except Exception as exc:  # a clip still being written: the next run picks it up
        return dict(id=path.stem, error=type(exc).__name__)


def measure_all(root: Path, out: Path, workers=48):
    """Append a line for every clip not measured yet, so it can run while clips still arrive."""
    done = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()
    todo = [p for p in sorted(root.glob("clips/*/*.wav")) if p.stem not in done]
    out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool, out.open("a") as f:
        for row in pool.map(_measure_file, todo, chunksize=16):
            if "error" not in row:
                f.write(json.dumps(row) + "\n")
    print(f"measured {len(todo)} new clips, {len(done)} already done")


def ancestors(clips: list[list[str]]) -> dict[str, set[str]]:
    """Labels are smeared upwards, so a class that accompanies every clip of another is its ancestor."""
    count, both = Counter(), Counter()
    for labels in clips:
        count.update(labels)
        both.update((a, b) for a in labels for b in labels if a != b)
    return {b: {a for a in count if count[a] > count[b] and both[a, b] == count[b]} for b in count}


def classify(labels, above) -> tuple[str, str] | None:
    """The one kind a clip belongs to. Clips that mix kinds are skipped: they would cross splits."""
    unknown = [c for c in labels if c not in KIND and c not in BROAD]
    if unknown:
        raise ValueError(f"unmapped classes {unknown}")
    general = set().union(*(above[c] for c in labels))
    kinds = {KIND[c] for c in labels if c in KIND and c not in general}
    return kinds.pop() if len(kinds) == 1 else None


def part_of(kind: str, clip: str) -> str:
    """A whole kind belongs to one split, except the sounds people make at Loopy, which every split must test."""
    return split_of(f"clip:{clip}") if kind in COMPANY else split_of(kind)


def catalog(root: Path, measured: Path, out: Path, per_kind=80, per_author=6):
    """Join labels, licences and measurements, then pack trimmed 16 kHz clips into one file."""
    import csv

    size = {json.loads(line)["id"]: json.loads(line) for line in measured.open()}
    rows, skipped = defaultdict(list), Counter()
    labels = {part: {r["fname"]: r["labels"].split(",") for r in csv.DictReader((root / f"labels/{part}.csv").open())} for part in ("dev", "eval")}
    above = ancestors([c for part in labels.values() for c in part.values()])
    for part, clips in labels.items():
        info = json.loads((root / f"metadata/{part}_clips_info_FSD50K.json").read_text())
        for name, classes in clips.items():
            m, clip, found = size.get(name), info.get(name, {}), classify(classes, above)
            licence = next((v for k, v in LICENCES.items() if k in clip.get("license", "")), None)
            why = ("not downloaded" if m is None else "licence" if licence is None else "several kinds" if found is None else
                   "silent" if "onset" not in m else "clipped" if m["clipped"] > 0.01 else
                   "unclear start" if m["snr"] < 12 and found[1] in ("sudden_loud", "odd", "human", "alarm", "household") else None)
            if why:
                skipped[why] += 1
                continue
            rows[found].append(dict(m, kind=found[0], family=found[1], split=part_of(found[0], name), licence=licence, licence_url=clip["license"],
                                    author=clip["uploader"], title=clip["title"], source=f"https://freesound.org/s/{name}/"))
    out.mkdir(parents=True, exist_ok=True)
    kept, at = [], 0
    with (out / "clips.i16").open("wb") as pack:
        for (_, family), group in sorted(rows.items()):
            group.sort(key=lambda r: hashlib.sha256(r["id"].encode()).digest())
            authors = Counter()
            for r in group:
                if authors[r["author"]] >= per_author or authors.total() >= per_kind:
                    continue
                authors[r["author"]] += 1
                x = read_mono(r["file"])
                a = max(0, int((r["onset"] - 0.01) * RATE))
                limit = 15 if family in ("water", "nature", "mechanical", "music", "speech") else 8
                x = x[a : a + int(min(r["active"] + 0.3, limit) * RATE)].copy()
                x[: RATE // 200] *= np.linspace(0, 1, len(x[: RATE // 200]))
                x[-RATE // 50 :] *= np.linspace(1, 0, len(x[-RATE // 50 :]))
                pack.write(np.clip(np.rint(x * 32767), -32768, 32767).astype("<i2").tobytes())
                kept.append(dict({k: v for k, v in r.items() if k != "file"}, at=at, n=len(x)))
                at += len(x)
    (out / "catalog.json").write_text(json.dumps(kept, indent=0))
    (out / "ATTRIBUTION.md").write_text("Sounds from FSD50K (Fonseca et al., CC BY 4.0), clips from freesound.org.\n\n" + "".join(
        f"- [{r['title']}]({r['source']}) by {r['author']}, {r['licence']} ({r['licence_url']}), trimmed and resampled\n" for r in kept))
    print("skipped", dict(skipped), "available", sum(map(len, rows.values())), "packed", len(kept), f"{at / RATE / 60:.0f} min")
    for family in FAMILIES:
        got = {s: sorted({r["kind"] for r in kept if r["family"] == family and r["split"] == s}) for s in ("train", "dev", "sealed")}
        print(f"{family:12s}", {s: len(v) for s, v in got.items()}, "dev", got["dev"], "sealed", got["sealed"])


class Library:
    """Loads any asset by name: ``fsd/<id>``, ``tune-*``, ``rhythm-*``, ``song/<stem>`` or a speech file."""

    def __init__(self, root: Path = HOME, speech: Path | None = VOICES):
        self.root, self.speech = Path(root), Path(speech) if speech else None

    def __reduce__(self):  # a worker process opens the files once instead of receiving copies
        return _opened, (self.root, self.speech)

    @cached_property
    def rows(self):
        return {r["id"]: r for r in json.loads((self.root / "catalog.json").read_text())}

    @cached_property
    def pack(self):
        return np.memmap(self.root / "clips.i16", "<i2", "r")

    @cached_property
    def lines(self):
        """Voiced lines with their split and speaker, for training the ear."""
        there = {p.stem for p in self.speech.iterdir()}
        return [dict(r, asset=f"{r['id']}.wav") for r in json.loads((self.speech / "lines.json").read_text()) if r["id"] in there]

    @cached_property
    def voiced(self):
        """Word times of every line, by id. ``cut`` is how long its spoken stage direction lasts."""
        table = next((d / "voices.json" for d in (self.speech, self.speech.parent) if (d / "voices.json").exists()), None)
        return {r["id"]: r for r in json.loads(table.read_text())} if table else {}

    @cached_property
    def songs(self):
        return json.loads((self.root / "songs.json").read_text())

    def find(self, split: str, *, family: str | None = None, kind: str | None = None) -> list[dict]:
        return [r for r in self.rows.values() if r["split"] == split and family in (None, r["family"]) and kind in (None, r["kind"])]

    def song(self, name: str, seconds: float = 40.0) -> Song:
        return _song(self.root, name, seconds)

    def load(self, asset: str, seconds: float = 40.0) -> np.ndarray:
        """Float audio as it would arrive from one metre away, starting at the event."""
        if asset.startswith("fsd/"):
            r = self.rows[asset[4:]]
            x = self.pack[r["at"] : r["at"] + r["n"]] / np.float32(32768)
            return x * np.float32(10 ** ((LEVEL[r["family"]] - r["loud"]) / 20))
        if asset.startswith(("tune-", "rhythm-", "song/")):
            x = self.song(asset, seconds).pcm
        else:
            path = self.speech / asset if self.speech else Path(asset)
            x = read_mono(path if path.exists() else path.with_suffix(".opus"))
            if self.speech and (self.speech / "voices.json").exists():  # the raw takes, which begin "Say this, warm: "
                x = _fade(x[round(self.voiced[path.stem]["cut"] * RATE) :], RATE // 100, 0)
        active = np.abs(x) > 0.05 * np.abs(x).max()  # pauses do not count towards a voice's level
        return x * np.float32(10 ** (LEVEL["speech"] / 20) / (np.sqrt(np.mean(x[active] ** 2)) + 1e-9))

    def say(self, line: Speech) -> np.ndarray:
        """A spoken line. If it was cut off, it falls silent where the first missing word would begin."""
        words = self.voiced[Path(line.asset).stem]["words"]
        x = self.load(line.asset)
        return x if len(line.words) >= len(words) else _fade(x[: int(words[len(line.words)][1] * RATE)], 0, RATE // 50)


@lru_cache
def _opened(root, speech):
    return Library(root, speech)


@lru_cache(maxsize=32)
def _song(root, name, seconds):
    if name.startswith("song/"):
        return external(name[5:], root)
    return rhythm(name) if name.startswith("rhythm-") else compose(name, seconds)


# Room and microphone -------------------------------------------------------------------------


@dataclass
class Placed:
    """One source in the room. ``bearing`` is room degrees, or one value per tick when it moves."""

    t: float
    pcm: np.ndarray
    bearing: float | np.ndarray = 0.0
    distance: float = 1.0
    gain_db: float = 0.0
    end: float | None = None
    speech: bool = False


@dataclass
class Audio:
    room: np.ndarray  # int16 microphone
    own: np.ndarray  # int16 playback, as handed to the speaker
    levels: np.ndarray = field(repr=False)  # (sources, ticks) loudness at the microphone, ground truth
    bearings: np.ndarray = field(repr=False)
    speech: np.ndarray = field(repr=False)


def _seed(*parts):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:8], "big"))


@lru_cache(maxsize=256)
def _echo(room: str, bearing: int, distance: float):
    """Impulse response: a direct path that weakens with distance over a steady diffuse tail."""
    size = _seed("room", room)
    decay, wet, bright = size.uniform(0.15, 0.6), size.uniform(0.12, 0.35), size.uniform(1500, 5000)
    rng = _seed("path", room, bearing, distance)
    n = int(decay * RATE)
    t = np.arange(n) / RATE
    tail = rng.standard_normal(n) * np.exp(-6.9 * t / decay)
    tail = lfilter([1 - np.exp(-2 * np.pi * bright / RATE)], [1, -np.exp(-2 * np.pi * bright / RATE)], tail)
    tail[: RATE // 250] = 0  # the first reflections need at least 4 ms
    tail *= wet / np.sqrt(np.sum(tail**2))
    for delay in rng.uniform(0.004, 0.03, 5):
        tail[int(delay * RATE)] += rng.choice([-1, 1]) * wet * rng.uniform(0.2, 0.5)
    tail[0] = 1 / max(distance, 0.3)
    return tail


def loudspeaker(x, rng):
    """A song as a phone, a laptop or a small box plays it: hardly any bass, the middle and the top pushed forward, and all of it squashed
    until the drums hardly stand out."""
    size, hop, squash = 1024, 256, rng.uniform(0, 0.7)
    f, loud = np.maximum(np.fft.rfftfreq(size, 1 / RATE), 1), np.sqrt(np.mean(np.square(x))) + 1e-9
    tone = np.interp(np.log(f), np.log(np.geomspace(60, 8000, 8)), rng.normal(0, 3, 8)) + rng.uniform(0, 9) * np.log2(np.clip(f, 200, 5000) / 1000)
    tone -= 10 * np.log10(1 + (rng.uniform(80, 900) / f) ** rng.choice([2, 4]))
    window, x = np.sqrt(np.hanning(size + 1)[:-1]), np.pad(x, (size, size + -len(x) % hop))
    y = np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, size)[::hop] * window)
    parts = np.searchsorted([300, 800, 2000, 4500], f)  # each part of the spectrum has a limiter of its own
    slow = 1 - np.exp(-hop / RATE / rng.uniform(0.02, 0.4))
    for k in range(5):
        level = np.sqrt((np.abs(y[:, parts == k]) ** 2).mean(1)) + 1e-9
        level = np.maximum(lfilter([slow], [1, slow - 1], level), 1e-3 * level.max() + 1e-9)
        y[:, parts == k] *= ((level / level.mean()) ** -squash)[:, None]
    out = np.zeros(len(x))
    for i, part in enumerate(np.fft.irfft(y * 10 ** (tone / 20), size) * window):
        out[i * hop : i * hop + size] += part
    out = out[size : len(x) - size]
    out *= loud / (np.sqrt(np.mean(out**2)) + 1e-9)
    drive = rng.uniform(0.1, 3) / loud
    out = np.tanh(drive * out)
    return out * loud / (np.sqrt(np.mean(out**2)) + 1e-9)


def suppressed(x, rng):
    """What the microphone array leaves of a room: in every band it takes for noise what has gone on there for a while, the held notes of
    a song as well. Hits stand out, and what lies between them comes and goes."""
    size, hop = 512, 128
    window = np.sqrt(np.hanning(size + 1)[:-1])
    x = np.pad(x, (size, size + -len(x) % hop))
    frames = np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, size)[::hop] * window)
    power, climb = np.abs(frames) ** 2, 10 ** (rng.uniform(1, 6) * hop / RATE / 10)
    least, over = 10 ** (rng.uniform(-24, -6) / 20), rng.uniform(1, 3)
    soft, floor, kept = power[0], power[0] + 1e-9, np.ones(power.shape[1])
    gains = np.empty_like(power)
    for i, p in enumerate(power):
        soft = 0.6 * soft + 0.4 * p
        floor = np.minimum(floor * climb, soft + 1e-9)
        kept = 0.5 * kept + 0.5 * np.maximum(1 - over * floor / (soft + 1e-9), least)
        gains[i] = kept
    out = np.zeros(len(x))
    for i, y in enumerate(np.fft.irfft(frames * gains, size) * window):
        out[i * hop : i * hop + size] += y
    return out[size : size + len(x) - 2 * size] / 2


def _agc(x, rng):
    """Slow rise in quiet, quick fall when loud. The first loud word after a long quiet can clip."""
    hop = RATE // 100
    level = db(np.sqrt(np.mean(x[: len(x) // hop * hop].reshape(-1, hop) ** 2, 1)))
    gain, most, gains = 0.0, rng.uniform(4, 11), np.zeros(len(level) + 1)
    for i, now in enumerate(level):  # the gain of a block follows only the blocks before it
        if now + gain > -20:
            gain -= min(0.35, (now + gain + 20) * 0.05)
        elif gain < most:
            gain += 0.015
        gains[i + 1] = max(gain, -12)
    return x * 10 ** (np.interp(np.arange(len(x)), np.arange(len(gains)) * hop, gains) / 20)


def _fade(x, rise, fall):
    x, rise, fall = x.copy(), min(rise, len(x)), min(fall, len(x))
    x[:rise] *= np.linspace(0, 1, rise, dtype=x.dtype)
    x[len(x) - fall :] *= np.linspace(1, 0, fall, dtype=x.dtype)
    return x


def _place(track, x, at):
    """Add a sound at a time. One that began before the scene is joined part-way through."""
    a = int(round(at * RATE))
    x, a = x[max(0, -a) :], max(0, a)
    b = min(len(track), a + len(x))
    if b > a:
        track[a:b] += x[: b - a]


def mix(sources: list[Placed], seconds: float, *, room: str = "home", seed: int = 0, own: list[Placed] = (), array=False) -> Audio:
    """Everything the microphone hears. Nothing before a source starts depends on that source. ``array`` takes noise out as the robot's does."""
    ticks = round(seconds * HZ)
    n = ticks * TICK
    x, levels, bearings = np.zeros(n), np.zeros((len(sources), ticks), np.float32), np.zeros((len(sources), ticks), np.float32)
    for i, s in enumerate(sources):
        pcm = np.asarray(s.pcm, float)
        if s.end is not None:
            # The fade comes after the end, so that nothing before it gives the end away.
            pcm = _fade(pcm[: max(0, int((s.end - s.t) * RATE) + RATE // 50)], 0, RATE // 50)
        track = np.zeros(n)
        bearing = np.broadcast_to(np.asarray(s.bearing, float), ticks) if np.ndim(s.bearing) else np.full(ticks, float(s.bearing))
        if len(pcm):
            start = bearing[min(ticks - 1, max(0, int(s.t * HZ)))]
            wet = oaconvolve(pcm, _echo(room, int(round(start / 10)), round(s.distance, 1)))
            _place(track, wet * 10 ** (s.gain_db / 20), s.t)
        x += track
        levels[i] = np.sqrt(np.mean(track.reshape(ticks, TICK) ** 2, 1))
        bearings[i] = bearing

    # Measured on the robot: quiet room -47 to -60 dBFS; antenna motors tick at -55 to -40.
    # Every part draws from its own stream, so siblings of any length or cast share their opening.
    rng = _seed("hiss", room, seed)
    colour, level = rng.uniform(0.5, 0.95), 10 ** (rng.uniform(-66, -54) / 20)  # the gain control adds up to 11 dB
    x += lfilter([level * np.sqrt(1 - colour**2)], [1, -colour], rng.standard_normal(n))
    rng, at = _seed("motors", room, seed), 0.0
    while (at := at + rng.exponential(9)) < seconds:
        click = rng.standard_normal(int(rng.uniform(0.04, 0.16) * RATE)) * 10 ** (rng.uniform(-55, -40) / 20)
        _place(x, sosfilt(butter(2, (900, 5000), "bandpass", fs=RATE, output="sos"), click) * np.hanning(len(click)), at)

    voice = np.zeros(n)
    for s in own:
        _place(voice, np.asarray(s.pcm, float) * 10 ** (s.gain_db / 20), s.t)
    voice = np.clip(voice, -1, 1)
    if own:
        # The echo canceller leaves -33 to -46 dB of a settled voice and more in its first moments.
        # It also ducks the room by up to 9 dB while Loopy talks.
        rng = _seed("echo", room, seed)
        talk = np.sqrt(lfilter([0.0008], [1, -0.9992], voice**2))
        settled = np.cumsum(talk > 0.01) / RATE
        leak = 10 ** ((rng.uniform(-46, -33) + rng.uniform(4, 16) * np.exp(-settled / rng.uniform(0.2, 1.0))) / 20)
        delay = int(rng.uniform(0.04, 0.14) * RATE)
        heard = np.tanh(2 * sosfilt(butter(2, (250, 6000), "bandpass", fs=RATE, output="sos"), voice)) / 2
        duck = np.minimum(talk / 0.02, 1) * rng.uniform(0, 9)
        x = x * 10 ** (-np.roll(duck, delay) * (np.arange(n) >= delay) / 20)
        x[delay:] += (heard * leak)[: n - delay]
    if array:
        x = suppressed(x, _seed("array", room, seed))[:n]
    x = np.clip(_agc(x, _seed("gain", room, seed)), -1, 32767 / 32768)
    return Audio(np.rint(x * 32768).astype(np.int16), np.rint(np.minimum(voice, 32767 / 32768) * 32768).astype(np.int16),
                 levels, bearings, np.array([s.speech for s in sources], bool))


def render(s: Situation, library: Library) -> Audio:
    """The audio of one situation. Sources are ordered by start, so siblings share their opening.

    Music with a negative start is already playing when the scene opens, that far into the song.
    """
    ticks = np.arange(round(s.seconds * HZ)) / HZ
    where = {a.id: np.array([row[:4] for row in a.path], float) for a in s.actors}

    def spot(who, t):
        path = where[who]
        return np.interp(ticks, path[:, 0], path[:, 1]), float(np.interp(t, path[:, 0], path[:, 3]))

    out, own = [], []
    for v in s.speech:
        if not v.asset:
            continue
        if v.who == "loopy":
            own.append(Placed(v.t, library.say(v) * 1.4))  # speaker plays near -21 dBFS
        else:
            bearing, distance = spot(v.who, v.t)
            loudness = float(_seed("loudness", v.asset).normal(0, 4))  # people murmur and people boom
            out.append(Placed(v.t, library.say(v), bearing, distance, loudness, speech=True))
    out += [Placed(v.t, library.load(v.asset), v.bearing, 1.0, v.gain_db, v.end) for v in s.sounds]
    out += [Placed(m.t, library.load(m.asset, max(40.0, m.end - m.t)), m.bearing, 1.5, m.gain_db, m.end) for m in s.music]
    out.sort(key=lambda p: p.t)
    return mix(out, s.seconds, room=s.room, seed=s.seed, own=own)


def directions(audio: Audio, yaw=0.0, seed: int = 0) -> np.ndarray:
    """What the 10 Hz direction sensor reports, held at 50 Hz: valid, degrees, speech, age.

    Degrees are relative to the head, positive left, and cannot tell front from back, as on the
    robot. Readings are late, noisy, sometimes plain wrong, and go stale when the room is quiet.
    """
    ticks = audio.levels.shape[1]
    yaw = np.broadcast_to(np.asarray(yaw, float), ticks)
    rng = _seed("direction", seed)
    draws = rng.random((ticks // 5 + 2, 5))
    bias, late = rng.normal(0, 3), int(rng.integers(4, 9))
    out, reading = np.zeros((ticks, 4), np.float32), None
    for tick in range(ticks):
        poll, phase = divmod(tick, 5)
        if phase == 0:
            u, seen = draws[poll], tick - late
            if seen >= 0 and len(audio.levels) and u[0] > 0.03:  # a few polls are lost
                i = int(np.argmax(audio.levels[:, seen]))
                if audio.levels[i, seen] > 0.003:
                    angle = np.radians(audio.bearings[i, seen] - yaw[seen])
                    angle = np.degrees(np.arcsin(np.sin(angle))) + bias + 5 * np.sqrt(-2 * np.log(u[1] + 1e-9)) * np.cos(2 * np.pi * u[2])
                    if u[3] < 0.05:  # a reflection wins
                        angle = 180 * u[4] - 90
                    heard_speech = audio.speech[i] if u[4] > 0.08 else not audio.speech[i]
                    reading = (float(np.clip(angle, -90, 90)), float(heard_speech), tick)
        if reading is not None and tick - reading[2] <= 2 * HZ:
            out[tick] = 1, reading[0], reading[1], (tick - reading[2]) / HZ
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("measure", "catalog"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HOME)
    parser.add_argument("--per-kind", type=int, default=80)
    args = parser.parse_args()
    if args.step == "measure":
        measure_all(args.root, args.out / "measured.jsonl")
    else:
        catalog(args.root, args.out / "measured.jsonl", args.out, args.per_kind)
