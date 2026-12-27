"""The motion bank at run time: short human phrases as offsets from a neutral pose. Needs numpy only.

Offsets are rows of roll, pitch, yaw, body, right, left in degrees and x, y, z in metres. Add them
to the pose Loopy already holds, as the writer does for every generated move.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from functools import cached_property
from pathlib import Path
from weakref import WeakKeyDictionary

import numpy as np

HZ = 50
STEP = np.array([.01] * 6 + [1e-5] * 3)  # one stored count, degrees then metres
# What a viewer sees: one degree of head turn counts as one, an ear degree as a quarter, 1 mm as 0.6.
SEEN = np.array([1, 1, 1, .7, .25, .25, 600, 600, 600])
OCTAVES = (1., 2., .5)  # clip beats per music beat
GUARDED = frozenset({"tender", "sad", "suspicious", "sulky", "shy", "sleepy"})  # what is drawn for these moods alone is lent to no other


@dataclass(frozen=True, eq=False)
class Clip:
    id: str
    skills: tuple[str, ...]
    moods: tuple[str, ...]
    source: str  # owner/library/take, or authored/<skill>
    licence: str
    split: str
    seconds: float
    beats: int  # length in beats, 0 when the clip is not musical
    tempo: float  # beats per minute at natural speed, 0 when not musical
    first_beat: float  # clip second to play on a beat, so that the clip's own strokes land on beats; may be negative
    rate: tuple[float, float]  # playback speeds that still look right and fit the writer
    accents: tuple[tuple[float, float], ...]  # (clip second, weight 0..1) where a stroke lands
    axes: tuple[str, ...]  # fields that carry the movement; the others may be given away
    energy: float  # visible speed at full size, about degrees a second
    slew: float  # share of the writer's speed limit used at full size and natural speed
    fit: tuple[float, ...]  # largest size that passed the writer from each of Bank.gazes
    samples: np.ndarray  # (T, 9) at 50 Hz
    clear: float = 0.  # 0..1, how plainly the strokes mark the beat without any help
    lead: str = ""  # the axis those strokes are on, as score.AXES names it
    stays: bool = False  # it ends in a pose that is the point of it, offset from the awake one, and brings its own mood

    def sample(self, phase_seconds: float) -> np.ndarray:
        """Offsets at a clip time, held at either end."""
        at = min(max(phase_seconds, 0.), self.seconds) * HZ
        i = min(int(at), len(self.samples) - 2)
        a = self.samples[i]
        return a + (self.samples[i + 1] - a) * (at - i)

    def velocity(self, phase_seconds: float) -> np.ndarray:
        """Offsets per second at natural speed."""
        i = min(max(int(phase_seconds * HZ), 0), len(self.samples) - 2)
        return (self.samples[i + 1] - self.samples[i]) * HZ

    @cached_property
    def entry(self) -> tuple[np.ndarray, np.ndarray]:
        return self.sample(0.), self.velocity(0.)

    @cached_property
    def exit(self) -> tuple[np.ndarray, np.ndarray]:
        return self.sample(self.seconds), self.velocity(self.seconds - 1e-6)

    @cached_property
    def accent_beats(self) -> tuple[tuple[float, float], ...]:
        """(beat, weight): the fraction is how far after the beat the stroke lands."""
        return tuple(((t - self.first_beat) * self.tempo / 60, w) for t, w in self.accents if self.tempo)

    @property
    def tempo_range(self) -> tuple[float, float]:
        return self.tempo * self.rate[0], self.tempo * self.rate[1]

    def octave(self, bpm: float) -> float:
        """Clip beats to play for each music beat: 1, or 2 or a half when only that suits the clip."""
        return min(OCTAVES, key=lambda k: (not self.rate[0] <= bpm * k / self.tempo <= self.rate[1],
                                           abs(math.log(bpm * k / self.tempo))))


def _blink(gazes):
    """Both ears sink slowly and come up again, as a cat shuts its eyes at somebody it likes. The one clip that is drawn here, because it has no
    head in it that would have to be fitted. It is what ``ear_flick`` means for somebody delighted."""
    t = np.arange(round(1.5 * HZ) + 1) / HZ
    shut, up = (np.clip((t - since) / takes, 0, 1) for since, takes in ((0., .5), (.65, .85)))
    out = 44. * (shut**3 * (10 - 15 * shut + 6 * shut**2) - up**3 * (10 - 15 * up + 6 * up**2))
    rows = np.zeros((len(t), 9), np.float32)
    rows[:, 4], rows[:, 5] = -out, out
    return Clip("ear_flick.blink", ("ear_flick",), ("delighted",), "authored/ear_flick", "original", "train", 1.5, 0, 0., 0., (.75, 1.33), ((.5, 1.),), ("right", "left"),
                15., .4, (1.,) * gazes, rows)


class _Shelf:
    """One skill's clips with the columns pick() scores."""

    def __init__(self, clips):
        def ranked(values):  # relative within a skill: a big shrug is still smaller than a small dance
            return np.argsort(np.argsort(values, kind="stable")) / max(1, len(values) - 1)

        self.clips = clips
        self.musical = all(c.tempo for c in clips)
        self.size = ranked([c.energy if self.musical else np.ptp(c.samples * SEEN, axis=0).max() for c in clips])
        self.quick = ranked([c.slew if self.musical else -c.seconds for c in clips])
        self.human = np.array([c.licence != "original" for c in clips])
        self.tempo = np.array([c.tempo or np.nan for c in clips])
        self.slow, self.fast = np.array([c.rate for c in clips]).T
        self.short = np.array([c.beats == 1 for c in clips])
        self.clear = np.array([c.clear for c in clips])

    def suits(self, mood):
        """The clips made for a mood when there are any. Otherwise all but the guarded ones."""
        made = np.array([mood in c.moods for c in self.clips])
        lent = np.array([not GUARDED.issuperset(c.moods) for c in self.clips])
        return made if made.any() else lent if lent.any() else ~lent

    def score(self, mood, intensity, tempo):
        """How well each clip suits. Of a gesture's takes the largest is liked best, however large a one is wanted: making
        it smaller is for the player. A dance has hundreds of phrases of one kind, and there a big one suits a big mood."""
        s = 1.2 * np.array([mood in c.moods for c in self.clips]) + .4 * self.human
        if not self.musical:
            return s + .8 * self.size - abs(self.quick - tempo)
        s += .4 * self.human - 2.5 * abs(self.size - intensity)
        if tempo <= 1:
            return s - abs(self.quick - tempo)
        rate = tempo * np.array([[c.octave(tempo) if c.tempo else 1.] for c in self.clips])[:, 0] / self.tempo
        miss = np.maximum(1, np.maximum(self.slow / rate, rate / self.fast))
        return s + np.nan_to_num(-1.5 * abs(np.log2(rate)) - 20 * np.log2(miss) - .6 * self.short + 1.5 * self.clear, nan=-20)


class Bank:
    def __init__(self, path):
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        with np.load(path.with_suffix(".npz")) as data:
            # Stored as differences, which compress to about half the size.
            rows = (np.cumsum(data["delta"], axis=0, dtype=np.int64) * STEP).astype(np.float32)
            starts = data["starts"].tolist()
        self.gazes = {name: tuple(g) for name, g in meta["gazes"].items()}  # yaw, pitch, body in degrees
        self._gaze = np.array(list(self.gazes.values()), float)
        known = {f.name for f in fields(Clip)}  # a newer bank may describe its clips further

        def plain(name, value):
            return tuple(map(tuple, value)) if name == "accents" else tuple(value) if isinstance(value, list) else value

        self.all = tuple(Clip(**{k: plain(k, v) for k, v in c.items() if k in known}, samples=rows[a:b])
                         for c, a, b in zip(meta["clips"], starts[:-1], starts[1:], strict=True)) + (_blink(len(self.gazes)),)
        self.by_id = {c.id: c for c in self.all}
        kinds = {s: tuple(c for c in self.all if s in c.skills) for s in {s for c in self.all for s in c.skills}}
        self._clips = kinds
        self._shelf = {s: _Shelf([c for c in clips if c.tempo] or clips) for s, clips in kinds.items()}
        # A skill kept to a beat may also have clips that never needed one. They are for when none is heard.
        self._beatless = {s: _Shelf(free) for s, clips in kinds.items() if 0 < len(free := [c for c in clips if not c.tempo]) < len(clips)}
        self._played = WeakKeyDictionary()  # what each performer, known by its ``rng``, last did for a skill

    def clips(self, skill: str, split: str | None = None) -> tuple[Clip, ...]:
        return tuple(c for c in self._clips.get(skill, ()) if split in (None, c.split))

    def pick(self, skill: str, mood: str = "", intensity: float = .5, tempo: float = .5, rng=None,
             avoid=(), split: str | None = None) -> Clip | None:
        """One suitable clip, or None when the skill has none.

        ``tempo`` up to 1 is a manner, slow to quick. Above 1 it is the music's beats per minute.
        ``rng`` needs ``random()``. The same state from the start gives the same clips. A ``random.Random`` never gets
        one clip twice running when the skill has others. Without one the best match wins.
        """
        shelf = tempo <= 1 and self._beatless.get(skill) or self._shelf.get(skill)
        if not shelf:
            return None
        allowed = np.array([split in (None, c.split) for c in shelf.clips])
        if not shelf.musical and (allowed & shelf.suits(mood)).any():
            allowed &= shelf.suits(mood)
        last = self._recent(rng)
        fresh = allowed & np.array([c.id not in avoid and c.id != last.get(skill) for c in shelf.clips])
        allowed = fresh if fresh.any() else allowed
        if not allowed.any():
            return None
        score = np.where(allowed, shelf.score(mood, intensity, tempo), -np.inf)
        if rng is None:
            return shelf.clips[int(score.argmax())]
        odds = np.cumsum(np.exp(2 * (score - score.max())))
        clip = shelf.clips[int(np.searchsorted(odds, rng.random() * odds[-1], side="right"))]
        last[skill] = clip.id
        return clip

    def _recent(self, rng):
        try:
            return self._played.setdefault(rng, {}) if rng else {}
        except TypeError:  # numpy's generators cannot be remembered this way
            return {}

    def size(self, clip: Clip, yaw: float = 0., pitch: float = 0., body: float = 0., rate: float = 1.) -> float:
        """Largest amplitude (0..1) for this gaze and speed, read from the nearest gaze that was tried."""
        g = self._gaze
        far = abs((g[:, 0] - g[:, 2]) - (yaw - body)) + abs(g[:, 1] - pitch) + .2 * abs(g[:, 2] - body)
        return min(clip.fit[int(far.argmin())], 1 / max(clip.slew * rate, 1e-6))
