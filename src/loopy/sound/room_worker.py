"""Private stdin/stdout worker that hears the room. No SDK, no microphone, no motion.

``Room`` turns microphone frames and Loopy's own playback into one answer for each 20 ms: what just happened, the
next beat, the last taps and how somebody speaks. ``RoomEars`` in ``room.py`` starts it and keeps the answers.
"""

from __future__ import annotations

import json
import math
import struct
import sys
from collections import deque
from pathlib import Path

import numpy as np

from loopy.sound.beat import STEP, BeatTracker, PlainBeat
from loopy.sound.hearing import BANDS, COL, HOP, HZ, RATE, TICK, Hearing, Net
from loopy.sound.motors import SOUNDS_S
from loopy.sound.stops import Watch
from loopy.sound.tune import catch

HEADER = struct.Struct("<cdII")  # kind, time, sample rate, bytes to follow
MIC, PLAYED, HUSH, FORGET, MOVED = b"m", b"p", b"h", b"f", b"v"  # only a microphone frame is answered, and each one is

# On the owner's Mac a sound is stamped 0.37 s after it was made: 285 lines spoken by the Mac and recorded by both
# microphones on 20 and 21 December 2026 gave 0.354 to 0.362 s, plus about 0.015 s for the Mac's own microphone.
# Playback stamped as audible now is back at the microphone 0.67 to 0.73 s later, by the same recordings.
MIC_LATE_S = 0.37
LOOP_S = 0.62  # the earliest echo. Hearing looks for it up to 0.18 s after this
# The same for the quick way (``devices.quick_media``), measured beside the other on 25 December 2026, over one connection:
# a sound is stamped 0.160 s after it was made, and Loopy's speaker is 0.307 s behind the time that the SDK gives, so its
# echo comes after 0.47 s, and after 0.46 to 0.52 s by the recordings above. One that comes 0.02 s too early for hearing
# is taken for somebody's voice, and one that comes 0.2 s after the earliest is not, so this leaves 0.09 s before it.
SPEAKER_S = 0.31  # so by either way what the SDK calls audible now is heard in the room so much later
QUICK_LATE_S = 0.16
QUICK_LOOP_S = 0.38
HOLE_S = 0.06  # stamps that jump further than this have lost sound between them
AWAY_S = 3.0  # and after this long without any it is a new room, for the beat as for everything else

# What the net in room.npz answers every 10 ms. Its third answer, laughter, goes unused: it finds half of it, and
# once in two minutes finds some in ordinary talk.
BANG, TAP, LAUGH, APPLAUSE = range(4)


class Tape:
    """Loopy's playback, kept until its echo is due. Every place on it stands for one moment, so nothing comes round again."""

    LONG = 8 * RATE  # playback is handed over up to 2.5 s early

    def __init__(self):
        self.pcm, self.end = np.zeros(self.LONG), 0  # recorded up to this sample

    def put(self, at, pcm, rate):
        if rate != RATE:
            pcm = np.interp(np.arange(0, len(pcm), rate / RATE), np.arange(len(pcm)), pcm)
        begin = round(at * RATE)
        if begin > self.end:  # nothing was played in between
            self.pcm[np.arange(max(self.end, begin - self.LONG), begin) % self.LONG] = 0
        self.pcm[np.arange(begin, begin + len(pcm)) % self.LONG] = pcm
        self.end = max(self.end, begin + len(pcm))

    def hush(self, at):
        """What was to sound from now on never will."""
        self.end = min(self.end, round(at * RATE))

    def take(self, at):
        where = round(at * RATE) + np.arange(TICK)
        return np.where((where >= self.end - self.LONG) & (where < self.end), self.pcm[where % self.LONG], 0)


class Pitch:
    """How plainly 64 ms of sound have a pitch, 0 to 1, and which, in semitones over 100 Hz."""

    WIN, LAGS = 1024, slice(RATE // 400, RATE // 75)

    def __init__(self):
        self.window = np.hanning(self.WIN + 1)[:-1]
        alone = np.fft.irfft(np.abs(np.fft.rfft(self.window, 2 * self.WIN)) ** 2)[: self.WIN // 2]
        self.fade = alone / alone[0]

    def __call__(self, pcm):
        power = np.abs(np.fft.rfft((pcm - pcm.mean()) * self.window, 2 * self.WIN)) ** 2
        power[: 50 * 2 * self.WIN // RATE] = 0
        match = np.fft.irfft(power)[: self.WIN // 2]
        match = match / (match[0] + 1e-9) / self.fade
        i = self.LAGS.start + int(np.argmax(match[self.LAGS]))
        half = i // 2
        if half >= self.LAGS.start and match[half - 1 : half + 2].max() > 0.87 * match[i]:
            i = half  # two periods fit as well as one
        return float(match[i]), 12 * math.log2(RATE / i / 100)


class Talk:
    """How loud, how fast, and whether up or down, for whoever is speaking."""

    SYLLABLES = slice(4, 14)  # bands around 370 to 1400 Hz, where vowels are
    DIP_DB, SPAN_S = 2.5, 2.0
    MISSED = 1.14  # it finds seven syllables of every eight in 120 lines with known words
    VOICED = 0.6  # a pitch plainer than this
    LIFT_S = 0.6

    def __init__(self):
        self.floor, self.top, self.loud, self.on = -55.0, -35.0, 0.0, 0.0
        self.env = deque([-60.0] * 5, 5)
        self.up, self.edge, self.crest = False, 0.0, -45.0  # the syllable being followed
        self.syllables, self.spoken = deque(), deque(maxlen=round(self.SPAN_S * HZ))
        self.pitches = deque(maxlen=round(self.LIFT_S * HZ))

    def __call__(self, t, level, speech, spectra, pitch):
        """One tick, with the pitch of the last 64 ms. Returns (loud, pace, lift), or None while nobody speaks."""
        self.floor += (level - self.floor) * (0.1 if level < self.floor else 0.0005)
        self.on += 0.15 * (speech - self.on)
        if speech > 0.5:  # everybody's own loudest counts as loud, wherever they sit
            self.top += (level - self.top) * (0.08 if level > self.top else 0.002)
        size = min(1.0, max(0.0, (level - self.floor - 6) / max(self.top - self.floor - 6, 12)))
        self.loud += (speech * size - self.loud) * (0.35 if speech * size > self.loud else 0.12)
        self.spoken.append(speech > 0.5)
        self.pitches.append((t, pitch[1] if speech > 0.5 and pitch[0] > self.VOICED else None))
        while self.syllables and self.syllables[0] < t - self.SPAN_S:
            self.syllables.popleft()
        for i, row in enumerate(spectra):
            self._syllable(t + (i - 1) * STEP, float(10 * np.log10(np.sum(10 ** (row[self.SYLLABLES] / 10)))), speech)
        voiced = sum(p is not None for _, p in self.pitches)  # rustling can pass for speech, but has no pitch
        return (round(self.loud, 3), round(self._pace(), 2), round(self._lift(), 1)) if self.on > 0.5 and voiced > 3 else None

    def _syllable(self, t, level, speech):
        self.env.append(level)
        e = sum(self.env) / len(self.env)
        self.crest = max(e, self.crest - 0.01)
        if self.up:
            if e > self.edge:
                self.edge, self.at = e, t
            elif e < self.edge - self.DIP_DB:
                self.up, self.edge = False, e
                if speech > 0.3:
                    self.syllables.append(self.at)
        elif e < self.edge:
            self.edge = e
        elif e > self.edge + self.DIP_DB and e > self.crest - 25:
            self.up, self.edge, self.at = True, e, t

    def _pace(self):
        spoken = sum(self.spoken) / HZ
        return self.MISSED * len(self.syllables) / spoken if spoken > 0.6 else 0.0

    def _lift(self):
        known = np.array([(t, p) for t, p in self.pitches if p is not None]).reshape(-1, 2)
        known = known[abs(known[:, 1] - np.median(known[:, 1])) < 6] if len(known) else known  # an octave off is a mistake
        if len(known) < 8:
            return 0.0
        t, p = (known - known.mean(0)).T
        return float(np.clip(t @ p / (t @ t + 1e-9), -40, 40))


class Rising:
    """Whether a likelihood has just gone above ``sure``. It has to halve before it can do so again."""

    WAIT_S = 0.05  # it counts as just risen for this long, so that another doubt can clear up

    def __init__(self, sure, again_s):
        self.sure, self.again_s, self.since, self.told = sure, again_s, None, -math.inf

    def __call__(self, now, p):
        if p < self.sure / 2:
            self.since = None
        elif p > self.sure:
            self.since = now if self.since is None else self.since
            return now - self.since <= self.WAIT_S and now - self.told > self.again_s
        return False


class Alone:
    """For how long nothing has been heard but Loopy's own motors and what is always there in this room.

    To the ear a dance sounds like music, on the beat and all. So a song that is cut leaves something behind that passes for it, 20 dB below,
    and only whoever knows how loud the motors should be can tell.
    """

    HEARD, MADE = 5, 15  # ticks: a tenth of a second of the room, against the last 0.3 s of the motors
    MOTORS, STILL = 10**0.35, 10**0.6  # so much louder than the motors, and than the room at its quietest, is something else
    SOON_S, SURER = 0.25, 10**0.6  # after so long without anything it has to be louder than the motors by this much more
    CLIMBS, MOST = 10 ** (0.004 / 10), 10**-5.0  # what counts as quiet goes up by 0.2 dB a second, and never above -50 dBFS
    STALE_S = 0.5  # nobody has said for so long how the motors go
    REST = 10**-5.8  # motors below this cannot be heard

    def __init__(self):
        self.heard, self.made, self.coming = deque(maxlen=self.HEARD), deque(maxlen=self.MADE), deque(maxlen=4 * HZ)
        self.at, self.power, self.floor, self.since = -math.inf, 0.0, self.MOST, None

    def moved(self, at, power):
        self.coming.append((at + SOUNDS_S, power))

    @property
    def rests(self):
        """Whether the motors have been quiet for as long as ``MADE``, so that all there is to be heard is the room."""
        return max(self.made, default=0.0) < self.REST

    def __call__(self, t, level, hidden):
        """``hidden`` is whether Loopy's own voice covers the room. Then nobody can tell."""
        while self.coming and self.coming[0][0] <= t:
            self.at, self.power = self.coming.popleft()
        self.made.append(self.power if t - self.at < self.STALE_S else 0.0)
        self.heard.append(10 ** (level / 10))
        now = sum(self.heard) / len(self.heard)
        if not hidden:
            self.floor = min(self.floor * self.CLIMBS, now, self.MOST)
        doubt = self.SURER if self.since is not None and t - self.since > self.SOON_S else 1.0
        if hidden or now > doubt * self.MOTORS * sum(self.made) / len(self.made) + self.STILL * self.floor:
            self.since = None
        elif self.since is None:
            self.since = t - self.HEARD / HZ
        return 0.0 if self.since is None else t - self.since


class Own:
    """How loud Loopy herself may be, for whoever has to tell from it what happens in the room: her motors, by the gain of the moment, and
    the first moment of her voice.

    When she wakes the microphone has turned itself up in the quiet. Her motors can then be 10 to 20 dB louder than ``sound.motors``
    has them, and her own ears would pass for a bang. So they are taken to be that loud until they are heard to be softer. And
    when her voice sets in, it takes the array some tenths of a second to take it out of the room again.
    """

    WAKES_DB, CLICKS_DB = 16.0, 14.0  # so much louder than expected at most, and by so much their loudest moment stands out
    LOUDER_DB, SOFTER_DB = 1.2, 1.8  # for each second of moving
    RUNS = 10**-4.6  # motors above this are heard in most rooms
    PAUSE_S, SETS_IN_S = 0.15, 0.35

    def __init__(self):
        self.louder, self.began, self.spoke, self.loud = self.WAKES_DB, -math.inf, -math.inf, 0.0  # and how loud her voice was since it set in
        self.said = 0.0  # seconds that she has spoken since she woke

    def alone(self, level, made):
        """One tick in which there should be nothing but her motors. ``made`` is their power, as expected."""
        if made > self.RUNS:
            off = self.LOUDER_DB if level > 10 * math.log10(made) + self.louder else -self.SOFTER_DB
            self.louder = min(self.WAKES_DB, max(0.0, self.louder + off / HZ))

    def voice(self, at, pcm):
        """What she played, when its echo may be here at the earliest."""
        if (loud := 2 * float(np.mean(np.square(pcm / 32768)))) > 1e-5:
            self.began, self.loud = (at, loud) if at - self.spoke > self.PAUSE_S else (self.began, max(self.loud, loud))
            self.spoke, self.said = at, self.said + len(pcm) / RATE

    def __call__(self, at, made):
        """dBFS that she may come to just now."""
        echo = self.loud if at - self.began < self.SETS_IN_S else 0.0
        return 10 * math.log10(max(echo, made * 10 ** ((self.louder + self.CLICKS_DB) / 10), 1e-12))


class Blows:
    """How hard the last sharp sound was, and whether it was only a key of a keyboard.

    To the net for bangs, and to the one that names sounds, a key on a mechanical keyboard is a small bang. Keys, knocks and claps that
    were recorded with both microphones on 28 December 2026 tell them apart: a key has fallen by 10 dB within 45 ms and is made of the middle of the
    spectrum alone. A knock on the table has a body below 400 Hz, a clap rings on for longer, and what clinks lies higher. In 50 ms of it the
    loudest of 170 keys came to -18.5 dBFS, the softest knock to -20 and seven claps to -5 to -9. So a bang has to be loud in itself, and what
    may be a key much louder, and louder than the keys before it.
    """

    FRAME, KEEPS, LATELY = 80, 48, 30  # 5 ms, how many are kept, and in how many of the last the loudest is looked for
    LOUD, KEY = -26.0, -15.0  # dBFS over 50 ms that a bang has at least, and a sound like a key before it is one
    SHORT, FALLS_DB = 9, 10.0  # frames within which a key has fallen by so much
    LOW, HIGH = 0.2, 0.35  # and shares of its power below 400 and above 3200 Hz that it never reaches
    OUT_DB = 12.0  # a blow stands out from the moment before by this much
    TYPES_S, AMONG_DB = 8.0, 3.0  # by so much it is louder than any key in so long before
    SAME_S, ECHO_S = 0.1, 0.4  # what comes sooner after a blow and is no louder is a part of it, and for so long a key rings on in the room
    MOMENT_S, CLAPS = 1.2, -17.0  # what may have been applause is judged by the hardest blow of so long, and is typing if that is like a key and softer than this
    # In the quiet before she wakes the microphone has turned itself up by 10 dB and more, and keys clip. The first seconds of her own voice turn
    # it down again. Until then the quiet of the room tells how far it is up, which while she is awake is no louder than this, and so do her motors.
    QUIET, SPOKEN_S = -62.0, 2.0

    def __init__(self):
        self.pcm = np.zeros(self.FRAME * self.KEEPS)
        self.window = np.hanning(8 * self.FRAME + 2)[1:-1]
        hz = np.fft.rfftfreq(1024, 1 / RATE)
        self.low, self.high = (hz > 60) & (hz < 400), hz >= 3200
        self.over, self.key = math.inf, False  # dB by which the loudest of the last 0.15 s is louder than a bang has to be, and whether it may be a key
        self.lately = deque(maxlen=64)  # [when, dBFS, whether it was like a key, whether it was too soft for a bang] of each blow

    @classmethod
    def turned_up(cls, own, floor):
        """dB by which the microphone may have turned itself up. ``floor`` is the quiet of the room as ``Alone`` has it."""
        return 0.0 if own.said > cls.SPOKEN_S else min(own.louder, max(0.0, 10 * math.log10(floor) - cls.QUIET))

    def __call__(self, t, pcm, up=0.0):
        """One tick that ends at ``t``. What has not lasted for long enough to tell may still be a key."""
        n, first = self.FRAME, self.KEEPS - self.LATELY
        self.pcm = np.concatenate([self.pcm[len(pcm) :], pcm / 32768])
        power = np.square(self.pcm).reshape(-1, n).mean(1) + 1e-10
        total = np.concatenate([[0.0], np.cumsum(power)])
        k = first + int(np.argmax(power[first:]))
        loud = 10 * math.log10(((total[10:] - total[:-10]) / 10)[first:].max())
        after = power[k + 1 :]
        at = t - len(after) * n / RATE
        short = len(after) <= self.SHORT or after[: self.SHORT].min() < power[k] * 10 ** (-self.FALLS_DB / 10)
        out = power[k] > 10 ** (self.OUT_DB / 10) * np.median(power[k - 18 : k - 2])
        keys = [blow for blow in self.lately if blow[2] and blow[3]]
        rings = not out and bool(keys) and at - keys[-1][0] < self.ECHO_S and loud < keys[-1][1]
        # As long as the microphone may be up her own motors are loud, too, and what does not stand out from them may be anything.
        self.key = rings or bool(short and self._between(k) if out else up)
        typed = max((blow[1] for blow in keys if self.SAME_S < at - blow[0] < self.TYPES_S), default=-math.inf)
        self.over = loud - (max(self.KEY + up, typed + self.AMONG_DB) if self.key else self.LOUD)
        if out and len(after) > self.SHORT and not (self.lately and at - self.lately[-1][0] < self.SAME_S and loud < self.lately[-1][1] + 1):
            self.lately.append((at, loud, self.key, self.over < 0))  # by now it is known what it was

    def _between(self, k):
        """Whether the power of that blow, without what sounded before it, lies neither low nor high."""
        a = (k - 3) * self.FRAME
        blow, before = self.pcm[a : a + len(self.window)], self.pcm[a - len(self.window) : a]
        power = np.abs(np.fft.rfft(blow * self.window[: len(blow)], 1024)) ** 2
        power = np.maximum(power - np.abs(np.fft.rfft(before * self.window, 1024)) ** 2, 0.0)
        whole = power.sum() + 1e-12
        return power[self.low].sum() < self.LOW * whole and power[self.high].sum() < self.HIGH * whole

    def typing(self, t):
        """Whether the hardest blow of the last moment was no harder than a key. Somebody who types quickly passes for applause."""
        loud, key, _ = max((blow[1:] for blow in self.lately if t - blow[0] < self.MOMENT_S), default=(0.0, False, False))
        return loud < (self.CLAPS if key else self.LOUD)


class Same:
    """How surely what is heard now is the song that has been playing, from about 0 for talk to 3.

    The ear takes many a loud song out of a small loudspeaker for noise, and whoever sings in it for somebody who talks. But once a song plays
    it is known how loud it is in every band. Talk and laughter do not fill them all, and what does, a hoover or applause, has another colour.
    Fitted to 15 minutes of songs and talk between them in a test room, 25 and 26 December 2026, and to the gym's songs and noises.
    """

    MUSIC, SPEECH = 0.5, -1.0  # what the two likelihoods count
    FILLS, NEAR_DB, COLOUR = 1.9, 10.0, 1.2  # and the share of the bands that are as loud as in the song, and how alike the bands are in what is louder than what
    HERE_S, SOON_S, LEARNS_S = 0.2, 0.3, 8.0
    GOES_ON, BACK, ALIKE = 0.8, 2.0, 0.65  # above the first a song that plays goes on, and above the other two one that was quiet is back
    UNCOUNTED_S, AGAIN_S = 12.0, 7.0  # for so long it goes for the song without a beat that anybody could count, and for so long when it has just come back

    def __init__(self):
        self.here = np.full(BANDS, -60.0)  # dB, now
        self.lately, self.song, self.period = self.here, None, 0.0  # over the last seconds, whatever it was, and in the last song that had a beat, with that beat
        self.sure, self.alike = 0.0, 0.0
        self.left, self.other = 0.0, True  # for how long that counts, and whether what plays is another song, not known yet

    def __call__(self, mel, music, speech, alone, on, surely, beat):
        """``on`` is whether music plays, ``surely`` whether that is beyond doubt, and ``beat`` the ``PlainBeat`` that counts it."""
        self.here = self.here + (mel - self.here) / (self.HERE_S * HZ)
        self.lately = self.lately + (self.here - self.lately) / (2 * HZ)
        surely = surely or self.goes_on
        if on and surely and beat.fresh:
            self.song, self.period = self.lately if self.other else self.song, beat.period
            self.left, self.other = self.UNCOUNTED_S, False
        elif on and not self.other:
            self.left -= 1 / HZ
        now, alike, known = 0.0, 0.0, self.song is not None and self.left > 0 and not (on and self.other)
        if alone:  # it has to be heard again before it is back
            self.sure = min(self.sure, self.GOES_ON)
        elif known:
            here, song = self.here - self.here.mean(), self.song - self.song.mean()
            alike = float(here @ song / math.sqrt((here @ here) * (song @ song) + 1e-6))
            now = self.MUSIC * music + self.SPEECH * speech + self.FILLS * float(np.mean(self.here > self.song - self.NEAR_DB)) + self.COLOUR * alike
        if on and known and surely and not alone:
            self.song = self.song + (self.here - self.song) / (self.LEARNS_S * HZ)
        self.sure += (now - self.sure) / (self.SOON_S * HZ)
        self.alike += (alike - self.alike) / (self.SOON_S * HZ)

    @property
    def goes_on(self):
        return self.sure > self.GOES_ON

    @property
    def back(self):
        return self.sure > self.BACK and self.alike > self.ALIKE

    def begins(self, known):
        """Whether the song that begins is the last one, which it can only be if that was lately ``known``. Another one has to be counted first."""
        self.other = not (known and self.back)
        self.left = self.left if self.other else min(self.left, self.AGAIN_S)
        return not self.other


class Music:
    """Says once that music plays, and once that it has ended."""

    SURE, GONE, WIDE = 0.8, 0.3, 0.4  # likelihoods, and the share of the spectrum it fills. A buzzing phone fills little
    WAIT_S, END_S, FALL_DB = 1.0, 0.8, 18.0
    OVER_S = 0.3  # the beat tracker says that a song has stopped after 0.2 s, and is wrong twice a minute, but seldom for so long
    # A song that comes back within a minute needs less proof than a new one: likelihood, share of the spectrum and seconds. A clock that
    # ticks in the silence fills less than that, and what Loopy says itself is no proof.
    KNOWN_S, BACK = 60.0, (0.5, 0.2, 0.4)
    BACK_S = 0.2  # and still less if it sounds like itself
    GAP_S = 0.6  # nothing but Loopy itself for longer than this is no song
    UNLIKE_S = 1.5  # and a song that no longer sounds like itself, though the room is as loud as before, is over after this

    def __init__(self):
        self.likely, self.wide, self.level = 0.0, 0.0, -60.0
        self.low = np.full(BANDS, -50.0)  # what each band falls back to when nothing sounds
        self.since = self.loud = self.heard = self.like = self.back = self.stopped = None
        self.on, self.over_at = False, -math.inf

    def __call__(self, t, music, level, mel, stopped=False, alone=0.0, over=0.0, hidden=False, goes_on=False, back=False):
        """``alone`` is for how long Loopy has heard nothing but itself, and ``over`` how long ago the song ended, if the body has stopped and
        listened and there was none. While its voice hides the room the song goes on, or every remark of its own would end the dance.
        ``goes_on`` and ``back`` are whether it sounds like the song that has been playing, by ``Same``."""
        if hidden and self.on:
            self.heard, self.like, self.stopped = t, t, None
            return []
        a = 1 / (0.8 * HZ)
        self.low += np.where(mel < self.low, 0.1, 0.0005) * (mel - self.low)
        self.wide += a * (np.mean(mel > np.maximum(self.low + 6, -58)) - self.wide)
        self.likely += a * (music - self.likely)
        self.level += 0.07 * (level - self.level)  # so that a bang does not make the music seem to have gone
        if self.on:
            self.loud = max(self.level, self.loud - 0.02)
            self.like = t if self.likely > self.GONE or goes_on else self.like
            self.stopped = (self.stopped or t) if stopped and not goes_on else None
            if self.stopped and t - self.stopped > self.OVER_S:
                return self._over(t, self.stopped - 0.15)
            if over:
                return self._over(t, t - over)
            self.heard = t if level > self.loud - self.FALL_DB else self.heard
            if t - self.heard > self.END_S or t - self.like > self.UNLIKE_S:
                return self._over(t, min(self.heard, self.like))
            return []
        if music > 0.4 and self.since is None and not alone:
            self.since = t
        elif music < 0.4 and self.likely < 0.2 or alone > self.GAP_S:
            self.since = None
        known = t - self.over_at < self.KNOWN_S
        self.since = None if known and hidden else self.since
        sure, wide, wait = self.BACK if known else (self.SURE, self.WIDE, self.WAIT_S)
        self.back = (self.back or t) if known and not hidden and not alone and back and level > self.loud - self.FALL_DB else None
        if self.likely > sure and self.wide > wide and self.since is not None and t - self.since > wait or self.back and t - self.back > self.BACK_S:
            self.on, self.loud, self.heard, self.like, self.back = True, self.level, t, t, None
            return [("music_start", t)]
        return []

    def _over(self, t, at):
        self.on, self.over_at, self.since, self.likely = False, t, None, min(self.likely, self.GONE)
        return [("music_stop", at)]


class Quiet:
    """Says once that the room has fallen silent, after somebody or something other than Loopy filled it."""

    AFTER_S, ENOUGH_S = 2.5, 1.0
    ABOVE_DB = 8.0

    def __init__(self):
        self.floor, self.busy, self.last = -55.0, 0.0, None

    def __call__(self, t, level, own):
        """``own`` is whether Loopy itself can be heard, which is no silence either."""
        self.floor += (level - self.floor) * (0.05 if level < self.floor else 0.0007)
        if level > max(self.floor + self.ABOVE_DB, -50):
            self.busy, self.last = min(self.busy + 1 / HZ, 5.0), t
        elif self.busy and own:
            self.last = t
        elif self.busy and t - self.last > self.AFTER_S:
            enough, self.busy = self.busy > self.ENOUGH_S, 0.0
            return [("silence", t)] if enough else []
        return []


def _same(period, ahead, other, other_ahead):
    """Whether two beats are one, or one of them is every second of the other."""
    level = math.log2(period / other)
    off = (ahead - other_ahead) / min(period, other)
    return abs(level - round(level)) < 0.06 and abs(off - round(off)) < 0.15


class Room:
    """Everything heard so far. ``hear`` takes one 20 ms frame and returns one answer.

    ``stop`` in it is how likely somebody has just told Loopy to stop, or 0 (``sound.stops``).

    A bang, a clap and the end of music are given with the moment they happened, applause, music and silence with
    the moment they had gone on for long enough to be sure of.
    """

    VOICE, VOICED_DB = 0.6, 4.0  # a bang has no pitch as plain as this, and a loud word has, in one of its loudest moments at least
    WORD, WORD_DB = 0.9, -16.0  # as likely as this somebody speaks, and whatever is louder than this is not one of their words
    DRUM_DB, DRUM_S = 2.0, 5.0  # and in music or talk it is this much louder than the loudest beat or word for so long before
    LATE_S = 0.02  # the sharpest rise is seen this long after a sound begins
    RUN_S = 1.5  # a longer gap ends a run of taps
    # Something begins when all bands rise by the first of these and the room stands out by the second, or when it stands
    # out by the third after a moment without. A giggle has a few bands and rises in none of the others.
    RISE_DB, OUT_DB, PLAIN_DB = 3.0, 5.0, 8.0
    MOMENT_S = 0.25
    HALVES = 16  # half beats told to the dance
    LEADS = 60  # steps of a song that have been heard when it is known to be back
    # Knocking at a desk can seem to have a beat, and so can talk, and the hiss of a fan or of Loopy's own motors, faint as they are. So
    # until it is certainly music a beat has to be as likely music as the first of these and as sure as the second, and to fill as much of
    # the spectrum as the third when it begins.
    LIKELY, SURE, FILLED = 0.5, 0.5, 0.15
    COUNTED = 0.6  # how sure a beat is at least that anybody could count
    FULL, FULL_S = (0.6, 0.4), 3.0  # the share of the spectrum that must have been filled for some seconds for that to be music, and then to go on. A machine or a knock fills less
    CARRY_S, HARDLY = (6.0, 12.0), 0.4  # a beat lost while the music plays on is carried on for so long, or if it surely is the same song, and is no surer than this
    # When nothing is heard but Loopy itself for longer than the song's own gaps, and at least and at most so long, no beat is told any more
    # and the body stops to listen. A song has its gaps again in the next bar and the next verse, so they are kept for about a minute, or the
    # dance would hitch at each of them. If the song goes on, so does the dance. Was it there all the time, then it is hardly louder than the
    # motors, and for a while the body is not asked again so soon.
    LISTENS_S, GAPS, FADES = (0.28, 0.5), 1.4, 0.9998
    AGAIN_S, PATIENT_S = 4.0, 1.0
    SINGS = 0.5  # what goes on has to be as likely music as this, and not only somebody who talks
    # The song is over when there has been nothing for the first of these, once the motors rest as well, or for the second however they go,
    # or when the body has listened for the third and heard nothing but talk.
    OVER_S = 1.2, 1.6, 1.5
    TALKED_S = 0.5  # and for so long after somebody's last word what is heard may be more than her motors
    HIDES_S = 0.3  # for so long after its last word the echo may still cover the room
    SONG_S = 20.0  # so much of a song is remembered while it plays, for its tune, and forgotten as soon as that is told

    def __init__(self, folder, late=MIC_LATE_S, loop=LOOP_S):
        self.folder, self.late, self.loop, self.tape = Path(folder), late, loop, Tape()
        self.forget()

    def forget(self):
        """Begin again in a room never heard before. The tape stays, because an echo may still be on its way."""
        self.hearing, self.beats, self.named = Hearing(self.folder / "ear.npz"), BeatTracker(self.folder / "beat.npz"), Net(self.folder / "room.npz")
        self.pitch, self.talk, self.music, self.quiet, self.plain = Pitch(), Talk(), Music(), Quiet(), PlainBeat()
        self.stops = Watch(self.folder / "stop.npz")
        self.zero = None  # when the beat tracker's clock was 0, by the microphone's stamps
        self.beating = False  # whether the tracker's beat was believed last time
        self.counted, self.full = False, 0.0  # whether anybody could count the beat of what fills the room, and how much of the spectrum that fills
        self.kept = None  # the last beat told, and when that was on the tracker's clock
        self.last_beat = None  # and when it was, the seconds to the next, and whether it was one of a waltz
        self.stood = -math.inf  # when something last stood out
        self.alone, self.hidden_at = Alone(), -math.inf  # and when Loopy's own voice last covered the room
        self.own, self.voiced_at = Own(), -math.inf  # and when somebody last spoke
        self.blows = Blows()
        self.same = Same()
        self.listens, self.heard_at = False, -math.inf  # whether the body has to be still, and when it last heard by that that the song goes on
        self.listening = 0.0  # seconds for which it has been
        self.gap = self.quiet_for = 0.0  # the longest gap there was in this song lately, and how long this one is
        self.recent = np.zeros(Pitch.WIN + TICK)
        self.levels = deque(maxlen=round(self.DRUM_S * HZ))
        self.plainly = deque(maxlen=8)  # how plain a pitch the last moments had
        self.rises = deque(maxlen=round(self.HALVES * 0.55 / STEP))  # dB, every 10 ms, newest last
        self.bang, self.tap, self.clapping = Rising(0.6, 0.4), Rising(0.7, 0.09), Rising(0.7, 1.5)
        self.applause, self.taps, self.dropped = 0.0, deque(maxlen=16), None
        self.song = deque(maxlen=round(self.SONG_S * HZ))
        self.ended = None  # when it stopped, for one frame: its tune takes 40 ms to find, and she is to know of the stop before that

    def played(self, at, pcm, rate):
        self.tape.put(at + self.loop, pcm, rate)

    def hush(self, at):
        self.tape.hush(at + self.loop)

    def moved(self, at, power):
        """How strong the sound of Loopy's own motors should be, for the pose that was sent at this time."""
        self.alone.moved(at, power)

    def hear(self, at, pcm):
        if self.zero is not None and at - self.beats.now - self.zero > AWAY_S:
            self.forget()
        self._keep_time(at)
        row = self.hearing.push(pcm, own := self.tape.take(at))[0]
        self.own.voice(at, own)
        self.beats.push(row[None])
        stop = max(self.stops(x[:BANDS]) for x in self.hearing.inputs)
        dropped, self.beats.drops = self.beats.drops, self.beats.drops[-1:]
        del self.beats.marks[:-1]  # whoever scores a whole song wants them all, and nobody does here
        t = self.zero + self.beats.now - self.late  # the room has been heard up to this moment
        inputs = self.hearing.inputs
        self.rises.extend(float(x[BANDS:].mean()) for x in inputs)
        for x in inputs:
            self.plain.push(x[BANDS:])
        level, speech, music = 30 * float(row[COL["outside"]]) - 60, float(row[COL["speech"]]), float(row[COL["music"]])
        self.plain.hear(level)
        self.full += (self.music.wide - self.full) / (self.FULL_S * HZ)
        self.counted = counted = bool(self.plain.on and (self.music.wide > self.FULL[1] if self.counted else min(self.full, self.music.wide) > self.FULL[0]))
        ear, music = music, max(music, float(counted))
        self.recent = np.concatenate([self.recent[TICK:], pcm])
        self.levels.append(level)
        self.hidden_at = t if self.hearing.masked else self.hidden_at
        hidden = t - self.hidden_at < self.HIDES_S
        alone = self.alone(t, level, hidden)
        mel = 30 * row[COL["mel_00"] :] - 60
        pitch = self.pitch(self.recent[TICK:])
        self.plainly.append(pitch[0])
        voice = self.talk(t, level, speech, [x[:BANDS] for x in inputs], pitch)
        self.voiced_at = self.voiced_at if voice is None else t
        if not (hidden or self.music.on or speech > self.WORD or t - self.voiced_at < self.TALKED_S):
            self.own.alone(level, max(self.alone.made))
        mine = self.own(at, max(self.alone.made))
        self.blows(t, pcm, self.blows.turned_up(self.own, self.alone.floor))
        if not hidden:
            self.same(mel, ear, speech, alone, self.music.on, self.music.likely > self.music.SURE, self.plain)
        over = 0.0 if hidden else self._listen(t, alone, music)  # under its own voice whoever dances goes on, and whoever listens too
        stopped = self.beats.stopped and (not counted or self.beats.trust > self.beats.TRUST)
        songs = self.music(t, music, level, mel, stopped, alone, over, hidden, self.same.goes_on, self.same.back)
        if songs and self.music.on:
            self._begins(t)
        seen = self._named(t, speech, mine, inputs) + songs + self.quiet(t, level, row[COL["own"]] > 0.5)
        self.song.append(pcm)
        tune, self.ended = self.ended and self._tune(t, self.ended), next((at for kind, at in seen if kind == "music_stop"), None)
        if not self.music.on and self.music.since is None and self.ended is None:
            self.song.clear()
        if dropped and dropped[-1] != self.dropped:
            self.dropped = dropped[-1]
            seen += [("drop", self.zero + self.dropped - self.late)] if self.music.on else []
        return dict(at=t, new=self._new(t, 10 * row[COL["onset"]], 20 * row[COL["jump"]]), room=[round(level, 1), round(speech, 3), round(10 * float(row[COL["onset"]]), 2), round(mine, 1), round(self.music.likely, 3), round(min(self.blows.over, 99.0), 1), self.blows.key], beat=self._beat(),
                    voice=voice,
                    taps=list(self.taps), seen=seen, stop=round(stop, 2), **(dict(tune=tune) if tune else {}))

    def _tune(self, t, stopped_at):
        """What could be hummed of the song that has just stopped: [when its last beat was, the seconds to the next, and the rest of a ``Tune``]."""
        if self.last_beat is None:
            return None
        at, period, waltz = self.last_beat
        size = max(0, len(self.song) - round((t - stopped_at) * HZ))
        heard = np.concatenate(list(self.song)[:size]) / 32768 if size > 6 * HZ else np.zeros(0)
        since = (stopped_at - at) % period
        tune = catch(heard, since, period, waltz) if len(heard) else None
        return tune and [round(stopped_at - since, 3), tune.period, tune.home, tune.minor, round(tune.plain, 2), [[n.at, n.beats, round(n.pitch, 2)] for n in tune.notes]]

    def _listen(self, t, alone, music):
        """Whether the song may just have been cut, and the body has to be still for a moment to tell. Returns how long ago it ended, or 0."""
        self.listening = self.listening + 1 / HZ if self.listens else 0.0
        sings = not alone and (music > self.SINGS or self.same.back)
        if self.listens and sings and self.alone.rests:
            self.heard_at = t
        self.gap = self.FADES * max(self.gap, 0.0 if alone else self.quiet_for) if self.music.on else 0.0
        self.quiet_for = alone
        least, most = self.LISTENS_S
        self.listens = self.listens and not sings or alone > (self.PATIENT_S if t - self.heard_at < self.AGAIN_S else min(most, max(least, self.GAPS * self.gap)))
        silent, whatever, talk = self.OVER_S
        rests = self.alone.rests
        return alone if alone > (silent if rests else whatever) else self.listening if rests and self.listening > talk else 0.0

    def _begins(self, t):
        """A song begins, or the last one goes on. That has the tempo it had, so it need not be counted anew."""
        if not self.same.begins(t - self.music.over_at < Music.KNOWN_S):
            self.kept = None
        else:
            self.plain.back(self.same.period, self.LEADS)
            self.counted, self.music.wide = True, max(self.music.wide, self.FULL[0])  # which takes a second to climb again, and it fills what it did

    def _keep_time(self, at):
        """Stamps jitter by a frame. A jump forward means that sound was lost, and the beat goes on without it."""
        zero = at - self.beats.now
        if self.zero is None or zero < self.zero - HOLE_S:
            self.zero = zero
        elif zero > self.zero + HOLE_S:
            self.beats.skip(lost := round((zero - self.zero) / STEP))
            self.plain.skip(lost)
        else:
            self.zero += 0.05 * (zero - self.zero)

    def _new(self, t, rise, out):
        """When something began just now, whatever it is, for the namer. Loopy's own echo does not stand out."""
        new = out > self.OUT_DB and rise > self.RISE_DB or out > self.PLAIN_DB and t - self.stood > self.MOMENT_S
        self.stood = t if out > self.OUT_DB else self.stood
        return [self._began(t)] if new else []

    def _named(self, t, speech, mine, inputs):
        seen, levels = [], list(self.levels)[-len(self.plainly) :]
        voiced = speech > 0.5 and any(plain > self.VOICE and level > max(levels) - self.VOICED_DB for plain, level in zip(self.plainly, levels, strict=True))
        for i, x in enumerate(inputs):
            now, p = t + (i - 1) * STEP, self.named(x)
            word = voiced or self.pitch(self.recent[(i + 1) * HOP :][: Pitch.WIN])[0] > self.VOICE
            if self.bang(now, p[BANG]) and not (word or max(levels) < mine or self._drum(speech) or self.blows.over < 0):
                self.bang.told = now
                seen.append(("bang", self._began(t)))
            if self.tap(now, p[TAP]):
                self.tap.told, at = now, self._began(t)
                if self.taps and at - self.taps[-1] > self.RUN_S:
                    self.taps.clear()
                self.taps.append(at)
                if len(self.taps) == 2 and not self.blows.typing(t):  # one knock may be anything, and two are somebody
                    seen.append(("clap", at))
            self.applause += 0.05 * (p[APPLAUSE] - self.applause)
            if self.clapping(now, self.applause) and not self.blows.typing(t):
                self.clapping.told = now
                seen.append(("clap", now))
        return seen

    def _drum(self, speech):
        """Whether what sounds like a bang is no louder than the music it comes in, or than the talk, where it is as soft as a word."""
        levels = [-math.inf] * 8 + list(self.levels)
        loud = max(levels[-5:])
        return (self.music.on or self.music.likely > 0.5 or speech > self.WORD and loud < self.WORD_DB) and loud < max(levels[:-7]) + self.DRUM_DB

    def _began(self, t):
        """When the sound now being named began: at the sharpest rise of the last 150 ms."""
        recent = list(self.rises)[-15:]
        return t - (len(recent) - 1 - int(np.argmax(recent))) * STEP - self.LATE_S

    def _beat(self):
        """[when, period, how hard each of the last half beats sounded, how likely the song is building up, when it last came
        crashing in, how sure the beat is, when the next bar of a waltz begins], or None without a beat."""
        if self.listens:
            return None
        music, sure = self.music, self.beats.sure
        likely = music.likely >= self.LIKELY and sure >= self.SURE and (self.beating or music.wide > self.FILLED)
        self.beating = found = self.beats.found and (music.on or likely)
        if not found and not self.counted:
            return self._carried()
        one, since = self.plain.period, self.plain.since + self.LATE_S / STEP
        if found:
            phase, period, _ = self.beats.best()
            ahead = (1 - phase if phase > 0.5 else -phase) * period  # to the nearest beat, so that the half beat before it was heard
        # Where the two disagree the tracker is right nine times out of ten, but it wavers more between every beat and every second one.
        if not found or self.counted and _same(period, ahead, one, -since):
            sure = max(sure * found, self.COUNTED)
            if not found or abs(period / one - 1) > 0.1:
                period, ahead = one, one - since if since > one / 2 else -since
        at = self.zero + self.beats.now + ahead * STEP - self.late
        rises = np.array(self.rises)
        where = len(rises) - 1 + ahead - period / 2 * np.arange(self.HALVES, 0, -1) + self.LATE_S / STEP
        near = np.rint(where[where > 4]).astype(int)[:, None] + np.arange(-4, 5)
        hard = rises[np.minimum(near, len(rises) - 1)].max(1)
        drop = round(self.zero + self.dropped - self.late, 4) if self.dropped is not None else -math.inf
        bar = self.beats.next_bar() if found else None
        bar = bar and round(self.zero + bar - self.late, 4)
        told = [round(at, 4), round(period * STEP, 4), np.round(hard / max(hard.max(initial=0), 1e-6), 2).tolist(), round(self.beats.build, 2), drop, round(sure, 2), bar]
        self.kept = self.beats.now, told
        self.last_beat = at, period * STEP, bar is not None
        return told

    def _carried(self):
        """The beat as it was, while a song goes on that has lost it: in a break of the drums, or under somebody's talk. None when nothing plays."""
        hidden = self.zero + self.beats.now - self.late - self.hidden_at < self.HIDES_S
        same = self.same.goes_on
        if self.kept is None or not self.music.on or self.beats.stopped and not hidden and not same or self.beats.now - self.kept[0] > self.CARRY_S[same]:
            self.kept = None
            return None
        at, period, _, _, drop, sure, _ = self.kept[1]
        now = self.zero + self.beats.now - self.late
        return [round(at + round((now - at) / period) * period, 4), period, [], 0.0, drop, min(sure, self.HARDLY), None]


def run():
    room, pipe = Room(sys.argv[1], *map(float, sys.argv[2:])), sys.stdin.buffer
    print(json.dumps({"ready": True}), flush=True)
    while len(header := pipe.read(HEADER.size)) == HEADER.size:
        kind, at, rate, size = HEADER.unpack(header)
        pcm = np.frombuffer(pipe.read(size), "<f4" if kind == MOVED else "<i2").astype(float)
        if kind == MIC:
            print(json.dumps(room.hear(at, pcm)), flush=True)
        elif kind == PLAYED:
            room.played(at, pcm, rate)
        elif kind == MOVED:
            room.moved(at, float(pcm[0]))
        elif kind == HUSH:
            room.hush(at)
        elif kind == FORGET:
            room.forget()


if __name__ == "__main__":
    run()
