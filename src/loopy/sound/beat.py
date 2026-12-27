"""Causal beat tracker: a Bayesian filter over tempo, phase and feel, plus the possibility of no beat at all.

It reads ``hearing`` rows and predicts beats before they are heard, so motion can be sent early enough
to land on them. A small net beside it hears when a song stops, builds up and drops. Another looks back four times a
second over what has been heard, because the filter can settle on three beats for every two, or on the off-beat, and
then holds on to that. Play and the gym share it all.
"""

from __future__ import annotations

from collections import deque
from itertools import islice

import numpy as np

from loopy.sound.hearing import COL, HZ, Net

STEP = 0.01  # seconds; hearing gives two activations per tick
DELAY = 0.03  # the ear marks a beat this long after it sounds
PERIODS = np.arange(29, 110)  # steps per beat: 207 down to 55 BPM
NEAR, FAR = 4, 24  # observation cells: every step within 40 ms of a beat, then parts of a beat that hold quarters and thirds
# A beat may pass unplayed and neighbouring steps are not independent, so evidence has a floor, a
# cap and a power. A step without any activation slightly favours no beat. Tuned on training songs.
MISS, CAP, POWER, IDLE = 0.56, 70.0, 0.34, 0.99
LEVELS = np.array([0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9])  # activation bin edges
MEL = COL["mel_00"]  # the spectrum fills the rest of a row
# Columns returned for every tick. ``to_beat`` is seconds until the next beat, ``bar`` the chance
# that the next beat is a downbeat, ``bpm`` 0 when nothing has been found. ``playing`` and ``build`` are
# chances that a song plays and that it builds up, ``drop`` is 1 on the tick in which a drop is heard.
COLUMNS = ("confidence", "sin", "cos", "bpm", "to_beat", "bar", "playing", "build", "drop")


def _against(usual, row):
    """The spectrum of about the last second, and the row with its own set against that. Timbre and level drop out."""
    mel = row[MEL:]
    usual = mel.copy() if usual is None else usual + 0.02 * (mel - usual)
    return usual, np.concatenate([row[:MEL], mel - usual])


def cell(phase, period):
    """Which observation cell a phase (0..1) falls in, for a beat ``period`` steps long."""
    off = np.rint(((np.asarray(phase) + 0.5) % 1 - 0.5) * period).astype(int)
    far = 2 * NEAR + 1 + np.rint(np.asarray(phase) * FAR).astype(int) % FAR
    return np.where(np.abs(off) <= NEAR, off + NEAR, far)


# Looking back: over so many seconds, with a beat cut into so many parts, at the tempos that are easily taken for the right one.
BACK_S, PARTS = 6.0, 12
RELATED = (1.0, 3 / 2, 2 / 3, 4 / 3, 3 / 4)


def signals(rows):
    """(ticks, 10): how plainly the ear marks beats and downbeats, and how much each of eight groups of bands rises. The first row only
    stands for what was before."""
    rise = np.maximum(np.diff(rows[:, MEL:], axis=0), 0).reshape(len(rows) - 1, 8, -1).mean(2)
    pairs = (rows[1:, COL[a]].clip(rows[1:, COL[b]]) for a, b in (("beat_a", "beat_b"), ("down_a", "down_b")))
    return np.column_stack([*pairs, rise])


def folded(heard, period, since):
    """What ``signals`` looks like from one beat to the next, if there is one every ``period`` seconds and the last was ``since`` ago:
    the mean of every two beats, how much they differ, the tempo, and how plain the marks are at all."""
    beats = (since - np.arange(len(heard))[::-1] / HZ) / period + 0.5 / PARTS
    part = ((beats % 2) * PARTS).astype(int) % (2 * PARTS)
    n = np.bincount(part, minlength=2 * PARTS)[:, None] + 1e-3
    usual = heard.mean(0) + 1e-3
    one, other = (np.stack([np.bincount(part, x, minlength=2 * PARTS) for x in heard.T], 1) / n / usual).reshape(2, PARTS, -1)
    return np.concatenate([np.minimum((one + other) / 2, 6).ravel(), np.minimum(abs(one - other), 6).ravel(), [np.log2(period / 0.5)], usual[:2]])


def relatives(heard, period, since):
    """[(period, since)]: the beat believed in first, then its off-beat and its relatives, each at the two phases that are marked most plainly."""
    out, ago = [(period, since), (period, (since + period / 2) % period)], np.arange(len(heard))[::-1] / HZ
    plain = heard[:, 0] + 0.5 * heard[:, 1]
    for p in (period * r for r in RELATED):
        k = (ago % p / p * 24).astype(int)
        v = np.bincount(k, plain, minlength=24) / (np.bincount(k, minlength=24) + 1e-3)
        v += 0.5 * (np.roll(v, 1) + np.roll(v, -1))
        first = int(v.argmax())
        apart = (np.arange(24) - first + 12) % 24 - 12
        phases = (first,) if p == period else (first, int(np.where(abs(apart) > 4, v, -1).argmax()))
        out += [(p, (i + 0.5) / 24 * p) for i in phases]
    return [out[0], *((p, x) for p, x in out[1:] if PERIODS[1] * STEP < p < PERIODS[-2] * STEP)]


class BeatTracker:
    # Chances per tick that a beat begins, that it ends, and that it ends once nothing tuneful has played
    # for 0.3 s. DRIFT is how strongly tempo holds from one beat to the next, SWITCH how often the feel changes.
    FOUND, LOST, GONE, DRIFT, SWITCH = 0.0007, 0.0006, 0.1, 113.0, 0.01
    TUNELESS = 0.35  # music likelihood below which there is nothing to dance to
    STOPS, PLAYS = 0.05, 0.5  # a song has stopped below the first chance that it plays, and is back above the second
    # The net may only stop a song that it took for one until then: singing and lone instruments can be strange to
    # it. Such a song has stopped when it is 6 dB quieter for 0.2 s than it ever was in the 4 s before.
    TRUST, HUSH, QUIETER = 0.8, 10, 0.2
    DROP = 0.8
    # Ticks from one look back to the next, how many there are before the first, the log odds by which another beat has to be likelier
    # so many times in a row, and how sure a beat is until then.
    THREES, FOURS = 0.2, 0.0  # how much more every third beat has to be like the last than every second and fourth, and to stay so
    AGAIN, FIRST, BETTER, PATIENCE, UNTRIED = HZ // 4, HZ // 2, 1.5, 3, 0.3

    def __init__(self, weights):
        """``weights`` holds the tables and the net. ``tables[feel, level, cell]`` is how much likelier an activation is there than without a beat.

        A feel is how a song divides its beats. Halves and thirds need tables of their own: under a single
        one, 6/8 time looks like a beat 1.5 times as fast.
        """
        with np.load(weights) as f:
            tables, share = f["tables"], f["share"].astype(np.float32)
            self.back = [f[k] for k in ("back_mean", "back_scale", "back_in", "back_bias", "back_out", "back_last")] if "back_in" in f else None
        self.follow = Net(weights)
        self.start = np.concatenate([[0], np.cumsum(PERIODS)[:-1]])
        self.last = self.start + PERIODS - 1
        self.period = np.repeat(PERIODS, PERIODS)
        self.phase = np.concatenate([np.arange(p) / p for p in PERIODS])
        self.seen = tables[:, :, cell(self.phase, self.period)].swapaxes(0, 1).astype(np.float32)
        drift = np.exp(-self.DRIFT * np.abs(PERIODS[None] / PERIODS[:, None] - 1))
        self.drift = (drift / drift.sum(1, keepdims=True)).astype(np.float32)
        self.feels = (1 - self.SWITCH) * np.eye(len(share), dtype=np.float32) + self.SWITCH * share[:, None]
        prior = np.exp(-0.5 * (np.log2(60 / STEP / PERIODS / 115) / 0.8) ** 2)
        self.prior = share[:, None] * np.repeat(prior / prior.sum() / PERIODS, PERIODS).astype(np.float32)
        self.state, self.none = self.prior * np.float32(0.01), 0.99
        self.memory = self.prior.copy()  # the last beat we were sure of, carried on through a pause
        self.usual = None  # the spectrum of the last second or so
        self.lately, self.calm, self.hush = deque(maxlen=self.HUSH), deque(maxlen=4 * HZ + self.HUSH), 0.0
        self.steps, self.quiet, self.tuneful, self.trust, self.stopped = 0, 0, 0.0, 0.0, False
        self.bars = {(m, i): 1 / 9 for m in (2, 3, 4) for i in range(m)}
        self.marks, self.due, self.down, self.settle, self.build = [], None, 0.0, 0, 0.0
        self.drops = []  # seconds of the drops heard, each on its beat
        self.strengths, self.waltz = deque(maxlen=24), False  # how each of the last beats sounded, and whether they go in threes
        self.doubt = 0  # how many looks in a row have found another beat likelier
        self.rows, self.along, self.sure = deque(maxlen=round(BACK_S * HZ) + 1), 0, self.UNTRIED if self.back else 1.0  # what was heard lately, ticks since a beat was found, and how likely it is that it is the right one

    @property
    def now(self):
        return self.steps * STEP

    @property
    def belief(self):
        """The chance of each tempo and phase, whatever the feel."""
        return self.state.sum(0)

    @property
    def found(self):
        return self.none < 0.5 and not self.stopped

    def _advance(self, x):
        y = np.empty_like(x)
        y[:, 1:] = x[:, :-1]
        y[:, self.start] = self.feels @ (x[:, self.last] @ self.drift)
        return y

    def _follow(self, row):
        """The chances that a song plays, builds up and drops, and with them whether it has just stopped."""
        self.usual, seen = _against(self.usual, row)
        playing, build, drop = self.follow(seen).tolist()
        self.lately.append(row[COL["outside"]])
        level = max(self.lately)
        self.calm.append(level)
        known = self.trust > self.TRUST
        if self.none >= 0.5:
            self.stopped = False
        elif self.stopped:
            self.stopped = playing < self.PLAYS and (known or level < self.hush)
        elif known:
            self.stopped = playing < self.STOPS
        elif playing < self.PLAYS:
            self.hush = min(islice(self.calm, 4 * HZ))
            self.stopped = level < self.hush - self.QUIETER
        if not self.stopped:
            self.trust += 0.02 * (playing - self.trust)
        self.tuneful += 0.04 * (row[COL["music"]] - self.tuneful)
        self.quiet = self.quiet + 1 if self.stopped or self.tuneful < self.TUNELESS else 0
        return playing, build, drop

    def _tick(self, activations, playing):
        sure, state = self.none < 0.2, self.state
        for a in activations:
            state = self._advance(state)
            state *= self.seen[np.searchsorted(LEVELS, a)]
            self.steps += 1
        held = float(state.sum())
        total, lost = held + self.none, self.GONE if self.quiet > 0.3 * HZ else self.LOST
        found = self.FOUND * (0.1 + 0.9 * playing)
        new = 0.5 * self.none * found / total
        keep = (1 - lost) / total
        if sure:  # the memory is the belief itself, and needs no steps of its own
            state *= np.float32(keep + new / held)
            state += np.float32(new) * self.prior
        else:
            for _ in activations:
                self.memory = self._advance(self.memory)
            self.memory += np.float32(0.004) * (self.prior - self.memory)
            state *= np.float32(keep)
            state += np.float32(new) * (self.prior + self.memory)
        self.state, self.none = state, (self.none * (1 - found) + held * lost) / total
        if self.none < 0.2:
            self.memory = state
        elif sure:
            self.memory = state / state.sum()

    def likely(self, heard, beats):
        """The log odds that each of these (period, since) is the beat."""
        mean, scale, into, bias, out, last = self.back
        x = np.array([folded(heard, *b) for b in beats])
        return np.maximum((x - mean) * scale @ into + bias, 0) @ out + last

    def _look_back(self):
        """Go over to a relative of the beat believed in when that explains the last seconds much better."""
        phase, period, _ = self.best()
        heard, period = signals(np.array(self.rows)), period * STEP
        beats = relatives(heard, period, (phase * period - DELAY) % period)
        odds = self.likely(heard, beats)
        best = int(odds.argmax())
        self.doubt = self.doubt + 1 if odds[best] > odds[0] + self.BETTER else 0
        if self.doubt >= self.PATIENCE:
            self._believe(*beats[best])
            odds, self.doubt = odds[best:], 0
        self.sure = float(1 / (1 + np.exp(-odds[0])))

    def _believe(self, period, since):
        """Put all there is on this beat. What the ear hears next may still move it."""
        off = (self.phase - since / period + 0.5) % 1 - 0.5
        near = np.exp(-0.5 * ((self.period * STEP / period - 1) / 0.015) ** 2 - 0.5 * (off / 0.04) ** 2).astype(np.float32)
        new = near * self.prior.sum(1, keepdims=True)
        self.state = new * np.float32(self.state.sum() / new.sum())
        self.memory, self.due = self.state / self.state.sum(), None
        self._new_metre()

    def _new_metre(self):
        self.strengths.clear()
        self.waltz = False

    def _in_threes(self):
        """Whether the beats go in threes, by how alike they are: in a waltz each is like the third before it."""
        self.strengths.append(signals(np.array(list(self.rows)[-9:])).max(0) if len(self.rows) > 9 else np.zeros(10))
        if len(self.strengths) < 9:
            return
        v = np.array(self.strengths)
        v = (v - v.mean(0)) / (v.std(0) + 1e-3)
        two, three, four = ((v[k:] * v[:-k]).mean() for k in (2, 3, 4))
        self.waltz = three - (two + four) / 2 > (self.FOURS if self.waltz else self.THREES)

    def next_bar(self):
        """Seconds of the next first beat of three on this tracker's clock, or None in any other metre."""
        if not (self.waltz and self.found and self.marks):
            return None
        plain = np.array(self.strengths)[:, 1]  # what the ear marks as a downbeat
        one = max(range(3), key=lambda k: plain[k::3].mean())
        phase, period, _ = self.best()
        coming = self.now + (1 - phase) * period * STEP
        number = len(plain) - 1 + (self.settle > 0) + round((coming - self.marks[-1]) / (period * STEP))  # in the same count as ``plain``
        return float(coming + (one - number) % 3 * period * STEP)

    def skip(self, n):
        """Let ``n`` steps pass that nobody heard. After three seconds of them it is a new room."""
        if n * STEP > 3:
            self.state, self.none = self.prior * np.float32(0.01), 0.99
        else:
            for _ in range(n):
                self.state, self.memory = self._advance(self.state), self._advance(self.memory)
        self.steps, self.due = self.steps + n, None

    def best(self):
        """Phase now (0 on the beat), period in steps, and the weight of the leading tempo."""
        belief = self.belief
        i = int(np.argmax(belief))
        k = int(np.searchsorted(self.start, i, "right")) - 1
        lo, hi = max(0, k - 2), min(len(PERIODS), k + 3)
        near = slice(self.start[lo], self.last[hi - 1] + 1)
        w = belief[near]
        off = (self.phase[near] - self.phase[i] + 0.5) % 1 - 0.5
        w = w * (np.abs(off) < 0.12)
        total = w.sum()
        if total <= 0:
            return 0.0, float(PERIODS[k]), 0.0
        period = float(w @ self.period[near] / total)
        return float((self.phase[i] + w @ off / total + DELAY / STEP / period) % 1), period, float(total)

    def hypotheses(self, n=3):
        """The leading distinct tempos as (bpm, probability, seconds to next beat)."""
        left, out = self.belief, []
        for _ in range(n):
            i = int(np.argmax(left))
            near = np.abs(self.period / self.period[i] - 1) < 0.06
            wait = (1 - self.phase[i]) * self.period[i] * STEP - DELAY
            out.append((60 / STEP / self.period[i], float(left[near].sum()), float(wait % (self.period[i] * STEP))))
            left[near] = 0
        return out

    def _bar(self, down):
        """Move the bar hypotheses on by one beat, given the downbeat likelihood just heard."""
        p = float(np.clip(down, 0.03, 0.9))
        moved = {k: 0.02 / len(self.bars) for k in self.bars}
        for (m, i), w in self.bars.items():
            moved[m, (i + 1) % m] += 0.98 * w
        moved = {k: w * (p / 0.3 if k[1] == 0 else (1 - p) / 0.7) for k, w in moved.items()}
        total = sum(moved.values())
        self.bars = {k: w / total for k, w in moved.items()}

    def predict(self, n=4):
        """Seconds of the next ``n`` beats on this tracker's clock. Empty without a beat, and from the moment a song stops."""
        if not self.found:
            return np.array([])
        phase, period, _ = self.best()
        return self.now + (1 - phase + np.arange(n)) * period * STEP

    def push(self, rows) -> np.ndarray:
        """One output row per hearing row, using nothing later than that row."""
        out = np.zeros((len(rows), len(COLUMNS)), np.float32)
        for r, row in enumerate(np.asarray(rows, np.float32)):
            playing, self.build, drop = self._follow(row)
            self._tick((row[COL["beat_a"]], row[COL["beat_b"]]), playing)
            self.rows.append(row)
            self.along = self.along + 1 if self.found else 0
            if self.back and not self.along:
                self.sure, self.doubt = self.UNTRIED, 0
                self._new_metre()
            elif self.back and self.along >= self.FIRST and not self.along % self.AGAIN:
                self._look_back()
            self.down = max(row[COL["down_a"]], row[COL["down_b"]], self.down * 0.75)
            phase, period, weight = self.best()
            wait = (1 - phase) * period * STEP
            if self.settle:  # the downbeat activation peaks just after the beat
                self.settle -= 1
                if not self.settle:
                    self._bar(self.down)
                    self._in_threes()
            fell = False
            if self.found:
                # The beat is announced from the prediction, on the tick in which it falls.
                if self.due is not None and self.now + 0.5 / HZ >= self.due and (not self.marks or self.due - self.marks[-1] > 0.4 * period * STEP):
                    self.marks.append(self.due)
                    self.settle, self.down = 3, 0.0
                self.due = self.now + wait
                on = self.due if phase > 0.5 else self.due - period * STEP  # a drop falls on a beat, so use the nearest one
                if drop > self.DROP and abs(on - self.now) < 0.12 and (not self.drops or on > self.drops[-1] + 2):
                    self.drops.append(on)
                    fell = True
            else:
                self.due = None
            next_down = sum(w for (m, i), w in self.bars.items() if i == m - 1)
            out[r] = weight * (not self.stopped), np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase), 60 / STEP / period * self.found, wait, next_down, playing, self.build * self.found, fell
        return out


class PlainBeat:
    """A beat that anybody could count: how regularly the sound of the last seconds rises, whatever it sounds like.

    It needs no net, and so it knows loud songs out of a small loudspeaker that the ear takes for noise. It takes longer than
    the tracker, is no judge of metre, and cannot tell a song from a machine that thumps. Whoever asks has to know that there is
    more to be heard than the thumps.
    """

    LAST, LOOK = 600, 20  # steps that count, and those from one look to the next
    LAGS = np.arange(29, 101)  # steps per beat
    SLOW, TWICE = 70, 0.5  # a beat with more steps than this is probably every second one, if twice as many are at least so much as regular
    SURE, LOST, LOOKS = 0.2, 0.1, 3  # how regular it has to be, on so many looks in a row, and below what it is over
    HUSHED = 0.25  # a rise this much smaller than usual is none, and after two beats without one it is over
    HOLD = 500  # steps for which it is taken to go on although it can no longer be counted
    QUIETER = 6.0  # dB below the least there was for four seconds: between two words one can hear that the song is over

    def __init__(self):
        self.rises, self.usual = deque(maxlen=self.LAST), 0.0
        self.steps, self.last, self.told = 0, 0, 0  # all of them, when something last rose, and when it was last regular
        self.regular, self.looks, self.on = 0.0, 0, False
        self.period, self.since, self.loud = 0.0, 0.0, 0.0  # steps per beat and since the last one, and what is much of a rise
        self.lately, self.least = deque(maxlen=10), deque(maxlen=4 * HZ)  # the level of the last 0.2 s, and the loudest of each such stretch

    def hear(self, level):
        """The level of the room in dB, once for every row of hearing."""
        self.lately.append(level)
        now = max(self.lately)
        if self.on and len(self.least) == self.least.maxlen and now < min(self.least) - self.QUIETER:
            self._over()
        self.least.append(now)

    def skip(self, n):
        """Let ``n`` steps pass that nobody heard."""
        self.rises.extend([0.0] * n)
        self.steps, self.since = self.steps + n, (self.since + n) % max(self.period, 1.0)

    def _over(self):
        self.rises.clear()
        self.least.clear()
        self.on, self.looks = False, 0

    @property
    def fresh(self):
        """Whether it was counted just now, and is not only taken to go on."""
        return self.on and 0 <= self.steps - self.told <= self.LOOK

    def back(self, period, since):
        """The song goes on after a pause, ``since`` steps ago and with ``period`` steps per beat as before. Only where its beats are now has to be heard."""
        self.rises = deque(list(self.rises)[-since:], self.LAST)
        self.on, self.period, self.last = True, period, self.steps
        self.told = self.steps + self.LAST - len(self.rises)  # sooner nobody can count it
        self._place(np.array(self.rises))

    def push(self, rise):
        """The rise in dB of every band in one step."""
        y = float(np.minimum(rise, 12.0).mean())
        self.usual += 0.01 * (y - self.usual)
        self.rises.append(max(y - self.usual, 0.0))
        self.steps, self.since = self.steps + 1, (self.since + 1) % max(self.period, 1.0)
        if not self.steps % self.LOOK:
            if len(self.rises) == self.LAST:
                self._look()
            elif self.on:
                self._place(np.array(self.rises))
        if self.on and y > self.usual + self.HUSHED * self.loud:
            self.last = self.steps
        if self.on and (self.steps - self.last > 2.2 * self.period or self.steps - self.told > self.HOLD):
            self._over()

    def _look(self):
        y, n = np.array(self.rises), self.LAST
        self.loud = float(np.percentile(y, 98))
        y = y - y.mean()
        alike = np.fft.irfft(np.abs(np.fft.rfft(y, 2 * n)) ** 2)[:n] / (y @ y + 1e-6) * n / np.arange(n, 0, -1)
        alike = np.convolve(alike, (0.25, 0.5, 0.25), "same")
        every = [np.mean([alike[k * lag] for k in (1, 2, 3, 4, 6, 8) if k * lag < 0.75 * n]) for lag in self.LAGS]
        best = int(np.argmax(every))
        lag, self.regular = int(self.LAGS[best]), float(every[best])
        self.looks = self.looks + 1 if self.regular > self.SURE else 0
        if self.looks < self.LOOKS and not (self.on and self.regular > self.LOST):
            return
        self.on, self.told, self.last = True, self.steps, self.last if self.on else self.steps
        half = (lag + 1) // 2 - self.LAGS[0]
        if lag > self.SLOW and max(every[half - 1 : half + 1]) > self.TWICE * self.regular:
            lag = int(self.LAGS[half])
        many = max(k for k in (1, 2, 3, 4, 6, 8) if k * lag < 0.75 * n)  # over many beats the length of one is told more closely
        near = np.arange(many * lag - many, many * lag + many + 1)
        self.period = float(near[np.argmax(alike[near])]) / many
        self._place(y)

    def _place(self, y):
        """Where in these rises the beats are, now that it is known how far apart."""
        part = np.floor((np.arange(len(y))[::-1] / self.period % 1) * 24).astype(int)
        fold = np.bincount(part, np.maximum(y, 0), minlength=24) / np.maximum(np.bincount(part, minlength=24), 1)
        self.since = (np.argmax(fold + 0.5 * (np.roll(fold, 1) + np.roll(fold, -1))) + 0.5) / 24 * self.period
