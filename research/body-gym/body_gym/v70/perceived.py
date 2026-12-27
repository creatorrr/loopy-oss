"""What Loopy can know at a moment: late, noisy, partly wrong facts, and nothing it has not yet met.

``perceived(situation, t, head_trace)`` works only from ``situation.happened(t)``, which drops events,
script names, unfinished plans and future words. Times inside the answer are seconds ago. Bearings
are in the room, positive to the left. Chance is tied to the scene seed and to each thing's own
start, so a fact, once reported, does not change by itself. ``head_trace`` holds measured poses, one
per tick from 0 s, never commands: what is in view depends on where the head really is.

``contract.DELAYS`` says how late each sense is. The room is heard as it was that long ago. Loopy's own
words, and what it is asked to do, are known at once.
"""

from __future__ import annotations

import math

import numpy as np

from loopy.judgment.facts import (
    HOLD_S,
    NOW_S,
    Heard,
    Orders,
    Perceived,
    Sight,
    Tune,
    Voice,
    _plain,
    attends,
    hand_spots,
    signs_of,
    steady,
    sways,
)
from loopy.judgment.live import BY_PEOPLE, ENDED_S, _travel
from loopy.perception.watching import gesture, nodding

from .contract import DELAYS, HZ, Situation
from .situation import happened
from .soundscape import KIND, LEVEL
from .stage import HALF_VIEW, Stage, Tracker, dice, look, pose_at

FORGET_S = 12.0  # someone gone longer than this is no longer mentioned
WATCH_S = 1.6  # how far back movement is judged
SEEN_S = 1.4  # and how old the newest sighting may be for that
LOOKS = 4  # sightings passed on with each view, more than arrive between two
MISSED, MISHEARD = 0.19, 0.02  # share of bangs that only their name gives away, and of first words that pass for a bang
LAUGH_S = 2.0  # somebody who has laughed this lately does not nod
AGAIN_S = 0.8  # into a line that goes on, the direction sensor has a second reading that owes nothing to the first


class Perception:
    """Follows one scene. Asking again, or for a later moment, costs only the new exposures."""

    def __init__(self, situation: Situation, stage: Stage | None = None):
        self.s, self.stage = situation, stage or Stage(situation)
        self._restart()

    def _restart(self):
        self.tracker, self.used, self.past, self.told = Tracker(self.stage), np.zeros((0, 9)), {}, {}

    def at(self, t: float, head_trace) -> Perceived:
        trace = np.atleast_2d(np.zeros(9) if head_trace is None else np.asarray(head_trace, float))
        trace = trace[np.minimum(np.arange(int(t * HZ + 1e-6) + 1), len(trace) - 1)]  # nothing after now
        same = min(len(self.used), len(trace))
        known = np.array_equal(self.used[:same], trace[:same])
        if known and t in self.told:
            return self.told[t]
        if not known or self.tracker.k and (self.tracker.k - 1) / 15 > t - DELAYS.sight + 1e-6:
            self._restart()
        self.used = trace
        while self.tracker.k / 15 + DELAYS.sight <= t + 1e-9:
            for row in self.tracker.step(trace):
                self.past.setdefault(row.id, []).append(row) if not self.past.get(row.id) or self.past[row.id][-1].seen_at < row.seen_at else None
        self.told[t] = self._tell(t, trace)
        return self.told[t]

    def _tell(self, t, trace):
        now, room = happened(self.s, t), happened(self.s, t - DELAYS.sound)
        def yaw(when):
            return float(pose_at(trace, min(when, t))[2])
        own, speaking = self._own(now, t)
        sounds = self._sounds(room, t, yaw, speaking)
        sights = self._sights(t, pose_at(trace, t), any(h.what == "laughter" and h.ago < LAUGH_S for h in sounds))
        voices = self._voices(room, now.actors, t, yaw, sights, speaking)
        music = self._music(room, t, yaw)
        orders, modes, held = self._orders(now, t)
        fresh = [s.known for s in sights if s.ago < 1] + [h.ago for h in sounds] + [v.quiet for v in voices] + [m.quiet if not m.going else m.ago for m in music]
        fresh += [0.0 if o["speaking"] else o["ended"] for o in own] + ([orders.ago] if orders else [])
        pose = pose_at(trace, t)
        return Perceived(round(t, 3), self.s.persona, modes, (round(float(pose[2]), 1), round(float(pose[1]), 1)), sights, sounds, voices, music, own, orders, held,
                         round(max(0.0, min([t, *fresh])), 2))

    # Sight

    def _sights(self, t, pose, laughing):
        out = []
        for rows in self.past.values():
            last = rows[-1]
            ago = t - last.seen_at
            if ago > FORGET_S or len(rows) < 2:
                continue
            view = math.degrees(math.atan2(math.sin(math.radians(last.bearing - pose[2])), math.cos(math.radians(last.bearing - pose[2]))))
            where = "out of view" if abs(view) > HALF_VIEW else "left" if view > 14 else "right" if view < -14 else "middle"
            box = last.head or last.box
            tall = box[3] - box[1]
            size = "tiny" if tall < 0.11 else "small" if tall < 0.23 else "medium" if tall < 0.5 else "large"
            moves = moves_of([r for r in rows if r.seen_at > last.seen_at - WATCH_S], laughing) if ago < SEEN_S else {}
            looks = [x for r in rows[-LOOKS:] if (x := look(r))] if last.kind == "person" else []
            out.append(Sight(last.id, last.kind, last.name, last.bearing, last.elevation, float(last.distance), where, round(t - last.born, 2), round(ago, 2), last.sure,
                             size, signs_of(moves), moves, last.head is not None and last.head[1] <= 0, looks))
        return sorted(out, key=lambda s: (s.ago > NOW_S, s.distance))[:10]

    # Hearing

    def _toward(self, key, bearing, when, yaw):
        """The direction sensor cannot tell front from back and is sometimes simply wrong."""
        rng = dice(self.s.seed, "toward", key)
        turn = yaw(when)
        off = math.degrees(math.asin(math.sin(math.radians(bearing - turn)))) + rng.normal(0, 8)
        if rng.random() < 0.06:
            off = rng.uniform(-90, 90)
        return round(turn + float(np.clip(off, -90, 90)), 1)

    def _sounds(self, room, t, yaw, speaking):
        out, before = [], []
        for s in room.sounds:
            ago = t - s.t
            kind, family = KIND.get(s.label, (s.label, "odd"))
            level = LEVEL.get(family, -25) + s.gain_db
            loud = "very loud" if level > -10 else "loud" if level > -17 else "quiet" if level < -31 else "ordinary"
            if level < -46 or family == "sudden_loud" and ago < DELAYS.name and dice(self.s.seed, "missed", s.t).random() < MISSED:
                continue
            rng = dice(self.s.seed, "name", s.t, s.asset)
            rivals = sorted({k for k, f in KIND.values() if f == family and k != kind})
            rival = rivals[int(rng.integers(len(rivals)))] if rivals else ""
            sure = float(np.clip(rng.normal(0.72, 0.14), 0.3, 0.95)) - (0.2 if any(o < s.t < z for o, z in speaking) else 0)
            wrong = bool(rival) and rng.random() < 0.12
            if ago < DELAYS.name:
                what, maybe, sure = ("a sudden loud noise" if family == "sudden_loud" else "a sound"), "", 0.5
            else:
                what, maybe = (rival, kind) if wrong else (kind, rival if sure < 0.75 else "")
            what, maybe = _plain(what), _plain(maybe)
            alike = sum(k == (kind, s.asset) and s.t - at < 15 for at, k in before)
            before.append((s.t, (kind, s.asset)))
            over = t - s.end if s.end is not None else 0.0
            if over < 8:
                bearing = self._toward(("s", s.t), s.bearing, s.t + 0.1, yaw) if ago > DELAYS.sound + 0.03 else None
                known = round(ago - DELAYS.name, 2) if what in BY_PEOPLE and over < ENDED_S else None
                out.append(Heard(round(ago, 2), what, round(sure, 2), maybe, bearing, loud, s.end is None, alike, known))
        for s in room.speech:
            if s.who != "loopy" and t - s.t < 8 and dice(self.s.seed, "misheard", s.t).random() < MISHEARD:
                out.append(Heard(round(t - s.t, 2), "a sudden loud noise", 0.8, "", None, "loud", False, 0))
        return sorted(out, key=lambda h: -h.ago)[-6:]

    def _voices(self, room, actors, t, yaw, sights, speaking):
        out, ids = [], {}
        playing = [(m.t, m.end) for m in room.music]
        for s in room.speech:
            if s.who == "loopy":
                continue
            who = ids.setdefault(s.who, f"voice {len(ids) + 1}")
            others = [(o.t, o.t + (o.words[-1][2] if o.words else 0)) for o in room.speech if o is not s]
            heard = []
            for i, (word, begin, end) in enumerate(s.words):
                if s.t + end + DELAYS.words > t:
                    break
                hard = 0.03 + 0.2 * any(a < s.t + end and s.t + begin < z for a, z in others) + 0.1 * any(a < s.t + end < z for a, z in playing)
                heard.append("[?]" if dice(self.s.seed, "word", s.t, i).random() < hard else word)
            path = np.asarray(next(a.path for a in actors if a.id == s.who), float)
            bearing, again = (self._toward((key, s.t), float(np.interp(s.t + after, path[:, 0], path[:, 1])), s.t + after, yaw) if made else None
                              for key, after, made in (("v", 0.2, t - s.t > DELAYS.sound + 0.13), ("v2", AGAIN_S, any(w[2] >= AGAIN_S for w in s.words))))
            close = [x.id for x in sights if x.kind == "person" and x.ago < 1 and bearing is not None and abs(x.bearing - bearing) < 16]
            # It goes on while there is a voice, or words still come in. The next word may be a long one.
            voiced, worded = s.t + (s.words[-1][2] if s.words else 0), s.t + (s.words[len(heard) - 1][2] + DELAYS.words if heard else 0)
            going, quiet = t - max(voiced + DELAYS.sound, worded) < 0.75, t - max(voiced, worded)
            if quiet < 20:
                out.append(Voice(who, " ".join(heard), round(t - s.t, 2), 0.0 if going else round(quiet, 2), bearing, close[0] if len(close) == 1 else "",
                                 s.tone if len(heard) > 2 and dice(self.s.seed, "tone", s.t).random() < 0.8 else "", any(a < s.t < z for a, z in speaking), again))
        return out[-6:]

    def _music(self, room, t, yaw):
        out = []
        for m in room.music:
            ago = t - max([m.t, *(z for _, z in m.pauses if z <= t)])  # since it last began
            if t - m.end > 12:
                continue
            tapping = m.asset.startswith("rhythm")
            beats = [x for x in m.beats if x + DELAYS.sound + 0.03 <= t]
            bpm = None
            if not tapping and len(beats) >= 5 and beats[-1] - beats[0] > 2:
                rng = dice(self.s.seed, "tempo", m.t)
                bpm = 60 / float(np.median(np.diff(beats[-12:]))) * rng.normal(1, 0.01) * (0.5 if rng.random() < 0.08 else 1)
            name = ("tapping" if len(beats) > 1 else "a sound") if tapping else "music" if t - m.t > DELAYS.sound + 0.68 else "a sound"
            stopped = m.end if m.end <= t else next((a for a, z in m.pauses if a <= t < z), None)
            if tapping and len(beats) > 1:  # nobody can say it is over before the next tap is missing
                missing = beats[-1] + 1.6 * float(np.median(np.diff(beats)))
                stopped = missing if missing <= t else None
            drop = max(m.drops, default=None)
            waltz = len(beats) > 12 and len(m.downbeats) > 2 and round(float(np.median(np.diff(m.downbeats)) / np.median(np.diff(m.beats)))) == 3
            out.append(Tune(name, round(ago, 2), stopped is None, 0.0 if stopped is None else round(t - stopped, 2), self._toward(("m", m.t), m.bearing, m.t + 0.2, yaw) if ago > DELAYS.sound + 0.13 else None,
                            None if bpm is None else round(bpm), len(beats) if tapping else 0,
                            None if drop is None else round(t - drop, 2), waltz))
        return out

    # Itself

    def _own(self, now, t):
        """Its own voice, known exactly but only as far as it has been played."""
        out, spans = [], []
        for s in now.speech:
            if s.who != "loopy":
                continue
            end = s.t + (s.words[-1][2] if s.words else 0)
            speaking = t - end < 0.45
            spans.append((s.t, end))
            words = " ".join(w[0] for w in s.words)
            if t - end < 20:
                out.append(dict(words=words, ago=round(t - s.t, 2), speaking=speaking, ended=round(max(0.0, t - end), 2),
                                cut=not speaking and bool(words) and words[-1] not in ".!?\"'”’…"))
        return out[-3:], spans

    def _orders(self, now, t):
        orders, modes, held = None, tuple(self.s.modes), False
        for d in now.directives:
            if d.modes:
                modes = tuple(d.modes)
            if d.kind == "state":
                continue
            held = d.kind in ("stop", "hold") and t - d.t < HOLD_S
            steps = [dict(step) for step in d.steps]
            for step in steps:  # System 2 points at the tracks it can see
                for key in ("name", "who"):
                    if step.get(key) in {a.id for a in self.s.actors}:
                        live = self.tracker.live.get(step[key])
                        step[key] = live["id"] if live and live["id"] else "someone unseen"
            orders = Orders(d.kind, d.text, steps, round(t - d.t, 2))
        return orders, modes, held


def moves_of(rows, laughing=False) -> dict[str, float]:
    """How one track moved in its last moments. A key is missing when too little was seen to tell."""
    last, out = rows[-1], {}
    span = last.seen_at - rows[0].seen_at
    if span > 0.5:
        third = max(2, len(rows) // 3)
        out["drift"] = (np.median([r.bearing for r in rows[-third:]]) - np.median([r.bearing for r in rows[:third]])) / span  # degrees a second
        tall = [r.head[3] - r.head[1] for r in rows if r.head and r.head[1] > 0.005 and r.head[3] < 0.995]
        if len(tall) > 8:
            out["growth"] = np.median(tall[-len(tall) // 3 :]) / np.median(tall[: len(tall) // 3])
    if last.kind == "person":
        if len(rows) > 3:  # a face that cannot be read just now is not turned away
            out["facing"] = attends([(r.seen_at, r.facing, r.yaw is None or abs(r.yaw) >= 40) for r in rows if r.facing is not None])
        if span > 0.5:
            out["sway"] = np.ptp(steady([r.side for r in rows]))
        turned = np.array([(r.seen_at, r.roll, r.pitch, r.yaw, r.height, r.spin) for r in rows if r.roll is not None])  # some pictures show no face to read
        if len(turned):
            out["roll"], out["pitch"], out["yaw"] = np.median(turned[-4:, 1:4], 0)
        if len(turned) > 4 and turned[-1, 0] - turned[0, 0] > 0.5:
            times, roll, pitch, yaw, height, spin = turned.T
            nods = None if laughing else nodding(times[-1], times, roll, pitch, yaw, height, spin)  # by the rules of the live eyes
            shakes = gesture("shake", times[-1], times, yaw, (pitch, roll))
            out.update(nods=len(nods or ()) // 2, shakes=2 * (len(shakes or ()) // 2),
                       energy=sum(np.abs(np.diff(steady(x))).sum() for x in (roll, pitch, yaw)) / (times[-1] - times[0]))  # degrees a second
        hands = [hand_spots(r) for r in rows]
        spots = [[p for p in pair if p] for pair in hands]
        up = [min(s, key=lambda p: p[1]) for s in spots if any(y < 1.0 for _, y in s)]
        if len(up) > 2 and np.mean([any(y < 1.0 for _, y in s) for s in spots[-4:]]) > 0.6:
            out.update(raised=np.median([math.hypot(*p) for p in up[-4:]]), swings=len(sways(steady([x for x, _ in up]), 0.13)))
        both = [math.hypot(s[0][0] - s[1][0], s[0][1] - s[1][1]) for s in spots if len(s) == 2]
        if len(both) > 6:
            out["claps"] = len(sways(steady(both), 0.18))
        reach = [_travel([pair[k] for pair in hands if pair[k]]) for k in (0, 1)]
        if any(v is not None for v in reach):
            out["reach"] = max(v for v in reach if v is not None)
    return {k: round(float(v), 3) for k, v in out.items()}


_last: list[Perception] = []


def perceived(situation: Situation, t: float, head_trace=None) -> Perceived:
    """The structured facts available by ``t``. The last few scenes are remembered to keep repeats cheap."""
    found = next((p for p in _last if p.s is situation), None)
    if found is None:
        found = Perception(situation)
        _last.append(found)
        del _last[:-64]  # enough to step many scenes side by side
    return found.at(t, head_trace)
