"""What must never happen on an evening of ``dream``, looked at on every tick. Each find keeps its minute, and what went on before it."""

from __future__ import annotations

import collections
import logging
import math
import resource
import time
import traceback

import numpy as np

from loopy.judgment.mind import KEPT
from loopy.judgment.reaction import MUSICAL
from loopy.motion.body import BodyState
from loopy.motion.expression import FIELDS
from loopy.motion.motion_stream import ACCEL, DT, LIMIT, SPEED
from loopy.motion.reach import CLEARANCE_MM

ROLL, PITCH, YAW, BODY = range(4)
CPU = time.perf_counter
STUCK_S = 200.  # she rests for 150 s at the most, and holds a pose for 20
HELD_S = 24.  # a stop lasts 20 s when nobody says anything else
DOUBT_S = 5.  # it is over after 2.1, and begins anew with each word that sounds like a stop
SULK_S = 75.  # a scolding hurts for 26 s
NOBODY_S = 120.  # she may look round the room for a while, and then somebody is there after all
STARES_S = 150.
SILENT_S, BEGINS_S = 5., 4.  # dancing so long after a song, or without one
LATE_S = 5.  # a sleep, a stop or an order takes no longer
AGAIN = 7, 60.  # so many times the same thing by herself in so many seconds
RESTLESS, QUIET_S = 13, 60.  # movements in a minute in which nothing has happened. A pastime has up to nine
TO_AND_FRO = 14, 60.  # turns from one side to the other
OFF_S = 640.  # she tries again after 20 s, and after two times in ten minutes only once those are over
STEP = np.array([1., 1., 1., 1., 6., 6., .0015, .0015, .0015])  # a pose that has not changed by this is the same
DANCES = frozenset({"groove", "headbang", "sway", "antenna_dance"})
ORDINARY = frozenset({"look", "glance", "ear_perk", "listen"})  # these go with every turn of a talk
GLOOMY = frozenset({"sulk", "droop", "grumble"})
MINUTE = 60.
BIN_S = 600.


class Ears(logging.Handler):
    """Hears what the app itself complains of."""

    def __init__(self, checks):
        super().__init__(logging.WARNING)
        self.checks = checks

    def emit(self, record):
        words = record.getMessage()
        if record.levelno >= logging.ERROR:
            if self.checks.w.now < self.checks.p.slow_until + 3 and "Overrun" in words or str(record.msg).startswith("Motion stream off"):
                self.checks.warned["given up on a slow machine" if "off" in words else "too slow a plan on a slow machine"] += 1
            else:
                self.checks.broke("error", self.checks.wrong, what=words[:110])
        else:
            self.checks.warned[str(record.msg)[:90]] += 1
            if "gave up" in words:
                self.checks.find("the link is given up", words=words[:200])


class Checks:
    def __init__(self, house, world):
        self.p, self.w = house, world
        self.finds, self.warned, self.counts = [], collections.Counter(), collections.Counter()
        self.last = {}  # kind: the find that may still go on
        self.steps = collections.deque(maxlen=400)  # (when, pose, whether the stream made it)
        self.since, self.longest = {}, {}  # condition: since when it has been so, and (the longest that it was, when)
        self.begun, self.calm_at = False, -math.inf
        self.rows, self.sizes, self.wakes = [], [], []
        self.ref, self.moved_at = None, 0.
        self.gap, self.sent = math.inf, None
        self.ears = Ears(self)
        self.issued = collections.deque(maxlen=40)
        self.side, self.turns = 0, collections.deque(maxlen=40)
        self.ticks, self.was = 0, None
        self.order_at, self.last_order = -math.inf, ""
        self.bin = None
        self.awake_s = 0.  # the hours that anything here is counted by
        self.danced, self.stumbles, self.dance_s = (False, -math.inf), collections.Counter(), collections.Counter()  # by how loud the song is
        self.clear, self.far_at = collections.deque(maxlen=40), -math.inf  # when her head went somewhere, and when it was last on its way
        self.asked = self.told = None  # (when, how many movements there had been, what) of a request, and (when, words) of a stop, of which something has yet to come
        self.lines = []  # [when it was over, act, ours, answered]
        self.asleep_at = self.wrong = None  # what was raised last, and is about to be complained of
        for name in ("loopy", "reachy"):
            logging.getLogger(name).addHandler(self.ears)
            logging.getLogger(name).setLevel(logging.WARNING)
            logging.getLogger(name).propagate = False

    # What the evening tells.

    def begin(self):
        """She is awake for the first time."""
        self.begun, self.moved_at = True, self.w.now
        house, step = self.p, self.p.motion.step

        def watched(now, dt):
            before = len(house.motion.written)
            out = step(now, dt)
            stream = house.body.stream
            row = np.array([getattr(out, f) for f in FIELDS])
            made = bool(before) and stream.sampled_at == now and house.motion.body.state == BodyState.AWAKE and not house.motion.embodied_gaze()
            self.steps.append((now, row, made, house.motion.enabled))
            self._step(now, row, made, stream)
            return out
        house.motion.step = watched
        self.bin = self._new_bin()
        self.wakes.append(self._state())

    def stalled(self, seconds=1.5):
        """Something has just gone wrong for real, so for a moment nothing can be expected of her."""
        self.calm_at = max(self.calm_at, self.w.now + seconds)

    def ordered(self, kind, said):
        self.asked = None
        if str(said.get("status")) in ("accepted", "set", "released") or str(said.get("status")).startswith("Queued"):
            self.order_at, self.last_order = self.w.now, kind
        if str(said.get("status")) == "accepted" and kind in ("perform", "dance", "named", "exact", "routine", "around"):
            self.asked = self.w.now, self.p.motion.movements.serial, kind

    def said(self, line):
        self.lines.append([line.over, line.act, line.ours, None])
        self.asked = None if line.act == "stop" else self.asked
        if line.ordered and line.act == "stop":
            self.told = line.over, line.text

    def _obeys(self, now, at):
        """Something comes of every request that is accepted and that nothing overtakes, and a stop stops a dance."""
        p, body = self.p, self.p.body
        if self.asked and now - self.asked[0] > 6:
            (since, serial, kind), self.asked = self.asked, None
            waits = body.run is not None and (body.run.cue is None or body.run.cue.phase == "wait")
            if self.moved_at < since + .1 and p.motion.movements.serial == serial and not waits and p.policy.hold_until <= now:
                self.find("nothing came of a request", what=kind)
        dances = at["skill"] in DANCES and at["stage"] == "play"
        if self.told and not dances:
            self.told = None
        elif self.told and now - self.told[0] > 4.5:
            self.find("danced on after a stop", words=self.told[1], own=self.w.own_at(self.told[0]), quick=body.words is not None)
            self.told = None

    def find(self, kind, *, on=False, **about):
        """``on`` is for what lasts: it is one find for as long as it goes on."""
        now = self.w.now
        old = self.last.get(kind + str(about.get("what", "")))
        if old is not None and now - old["until"] < (1. if on else 30.):
            old["until"], old["times"] = now, old["times"] + 1
            return old
        doing = self.p.body.stream.status(now) if getattr(self.p, "body", None) is not None else {}
        row = dict(kind=kind, t=round(now - self.w.zero, 1), until=now, times=1, **about, doing=f"{doing.get('skill')} {doing.get('stage')}", before=[n for n in self.w.notes[-5:]],
                   lately=[(round(r["t"] + self.p.mind.began - self.w.zero, 1), r["phase"], r["skill"], r.get("note", ""), r.get("about", "")) for r in self.p.mind.log.issued[-5:]] if getattr(self.p, "mind", None) else [])
        self.finds.append(row)
        self.last[kind + str(about.get("what", ""))] = row
        self.counts[kind] += 1
        return row

    def broke(self, kind, wrong, **about):
        """Something was raised, with where."""
        about.setdefault("what", repr(wrong)[:200])
        self.find(kind, trace="".join(traceback.format_exception(wrong))[-1800:] if wrong is not None else "", **about)
        self.wrong = None

    def _for(self, name, so, now):
        """For how long that has been so."""
        if not so:
            self.since.pop(name, None)
            return 0.
        lasts = now - self.since.setdefault(name, now)
        if lasts > self.longest.get(name, (0.,))[0]:
            self.longest[name] = round(lasts, 1), round(now - self.w.zero)
        return lasts

    # The path.

    def _step(self, now, row, made, stream):
        if self.sent is not None and abs(row - self.sent).max() > 0:
            if made and self.ticks % 2 == 0:
                sent = self.p.motion.written
                late = float(np.interp(now - .26, [t for t, _ in sent], [r[BODY] for _, r in sent]))
                there = row[None].copy()
                there[:, FIELDS.index("y")] *= .999
                gap = float(stream.shell.rehearse(there, np.array([late]), now)[0])
                if gap < min(self.gap, CLEARANCE_MM) - .05:
                    self.find("near the shell", gap=round(gap, 2), before_that=round(self.gap, 2))
                self.gap = gap
            elif not made:
                self.gap = -math.inf  # where somebody else has left it is not the stream's doing
        self.sent = row
        if len(self.steps) < 5:
            return
        (t0, a, m0, _), (t1, b, m1, _), (t2, c, m2, _), (t3, d, m3, _) = [self.steps[i] for i in (-4, -3, -2, -1)]
        ours = m1 and m2 and m3
        if made and (over := abs(row) - LIMIT).max() > .01:
            i = int(over.argmax())
            self.find("beyond a limit", axis=FIELDS[i], at=round(float(row[i]), 2))
        gaps = t1 - t0, t2 - t1, t3 - t2
        if max(gaps) > 2 * DT - 1e-6 or min(gaps) < .5 * DT:
            return
        pace, old = (d - c) / gaps[2], (c - b) / gaps[1]
        if self.p.motion.enabled and (abs(pace) > 1.03 * SPEED + 1e-6).any() and self.p.motion.body.state == BodyState.AWAKE:
            i = int((abs(pace) / SPEED).argmax())
            self.find("too fast", axis=FIELDS[i], pace=round(float(pace[i]), 1), what="hers" if ours else "others")
        if ours and m0 and (jump := abs(pace - old) / (ACCEL * DT)).max() > 1.06:
            i = int(jump.argmax())
            self.find("jerk", axis=FIELDS[i], jump=round(float(jump[i]), 2))

    # What she does.

    def tick(self, now):
        if not self.begun:
            return
        self.ticks += 1
        if self.ticks % 5:
            return
        p = self.p
        state, at = p.motion.body.state, p.body.stream.status(now)
        awake = state == BodyState.AWAKE and p.policy.active() and p.motion.enabled
        self.awake_s += .1 * awake
        fresh = now > self.calm_at
        row = np.array([getattr(p.motion.pose, f) for f in FIELDS])
        if self.ref is None or (abs(row - self.ref) > STEP).any():
            self.ref, self.moved_at = row, now
        if state != self.was:
            self._changed(now, state)
        self.was = state
        if state == BodyState.ASLEEP:
            if self.asleep_at is not None and now - self.asleep_at > 1 and abs(row - self.asleep_pose).max() > .01:
                self.find("moves in her sleep", on=True)
            return
        if not awake:
            self.since.clear()
            self.moved_at, self.asked, self.told = now, None, None
            if self._for("limbo", fresh and p.motion.enabled and not p.motion.waits_for_hat, now) > 40:
                self.find("neither awake nor asleep", on=True, state=str(state), engaged=str(p.host.runtime.snapshot.state))
            return
        self._senses(now, fresh)
        if p.body.fault is not None:  # she stands about like furniture, and all else comes of that
            self.since = {k: v for k, v in self.since.items() if k == "off"}
            self.moved_at = now
            return
        self._stuck(now, at, fresh)
        self._mood(now, at)
        self._gaze(now, at)
        self._music(now, at, fresh)
        self._again(now)
        self._count(now, row)
        self._obeys(now, at)

    def _changed(self, now, state):
        if state == BodyState.ASLEEP:
            self.asleep_at, self.asleep_pose = now, np.array([getattr(self.p.motion.pose, f) for f in FIELDS])
        elif state == BodyState.AWAKE and self.asleep_at is not None:
            self.asleep_at = None
            self.wakes.append(self._state())

    def _stuck(self, now, at, fresh):
        policy, body, stream = self.p.policy, self.p.body, self.p.body.stream
        hat = body.hat is not None and body.hat.still(now)
        self._for("still", now - self.moved_at > 1., now)
        held = policy.hold_until > now or policy.spoken_hold or hat
        if now - self.moved_at > STUCK_S and not held and fresh:
            self.find("stuck", on=True, seconds=round(now - self.moved_at), stopped=stream.stopped, run=body.run is not None, thought=body.thought is not None, effect=policy.effect is not None)
        if policy.hold_until > now + 60.5:
            self.find("a hold without end", on=True, left=policy.hold_until - now)
        still = stream.stopped and not body.doubt and policy.hold_until <= now and now - self.order_at > HELD_S and not hat and not self.p.motion.waits_for_hat
        if self._for("stopped", still and now - self.moved_at > HELD_S, now) > HELD_S:
            self.find("still long after a stop", on=True, hold=round(policy.hold_until - now, 1), spoken=policy.spoken_hold, fault=body.fault)
        if self._for("doubt", body.doubt is not None, now) > DOUBT_S:
            self.find("a doubt without end", on=True)
        ends = getattr(body.run, "deadline", None) or self.since.get("sweep", now) + 90.  # a look around has none
        if self._for("sweep", body.run is not None and not hasattr(body.run, "deadline"), now) > 90 or body.run is not None and now > ends + 2.:
            self.find("a performance without end", on=True, step=body.run.cue.step.summary if body.run.cue else None, late=round(now - ends))
        if policy.effect is not None and now > policy.effect.expires_at + 2.:
            self.find("a request without end", on=True, value=str(policy.effect.value), late=round(now - policy.effect.expires_at), movement=policy.precise_request and policy.precise_request.get("movement"))
        quiet = policy.hold_until > now and now - self.moved_at < .1 and policy.precise_request is None and not hat
        if self._for("held", policy.hold_until > now and policy.precise_request is None, now) > 1.2 and quiet and fresh and not self.p.motion.embodied_gaze():
            self.find("moves though she is held", on=True, spoken=policy.spoken_hold)

    def _mood(self, now, at):
        mind = self.p.mind
        feel = mind.judge.read.watcher.feel
        t = now - mind.began
        for name, left in (("hurt", feel.hurt_until - t), ("grief", feel.grief_until - t)):
            if left > 60:
                self.find("a feeling without end", what=name, on=True, left=round(left))
        gloomy = at["skill"] in GLOOMY and at["stage"] == "play" or mind.mood in ("sad", "sulky") and self.p.body.run is None
        sorry = any(now - over < 45 and act in ("bad_news", "scold", "sad", "stop", "argue", "whisper", "chat", "tease", "correction", "sorry") for over, act, _, _ in self.lines[-6:]) or now - self.order_at < 60
        if self._for("gloomy", gloomy and not sorry, now) > SULK_S:
            self.find("a sulk without end", on=True, skill=at["skill"], mood=mind.mood, seconds=round(self._for("gloomy", True, now)))

    def _gaze(self, now, at):
        p, w = self.p, self.w
        yaw = w.posed(now)[2]
        here = [(abs(s.place(now)[0] - yaw), s) for s in w.here() if abs(s.place(now)[0]) < 62 and s.place(now)[1] < 2.6]
        steady = [s for s in w.here() if now - s.way[-1][0] > 8]
        busy = p.body.run is not None or p.policy.effect is not None or p.policy.hold_until > now or p.motion.embodied_gaze() or at["skill"] in DANCES or p.eyes.fault is not None
        away = bool(here) and len(steady) == len(w.here()) and min(abs(s.place(now)[0] - yaw) for s in w.here()) > 38.
        lone = self._for("nobody", away and not busy, now)
        if lone > NOBODY_S:
            self.find("looks at nobody", on=True, seconds=round(lone), yaw=round(yaw), there=[round(s.place(now)[0]) for s in w.here()], pastime=p.mind.pastime.kind)
        face = min(here, default=(99., None), key=lambda r: r[0])
        spoken = bool(self.lines) and now - self.lines[-1][0] < 40
        if self._for("stares", face[0] < 6 and not busy and not spoken and now - self.moved_at > 5, now) > STARES_S:
            self.find("stares", on=True)
        side = 1 if yaw > 8 else -1 if yaw < -8 else self.side
        if side != self.side:
            self.side = side
            if not busy:
                self.turns.append(now)
        if len(self.turns) >= TO_AND_FRO[0] and now - self.turns[-TO_AND_FRO[0]] < TO_AND_FRO[1]:
            self.find("to and fro", people=len(here))

    def _music(self, now, at, fresh):
        p, w, body = self.p, self.w, self.p.body
        plays = at["skill"] in DANCES and at["stage"] == "play" and not body.stream.dancer.soft
        wanted = body.run is not None or now - self.order_at < 25
        song = w.song is not None and w.song.begin <= now < w.song.end and not any(a <= now - 1 and now < b for a, b in w.song.gaps)
        silent = self._for("silent", not song, now)
        if plays and not wanted and silent > SILENT_S and not any(s.dances for s in w.here()):
            began = self._for("dances alone", True, now)
            if began > .5:
                self.find("dances without music" if w.hum_at(now - 3) is None else "dances to a machine", on=True, silent=round(silent, 1), beat=body.beat is not None, music=body.music, real=p.sounds is not None)
        else:
            self.since.pop("dances alone", None)
        held = p.policy.hold_until > now or p.policy.effect is not None or body.run is not None
        enough = p.mind.judge.read.watcher.enough
        idle = song and w.song.plain and now - w.song.begin > 45 and not held and not enough and not plays and not p.mind.downcast and not w.own_at(now) and p.sounds is None and now - w.song.found > 12
        if self._for("no dance", idle and at["skill"] not in MUSICAL, now) > 45 and fresh:
            self.find("does not dance", on=True, beat=body.beat is not None, sure=body.beat and round(body.beat.sure, 2), eyes=body.thought is not None)
        dances = at["skill"] in DANCES and at["stage"] == "play"
        if dances != self.danced[0]:
            if dances and now - self.danced[1] < .7 and song:
                self.bin["stumbles"] += 1  # she stops to listen whether the song goes on, and it does
                self.stumbles[round(w.song.level)] += 1
            self.danced = dances, now
        if song and dances:
            self.dance_s[round(w.song.level)] += .1
        if song and w.song.plain:
            self.bin["song"] += .1
            self.bin["danced"] += .1 * (at["skill"] in MUSICAL and at["stage"] == "play")

    def _again(self, now):
        log = self.p.mind.log.issued
        for r in reversed(log):
            key = r["t"] + self.p.mind.began, r["skill"], r["phase"]
            if self.issued and key[0] <= self.issued[-1][0]:
                break
            if r["phase"] == "start":
                self.fresh_start = key
        new = [(r["t"] + self.p.mind.began, r["skill"], r.get("note", "")) for r in log[-12:] if r["phase"] == "start" and (not self.issued or r["t"] + self.p.mind.began > self.issued[-1][0])]
        for one in new:
            self.issued.append(one)
            self.bin["starts"][one[1]] += 1
            for line in self.lines[-4:]:
                if line[3] is None and -.5 < one[0] - line[0] < 3.5:
                    line[3] = one[0] - line[0]
            same = [t for t, skill, _ in self.issued if skill == one[1] and one[0] - t < AGAIN[1]]
            if len(same) >= AGAIN[0] * (3 if one[1] in ORDINARY else 1):
                self.find("again and again", what=one[1], note=one[2], times_a_minute=len(same))

    def _senses(self, now, fresh):
        body = self.p.body
        for name, sense in zip(("ears", "eyes", "words", "mind"), body.senses, strict=True):
            if sense is not None and getattr(body, name) is None:
                self.find("a sense is gone", what=name, on=True)
        if self._for("off", body.fault is not None, now) > OFF_S and now > self.p.slow_until + 60:
            self.find("the stream stays off", on=True, why=str(body.fault))
        if self._for("dull", body.thought is None and self.p.eyes.fault is None and fresh, now) > 10:
            self.find("no judgment", on=True)

    # What only shows after hours.

    def _new_bin(self):
        return dict(begin=self.w.now, moves=0, still=0., time=0., song=0., danced=0., starts=collections.Counter(), cpu=CPU(), stumbles=0)

    def _count(self, now, row):
        b = self.bin
        if now - b["begin"] >= BIN_S:
            self._close_bin()
            b = self.bin
        b["time"] += .1
        b["still"] += .1 * (now - self.moved_at > .5)
        far = self.__dict__.setdefault("far", row)
        if abs(row - far)[[ROLL, PITCH, YAW]].max() > 7:
            self.far, before, self.far_at = row, self.far_at, now
            if now - before < 1.2:  # it goes on
                return
            b["moves"] += 1
            self.clear.append(now)
            w = self.w
            last = max([self.order_at, *(x[0] for x in self.lines[-1:]), *(n[1] for n in list(w.noises)[-1:]), *(e for _, e in w.own), w.song_over, w.gestured])
            if now - last > QUIET_S and w.song is None and w.hum_at(now) is None and not any(s.dances for s in w.here()):
                many = sum(now - t < 60 and t > last for t in self.clear)
                if many >= RESTLESS:
                    self.find("restless", times_a_minute=many, people=len(w.here()), pastime=self.p.mind.pastime.kind)

    def _close_bin(self):
        b, self.bin = self.bin, self._new_bin()
        t0 = b["begin"] - self.w.zero
        lines = [x for x in self.lines if x[2] and b["begin"] <= x[0] < b["begin"] + BIN_S]
        seen = dict(sizes(self.p))
        self.sizes.append((self.w.now - self.w.zero, seen))
        self.rows.append(dict(t=round(t0), moves=round(b["moves"] / max(.1, b["time"] / 60), 2), still=round(b["still"] / max(.1, b["time"]), 3), stumbles=b["stumbles"], song=round(b["song"]), danced=round(b["danced"]),
                              starts=dict(b["starts"]), lines=len(lines), answered=sum(x[3] is not None for x in lines), late=round(float(np.mean([x[3] for x in lines if x[3] is not None] or [0])), 2),
                              cpu=round((CPU() - b["cpu"]) / max(.1, self.w.now - b["begin"]), 4), rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, stored=sum(seen.values())))
        self.lines = self.lines[-200:] if len(self.lines) > 4000 else self.lines

    def _state(self):
        return dict(flat(self.p.body, self.w.now, "body"), **flat(self.p.policy, self.w.now, "policy"), **flat(self.p.mind, self.w.now, "mind"), **flat(self.p.motion, self.w.now, "motion"))

    def finish(self):
        self.ended = self.w.now
        for name in ("loopy", "reachy"):
            logging.getLogger(name).removeHandler(self.ears)
        if self.begun and self.w.now - self.bin["begin"] > 120:
            self._close_bin()
        self._growth()
        self._left_over()

    def _growth(self):
        """Something that has more in it every ten minutes, and never gives any of it back."""
        if len(self.sizes) < 4:
            return
        for path in self.sizes[-1][1]:
            row = [seen.get(path, 0) for _, seen in self.sizes]
            half = row[len(row) // 2:]
            if row[-1] > (2 * KEPT if ".mind.log." in path or path.startswith("mind.log.") else 420) and all(b >= a for a, b in zip(half, half[1:], strict=False)) and row[-1] - half[0] > .2 * row[-1]:
                self.find("grows", what=path, sizes=row)

    def _left_over(self):
        """What is otherwise on the second morning than on the first."""
        self.left = collections.Counter()
        for state in self.wakes[1:]:
            for path, value in state.items():
                if path in self.wakes[0] and self.wakes[0][path] != value:
                    self.left[f"{path}: {self.wakes[0][path]} -> {value}"[:160]] += 1

    def report(self):
        for f in self.finds:
            f["seconds"] = round(f.pop("until") - self.w.zero - f["t"], 1)
        w = self.w
        return dict(number=w.number, kind=w.kind, traits=[k for k, v in w.traits.items() if v], people=len(w.people), seconds=round(self.ended - w.zero), awake=round(self.awake_s), finds=self.finds, warned=dict(self.warned), rows=self.rows,
                    most={k: v for k, v in sorted(self.sizes[-1][1].items(), key=lambda kv: -kv[1])[:25] if v > 60} if self.sizes else {}, left=dict(getattr(self, "left", {})), longest=self.longest, stumbles=dict(self.stumbles), dance_s={k: round(v, 1) for k, v in self.dance_s.items()}, wakes=len(self.wakes), lines=len(self.lines), notes=len(w.notes), failures=self.p.body.total_failures, unread=self.p.mind.reader.unread)


# Looking into things.

SKIP = ("bank", "clips", "player", "hummer", "reach", "libraries", "world", "checks", "sounds", "keys", "commands", "_loop", "loop", "book", "read_pose", "calibration", "steps", "own_ears")
MINE = ("loopy.", "body_gym.", "tests.")


def sizes(root, depth=8):
    """(path, how many there are) of everything that can hold more than one, but for what is bounded by itself."""
    out, seen = {}, set()

    def go(x, path, left):
        if id(x) in seen or left < 0:
            return
        seen.add(id(x))
        if isinstance(x, (dict, list, set, collections.deque)):
            if not (isinstance(x, collections.deque) and x.maxlen):
                out[path] = max(out.get(path, 0), len(x))
            some = list(x.values())[:40] if isinstance(x, dict) else list(x)[:40]
            for y in some:
                go(y, path + "[]", left - 1)
        elif type(x).__module__.startswith(MINE):
            for name in getattr(x, "__dict__", None) or getattr(type(x), "__slots__", ()):
                if name not in SKIP and (y := getattr(x, name, None)) is not None and not callable(y):
                    go(y, f"{path}.{name}", left - 1)
    for name in ("host", "motion", "policy", "body", "mind"):
        go(getattr(root, name), name, depth)
    return out


def flat(root, now, name, depth=4):
    """{path: value} of everything plain. A moment is only told from another by whether it is long past or not."""
    out, seen = {}, set()

    def go(x, path, left):
        if isinstance(x, (bool, str)) or x is None:
            out[path] = x if not isinstance(x, str) else x[:30]
        elif isinstance(x, (int, float)):
            out[path] = "a moment before" if 900 < x < now - 5 else "now" if 900 < x < now + 100 else round(float(x), 2) if math.isfinite(x) else str(x)
        elif left <= 0 or id(x) in seen:
            return
        elif isinstance(x, (tuple, list, collections.deque)):
            out[path + "#"] = len(x)
            for i, y in enumerate(list(x)[:4]):
                go(y, f"{path}[{i}]", left - 1)
        elif isinstance(x, (dict, set)):
            out[path + "#"] = len(x)
        elif type(x).__module__.startswith(MINE):
            seen.add(id(x))
            for key in getattr(x, "__dict__", None) or getattr(type(x), "__slots__", ()):
                if key not in SKIP and not callable(y := getattr(x, key, None)):
                    go(y, f"{path}.{key}", left - 1)
    go(root, name, depth)
    return out
