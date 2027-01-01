"""Her judgment alone among scenes wilder than any evening, which says where it breaks.

    python -m body_gym.v70.dream_wild BOOK.json --many 300 --workers 8     # half an hour each

``dream`` lives whole evenings at five times real time. This is the part of her that decides, without a body, at about fifty times. An error in it
leaves her dull until the next wake, and the last two came up in this only after 2 and after 34 hours. Every scene has its own mixture,
with some things missing altogether: where everything goes on at once half of the rules never come up.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import traceback
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

from loopy.contracts.performance import Step
from loopy.judgment.facts import Heard, Orders, Perceived, Sight, Tune, Voice
from loopy.judgment.log import Log
from loopy.judgment.watch import FAMILY, Judge
from loopy.motion import reach
from loopy.perception.curios import Spot

TICK, LINE_S, WORD_S, VIEW_DEG = .08, 12., .3, 34.
PER_MINUTE = dict(people=3., lines=8., own=5., sounds=5., song=.8, orders=3., held=1., noticed=6.)
NOTICED = ("pet", "show_object", "point", "reach", "approach", "arrive", "look_away", "conduct", "dance", "clap", "laugh", "wave", "drop_object", "ride")
SOUNDS = (*FAMILY, "a sudden loud noise", "a sound", "applause", "laughter")
SIGNS = ("nodding", "shaking their head", "swaying", "head tilted to the left of the picture", "head tilted to the right of the picture", "coming closer", "moving away", "moving left",
         "moving right", "a hand at the head", "a raised hand", "a raised hand moving side to side, 3 turns", "both hands moving together and apart", "a hand moving in front")
SKILLS = ("nod", "tilt", "laugh", "groove", "freeze", "hold", "look", "sway", "bounce", "daydream", "take_bow", "copy_head")
SPOTS = tuple(Spot(f"spot{i}", bearing, -8., .6, colour, 0.) for i, (bearing, colour) in enumerate(((-30., "red"), (4., "green"), (33., "blue"))))


class Wild:
    """What there is to see and hear, a tick at a time. ``rows`` are the written lines of ``dream_book``."""

    def __init__(self, seed, rows):
        self.rng = r = random.Random(seed)
        self.said, self.hers = ([row for row in rows if row["who"] == who] for who in ("room", "loopy"))
        busy = r.choice((.2, 1., 1., 3.))
        self.rate = {k: v * busy * r.choice((0., 0., .3, 1., 3.)) for k, v in PER_MINUTE.items()}
        self.ghostly = r.random() < .4  # every face is one that was never there
        self.eyes = r.random() < .5  # whether anybody can tell what their eyes do
        self.spots = SPOTS if r.random() < .7 else ()
        self.serial, self.held_until, self.song, self.orders = 0, -1., None, None
        self.people, self.lines, self.own, self.sounds, self.noticed, self.acts = [], [], [], [], {}, {}

    def _now(self, what):
        return self.rng.random() < self.rate[what] * TICK / 60

    def _name(self, kind):
        self.serial += 1
        return f"{kind}{self.serial}"

    def __call__(self, t, yaw):
        self._people(t, yaw)
        self._words(t)
        self._sounds(t)
        r = self.rng
        if self._now("orders"):
            kind = r.choice(("perform", "hold", "stop", "move", "dance", "state"))
            self.orders = Orders(kind, r.choice(self.said)["text"], [Step(skill=r.choice(SKILLS)) for _ in range(r.randint(0, 3))], t)
        if self._now("held"):
            self.held_until = t + r.choice((r.uniform(.1, 2), r.uniform(2, 20)))
        if self._now("noticed"):
            self.noticed[r.choice(NOTICED)] = t + r.uniform(.1, 5), r.uniform(.5, 1)
        self.noticed = {k: v for k, v in self.noticed.items() if v[0] > t}
        orders = replace(self.orders, ago=round(t - self.orders.ago, 2)) if self.orders and t - self.orders.ago < 60 else None
        fresh = max([0., *(x["at"] for x in (*self.lines, *self.own, *self.sounds))])
        return Perceived(round(t, 3), "at_home", (.4, .5, .6), (yaw, 0.), [self._sight(q, t) for q in self.people], [self._heard(s, t) for s in self.sounds], [self._voice(v, t) for v in self.lines],
                         self._music(t), [self._hers(o, t) for o in self.own], orders, t < self.held_until, round(t - fresh, 2), noticed={k: sure for k, (_, sure) in self.noticed.items()},
                         spots=self.spots, light=.5 if self.spots else None, window=(40., 10.) if self.spots else None)

    def meaning(self, begun, now, own):
        """What the line reader says of the line that began then, once it has had time for it."""
        act = next((act for at, act in self.acts.items() if abs(at - begun) < .06), "")
        return (act, begun + .8, .9) if act and now > begun + .8 else ("", 0., 0.)

    def _people(self, t, yaw):
        r = self.rng
        if self._now("people") and len(self.people) < 5:
            stays = r.uniform(.1, 1.4) if self.ghostly else r.choice((r.uniform(.1, 1.4), r.uniform(1, 20), r.expovariate(1 / 90)))
            self.people.append(dict(id=self._name("p"), kind="person" if r.random() < .93 else "thing", bearing=yaw + r.uniform(-33, 33), pace=0., born=t, until=t + stays, seen=t,
                                    distance=r.uniform(.3, 4), faces=r.random() < .6, signs=[], signs_until=0.))
        for q in list(self.people):
            q["bearing"] += q["pace"] * TICK
            if r.random() < .01:
                q["pace"] = r.choice((0., 0., r.uniform(-25, 25)))
            if r.random() < .006:
                q["faces"] = not q["faces"]
            if r.random() < .01:
                q["signs"], q["signs_until"] = r.sample(SIGNS, r.randint(1, 2)), t + r.uniform(.1, 5)
            if t < q["until"] and abs(q["bearing"] - yaw) < VIEW_DEG and r.random() > .02:
                q["seen"] = t
            if t - q["seen"] > r.choice((8, 30)):
                self.people.remove(q)
            elif r.random() < .0006 and t < q["until"]:  # the track breaks
                q["id"], q["born"] = self._name("p"), t

    def _words(self, t):
        r = self.rng
        if self._now("lines"):
            who, row = r.choice(self.people) if self.people and r.random() < .7 else None, r.choice(self.said)
            bearing = None if r.random() < .2 else who["bearing"] if who else r.uniform(-180, 180)
            self.lines.append(dict(id=self._name("v"), words=row["text"].split(), at=t, over=t + WORD_S * len(row["text"].split()), who=who, bearing=bearing, voice=r.choice(("", "S1", "S2")),
                                   name=r.choice(("", "", "Ada", "Bruno", None))))
            self.acts[t] = row["act"]
        if self._now("own"):
            row = r.choice(self.hers)
            self.own.append(dict(words=row["text"].split(), at=t, over=t + r.uniform(.4, 9), cut=r.random() < .15))
            self.acts[t] = row["act"]
        self.lines, self.own = ([x for x in rows if t - x["over"] < LINE_S] for rows in (self.lines, self.own))
        self.acts = {at: act for at, act in self.acts.items() if t - at < 60}

    def _sounds(self, t):
        r = self.rng
        if self._now("sounds"):
            self.sounds.append(dict(what=r.choice(SOUNDS), at=t, over=t + r.expovariate(.7), sure=r.uniform(.2, 1), bearing=r.choice((None, r.uniform(-180, 180))),
                                    loud=r.choice(("very loud", "loud", "ordinary", "quiet")), before=r.choice((0, 0, 1, 5)), known=r.random() < .3))
        self.sounds = [s for s in self.sounds if t - s["at"] < 15]
        if self.song is None and self._now("song"):
            self.song = dict(kind=r.choice(("music", "music", "music", "tapping")), at=t, over=t + r.choice((r.uniform(1, 8), r.uniform(10, 200))), bearing=r.choice((None, r.uniform(-90, 90))),
                             bpm=r.choice((None, r.uniform(50, 190))), dropped=None, waltz=r.random() < .1)
        if s := self.song:
            s["dropped"] = t if r.random() < .002 else s["dropped"]
            s["bpm"] = r.choice((None, r.uniform(50, 190))) if r.random() < .004 else s["bpm"]
            self.song = s if t - s["over"] < 6 else None

    def _sight(self, q, t):
        r, signs = self.rng, q["signs"] if t < q["signs_until"] else []
        moves = dict(facing=float(q["faces"]), aside=r.uniform(0, 8) if q["faces"] else r.uniform(8, 40), roll=r.uniform(-15, 15), nods=2. * ("nodding" in signs), growth=1.4 if "coming closer" in signs else 1.)
        if self.eyes:
            moves["contact"] = r.uniform(.1, 1) if q["faces"] else 0.
        if any("raised hand" in s for s in signs):
            moves |= dict(raised=1.2, swings=3. if any("side to side" in s for s in signs) else 0.)
        if "a hand moving in front" in signs:
            moves["reach"] = .8
        ago = round(t - q["seen"], 2)
        return Sight(q["id"], q["kind"], "person" if q["kind"] == "person" else "cup", q["bearing"], 8., q["distance"], "middle" if ago < .7 else "out of view", round(t - q["born"], 2), ago, .9,
                     "medium", list(signs), moves)

    def _voice(self, v, t):
        quiet, near = round(max(0., t - v["over"]), 2), v["who"]["id"] if v["who"] in self.people else ""
        words = " ".join(v["words"][:max(1, int((t - v["at"]) / WORD_S))])
        return Voice(v["id"], words, round(t - v["at"], 2), quiet, v["bearing"], near, "", False, voice=v["voice"], silent=quiet, name=v["name"] if t - v["at"] > 1.3 else "", ears=v["bearing"])

    def _hers(self, o, t):
        speaking = t < o["over"]
        words = o["words"][:max(1, int((t - o["at"]) / WORD_S))] if speaking else o["words"]
        return dict(words=" ".join(words), whole=" ".join(o["words"]), closing="", ago=round(t - o["at"], 2), speaking=speaking, ended=0. if speaking else round(t - o["over"], 2), cut=o["cut"] and not speaking)

    def _heard(self, s, t):
        ago = round(t - s["at"], 2)
        return Heard(ago, s["what"] if ago > .6 else "a sound", s["sure"], "", s["bearing"], s["loud"], t < s["over"], s["before"], ago if s["known"] and s["what"] in ("laughter", "applause") else None)

    def _music(self, t):
        if (s := self.song) is None:
            return []
        return [Tune(s["kind"], round(t - s["at"], 2), t < s["over"], round(max(0., t - s["over"]), 2), s["bearing"], s["bpm"], 5 * (s["kind"] == "tapping"),
                     None if s["dropped"] is None else round(t - s["dropped"], 2), s["waltz"])]


def live(seed, rows, seconds=1800.):
    """(seconds she lived, how many acts she began, what broke or None). Her body does everything it is told."""
    reach.use_model("refined")
    scene, judge, log, yaw = Wild(seed, rows), Judge(), Log(), 0.
    judge.reset(SimpleNamespace(persona="at_home", modes=(.4, .5, .6), seed=seed), scene.meaning)
    for k in range(int(seconds / TICK)):
        t = log.now = round(k * TICK, 3)
        try:
            decided = judge.decide(SimpleNamespace(quick=SimpleNamespace(seen_at=t, scene=scene(t, yaw)), log=log))
        except Exception as exc:
            where = traceback.extract_tb(exc.__traceback__)
            return t, len(log.issued), f"{type(exc).__name__}: {str(exc)[:90]} at " + " < ".join(f"{f.name}:{f.lineno}" for f in reversed(where[-4:]))
        for _, r in decided:
            log.issue(r, t)
            log.admit(r.skill)
            at = judge.tracks.get(r.about)
            if r.skill != "glance":  # which comes back
                yaw = max(-60., min(60., at[1] if at and r.phase == "start" else r.bearing if r.bearing is not None else yaw))
    return seconds, len(log.issued), None


def _one(job):
    seed, rows, seconds = job
    return seed, *live(seed, rows, seconds)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("book", type=Path)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--many", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seconds", type=float, default=1800.)
    a = p.parse_args()
    rows, hours, acts, broken = json.loads(a.book.read_text())["rows"], 0., 0, collections.Counter()
    with get_context("spawn").Pool(a.workers) as pool:
        for i, (seed, seconds, began, broke) in enumerate(pool.imap_unordered(_one, [(s, rows, a.seconds) for s in range(a.first, a.first + a.many)]), 1):
            hours, acts = hours + seconds / 3600, acts + began
            if broke:
                broken[broke] += 1
                if broken[broke] == 1:
                    print(f"scene {seed} at {seconds:.0f} s, after {hours:.0f} hours: {broke}", flush=True)
            if i % 50 == 0:
                print(f"{i} scenes, {hours:.0f} hours, {acts} acts, broke off {broken.total()} times", flush=True)
    print(f"{hours:.0f} hours, {acts} acts, " + (", ".join(f"{n} times {what}" for what, n in broken.most_common()) or "and it never broke"))
    sys.exit(bool(broken))


if __name__ == "__main__":
    main()
