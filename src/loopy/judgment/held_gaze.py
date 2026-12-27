"""What Loopy does while somebody goes on looking into her eyes (T1, T12). ``rules.eye_contact`` has the moment in which it begins.

    held = HeldGaze(pastime, seed)
    idea = held(p, x, acts)      the next small thing, as ``pastime.Idea``, or None to keep still and look back

She looks back and is otherwise still, because stillness is what being seen feels like from the outside. But whoever only stares is a
statue. So now and then both ears sink slowly and come up again, as a cat shuts its eyes at somebody it likes, or her head goes over a
little, and after a good while it becomes too much: she looks aside, shyly, and comes back. All of it waits while anybody speaks, and while
they move their head to see whether she goes along.
"""

from __future__ import annotations

import math
import random

from loopy.judgment.pastime import Idea, _r

BLINKS_S, TILTS_S, SHIES_S = (3.0, 9.0), (8.0, 18.0), (15.0, 28.0)  # from one to the next, or from when it began
ASIDE_DEG, LOW_DEG = (13.0, 20.0), (-9.0, -4.0)  # where a shy look goes: a little to one side and down
APART_S = (4.0, 8.0)  # from the beginning of one of them to the next, and the first of these from the last word of anybody
STRAYS_S = 4.0  # eyes that stray from hers for less than this, as they do while people talk, or that a stalled picture hides, have never left her
TAKEN_S = 1.5  # what the body has not begun by then is dropped


class HeldGaze:
    def __init__(self, pastime, seed=0):
        self.pastime, self.rng = pastime, random.Random(f"gaze {seed}")
        self.due, self.offered, self.number = None, None, 0  # {what: when}, and (idea, what, since when)
        self.met_at = -math.inf  # when she last saw them look
        self.free_at, self.side, self.high = 0.0, 1, 0.0  # when the next may begin, the side of the last shy look, and how high their face is

    def __call__(self, p, x, acts):
        t = p.t
        low = x.sorrow or x.hurt or x.held
        if low or t - self.met_at > STRAYS_S:
            self.due = None
        if low or not x.met:
            self.offered = None
            return None
        self.met_at = t
        if self.due is None:
            self.due = {what: t + self.rng.uniform(*span) for what, span in SPANS.items()}
        self.high = next((s.elevation for s in p.sights if s.id == x.company[0]), self.high) if x.company else self.high
        if self.offered:
            idea, what, since = self.offered
            taken = acts and acts[-1].t >= since - 0.01 and acts[-1].skill == idea.option.skill
            if not taken and t - since < TAKEN_S:
                return idea
            self.offered, self.free_at = None, t + self.rng.uniform(*APART_S)
            self.due[what] = t + self.rng.uniform(*SPANS[what])
        if x.speaking or x.hush or x.spoken_to or x.dance or x.moving or x.together:  # that has her attention, and shows it. She goes along with a head
            self.free_at = max(self.free_at, t + APART_S[0])
        ready = [what for what, at in self.due.items() if t >= max(at, self.free_at)]
        if not ready or x.doing.left > 0 and x.doing.skill != "still":
            return None
        what = min(ready, key=self.due.get)
        self.number += 1
        self.offered = Idea(-self.number, getattr(self, "_" + what)(t, x), True), what, t
        return self.offered[0]

    def _blink(self, t, x):
        return _r("ear_flick", "delighted", self.rng.uniform(0.6, 0.85), self.rng.uniform(0.3, 0.6), 1.1)  # the hold is for the ears to come up again

    def _tilt(self, t, x):
        return _r("tilt", "delighted", self.rng.uniform(0.25, 0.45), 0.25, self.rng.uniform(1.5, 3.0), x.company)

    def _shy(self, t, x):
        self.side = -self.side
        there = x.company[1] + self.side * self.rng.uniform(*ASIDE_DEG)
        return _r("look", "shy", 0.4, 0.4, self.rng.uniform(0.5, 1.1), self.pastime._place("aside", there, self.high + self.rng.uniform(*LOW_DEG), t))


SPANS = dict(blink=BLINKS_S, tilt=TILTS_S, shy=SHIES_S)
