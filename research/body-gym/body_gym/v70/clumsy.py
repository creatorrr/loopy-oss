"""The rules with human error, so training data also shows what to do after a slow, missed or wrong start.

When the rules act at once, "start now" is right for a single 80 ms row and every later row says "carry
on". A student that hesitates for one row would then be somewhere it was never shown. Labels are always
recomputed from what the body really did, so mistakes here are never taught, only their remedies.

    python -m body_gym.v70.episodes OUT --controller body_gym.v70.clumsy:controller
"""

from __future__ import annotations

from dataclasses import replace

from loopy.judgment.rules import RESTING

from .arena import Performer
from .contract import DETERMINISTIC, SKILLS
from .watch import Told

LATE, MISSED, WRONG = 0.3, 0.12, 0.1  # share of starts
LATE_S = (0.1, 0.9)
ANY = sorted(set(SKILLS) - DETERMINISTIC - RESTING)


class Clumsy(Told):
    def reset(self, situation):
        super().reset(situation)
        self.waiting = []

    def decide(self, obs):
        out = [x for x in self.waiting if x[0] <= obs.now]
        self.waiting = [x for x in self.waiting if x[0] > obs.now]
        out = [(seen, r) for _, seen, r in out]
        for seen, r in super().decide(obs):
            luck = self.rng.random() if r.phase == "start" else 1.0
            if luck < MISSED:
                continue
            if luck < MISSED + WRONG:
                r = replace(r, skill=str(self.rng.choice(ANY)))
            elif luck < MISSED + WRONG + LATE:
                self.waiting.append((obs.now + self.rng.uniform(*LATE_S), seen, r))
                continue
            out.append((seen, r))
        return out


def controller():
    return Performer(Clumsy())
