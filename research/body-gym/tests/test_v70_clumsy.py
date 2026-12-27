"""Mistakes happen as often as stated, late starts still arrive, and stops are untouched."""

from types import SimpleNamespace

import numpy as np
from body_gym.v70 import clumsy
from body_gym.v70.contract import Reaction
from body_gym.v70.watch import Told

from loopy.judgment.watch import Judge


def test_starts_are_missed_mistaken_or_late_and_the_rest_pass(monkeypatch):
    monkeypatch.setattr(Told, "reset", lambda self, s: setattr(self, "rng", np.random.default_rng(1)))
    monkeypatch.setattr(Judge, "decide", lambda self, obs: [(obs.now, Reaction("start", "tilt"))] if obs.ask else [])
    judge = clumsy.Clumsy()
    judge.reset(None)
    asked, got = 2000, []
    for i in range(asked):
        got += [(i, r) for _, r in judge.decide(SimpleNamespace(now=10.0 * i, ask=True))]
        got += [(i, r) for _, r in judge.decide(SimpleNamespace(now=10.0 * i + 5, ask=False))]
    assert len(got) / asked == np.clip(len(got) / asked, 1 - clumsy.MISSED - 0.03, 1 - clumsy.MISSED + 0.03)
    wrong = np.mean([r.skill != "tilt" for _, r in got])
    assert 0.07 < wrong < 0.15 and not judge.waiting


def test_endings_and_corrections_are_never_delayed(monkeypatch):
    monkeypatch.setattr(Told, "reset", lambda self, s: setattr(self, "rng", np.random.default_rng(1)))
    monkeypatch.setattr(Judge, "decide", lambda self, obs: [(obs.now, Reaction("finish", "tilt"))])
    judge = clumsy.Clumsy()
    judge.reset(None)
    assert all(len(judge.decide(SimpleNamespace(now=float(i)))) == 1 for i in range(200))
