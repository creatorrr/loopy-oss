"""The scorecard must notice a loss at the stage where it happens, and must not call luck a regression."""

from dataclasses import replace

import numpy as np
import pytest
from body_gym.v70 import expressive as E
from body_gym.v70.contract import Reaction


def deaf(x, picks=None):
    """The rules without any idea of mood or memory."""
    from loopy.judgment import rules as R

    return R.react(R.Context(x.cues, x.doing, quiet_for=x.quiet_for, company=x.company))


def test_rules_that_ignore_mood_score_zero_on_mood(monkeypatch):
    real = E.rules()
    assert real["gestures_in_use"] > 5 and 0 <= real["same_in_every_mood"] <= 1
    monkeypatch.setattr(E, "react", deaf)
    flat = E.rules()
    assert flat["bits_from_mood"] == pytest.approx(0, abs=1e-9) and flat["same_in_every_mood"] == 1 and flat["never_varies"] == 1


def test_the_answer_changes_with_mood_and_with_what_went_before():
    now = E.rules()
    assert now["changed_by_mood_or_past"] >= 0.6 and now["same_in_every_mood"] < 0.3 and not now["never_taught"]


def test_a_change_too_small_to_see_is_no_change(monkeypatch):
    nod = Reaction("start", "nod", intensity=0.5, tempo=0.5)
    assert not E.differs(nod, replace(nod, intensity=0.6, mood="playful", weight=0.2))
    assert E.differs(nod, replace(nod, tempo=0.65)) and E.differs(nod, replace(nod, skill="tilt"))
    look = replace(nod, skill="look")
    assert not E.differs(look, replace(look, intensity=1.0))  # nobody can see how large a look is

    def jittery(x, picks=None):
        answer = deaf(x)
        answer.reactions = [replace(r, intensity=min(1, r.intensity + 0.1 * x.arousal), weight=r.weight * (1 + 0.01 * x.valence)) for r in answer.reactions]
        return answer
    monkeypatch.setattr(E, "react", jittery)
    trembling = E.rules()
    assert trembling["same_in_every_mood"] == 1 and trembling["bits_from_mood"] > 0  # which the older score falls for


def test_a_reader_cannot_tell_gestures_that_move_alike():
    rng, seeds = np.random.default_rng(0), np.tile(np.arange(8) % 4, 3)
    said = np.repeat(["nod", "tilt", "think"], 8)
    x = np.r_[rng.normal(3, 0.5, (8, 30)), rng.normal(-3, 0.5, (16, 30))]  # tilt and think are the same movement
    pairs = E._read(x, said, seeds)
    assert all(a == b for a, b in pairs if a == "nod")
    assert np.mean([a == b for a, b in pairs if a != "nod"]) < 0.8


def test_only_a_clear_loss_against_the_best_counts_as_worse():
    past = [dict(stage="movement", score=dict(gesture=g)) for g in (0.6, 0.82, 0.8)]
    verdict = lambda v: E.judge("movement", dict(gesture=v), past)[0][3]  # noqa: E731
    assert [verdict(v) for v in (0.70, 0.80, 0.90)] == ["WORSE", "same", "better"]
    fewer = [dict(stage="rules", score=dict(never_varies=0.5))]
    assert E.judge("rules", dict(never_varies=0.9), fewer)[0][3] == "WORSE"  # here less is better
    assert E.judge("rules", dict(never_varies=0.9), [])[0][3] == "first"
    small = [dict(stage="rules", score=dict(bits_from_mood=0.04))]
    assert E.judge("rules", dict(bits_from_mood=0.02), small)[0][3] == "WORSE"  # half of a small score is a loss
