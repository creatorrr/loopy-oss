"""Closed-loop comparison: the blind control is blind, and following is measured against what people truly did."""

from dataclasses import replace

import numpy as np
import pytest
from body_gym.v70 import compare
from body_gym.v70.arena import Trace
from body_gym.v70.contract import DELAYS, HZ, Actor, Event, Situation
from body_gym.v70.watch import RulesController

from loopy.judgment.rules import Context, Cue, react


def test_the_blind_control_picks_gestures_the_rules_would_not():
    judge = compare.shuffled().judge
    judge.rng = np.random.default_rng(0)
    answer = react(Context((Cue("wave", 0.1, "p1", 10.0),), ease=0.8))
    chosen = {judge._choose(answer).skill for _ in range(40)}
    assert len(chosen) > 15 and chosen - {r.skill for r in answer.reactions}
    assert isinstance(judge, type(RulesController().judge)) and judge.late_s == RulesController().judge.late_s == DELAYS.sound


@pytest.mark.parametrize("late,copies", [(0.8, True), (0.8, False)])
def test_following_is_measured_against_the_person(late, copies):
    s = Situation("s", "dev", "visit/goes on", 20.0, "home", "room", "at_home", 1)
    t = np.arange(0, 20, 0.08)
    them = np.stack([12 * np.sin(t * 1.9), 8 * np.sin(t * 3.1), 0 * t], axis=1)
    poses = np.zeros((1001, 9))
    now = np.arange(1001) / 50
    if copies:
        poses[:, 0], poses[:, 1] = 9 * np.sin((now - late) * 1.9) + 5, 6 * np.sin((now - late) * 3.1) - 9
    else:
        poses[:, 0], poses[:, 1] = 9 * np.sin(now * 2.7), 6 * np.sin(now * 1.1)
    found = compare.company([dict(followed=compare.followed(s, dict(p1=them), poses, lambda t: "p1"))])
    if copies:
        assert all(r > 0.95 and size == pytest.approx(0.75, abs=0.05) for r, size in found.values())
    else:
        assert all(r < 0.3 for r, _ in found.values())


@pytest.mark.parametrize("size,tilts,nods,best", [(0.8, "a", "a", 0.95), (0.001, "a", "a", 0.0), (0.8, "b", "b", 0.35), (0.8, "a", "b", 0.95)])
def test_only_what_can_be_seen_of_the_one_it_is_with_counts(size, tilts, nods, best):
    s = Situation("s", "dev", "two_visitors/x", 20.0, "home", "room", "at_home", 1)
    t = np.arange(250) * 0.08
    people = dict(a=np.stack([12 * np.sin(5 * t), 10 * np.sin(4 * t), 0 * t], 1), b=np.stack([10 * np.cos(3 * t), 14 * np.cos(6 * t), 0 * t], 1))
    poses = np.zeros((1000, 9))
    for k, who in enumerate((tilts, nods)):  # 0.8 s later
        poses[:, k] = np.interp(np.arange(1000) - 40, 4 * np.arange(250), size * people[who][:, k])
    tilt, nod = compare.company([dict(followed=compare.followed(s, people, poses, lambda t: "a"))]).values()
    assert (tilt[0] > best if best == 0.95 else tilt[0] <= best) and (nod[0] > best if best == 0.95 and nods == "a" else nod[0] <= 0.35)
    if best == 0.95:
        assert tilt[1] == pytest.approx(0.8, abs=0.1)


def nod_at(start):
    """A measured pose that dips once by ten degrees."""
    poses, u = np.zeros((500, 9)), np.arange(30) / 30
    poses[:, 4:6] = -10, 10
    poses[round(start * HZ) : round(start * HZ) + 30, 1] = 5 * (1 - np.cos(2 * np.pi * u))
    return poses


@pytest.mark.parametrize("about,admitted,moves,answered", [("P1", True, 4.5, True), ("P2", True, 4.5, False), ("P1", False, 4.5, False), ("P1", True, None, False), ("P1", True, 8.0, False)])
def test_an_answer_has_to_begin_reach_the_right_person_and_be_seen_in_time(monkeypatch, about, admitted, moves, answered):
    fine = react(Context((Cue("speech", 0.1, "p1", 10.0, detail="call"),), ease=0.8))
    monkeypatch.setattr(compare, "react", lambda x: replace(fine, reactions=[replace(fine.reactions[0], skill="nod", phase="start", onset=(0.0, 0.8))]))
    s = Situation("s", "dev", "f", 10.0, "home", "room", "at_home", 1, actors=[Actor(k, "person", "person:x", [(-1, b, 5, 1), (12, b, 5, 1)]) for k, b in (("p1", 10.0), ("p2", -30.0))],
                  events=[Event(3.0, "speech", "p1", 10.0, text="call", evident=3.4)])
    poses = nod_at(moves) if moves else nod_at(4.5)[:1].repeat(500, 0)
    issued = [dict(t=4.2, skill="nod", phase="start", about=about, bearing=10.0)]
    trace = Trace("s", poses, poses, issued=issued, admissions=[dict(t=4.2, skill="nod")] if admitted else [])
    (row,) = compare.understood(s, trace, lambda track, t: track.lower())
    assert row["understood"] and row["answered"] is answered


def test_somebody_near_who_moves_their_head_is_worth_going_along_with():
    still, tilt = np.zeros((100, 3)), np.zeros((100, 3))
    tilt[40:60, 0] = 12
    assert compare.joined(dict(p1=still, p2=np.full((100, 3), np.nan))) == []
    spans = compare.joined(dict(p1=tilt))
    assert min(a for a, _ in spans) < 3.2 < 4.8 < max(b for _, b in spans) < 9
