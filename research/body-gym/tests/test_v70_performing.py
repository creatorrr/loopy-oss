"""Requests of System 2 in the gym are carried out as Play carries them out."""

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from body_gym.v70.arena import Performer, run
from body_gym.v70.perceived import Perception
from body_gym.v70.performing import Request
from body_gym.v70.situation import Directive, steps_of
from test_v70_watch import Blind, scene

from loopy.motion.motion_stream import Beat, MotionStream


class Quiet:
    """Asks for nothing of its own, and hears two beats a second except in ``gaps``."""

    def __init__(self, *gaps):
        self.gaps, self.beat = gaps, None

    def reset(self, situation):
        pass

    def decide(self, obs):
        self.beat = None if any(a <= obs.now < b for a, b in self.gaps) else Beat(math.ceil(obs.now * 2 + 1e-6) / 2, 0.5)
        return []


def carried_out(steps, seconds, judge=None):
    """The trace of a scene in which this is asked, as (when, steps)."""
    asked = replace(scene(seconds=seconds), directives=[Directive(at, text, steps_of(text)) for at, text in steps])
    see = Perception(asked, Blind(asked))
    return run(asked, Performer(judge or Quiet()), perceive=lambda _, t, poses: see.at(t, poses))


@pytest.mark.parametrize("last", ["freeze for=1", "hold for=1"])
def test_a_dance_does_not_wake_when_the_freeze_after_it_ends(last):
    trace = carried_out([(0.5, f"groove for=2 | {last}")], 9.0)
    assert np.ptp(trace.poses[60:120, :4], axis=0).max() > 5  # it danced
    after = trace.poses[300:, :4]  # and long after that it does not dance again: it only lets go of the pose, and that goes one way
    assert (abs(np.diff(after, axis=0)).sum(axis=0) - np.ptp(after, axis=0)).max() < 1


@pytest.mark.parametrize("gap", [0.2, 0.8, 1.3])
def test_a_dance_asked_for_while_the_beat_is_gone_begins_as_soon_as_it_may(gap):
    trace = carried_out([(0.5, "sway for=9"), (3.0, "groove for=3")], 6.5, Quiet((3.02 - gap, 3.1)))
    assert {d["skill"] for d in trace.doing if 3.3 < d["t"] < 5.5} == {"groove"}


def test_a_repetition_that_nobody_could_see_is_made_once_more_and_one_that_waits_for_room_is_none(monkeypatch):
    done, react, seen = [], MotionStream.react, MotionStream.seen
    monkeypatch.setattr(MotionStream, "react", lambda self, now, r, **k: (r.skill == "nod" and r.phase == "start" and done.append(now)) or react(self, now, r, **k))
    for blind, tries in ((0, 2), (1, 3), (9, 4)):
        done.clear()
        monkeypatch.setattr(MotionStream, "seen", lambda self, skill, blind=blind: len(done) > blind and seen(self, skill))
        carried_out([(0.5, "nod x2")], 14.0)
        assert len(done) == tries
    request = Request(Directive(0.0, "nod", steps_of("nod")))
    request.active, request.cue_at, request.asked = request.run.plan.steps[0], (0, "move", 0.0), 0.0
    waiting = SimpleNamespace(status=lambda now: dict(skill="look", stage="rest", second=0.0), queued=object(), script=())
    assert not request._rep(0.7, waiting, 0.0)
