"""The trained network in charge of the body, live. It sees exactly the rows that ``episodes`` writes.

It never reads the script. Requests, stops and holds stay with ``arena.Performer``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from loopy.judgment.rules import Cue, note_for
from loopy.judgment.watch import STOP_S, Body

from .arena import Performer
from .contract import HZ, MAX_TRACKS, MOTION_EVERY, Reaction
from .episodes import self_row, slots, track_rows
from .mind import NOTHING, SLOW, SOUND, SPEAKER, Decider, Runner


class Player:
    def __init__(self, weights: Path, slow=None, **decider):
        """``slow(seen_at)`` may give Gemma's newest (SLOW + 2,) row. Without it the network works alone."""
        self.net, self.slow, self.options = Runner(weights), slow, decider

    def reset(self, situation):
        self.net.reset()
        self.decider, self.body = Decider(seed=situation.seed, **self.options), Body()
        self.poses, self.heard, self.tracks, self.cues = [], [], {}, ()

    def rows(self, obs):
        """What the network is given for the newest quick view, or None before anything was heard."""
        p = obs.quick.scene
        tick = round(p.t * HZ)
        if tick < MOTION_EVERY:
            return None
        music = any(m.kind == "music" and m.quiet < STOP_S for m in p.music)
        doing, recent = self.body.at(p.t, obs.log, music)
        hear = np.concatenate(self.heard[tick - MOTION_EVERY + 1 : tick + 1])
        return hear, track_rows(p), self_row(p, self.poses[: tick + 1], doing, recent), doing

    def decide(self, obs):
        self.poses.append(np.array(obs.measured))
        self.heard.append(obs.hear)
        if obs.quick is None or (rows := self.rows(obs)) is None:
            return []
        p, (hear, tracks, me, doing) = obs.quick.scene, rows
        self.tracks.update({s.id: (p.t - s.ago, s.bearing, -s.elevation) for s in p.sights if s.ago < 0.6})
        out = self.net.step(hear, tracks, me, np.zeros(SLOW + 2, np.float32) if self.slow is None else self.slow(p.t))
        if p.held or self.body.asked:  # not even to put something down
            return []
        chosen = self.decider(out)
        if chosen["phase"] == "finish" and doing.skill != "still":
            return [(obs.quick.seen_at, Reaction("finish", doing.skill, doing.about))]
        if chosen["phase"] not in ("start", "revise") or chosen["skill"] == doing.skill and chosen["phase"] == "start":
            return []
        about, bearing = whereabouts(chosen["about"], p)
        cue = Cue(chosen["kind"], 0.0, about, bearing, sure=chosen["sure"])
        self.cues = (cue,) if chosen["sure"] > 0.6 else ()
        skill = doing.skill if chosen["phase"] == "revise" and doing.skill != "still" else chosen["skill"]
        phase = "revise" if skill == doing.skill else "start"
        return [(obs.quick.seen_at, Reaction(phase, skill, about, bearing, chosen["mood"], chosen["intensity"], chosen["tempo"], chosen["hold_s"], note=note_for(cue)))]


def whereabouts(slot, p):
    """The id and bearing behind a slot number, as ``episodes.answers`` numbered them."""
    if slot < MAX_TRACKS:
        s = slots(p)[slot]
        return s.id, s.bearing
    heard = dict([(SOUND, [*p.sounds, *p.music]), (SPEAKER, p.voices)]).get(slot, ()) if slot != NOTHING else ()
    near = min((x for x in heard if x.bearing is not None), key=lambda x: x.ago, default=None)
    return {SOUND: "sound", SPEAKER: "speaker"}.get(slot, ""), near.bearing if near else None


def controller(weights, **options):
    return Performer(Player(Path(weights), **options))
