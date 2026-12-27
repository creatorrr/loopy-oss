"""Carries out a System 2 ``perform`` request in the gym, step by step, as ``stream_body.StreamBody`` does in Play.

``PerformanceRun`` decides which step is active. What it waits for must have been noticed first: the
cues of the judge, Loopy's own words as they become audible, and the beat as heard.
"""

from __future__ import annotations

import math

import numpy as np

from loopy.contracts.performance import (
    EVENTS,
    LASTING,
    PerformanceRun,
    Seen,
    read_performance,
)
from loopy.motion.expression import FIELDS
from loopy.motion.motion_stream import COPIES, LOOPING, MEANT, SCRIPTS
from loopy.motion.stream_body import FREEZES, LEVEL, PACE, QUIETLY, SIZE, TURN, toward

from .contract import HZ, Reaction

UNSEEN = "someone unseen"  # perceived.py's name for a person or thing without a track
SILENCE_S = 0.8
SURE = 0.5
TAKES_S = 0.15  # until then the stream may still show an earlier clip of the same skill


class Noticer:
    """Turns what the judge perceives into the observations a waiting step can use, each once.

    What began before the request was made is not what it waits for.
    """

    def __init__(self, since):
        self.since, self.begun, self.talking, self.said, self.beat_at = since, {}, False, None, -math.inf

    def __call__(self, now, view, cues, beat):
        seen = self._beat(beat, now)
        if view is None:
            return seen
        for c in cues:
            began, last = now - c.age, self.begun.get((c.kind, c.about), -math.inf)
            if c.kind not in EVENTS or c.sure < SURE and c.kind != "speech":
                continue
            if began > max(self.since, last + 1.0) and c.age < 1.0:
                seen.append(Seen(c.kind, now, c.about))
            self.begun[c.kind, c.about] = max(began, last)
        quiet = min((v.quiet for v in view.scene.voices), default=math.inf)
        if self.talking and quiet >= SILENCE_S:
            seen.append(Seen("silence", now))
        self.talking = quiet < SILENCE_S
        # Only the latest line can still grow.
        words = " ".join(o["words"] for o in view.scene.own if o["speaking"]).split()
        seen += [Seen("word", now, w) for w in words[len(words) if self.said is None else self.said :]]
        self.said = len(words)
        return seen

    def _beat(self, beat, now):
        if beat is None:
            return []
        at = beat.at - beat.period * math.ceil((beat.at - now) / beat.period)
        if at <= self.beat_at + 0.5 * beat.period:
            return []
        self.beat_at = at
        return [Seen("beat", at)]


class Request:
    """One request on its way through the motion stream. ``step`` returns False once it is over."""

    def __init__(self, directive):
        self.at = self.asked = directive.t
        self.steps = [dict(s) for s in directive.steps]
        self.run = PerformanceRun(read_performance(dict(steps=[{k: v for k, v in s.items() if k != "who"} for s in self.steps])), self.at)
        self.cue_at, self.active, self.played, self.second, self.copied_at = None, None, False, 0.0, -math.inf
        self.wanted, self.missed, self.again = None, False, False  # what the engine has refused so far, whether nobody could see the last repetition, and whether it is due once more
        self.spots, self.about, self.bearing, self.last = {}, "", None, None
        # Only a request that names somebody has to wait for the next view to say who that is.
        self.named = not any(s.get("who") or s.get("target") in ("person", "object") for s in self.steps)
        self.notice = Noticer(directive.t)

    def look(self, scene):
        """Names in a request are the script's. The latest view says which tracks they are now."""
        if scene.orders is not None and scene.orders.kind == "perform" and abs(scene.t - scene.orders.ago - self.at) < 0.05:
            self.steps, self.named = scene.orders.steps, True

    def step(self, obs, stream, scene, tracks, cues, beat) -> bool:
        seen = self.notice(obs.now, obs.quick, cues, beat)
        if not self.named:  # the next view will say who is meant
            return True
        now, speed = obs.now, 0.0 if self.last is None else abs(obs.command - self.last)[:4].max() * HZ
        self.last = obs.command.copy()
        rep = self._rep(now, stream, speed)
        seen = [s for s in seen if self._theirs(s)] + ([Seen("rep", now, step=self.cue_at[0])] if rep else [])
        cue = self.run.advance(now, seen)
        if cue is None:  # its last pose stays until the performer lets go of it. A dance neither goes on nor wakes when a freeze that covers it ends
            if self.run.outcome == "finished":
                stream.react(now, Reaction("finish", stream.status(now)["skill"]))
            return False
        if (cue.index, cue.phase, cue.since) != self.cue_at:
            self.cue_at = cue.index, cue.phase, cue.since
            self._enter(cue, obs, stream, scene, tracks)
        elif self.again or rep and cue.step.skill not in LOOPING:
            self.again = False
            self._ask(cue, obs, stream, scene, tracks)
        return True

    def _theirs(self, s):
        """A step that waits for one person is not set off by another."""
        at = self.cue_at[0] if self.cue_at else 0
        wanted = {self.steps[i].get("who", "") for i in (at, min(at + 1, len(self.steps) - 1))} - {"", UNSEEN}
        return s.kind in ("word", "beat", "silence") or not wanted or s.text in wanted

    def _enter(self, cue, obs, stream, scene, tracks):
        if cue.phase == "hold":
            stream.hold(obs.now, FIELDS)
        elif cue.phase == "move":
            self.missed = self.again = False
            self._ask(cue, obs, stream, scene, tracks)
            obs.log.admit(cue.step.skill)
            obs.log.label(cue.step.skill, self.bearing, "asked to")
        elif self.active is not None and self.active.skill in LASTING - FREEZES:
            stream.react(obs.now, Reaction("finish", self.active.skill))  # a dance does not go on while it waits

    def _ask(self, cue, obs, stream, scene, tracks):
        stream.release()
        step = self.active = cue.step
        self.asked, self.played, self.second, self.wanted = obs.now, False, 0.0, None
        if step.skill in FREEZES:
            stream.hold(obs.now, FIELDS)
            return
        side = step.name if step.target == "direction" else ""
        self.about, self.bearing = ("", None) if side and step.skill in MEANT else self._aim(cue, obs, scene, tracks)
        self.wanted = Reaction("start", step.skill, self.about, None, "calm", SIZE[step.size], PACE[step.speed]), side
        self._begin(obs.now, stream)

    def _begin(self, now, stream):
        """No dance begins right after the beat has gone, so it is asked for again until it may."""
        reaction, side = self.wanted
        if stream.react(now, reaction, asked=side):
            self.wanted, self.asked = None, now

    def _rep(self, now, stream, speed):
        """Whether the repetition being played has just finished. As in Play, one that nobody could see is due once more."""
        if self.active is None or self.cue_at is None or self.cue_at[1] != "move" or self.active.skill in FREEZES:
            return False
        if self.wanted is not None:
            self._begin(now, stream)
            return False
        if now - self.asked < TAKES_S:
            return False
        at = stream.status(now)
        playing = at["skill"] == self.active.skill and at["stage"] == "play"
        if stream.queued is not None and not playing:
            return False  # it waits for room
        again = playing and self.played and at["second"] < self.second - 0.2
        self.second = at["second"] if playing else self.second
        over = self.played and not playing or not self.played and at["stage"] == "rest" and now - self.asked > 0.6
        self.played = playing or self.played
        if over and self.active.skill in SCRIPTS:
            over = not stream.script and speed < 5
        if self.active.skill in COPIES and stream.mirror.shown > max(self.copied_at, self.cue_at[2]):  # going along with them was the copy
            self.copied_at, self.played, self.asked = stream.mirror.shown, False, now
            return True
        if over and not self.played and self.active.skill in COPIES:  # it goes on waiting for somebody to do something, and that is no repetition
            self.asked, self.again = now, self.active.skill not in LOOPING
            return False
        if over:
            unseen = self.active.skill not in QUIETLY and stream.bank.clips(self.active.skill) and not (self.played and stream.seen(self.active.skill))
            self.played, self.asked = False, now
            self.missed = self.again = bool(unseen and not self.missed)
        return again or over and not self.again

    # Where a step points

    def _aim(self, cue, obs, scene, tracks):
        """(track id or spot, bearing) or ("", None) to leave the gaze where it is."""
        step, pose, turn = cue.step, obs.command, TURN[cue.step.size]
        if step.target == "direction":
            if step.name == "ahead":
                return self._spot(0.0, LEVEL, obs.now)
            return self._spot(*toward(step.name, float(pose[2]), float(pose[1]), turn), obs.now)
        if step.target in ("person", "object"):
            name = self.steps[cue.index].get("name", "")
            return (name, tracks[name][1]) if name in tracks else ("", None)
        people = [] if scene is None else [s for s in scene.sights if s.kind == "person"]
        near = min(people, key=lambda s: (s.ago > 1, s.distance), default=None)
        if step.target == "away":  # to whichever side leaves everybody else out of it too
            yaw = near.bearing if near else pose[2]
            ways = [float(np.clip(yaw + turn, -48, 48)) for turn in (-40.0, 40.0)]
            crowd = [s.bearing for s in people] or [yaw]
            return self._spot(max(ways, key=lambda way: min(abs(way - at) for at in crowd)), -5.0, obs.now)
        heard = {"speaker": scene.voices, "sound": scene.sounds}.get(step.target, ()) if scene else ()
        last = min((h for h in heard if h.bearing is not None), key=lambda h: h.ago, default=None)
        if step.target == "speaker" and last is not None and last.near in tracks:
            return last.near, tracks[last.near][1]
        if last is not None:
            return self._spot(last.bearing, LEVEL, obs.now)
        return (near.id, near.bearing) if step.target == "speaker" and near else ("", None)

    def _spot(self, yaw, pitch, now):
        """A fixed place as a track, since a bearing alone cannot say how high to look."""
        name = f"spot{len(self.spots) + 1}"
        yaw = float(np.clip(yaw, -48, 48))
        self.spots[name] = now, yaw, float(pitch)
        return name, yaw


__all__ = ["Request"]
