"""Controllers without judgment, on the real engine and perception, that any trained model has to beat.

Each makes one fixed gesture toward every new thing it perceives and never asks the rules anything.
"""

from __future__ import annotations

from .arena import Performer
from .contract import Reaction


class Fixed:
    """``skills`` are all announced at once. Only the last one plays."""

    def __init__(self, *skills):
        self.skills = skills

    def reset(self, situation):
        self.tracks, self.cues, self.known = {}, (), set()

    def decide(self, obs):
        if obs.quick is None:
            return []
        p = obs.quick.scene
        self.tracks.update({s.id: (p.t - s.ago, s.bearing, -s.elevation) for s in p.sights if s.ago < 0.6})
        fresh = [x for x in news(p) if x[0] not in self.known]
        self.known |= {x[0] for x in fresh}
        if not fresh or p.t < 0.5 or p.held:
            return []
        _, about, bearing = fresh[0]
        return [(obs.quick.seen_at, Reaction("start", s, about, bearing, "curious", 0.6, 0.5)) for s in self.skills]


def news(p):
    """(identity, who or what, bearing) of everything there is to notice."""
    out = [(("sound", round(p.t - h.ago, 1)), "sound", h.bearing) for h in p.sounds]
    out += [((kind, round(p.t - v.ago, 1)), v.near or "speaker", v.bearing) for v in p.voices for kind in ("voice", "end")[: 1 + bool(v.quiet)]]
    out += [(("music", round(p.t - m.ago)), "sound", m.bearing) for m in p.music]
    out += [((s.id, sign.split(",")[0]), s.id, s.bearing) for s in p.sights for sign in ("here", *s.signs)]
    return [x for x in out if x[2] is not None]


def always_look():
    return Performer(Fixed("look"))


def always_inspect():
    return Performer(Fixed("inspect"))


def names_many():
    return Performer(Fixed("perk_up", "tilt", "greet", "giggle", "listen", "look"))
