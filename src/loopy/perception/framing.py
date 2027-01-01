"""Where she has to look so that everybody who is there is in her picture.

    crowd = about(keepsake, now, gaze)          a ``One`` for each: whoever she sees, and whoever she knows to be just beside her picture
    view = fit(crowd, first, reach)             a ``Framing``: where to look, who is in then, and for whom there is no room
    holds(one, yaw, pitch)                      whether somebody is wholly in a picture that is taken from there

Places are those of the room, in degrees, positive to her left. Nobody is recognised here. Whoever wants to be forgotten is never looked for,
and there is no picture with their place in it.
"""

from __future__ import annotations

import math
from typing import NamedTuple

from loopy.perception.keepsake import AGAIN, ALIKE, HERE_S, differ
from loopy.perception.views import HFOV

WIDE, HIGH = 66., 40.  # degrees of a picture that can be counted on. It has a few more, and the head stops a degree or two beside where it was sent
EDGE_DEG = 1.  # a face is not to touch the rim of that
SHOWS_DEG = HFOV / 2 - 6.  # so far beside the middle a face is sure to be seen, so whoever is not seen there has gone
GUESS_DEG = 8.  # a voice is put at the rim of what she saw just then, and since then she has turned a little
LATELY_S = 40.  # and whoever was farther aside so lately is there still
HEARD_DEG, LEVEL = 7., -9.  # half of the room for somebody who was only heard, and how high their face will be
SAME_DEG = 15.  # a voice from so near to a face is theirs. Out of her view the microphones are farther off, so there it is whoever was seen on that side


class One(NamedTuple):
    yaw: float
    pitch: float
    half: float  # degrees from the middle of their face to where they end, with some room
    seen: bool = True  # now
    name: str = ""
    shy: bool = False  # nobody is to have a picture of them


class Framing(NamedTuple):
    yaw: float
    pitch: float
    within: tuple = ()
    without: tuple = ()


def about(keepsake, now, gaze, heard=(), glimpsed=(), busy=(), asker=None):
    """Everybody who is there, as far as anybody knows. ``heard`` has (when, where, name) of voices whose faces were not to be seen, and ``glimpsed`` (where, name) of
    people whom the live eyes see, who know somebody by a shoulder at the rim of the picture, too. ``busy`` has (where, name) of those out of view who are on the telephone,
    and nobody calls them. ``asker`` is where whoever wants the picture is, who is there also while nothing sees them."""
    here, beside = [], []
    for p in keepsake.people:
        one = One(p.yaw, p.pitch, EDGE_DEG + min(12., max(2., (p.box[2] - p.box[0]) * HFOV / 2)), True, p.name, p.unkept)
        if now - p.seen < HERE_S:
            here += [(p, one)] if p.sightings >= AGAIN or p.unkept else []
        elif (p.met or p.unkept) and now - p.seen < LATELY_S and abs(p.yaw - gaze) > SHOWS_DEG:
            beside.append((p, one._replace(seen=False)))
    # Whoever has only changed their seat is not there twice.
    beside = [(p, one) for p, one in beside if p.unkept or not any(q.born > p.seen and differ(p.wears, q.wears) < ALIKE or p.name and p.name == q.name for q, _ in here)]
    glimpsed = [(yaw, name) for yaw, name in glimpsed if abs(yaw - gaze) < SHOWS_DEG or not any(name == other if name and other else abs(yaw - there) < SAME_DEG for there, other in busy)]
    for yaw, name in busy:
        same = [(p, one) for p, one in beside if not p.unkept and (one.name == name if name and one.name else (one.yaw > gaze) == (yaw > gaze))]
        beside = [row for row in beside if row not in same or row is not min(same, key=lambda s: (s[1].name != name, abs(s[1].yaw - yaw)))]
    out = [one for _, one in here + beside]
    out += [One(float(yaw), LEVEL, HEARD_DEG, True, name) for yaw, name in glimpsed if not any(abs(o.yaw - yaw) < SAME_DEG or name and name == o.name and o.seen for o in out)]
    for at, yaw, name in heard:
        known = any(abs(o.yaw - yaw) < SAME_DEG or name and name == o.name or not o.seen and (o.yaw > gaze) == (yaw > gaze) for o in out)
        if now - at < LATELY_S and abs(yaw - gaze) > SHOWS_DEG - GUESS_DEG and not known:
            out.append(One(float(yaw), LEVEL, HEARD_DEG, False, name))
    if asker is not None and not any(abs(o.yaw - asker) < SAME_DEG or not o.seen and abs(asker - gaze) > SHOWS_DEG and (o.yaw > gaze) == (asker > gaze) for o in out):
        out.append(One(float(asker), LEVEL, HEARD_DEG, False))
    return out


def holds(one, yaw, pitch, give=0.):
    """``give`` is by how much it may be less, where turning once more would gain nothing."""
    return abs(one.yaw - yaw) + one.half <= WIDE / 2 + give and abs(one.pitch - pitch) <= HIGH / 2 - EDGE_DEG + give


def fit(crowd, first=None, reach=lambda yaw, pitch: (yaw, pitch)):
    """As many of them as fit beside ``first``, who is in whatever happens, or None if nobody can be in without somebody who doesn't want to be. Of two
    ways for as many she takes the one with those whom she sees, and then the one where they sit closer together. If the others are all on one side they get
    the room there that is left over, so that they are in as soon as they have moved closer. If somebody stands beside a child, and they don't fit in
    upright, ``first`` is in and the other one is not."""
    wanted, best, tall = [o for o in crowd if not o.shy], None, HIGH / 2 - EDGE_DEG
    for left in (o.yaw + o.half for o in wanted):
        chosen = [o for o in wanted if o.yaw + o.half <= left + 1e-6 and o.yaw - o.half >= left - WIDE]
        if not chosen or first is not None and first not in chosen:
            continue
        right = min(o.yaw - o.half for o in chosen)
        pitches, sides = [o.pitch for o in chosen], {o.yaw > left for o in wanted if o not in chosen}
        aim = (left + right) / 2 if len(sides) != 1 else right + WIDE / 2 if sides == {True} else left - WIDE / 2
        height, apart = (min(pitches) + max(pitches)) / 2, max(pitches) - min(pitches) > 2 * tall
        if apart and first is not None:
            height = max(first.pitch - tall, min(first.pitch + tall, height))
        yaw, pitch = reach(aim, height)
        within = tuple(o for o in wanted if holds(o, yaw, pitch, .01) or o in chosen and abs(yaw - aim) < .5 and (not apart or o == first))
        if any(o.shy and abs(o.yaw - yaw) < HFOV / 2 + o.half for o in crowd):
            continue
        worth = len(within), sum(o.seen for o in within), right - left
        if best is None or worth > best[0]:
            best = worth, Framing(yaw, pitch, within, tuple(o for o in wanted if o not in within))
    return best and best[1]


def side(one, yaw, pitch=None):
    """On which side of the picture somebody is, from hers, or whether they are only too high up or too low for it."""
    if pitch is not None and abs(one.yaw - yaw) + one.half <= WIDE / 2 + EDGE_DEG:
        return "too high up" if one.pitch < pitch else "too far down"
    return "to your left" if math.copysign(1., one.yaw - yaw) > 0 else "to your right"
