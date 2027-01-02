"""Who is who, whom Loopy is with, and what its body is busy with, as both the gym and Play need to know them."""

from __future__ import annotations

import math

from loopy.judgment.facts import HALF_VIEW
from loopy.judgment.reaction import MUSICAL, Reaction
from loopy.perception.watching import FORGET_S, apart, one_to_one

TENDER = ("tender", "sad")
SOMEBODY_S = 1.  # who has been seen for less than this may have been nobody, and is nobody to turn to while she is with somebody else
THERE_S = 1.2  # somebody last seen no longer ago than this is still there. The newest picture is .43 s old, and faces are missed for a while
ENDLESS = 60.  # seconds left of a dance, which goes on until something ends it
KEEPS, INVITES, PARTS = "keeping company with you", "inviting you to copy me", "no longer moving with you"  # what System 2 hears
RIDES = "rolling along with you"


class Names(dict):
    """{track: name}: one name for each person or thing, however often a tracker loses them and begins a new track.

    A new track is somebody known if they were lost before it began and it is about where they were. Whoever has not been
    there for ``FORGET_S`` of looking at that place, or not been seen for ``AWAY_S`` while Loopy looked elsewhere, is gone:
    the next one there is new, and their visit begins with that track. Everything that asks who somebody is asks this.
    """

    AWAY_S = 40.  # longer than a sulk with its back to them
    MISSED_S = .8  # a tracker overlooks somebody this long without anything being the matter
    AWAIT_S, WIDER = 20., .5  # whoever Loopy waits for is known again for longer, and from twice as far off
    EDGE_DEG = 12.  # so near the edge of the picture a face is often cut off or not found, and whoever sits there has not gone
    GONE_S = 2.  # and nobody else can have taken their place in less time than this

    def __init__(self):
        super().__init__()
        self.t, self.last = 0., {}  # and name: [when last seen, the sighting, seconds of looking there in vain]
        self.awaited, self.faces, self.doubts = "", {}, {}  # who that is, {face that has been met: name}, and how often a face contradicted a name
        self.said, self.joined = {}, []  # {name: what somebody has said they are called}, and (name, old name) of each acquaintance found again
        self.numbers, self.guesses = {}, {}  # {name: the number whose clothes they wear}, and {track: how that person was last seen} where only the place says who it is

    def look(self, t, sights, yaw):
        """Take in one view, with the head turned to ``yaw``."""
        gap, self.t = t - self.t, t
        for s in sights:
            if s.id in self:
                self._seen(s)
        self.last = {name: row for name, row in self.last.items() if t - row[0] < self.AWAY_S}
        for row in self.last.values():
            if t - row[0] > self.MISSED_S and abs(row[1].bearing - yaw) < HALF_VIEW - self.EDGE_DEG:
                row[2] += gap
        new = {s.id: s for s in sights if s.id not in self}
        self.update(one_to_one(((apart(_place(row[1]), _place(s)) * (self.WIDER if self._awaits(name) else 1),), name, s.id)
                               for s in new.values() for name, row in self.last.items() if self._may_be(row, s, self._awaits(name))))
        for s in new.values():
            if t - s.known - (row := self.last.get(self.setdefault(s.id, s.id), [t]))[0] > self.GONE_S:
                self.guesses[s.id] = [*row]
            self._seen(s)
        return self

    def dressed(self, track, number):
        """Whose clothes they wear, by the number that ``perception.keepsake`` gives everybody. Whoever sits down where somebody else has
        sat, and is dressed otherwise, is not that person."""
        name, row = self.get(track), self.guesses.pop(track, None)
        if name is not None and row and self.numbers.get(name, number) != number:
            self.last[f"{track}'"], self.last[name] = self.last.get(name, row), row
            name = self[track] = f"{track}'"
        if name is not None:
            self.numbers[name] = number

    def vain(self, name):
        """For how long Loopy has looked where they were and not found them."""
        return self.last[name][2] if name in self.last else 0.

    def recognise(self, track, face):
        """The face on this track has been met, so whoever it is keeps the name they had, however they have moved about since. What only
        one look says against everything else is not believed yet."""
        name, mine = self.get(track), self.faces.get(face)
        other = next((f for f, n in self.faces.items() if n == name and f != face), None)
        if name is None or mine == name or mine is None and other is None:
            self.faces.setdefault(face, name) if name else None
            self.doubts.pop(track, None)
            return
        here = mine in self.last and self.last[mine][0] > self.t - self.MISSED_S  # under another track
        self.doubts[track] = self.doubts.get(track, 0) + 1
        if (here or other) and self.doubts[track] < 2:
            return
        del self.doubts[track]
        row = self.last.pop(name, None)
        if here:  # they have changed places while nobody saw it
            swap = {name: mine, mine: name}
            self.update({t: swap.get(n, n) for t, n in self.items()})
            self.last[name] = self.last.pop(mine)
        elif mine is not None and other is None:
            return self.join(name, mine, row)
        else:  # taken for somebody else who had been about here
            self.faces[face] = self[track] = mine = mine or f"{track}'"
        if row is not None:
            self.last[mine] = row

    def call(self, track, word):
        """Somebody has said what they are called. The last word counts, and only one person goes by it: whoever did before and is not to
        be seen now was them."""
        name = self.get(track)
        old = next((n for n, w in self.said.items() if w == word and n != name), None)
        if name is None:
            return
        if old:
            del self.said[old]
            if not (name in self.faces.values() or old in self.last and self.last[old][0] > self.t - self.MISSED_S):
                self.join(name, old)
                name = old
        self.said[name] = word

    def join(self, name, old, row=None):
        """Whoever was taken for somebody new is an old acquaintance."""
        self.joined.append((name, old))
        self.update({t: old for t, n in self.items() if n == name})
        if row := row or self.last.pop(name, None):
            self.last[old] = row

    def somebody(self, s):
        """Whether they have been seen for long enough, now or before, to be no mistake of the eyes."""
        return s.known > SOMEBODY_S or self.get(s.id, s.id) != s.id

    def called(self, name):
        """What this person is called, or "" when nobody has met them."""
        return self.said.get(name) or next((face for face, n in self.faces.items() if n == name), "")

    def goes_by(self, word):
        """Who is called that, whether they are here or not, or ""."""
        return self.faces.get(word) or next((name for name, w in self.said.items() if w == word), "") if word else ""

    def nameless(self):
        """Nobody is called anything any more, until it is told again."""
        self.faces, self.said = {}, {}

    def _awaits(self, name):
        return name == self.awaited and not self.called(name)  # somebody who has been met will be recognised

    def _may_be(self, row, s, awaited=False):
        at, old, vain = row
        return (old.kind, old.name) == (s.kind, s.name) and at < self.t - max(s.known, s.ago) - .02 and vain < (self.AWAIT_S if awaited else FORGET_S)

    def _seen(self, s):
        at, row = self.t - s.ago, self.last.get(self[s.id])
        if row is None or at > row[0] + .03:  # ages are rounded, so an old sighting may seem a little newer
            self.last[self[s.id]] = [at, s, 0.]


def _place(s):
    return s.bearing, s.elevation, s.distance


class Diary:
    """Writes down what is playing and how long it would still take, as known at each moment."""

    def __init__(self):
        self.playing, self.since, self.epoch, self.told = "still", 0., 0, 0

    def __call__(self, log, stream, now, about, asked, *, began=0.):
        """``now`` is the stream's clock and ``began`` its reading when the log's clock stood at zero."""
        s = stream.status(now)
        skill = "still" if s["stage"] == "rest" else s["skill"]
        if skill != self.playing:
            self.playing, self.since = skill, now
        left = 0. if skill == "still" else ENDLESS if skill in MUSICAL else .5
        if s["stage"] == "play" and skill not in MUSICAL:
            known = stream.bank.by_id.get(s["clip"])  # a copy of what somebody did is in no bank
            left = max(0., (known.seconds if known else s["seconds"]) - s["second"]) / max(s["rate"], .5)
        led = stream.mirror.led
        copied = led.taken_at - began if led and led.taken_at is not None else None
        halted, self.epoch = stream.epoch != self.epoch, stream.epoch
        ride = stream.mirror.ride
        new, self.told = ride.told - self.told if ride.told >= self.told else ride.told, ride.told  # a new stream counts from nothing
        log.play(skill, about if left else "", now - self.since, left, asked, copied, halted, tuple(ride.news)[-new:] if new else (), ride.rolls(now))


def first_look(partner, mood="calm"):
    """Awake, let go, interrupted or seeing again, it turns to whoever is there before anything else."""
    return Reaction("start", "look", partner, None if partner else 0., mood)


def glance(spot):
    """There and back, to people on a screen. Nobody follows them, and they take her from nobody."""
    return Reaction("start", "glance", spot, None, "delighted", .5, .5)


class Along:
    """What System 2 should hear of a body that goes along with somebody: once as it begins, once as it ends, each invitation, and each ride on a chair."""

    BEGINS, ENDS = .45, .15  # of how well it follows them, which looks back over eight seconds
    MOVED_S = 3.  # and only a movement of theirs begins it, not the jitter of a camera
    PAUSE_S = 2.5  # a glance elsewhere does not end it, and a new beginning so soon is the same company
    IDEA_S = 2.4  # an invitation takes this long

    def __init__(self):
        self.keeps, self.led, self.last, self.rode, self.rides = False, None, -math.inf, -math.inf, False

    def __call__(self, mirror, now):
        """(skill, note) when there is news, or None."""
        with_them = mirror.who and mirror.strength > 0
        if with_them and mirror.led and mirror.led.at != self.led:
            self.led = mirror.led.at
            return mirror.led.kind, INVITES
        glides = [n.at for n in mirror.ride.news if n.what == "glide" and n.who == mirror.who and n.at > self.rode]
        self.rides = bool(with_them) and mirror.ride.rolls(now) == mirror.who and (self.rides or bool(glides))
        if with_them and glides:
            self.rode = glides[-1]
            return "copy_head", RIDES
        before, moved = self.keeps, mirror.partner is not None and now - mirror.partner.active_at < self.MOVED_S
        if with_them and mirror.coupling.following > (self.ENDS if before else self.BEGINS) and (before or moved and now - self.last > 2 * self.PAUSE_S):
            self.keeps, self.last = True, now
        elif now - self.last > self.PAUSE_S:
            self.keeps = False
        return None if self.keeps == before else ("copy_head", KEEPS) if self.keeps else ("still", PARTS)

    def goes_on(self, now):
        return self.keeps or self.rides or self.led is not None and now - self.led < self.IDEA_S


class Company:
    """Whoever it is with by its judgment (``whom.Whom``) or who last spoke, then whoever it looks at, then the nearest. Never somebody
    who looks elsewhere or is busy with something else, unless it has been asked to stay with them."""

    AT_EASE = .65
    SPOKE_S, NEAR_M = 8., 2.4  # who spoke this lately is who Loopy is with, and nobody farther away than this

    def __init__(self):
        self.who = self.about = ""

    def partner(self, scene, names, whom=None):
        """The track of whoever it is now. ``who`` keeps their name from ``Names``, so a new track is no new company."""
        there = {names.get(s.id, s.id): s for s in sorted(scene.sights, key=lambda s: -s.ago) if s.kind == "person" and s.ago < THERE_S}
        if whom and whom.chosen:
            self.who = whom.chosen if whom.chosen in there else ""
            return there[self.who].id if self.who else ""
        busy, before = whom.busy if whom else (), {self.who, whom.who if whom else ""} - {""}
        near = {name: s for name, s in there.items() if s.distance < self.NEAR_M and s.moves.get("facing", 1) >= .5 and name not in busy and (not before or name in before or names.somebody(s))}
        spoke = [whom.who] if whom else [names.get(v.near, v.near) for v in sorted(scene.voices, key=lambda v: v.quiet) if v.quiet < self.SPOKE_S]
        lately = [*spoke, self.who, names.get(self.about, self.about)]
        self.who = next((w for w in lately if w in near), min(near, key=lambda k: near[k].distance, default=""))
        return near[self.who].id if self.who else ""

    def at_ease(self, share, mood):
        """Whether it may try things of its own."""
        return share >= self.AT_EASE and mood not in TENDER
