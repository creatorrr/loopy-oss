"""What Loopy is up to while nobody needs it (T7, T12: idle is its favourite activity, not standby).

    pastime = Pastime(seed)
    idea = pastime(p, x, acts)    asked at every look of the judgment, with what was perceived, the ``rules.Context`` and what the body did.
                                  The next thing to do now, or None to keep still. ``rules.quiet`` plays it
    pastime.tracks                where the places are that it looks at, for the gaze
    pastime.fetched               (who, bearing) of somebody who has begun to speak, or has looked up and found it dreaming: it comes back to them
    pastime.missed                seconds for which nobody had been there before whoever has just come in
    pastime.account(t)            what it has been up to, for the voice model. Changes seldom
    pastime.lately(t)             the same with when and where each was, for a voice model that has forgotten
    pastime.remark                (when, why) of a moment in which it might say something small by itself. There is hardly ever one

It drifts between a daydream, a visit to something in the room, a walk round it with its eyes, the light in the window, its own ears, a soft
look at whoever is there and a nap, and between them it rests, for a while that is never the same, and nothing moves. Each is a short row of
beats that belong together, and what it did lately decides what comes next: no place twice in a row, no more than ``MOST_MOVES`` clear
movements a minute, and the more there were lately the longer it rests. It looks at real things (``perception.curios``, or a thing that the
tracks know), first at what is new or was moved, tires of what it has seen and has a few favourites. Anything that happens ends it at once.

Beside somebody who is busy it has a life of its own, turned into the room, with them in the corner of its eye. To look at somebody and wait
is to ask for something. So it does that in one way only, ``_show``: it has found something new, looks from there to them and back, and if
nobody comes it goes on by itself.

A toy would be a ``Thing`` that it is fond of from the start and does not tire of. Nothing else here would have to change.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field, replace
from typing import NamedTuple

from loopy.judgment.facts import regards
from loopy.judgment.rules import (
    AWAY,
    GLAD_S,
    RESTING,
    SHY,
    WITH_S,
    Option,
    clatter,
    pull,
)

DOES = frozenset({"daydream", "glance", "relief", "giggle", "doze", "wake_start", "check_in", "yawn", "sneeze", "hiccup", "ear_flick", "look", "tilt", "peek", "inspect", "lean_in", "doubt",
                  "perk_up", "wiggle"})
MOST_MOVES, MINUTE_S = 4, 60.0  # clear movements it makes by itself in so long: enough for one walk, and then it sits
REST_S, UNEVEN, RESTS_S = (32.0, 22.0), 0.6, (12.0, 150.0)  # nothing moves for about so long between two pastimes, beside somebody and alone, by how much that differs, and at least and at most
MANY, LATELY_S = 10, 600.0  # for so many movements in the last minutes it rests twice as long as for none
SLOW = (0.0, 0.06)  # the tempo of a look that has all the time in the world
STAYS, LONGEST_S = 0.6, 20.0  # odds that it rests as it is, with its head still tilted at the thing, and the most a pose is held
POSES = frozenset({"inspect", "tilt", "lean_in", "peek", "daydream"})  # those in which one can rest. Nobody likes to be stared at, so no look at a person is one
SOON_S = (2.0, 6.0)  # and before the first, once it is left alone
UNDISTURBED_S = 4.0  # after the last thing that happened with nobody there. Somebody who has just moved to it gets ``WITH_S``
TALKED_S = 20.0  # and so long after the last word of anybody, its own and requests included. A voice is company, whether it can be seen or not
TAKEN_S = 3.0  # an idea that the body has not taken by then is dropped
REACH_DEG, UP_DEG, DOWN_DEG = 66.0, 20.0, 32.0  # what it can turn its eyes to, or nearly
FAR_YAW, NEAR_YAW, LOW_DEG = 58.0, 1.4, -1.0  # how far aside head and body get together, and by how much less for every degree that it looks lower than this
HEIGHTS = ((9.0, 16.0), (-3.0, 5.0), (-10.0, -5.0))  # on a walk it looks high, level and low
TIRES_S, WEARY = 300.0, 0.25  # one visit leaves so much of the interest, and it comes back in about this time
NEWS_S = 240.0  # what is new or was moved stays so for this long, or until it has been looked at
MOVED_DEG = 5.0
BESIDE_DEG = 8.0  # what is this near to something it has just looked at has been seen with it
FAR_DEG = 11.0  # the next place is at least this far from the last one
STARES_DEG = 15.0  # and from somebody's face, who would feel stared at
PAST_DEG = 20.0  # a daydream goes past them by more than this
CORNER_DEG = 31.0  # and by no more than this, or their face would leave its view, and a wave or a nod would go unseen
RESTS_DEG = (21.0, 26.0)  # beside somebody it rests turned this far from them. Any farther and the eyes begin to miss them
ASIDE, LIFTED = (18.0, 48.0), (11.0, 17.0)  # degrees aside and up that the eyes drift off to
WALKS_S, LIGHT_S, EARS_S, NAPS_S = 90.0, 600.0, 420.0, 1200.0  # so long after the last one it is in the mood for another
CHECKS_S, WORKS = (60.0, 140.0), 3.0  # between two looks at whoever is there, and so many times as long when they are busy
THERE_S = 180.0  # somebody it has not seen for so long, because it looked elsewhere, is taken to be there still
MET_S = 1.5  # but whoever was seen for less than this may have been nobody. The eyes take a lamp or a cushion for a face now and then
SLIPS_S = 10.0  # eyes that come back within this time have only strayed
BLIND_S = 2.0  # the eyes may miss somebody for so long who has not moved
SEES_DEG, GONE_S = 20.0, 3.0  # and whoever is not to be seen for so long, though it looks their way, has gone
WORKING_S, FOUND_OUT_S = 4.0, 0.6  # who has looked elsewhere for so long and then at it for so long wants something, or has caught it dreaming
BACK_S = 1.0  # by then it has turned to whoever fetched it
LETS_GO_S = 3.0  # so long after they have gone back to what they were doing it turns aside, or its eyes would go up and down with their face
LONELY_S = 420.0  # and then thinks of them now and again
GAZES_S = (35.0, 60.0)  # nobody looks into a silent face for longer than this. Then it looks at something else for a moment, whether they nod at it or not
# It asks somebody to come and see no more than once in so long, only who has had time for it before and since the last time in vain, and
# so long after the last word of anybody and the last sound of typing or the like.
SHOWS_S, HUSH_S, HANDS_S = 900.0, 60.0, 20.0
ASKS_S = 12.0  # and so long after it they still come because of that
# With ``aloud`` it can be heard. It sneezes, hiccups or whistles when it is in the mood again after so long, and may, and how likely that is beside the rest.
ODD_S, ODD, WHISTLES_S, WHISTLES = 1200.0, 0.7, 1500.0, 0.6
# And it clears its throat only for somebody beside it who has not looked at it for so long, nor has anybody said a word for so long. How likely that is, then.
UNSEEN_S, UNHEARD_S, COUGHS = 600.0, 240.0, 1.0
TELLS_S = 150.0  # between two accounts for System 2 at least
# It says something by itself only to somebody who has just looked up at it for so long, after so long without a word from anybody, and seldom.
LOOKED_UP_S, HUSHED_S, REMARKS_S = 1.5, 180.0, 480.0


@dataclass
class Thing:
    """Something it can be curious about, and how it has got on with it."""

    id: str
    bearing: float
    elevation: float
    pull: float  # 0 to 1: how much it stands out in the room
    what: str  # "something orange", or its name if anybody knows it
    news: float = -math.inf  # when it was new or moved
    seen: float = 0.0
    visits: list = field(default_factory=list)  # when
    fond: float = 0.0  # 0 to 1.5: how much it likes to come back


class Beat(NamedTuple):
    option: Option
    after: float = 0.0  # stillness before it
    clear: bool = True  # whether it counts as a movement that anybody would notice across the room
    likes: Thing | None = None  # what it is pleased with, once it has shown that
    sees: Thing | None = None  # what it comes past on a walk
    noise: str = ""  # and what is to be heard with it, if its skill does not say that (``sound.body_sounds``)


class Idea(NamedTuple):
    number: int  # so that it is decided once
    option: Option
    brief: bool = False  # a look aside in the middle of company, and back


@dataclass
class Did:
    kind: str
    at: float
    what: str = ""
    times: int = 1


def _r(skill, mood, size, tempo, hold=0.0, at=("", None)):
    return Option(skill, 1.0, mood, round(size, 2), round(tempo, 2), round(hold, 1), (0.0, TAKEN_S), at=at, why=("pastime",))


def _apart(thing, bearing, elevation):
    return math.hypot(bearing - thing.bearing, elevation - thing.elevation)


def side(bearing):
    return "in front of you" if abs(bearing) < 12 else f"{'a little' if abs(bearing) < 35 else 'far'} to your {'left' if bearing > 0 else 'right'}"


class Pastime:
    carried = False  # whether somebody has it in their hands. That is company enough

    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.things, self.tracks, self.serial = {}, {}, 0
        self.plan, self.kind, self.about, self.visited = deque(), "", None, None  # beats still to come, of which pastime, the thing that it is about, and the last one
        self.offered, self.number, self.act = None, 0, None  # (idea, beat, since when), and what the body did of it last, a ``watch.Act``
        self.rest_until, self.rest, self.disturbed_at, self.ended_at = 0.0, 0.0, 0.0, 0.0
        self.free = self.begun = False  # whether nobody needs it, and whether the body has begun with this pastime
        self.moves, self.places, self.dreamt = deque(maxlen=40), deque(maxlen=4), deque(maxlen=2)  # when it moved, where to, and where to in its dreams
        self.did, self.lately_did = deque(maxlen=24), deque(maxlen=2)  # for the voice, and the kinds of the last two
        self.there = frozenset()  # the spots that the finder has now
        self.somebody, self.checked_at, self.check_in = None, 0.0, 0.0  # (id, bearing, when last seen)
        self.gone, self.missing_since = False, None  # whether it has looked for them in vain, and since when it does
        self.elsewhere_since, self.up_since, self.heeded = None, None, False  # since when they look elsewhere or up at it, and whether that has had its answer
        self.gazing_since, self.gaze = None, GAZES_S[0]  # since when it looks into a silent face, and for how long this time
        self.talked_at, self.fetched, self.fetched_at, self.busy_until = 0.0, None, -math.inf, -math.inf  # the last: when what it began itself will be over
        self.missed, self.back_at = 0.0, -math.inf
        self.round = {-1: -math.inf, 1: -math.inf}  # when it last had a look at what is on either side
        self.noise, self.light = None, None  # (when, bearing) of the last odd noise
        self.told, self.told_at, self.told_kind = "", 0.0, ""
        self.remark, self.remarked_at = None, 0.0
        self.window, self.last = None, {}  # where the light comes in, and when each kind of pastime last began
        self.met_at = self.shown_at = self.sound_at = -math.inf  # when they last had time for it, when it last asked them to come and see, and the last sound of any kind
        self.left_at = None  # since when they are busy again
        self.looked_from = self.looked_at = -math.inf  # when they began to look into its eyes, now and then at least, and when they did last
        self.showing = self.wished = None  # what it would like them to see, and the same once it has asked them to
        self.aloud, self.coughed_at = None, -math.inf  # whoever knows whether a noise may be made now, if there are any, and when it last cleared its throat

    # What it knows.

    def __call__(self, p, x, acts):
        self._learn(p, x)
        self._watch_them(p, x)
        self.left_at = (self.left_at or p.t) if x.busy else None
        alone = self._undisturbed(p, x)
        if not alone and not self._needs_a_look_aside(p, x):
            self._drop(p.t)
            return None
        if not self.free:
            soon = self.rng.uniform(*SOON_S) if alone or not x.busy else 0.0
            self.free, self.ended_at, self.rest_until = True, p.t, max(self.rest_until, p.t + soon)
        if self.offered:
            idea, beat, since = self.offered
            if acts and acts[-1].t >= since - 0.01 and acts[-1].skill == idea.option.skill:
                self._taken(p.t, beat, acts[-1])
            elif p.t - since < TAKEN_S:
                return idea
            else:  # there was no room for it, or somebody else had the body
                self._drop(p.t)
        if x.doing.skill not in RESTING and x.doing.left > 0:
            self.ended_at = p.t
            return None
        if not self.plan:
            if self.kind:
                self.kind, self.about, self.showing, self.rest_until = "", None, None, p.t + self.rest
            them = self._them(p.t)
            left = self._left(p.t)
            if alone and (x.busy or not x.company) and them and abs(x.facing - them[1]) > CORNER_DEG + BESIDE_DEG / 2 and p.t - self.ended_at > UNDISTURBED_S:  # something has turned it far away from them
                self.kind, self.begun = "back", True
                self.plan.append(self._corner(p.t, x.facing, them[1]))
            elif alone and left < 1 or p.t < self.rest_until and not (alone and p.t - self.ended_at > SOON_S[1] and self._anything_new(p.t)):
                return None
            elif alone:
                self._think(p, x)
            else:
                self._look_aside(p.t, x)
            while self.kind not in ("aside", "back", "show") and sum(beat.clear for beat in self.plan) > left:  # it is content with less, and does not tear apart what belongs together
                self.plan.pop()
            there = next((beat.option.at[1] for beat in reversed(self.plan) if beat.option.at[1] is not None), None)
            if there is not None and them and abs(there - them[1]) > CORNER_DEG and self.kind not in ("aside", "back"):  # it may look at anything, and then comes back to where it sees them
                self.plan.append(self._corner(p.t, there, them[1]))
            self.ended_at = p.t
        if not self.plan or p.t < self.ended_at + self.plan[0].after:
            return None
        beat, self.number = self.plan.popleft(), self.number + 1
        if not self.plan:  # and then it rests, as it is or once it has let go
            about = REST_S[not self._them(p.t)] * math.exp(self.rng.gauss(0, UNEVEN)) * (1.4 if self._sleepy(x) > 0.1 else 1.0)
            self.rest = min(RESTS_S[1], max(RESTS_S[0], about * (0.7 + 0.7 * sum(p.t - t < LATELY_S for t in self.moves) / MANY)))
            if beat.option.skill in POSES and self.kind != "company" and self.rng.random() < STAYS:
                held = min(LONGEST_S, beat.option.hold + self.rest)
                beat, self.rest = beat._replace(option=beat.option._replace(hold=round(held, 1))), max(1.0, beat.option.hold + self.rest - held)
        self.offered = Idea(self.number, beat.option, self.kind == "aside"), beat, p.t
        return self.offered[0]

    def _left(self, t):
        """How many more clear movements this minute has room for."""
        return MOST_MOVES - sum(t - at < MINUTE_S for at in self.moves)

    def _taken(self, t, beat, act):
        """The body has begun it. Only now has it been done, and may be told of."""
        self.offered, self.busy_until, self.act = None, act.end, act
        if beat.clear:
            self.moves.append(t)
        if beat.likes:
            beat.likes.fond = min(1.5, beat.likes.fond + 0.5)
        if beat.sees:
            beat.sees.visits = [*beat.sees.visits[-5:], t]
        if self.showing and act.about == self.somebody[0]:
            self.shown_at, self.wished = t, self.showing
        if beat.noise == "ahem":
            self.coughed_at = t
        if self.begun:
            return
        self.begun, thing = True, self.about
        self.last[self.kind] = t
        if self.kind != "aside":
            self.lately_did.append(self.kind)
        if thing:
            thing.visits, self.visited = [*thing.visits[-5:], t], thing
        what = f"{thing.what}, {side(thing.bearing)}" if thing else ""
        if self.did and (self.did[-1].kind, self.did[-1].what) == (self.kind, what):
            self.did[-1].at, self.did[-1].times = t, self.did[-1].times + 1
        else:
            self.did.append(Did(self.kind, t, what))

    def _drop(self, t):
        """Somebody or something wants it, so whatever it was up to is over."""
        self.busy_until = -math.inf
        self.plan.clear()
        self.offered, self.kind, self.about, self.showing, self.free = None, "", None, None, False
        self.rest_until = min(self.rest_until, t)

    def _undisturbed(self, p, x):
        if any(c.sure >= 0.5 and pull(c) >= 0.12 and not clatter(c, x) for c in x.cues):  # what may be anything is no reason to look up from a thought
            self.disturbed_at = p.t
        if self._busy(x) or x.together:
            return False
        if p.t - self.looked_at < 1 and p.t - self.looked_from < GAZES_S[1]:  # nobody looks into its eyes for longer without a word
            return False
        return p.t - self.talked_at >= TALKED_S and p.t - self.disturbed_at >= UNDISTURBED_S and x.left_alone >= WITH_S

    def _busy(self, x):
        return self.carried or x.stays or x.met or x.held or x.then or x.tender or x.sorrow or x.hurt or x.speaking or x.spoken_to

    def _needs_a_look_aside(self, p, x):
        """Whether it has looked into a face for long enough. Somebody may sit there and only watch it, and nod or seem to nod now and then."""
        if self._busy(x) or p.t - self.disturbed_at < UNDISTURBED_S:
            return False
        if self.left_at is not None and p.t - self.left_at > LETS_GO_S and self.somebody and (self.kind == "aside" or abs(self.somebody[1] - x.facing) < STARES_DEG):
            return True
        if p.t - self.talked_at < GAZES_S[0]:
            return False
        return self.kind == "aside" or not x.moving and self.gazing_since is not None and p.t - self.gazing_since > self.gaze

    def _learn(self, p, x):
        """Take in who talks, and what there is to look at."""
        voice = next((v for v in p.voices if not v.quiet), None)
        self.talked_at = max([self.talked_at, *(p.t - v.quiet for v in p.voices), *(p.t - o["ended"] for o in p.own), *([p.t - p.orders.ago] if p.orders else [])])
        if p.t - self.fetched_at > BACK_S:
            self.fetched = None
        if (voice or x.speaking) and p.t < self.busy_until and self.kind != "company":  # it was somewhere else in its thoughts, and here is somebody
            there, them = voice and (voice.again if voice.bearing is None else voice.bearing), self._them(p.t)
            theirs = them and (there is None or abs(there - them[1]) < CORNER_DEG)  # though it does not see them just now
            self.fetched, self.fetched_at = x.company or (them[:2] if theirs else ("speaker" if there is not None else "", there or 0.0)), p.t
        self.sound_at = max([self.sound_at, *(p.t - s.ago for s in p.sounds)])
        self.light, self.window, self.there = p.light, p.window, frozenset(s.id for s in p.spots)
        for s in p.spots:
            self._know(s.id, s.bearing, s.elevation, s.pull, s.name or f"something {s.colour}", p.t, s.news)
        for s in p.sights:
            if s.kind != "person" and s.ago < 0.7 and s.known > 1:
                self._know(s.id, s.bearing, s.elevation, 0.5, s.name, p.t)
        self.things = {k: thing for k, thing in self.things.items() if p.t - thing.seen < 900}
        self.noise = max((h for h in ((p.t - s.ago, s.bearing) for s in p.sounds if s.bearing is not None and s.loud != "quiet")), default=self.noise)
        if abs(x.facing) > 20:
            self.round[1 if x.facing > 0 else -1] = p.t

    def _know(self, ident, bearing, elevation, pull, what, t, news=-math.inf):
        thing = self.things.get(ident)
        if thing is None:  # the finder loses a spot at times and finds it again under another name
            lost = [o for o in self.things.values() if o.id.startswith("spot") and o.id not in self.there and _apart(o, bearing, elevation) < MOVED_DEG]
            thing = min(lost, key=lambda o: _apart(o, bearing, elevation), default=None) if ident in self.there else None
            thing = self.things.pop(thing.id) if thing else Thing(ident, bearing, elevation, pull, what)
            self.things[ident], thing.id = thing, ident
        elif news == -math.inf and _apart(thing, bearing, elevation) > MOVED_DEG:
            news = t
        thing.news = max(thing.news, news)
        thing.bearing, thing.elevation, thing.pull, thing.what, thing.seen = bearing, elevation, pull, what, t

    def _watch_them(self, p, x):
        """Who is there, whether they have just come back, and whether they have found it dreaming."""
        near = next((s for s in p.sights if s.kind == "person" and s.ago < 1 and x.company and s.id == x.company[0]), None)
        if near is None:
            if self.somebody is None or p.t - self.somebody[2] > BLIND_S:
                self.elsewhere_since = self.up_since = None
            looks = self.somebody and not self.gone and abs(max(-REACH_DEG, min(REACH_DEG, self.somebody[1])) - x.facing) < SEES_DEG
            self.missing_since = (self.missing_since or p.t) if looks else None
            if looks and p.t - self.missing_since > GONE_S:
                self.gone = True
                if self.kind == "company" and self.begun:  # it wanted to see how they were getting on, and that is not what it saw
                    self.plan.clear()
                    last = self.did.pop()
                    self.did += [replace(last, times=last.times - 1)] * (last.times > 1) + [Did("miss", last.at)]
            return
        self.missing_since = None
        if abs(near.bearing - x.facing) > STARES_DEG or p.t - self.talked_at < TALKED_S:
            self.gazing_since, self.gaze = None, self.gaze if self.gazing_since is None else self.rng.uniform(*GAZES_S)
        else:
            self.gazing_since = self.gazing_since or p.t
        if self.somebody is None or p.t - self.somebody[2] > GLAD_S:
            self.missed, self.back_at = p.t - (self.somebody[2] if self.somebody else 0.0), p.t
        elif p.t - self.back_at > 6:
            self.missed = 0.0
        again = self._them(p.t) and abs(near.bearing - self.somebody[1]) < BESIDE_DEG  # the eyes lose somebody for a moment and count anew
        if near.known - near.ago < MET_S and not again:
            return
        if not self._them(p.t):
            self.checked_at, self.check_in = p.t, self.rng.uniform(*CHECKS_S)
        self.somebody, self.gone = (near.id, near.bearing, p.t), False
        if x.spoken_to:
            self.met_at = p.t
        if "facing" not in near.moves and "contact" not in near.moves:
            return
        if not regards(near.moves):
            self.elsewhere_since, self.up_since, self.heeded = self.elsewhere_since or p.t, None, False
            return
        self.up_since, contact = self.up_since or p.t, near.moves.get("contact")
        if contact:
            self.looked_from, self.looked_at = p.t if p.t - self.looked_at > SLIPS_S else self.looked_from, p.t
        # Whoever faces it all the time may be reading what stands behind it. Only who has looked up looks at it, unless their eyes say so.
        up = contact if contact is not None else p.t - self.up_since if self.elsewhere_since is not None and self.up_since - self.elsewhere_since > WORKING_S else 0.0
        if self.heeded or up < FOUND_OUT_S:
            return
        if p.t - self.fetched_at > LOOKED_UP_S and (x.doing.skill in AWAY or abs(near.bearing - x.facing) > STARES_DEG):
            self.fetched, self.fetched_at, self.disturbed_at, self.checked_at = x.company, p.t, p.t, p.t
        if up > LOOKED_UP_S:
            self.heeded, self.elsewhere_since, self.met_at = True, None, p.t
            self._perhaps_say_something(p.t, x)

    def _them(self, t):
        """Whoever is there, (id, bearing, when last seen), or None."""
        return self.somebody if self.somebody and not self.gone and t - self.somebody[2] < THERE_S else None

    def _perhaps_say_something(self, t, x):
        """Nobody at work is ever spoken to. But they have looked up, it has been quiet for long, and there is something to tell."""
        did = self.did[-1] if self.did else None
        if self.wished and t - self.shown_at < ASKS_S:  # they have come to see what it has found
            self.remark, self.remarked_at, self.wished = (t, SAYS["show"].format(f"{self.wished.what}, {side(self.wished.bearing)}")), t, None
        elif t - self.coughed_at < ASKS_S:
            self.remark, self.remarked_at, self.coughed_at = (t, SAYS["ahem"]), t, -math.inf
        elif did and did.kind in ("wonder", "dream", "nap") and t - did.at < HUSHED_S and t - max(self.talked_at, 0.0) > HUSHED_S and t - self.remarked_at > REMARKS_S and x.ease >= SHY:
            self.remark, self.remarked_at = (t, SAYS[did.kind].format(did.what)), t

    # What to do next.

    def _sleepy(self, x):
        dark = 0.0 if self.light is None else max(0.0, 0.25 - self.light)
        return max(0.0, 0.35 - x.arousal) + dark

    def _think(self, p, x):
        """Choose the next pastime. What it feels like and what there is decide the odds, and what it has just done is less likely."""
        t, sleepy = p.t, self._sleepy(x)
        thing = self._most_curious(t, x)
        there = self._them(t)
        before_them = there and x.busy and abs(there[1] - x.facing) < STARES_DEG  # what shows best from the front would be meant for them

        def due(kind, after):
            return min(1.0, (t - self.last.get(kind, -math.inf)) / after)**2
        kinds = dict(dream=1.0 + 0.6 * (1 - x.arousal),
                     wonder=0.0 if thing is None else 0.8 + 1.0 * x.exploration + (9.0 if self._news(thing, t) else 0.0),
                     walk=(1.5 + 1.0 * x.exploration) * due("walk", WALKS_S) if self._left(t) > 2 else 0.0,
                     light=0.6 * due("light", LIGHT_S) if self.window and self.light > 0.15 and not self._out_of_reach(*self.window) and not (there and abs(self.window[0] - there[1]) < PAST_DEG) else 0.0,
                     ears=0.35 * due("ears", EARS_S),
                     company=4.0 if there and t - self.checked_at > self.check_in * (WORKS if x.busy else 0.6 if x.eyes else 1.0) else 0.0,
                     nap=0.0 if before_them else 2.5 * sleepy + (0.3 if t - self.talked_at > NAPS_S / 2 else 0.0) * due("nap", NAPS_S), odd=0.0 if before_them else 0.05,
                     miss=0.25 if not there and self.somebody and t - self.somebody[2] > LONELY_S else 0.0)
        if self.aloud is not None:
            self._think_aloud(kinds, p, x, due, before_them)
        last = list(self.lately_did)
        for kind in kinds:
            kinds[kind] *= 0.02 if last == [kind, kind] else 0.25 if last[-1:] == [kind] else 0.8 if kind in last else 1.0
        kind = self.rng.choices(list(kinds), list(kinds.values()))[0]
        self.kind, self.about, self.begun = kind, thing if kind == "wonder" else None, False
        if kind == "wonder":
            self._show(thing, t) if self._would_show(thing, p, x) else self._wonder(thing, t, x)
        elif kind == "company":
            self._company(there, t, x)
        elif kind == "miss":
            self._miss(t)
        else:
            dict(dream=self._dream, walk=self._walk, light=self._watch_the_light, ears=self._play_with_its_ears, nap=self._nap, odd=self._odd, whistle=self._whistle, ahem=self._ahem)[kind](t, x)

    def _think_aloud(self, kinds, p, x, due, before_them):
        """What can be heard is worth more than a movement that nobody notices, and it has something to whistle and to cough for."""
        if not before_them and (self.aloud.may("sneeze") or self.aloud.may("hiccup")):
            kinds["odd"] = ODD * due("odd", ODD_S)
        if not before_them and self.aloud.may("whistle"):
            kinds["whistle"] = WHISTLES * due("whistle", WHISTLES_S)
        if self._wants_them(p, x) and self.aloud.may("ahem"):
            kinds["ahem"] = COUGHS

    def _place(self, name, yaw, pitch, t):
        """A place for the gaze. ``pitch`` is positive up here and down for the body."""
        self.serial += 1
        ident = f"{name}~{self.serial}"
        self.tracks = dict([*self.tracks.items()][-7:]) | {ident: (t, yaw, -pitch)}
        self.places.append(yaw)
        return ident, round(yaw, 1)

    @staticmethod
    def _aside(yaw, elevation):
        """As far to that side as head and body get together at this height."""
        far = FAR_YAW + NEAR_YAW * min(0.0, max(elevation, -10.0) - LOW_DEG)
        return max(-far, min(far, yaw))

    def _corner(self, t, here, them):
        """Turned into the room, with somebody in the corner of its eye. There it looks at nothing, and nobody feels looked at."""
        way = math.copysign(1.0, here - them)
        way = -way if abs(them + way * CORNER_DEG) > FAR_YAW else way
        at = self._place("rest", them + way * self.rng.uniform(*RESTS_DEG), self.rng.uniform(-6, 6), t)
        return Beat(_r("look", "calm", 0.15, self.rng.uniform(*SLOW), 0.0, at))

    def _dream(self, t, x):
        """The gaze lifts and drifts off to one side, the ears sink, and everything slows. Now and then something happens in there."""
        ways = [w * a for w in (-1, 1) for a in (ASIDE[0], sum(ASIDE) / 2, ASIDE[1])]
        them = self._them(t) and self.somebody[1]
        middle = (PAST_DEG + CORNER_DEG + 2) / 2
        clear = [y for y in (*ways, them - middle, them + middle) if PAST_DEG + 2.5 < abs(y - them) < CORNER_DEG and abs(y) < FAR_YAW] if them is not None else []
        clear = clear or ways  # whoever is farther aside than that cannot be kept in the corner of its eye
        fresh = [y for y in clear if abs(y - x.facing) > 15 and all(abs(y - q) > FAR_DEG for q in (*list(self.places)[-1:], *self.dreamt))]
        yaw = self.rng.choice(fresh or [max(clear, key=lambda y: min([abs(y - x.facing), *(2 * abs(y - q) for q in self.dreamt)]))]) + self.rng.uniform(-2.5, 2.5)
        self.dreamt.append(yaw)
        at = self._place("dream", yaw, self.rng.uniform(*LIFTED), t)
        deep, slow = self.rng.uniform(0.55, 0.95), self.rng.uniform(0.0, 0.12)
        self.plan.append(Beat(_r("daydream", "calm", deep, slow, self.rng.uniform(3, 11), at)))
        sleepy = self._sleepy(x)
        nods = 0.0 if x.busy else 0.35 + 3 * sleepy  # to somebody who only sees it from the side that looks like bowing
        inside = self.rng.choices(("", "sigh", "ear", "amused", "nods off"), (1.6, 1.0, 0.8, 0.5 if x.valence > 0.2 else 0.1, nods))[0]
        if inside == "sigh":
            self.plan.append(Beat(_r("relief", "calm", 0.35, 0.15, 1.0, at), 0.0, False))
        elif inside == "ear":  # one of them comes up a little, or sinks, and it dreams on
            self.plan.append(Beat(_r("daydream", "calm", 1.5 - deep if deep > 0.75 else 0.95, slow, at=at)._replace(phase="revise"), 0.0, False))
        elif inside == "amused":  # nobody will ever know by what
            self.plan.append(Beat(_r("giggle", "playful", 0.25, 0.4, at=at), 0.0, False))
        elif inside == "nods off":
            self.plan += [Beat(_r("doze", "sleepy", 0.6, 0.1, self.rng.uniform(0, 3), at), 0.0), Beat(_r("wake_start", "sleepy", 0.45, 0.4, at=at), 0.0, False)]
            if them is not None:  # did anybody see that?
                self.plan.append(Beat(_r("check_in", "shy", 0.35, 0.5, at=self.somebody[:2]), 0.5, False))

    def _nap(self, t, x):
        self.plan += [Beat(_r("yawn", "sleepy", 0.6, 0.2)), Beat(_r("doze", "sleepy", 0.8, 0.05, self.rng.uniform(6, 14)), 1.0)]

    def _odd(self, t, x):
        heard = [kind for kind in (("sneeze", "startled", 0.7), ("hiccup", "startled", 0.6)) if self.aloud is not None and self.aloud.may(kind[0])]
        skill, mood, size = self.rng.choice(heard or (("sneeze", "startled", 0.7), ("hiccup", "startled", 0.6), ("ear_flick", "calm", 0.4)))
        self.plan.append(Beat(_r(skill, mood, size, 0.6)))

    def _whistle(self, t, x):
        """It looks up and away as if nothing were the matter, and whistles."""
        self._dream(t, x)
        first = self.plan.popleft()
        self.plan.clear()
        self.plan.append(first._replace(option=first.option._replace(tempo=0.3, hold=1.5), noise="whistle"))

    def _ahem(self, t, x):
        """It looks at them and nobody looks back. So it clears its throat and waits, with both ears up, and then lets it be."""
        them = self.somebody[:2]
        self.plan += [Beat(_r("look", "curious", 0.5, 0.3, 2.5, them)), Beat(_r("perk_up", "calm", 0.6, 0.05, 3.0, them), 0.0, False, noise="ahem"),
                      Beat(_r("relief", "calm", 0.35, 0.15, 1.0, them), 0.0, False), self._corner(t, x.facing, them[1])]

    def _company(self, there, t, x):
        """One soft look, to see how they are getting on. Whoever is busy gets a glance, or they would think that it wants something."""
        self.checked_at, self.check_in = t, self.rng.uniform(*CHECKS_S)
        if x.busy:
            self.plan.append(Beat(_r("glance", "calm", 0.2, 0.2, 0.7, there[:2])))
            return
        self.places.append(there[1])
        self.plan.append(Beat(_r("look", "calm", 0.45, 0.1, self.rng.uniform(2.5, 4.5), there[:2])))
        if self.rng.random() < 0.4:
            self.plan.append(Beat(_r("tilt", "calm", 0.35, 0.15, 1.5, there[:2]), 0.0, False))
        self.plan.append(self._corner(t, x.facing, there[1]))  # nobody can work under somebody's eyes

    def _look_aside(self, t, x):
        """Eyes that never leave a face are a stare. It looks at something else for a moment and comes back to them."""
        self.kind, self.about, self.begun = "aside", None if x.busy else self._most_curious(t, x), False
        if x.busy and self.somebody:  # a face that has only just come up may be nobody yet
            self.plan.append(self._corner(t, x.aside, self.somebody[1]))
            return
        thing, them = self.about, x.company[1] if x.company else x.facing
        yaw = thing.bearing if thing else them - math.copysign(self.rng.uniform(18, 28), them or self.rng.choice((-1, 1)))
        at = self._place("aside", yaw, thing.elevation if thing else self.rng.uniform(-6, 8), t)
        self.plan.append(Beat(_r("look", "curious" if thing else "calm", 0.5, 0.35, self.rng.uniform(1.5, 3.0), at)))

    def _miss(self, t):
        """T12: a thin blue thread. It looks to where somebody was, and sighs, and that is that."""
        at = self._place("gone", max(-40.0, min(40.0, self.somebody[1])), 6.0, t)
        self.plan += [Beat(_r("look", "calm", 0.5, 0.15, 3.0, at)), Beat(_r("relief", "calm", 0.45, 0.15, 1.5, at), 0.0, False)]

    def _walk(self, t, x):
        """Its eyes go for a walk, out to where it has not looked for longest or, alone, all across the room, high and low, as far as head and
        body turn. Where there is something they stop, and may take a closer look. It cannot be curious about what it has never seen."""
        them, way, draw = self._them(t), min(self.round, key=self.round.get), self.rng.uniform
        self.round[way] = t
        out = [way * draw(18, 30), way * draw(36, 46), way * draw(52, 60)]
        if them:
            stops = [yaw for yaw in out if abs(yaw - them[1]) > PAST_DEG][-2:]
        else:
            stops = self.rng.choice((out, out[::-1], [out[2], out[0], -way * draw(16, 34), -way * draw(48, 60)], [out[1], -way * draw(20, 32), -way * draw(52, 60)]))
        height = self.rng.randrange(3)
        for yaw in stops:
            height = (height + self.rng.choice((1, 2))) % 3
            thing = max((o for o in self.things.values() if abs(o.bearing - yaw) < BESIDE_DEG), key=lambda o: self.interest(o, t), default=None)
            thing = thing if thing and self.interest(thing, t) > 0.04 and thing.what not in [b.sees and b.sees.what for b in self.plan] else None
            up = thing.elevation if thing else draw(*HEIGHTS[height])
            at = self._place("walk", self._aside(thing.bearing if thing else yaw, up), up, t)
            self.plan.append(Beat(_r("look", "curious" if thing else "calm", draw(0.15, 0.3), draw(*SLOW), draw(3.5, 7.5), at), draw(0.5, 1.5), sees=thing))  # the body takes one look begun in the last moment of another for the same
            if thing and self.rng.random() < 0.5:
                self.plan.append(Beat(_r(self.rng.choice(("lean_in", "tilt")), "curious", draw(0.5, 0.8), 0.2, draw(1.5, 3.0), at), 0.0, False))

    def _watch_the_light(self, t, x):
        """It looks into the light for a long while, and thinks of nothing."""
        at = self._place("light", self._aside(*self.window), min(self.window[1], UP_DEG - 4), t)
        self.plan.append(Beat(_r("look", "calm", 0.2, 0.0, self.rng.uniform(8, 16), at)))
        if self.rng.random() < 0.5:
            self.plan.append(Beat(_r("relief", "calm", 0.25, 0.1, 2.0, at), 0.0, False))

    def _play_with_its_ears(self, t, x):
        """What is that up there? One of its ears. It twitches when one thinks of it, and so does the other one."""
        them, here = self._them(t), max(-40.0, min(40.0, x.facing))
        ways = [here + way * self.rng.uniform(9, 14) for way in (-1, 1)]
        away = [yaw for yaw in ways if them is None or abs(yaw - them[1]) > PAST_DEG] or [self._corner(t, here, them[1]).option.at[1]]
        at = self._place("ear", self.rng.choice(away), self.rng.uniform(13, 17), t)
        self.plan.append(Beat(_r("look", "curious", 0.2, 0.05, self.rng.uniform(1.0, 2.0), at)))
        for _ in range(self.rng.choice((2, 2, 3))):
            self.plan.append(Beat(_r("ear_flick", "playful", self.rng.uniform(0.3, 0.8), 0.5, at=("", None)), self.rng.uniform(0.6, 2.4), False))
        if not them:  # who would think that its head on one side is meant for them
            self.plan.append(Beat(_r("tilt", "playful", 0.45, 0.2, self.rng.uniform(1.5, 3.0), at), 0.5, False))

    # Asking for somebody.

    def _wants_them(self, p, x):
        """Whether somebody is right there who has not looked at it for long, and does nothing just now that one may not disturb: no telephone, no typing."""
        them, t = self._them(p.t), p.t
        near = next((s for s in p.sights if x.company and s.id == x.company[0] and s.ago < 1), None)
        return bool(them and near and x.busy and x.ease >= SHY and x.valence > -0.1 and self.met_at > -math.inf and t - max(self.met_at, self.coughed_at) > UNSEEN_S and t - self.talked_at > UNHEARD_S
                    and t - self.sound_at > HANDS_S and "a hand at the head" not in near.signs and near.moves.get("reach", 0) < 0.4)

    def _would_show(self, thing, p, x):
        """Whether this is worth asking them to come and see: it is new, they have had time for it before, and just now nobody types,
        telephones or talks."""
        them, t = self._them(p.t), p.t
        near = next((s for s in p.sights if x.company and s.id == x.company[0] and s.ago < 1), None)
        return bool(them and near and x.busy and self._news(thing, t) and x.ease >= SHY and x.valence > -0.1 and self.met_at > self.shown_at and t - self.shown_at > SHOWS_S
                    and t - self.talked_at > HUSH_S and t - self.sound_at > HANDS_S and "a hand at the head" not in near.signs and near.moves.get("reach", 0) < 0.4)

    def _show(self, thing, t):
        """Come and see! It looks at what it has found, then up at them with both ears high, back there and at them again, and waits. When nobody
        comes its ears sink, and it goes back to looking at it alone."""
        self.kind, self.showing, them = "show", thing, self.somebody[:2]
        self.about = thing
        at = self._place("thing", thing.bearing, thing.elevation, t)
        self.plan += [Beat(_r("inspect", "curious", 0.7, 0.4, 2.0, at)),
                      Beat(_r("perk_up", "delighted", 0.8, 0.5, 1.6, them)),
                      Beat(_r("look", "curious", 0.6, 0.6, 0.6, at), 0.0, False),
                      Beat(_r("perk_up", "delighted", 0.6, 0.4, 3.0, them), 0.0, False),
                      *[Beat(_r("look", "curious", 0.6, 0.6, 0.6, at), 0.0, False), Beat(_r("perk_up", "calm", 0.6, 0.05, 3.0, them), 0.0, False, noise="ahem")] * (self.aloud is not None and self.aloud.may("ahem")),
                      Beat(_r("relief", "calm", 0.35, 0.15, 1.0, them), 0.0, False),
                      Beat(_r("inspect", "calm", 0.4, 0.1, 5.0, at))]

    def _out_of_reach(self, bearing, elevation):
        return abs(bearing - self._aside(bearing, elevation)) > BESIDE_DEG

    # Being curious.

    def _news(self, thing, t):
        return t - thing.news < NEWS_S and all(v < thing.news for v in thing.visits)

    def _anything_new(self, t):
        return any(self._news(thing, t) and self.interest(thing, t) > 0 for thing in self.things.values())

    def interest(self, thing, t, facing=0.0):
        """How much it would like to look at this now. 0 is not at all."""
        if self._out_of_reach(thing.bearing, thing.elevation) or not -DOWN_DEG < thing.elevation < UP_DEG or thing.id.startswith("spot") and thing.id not in self.there:
            return 0.0
        if self.places and abs(thing.bearing - self.places[-1]) < FAR_DEG or self._them(t) and abs(thing.bearing - self.somebody[1]) < STARES_DEG:
            return 0.0
        keen = (0.12 + thing.pull) * (1 + thing.fond) * (1.5 if not thing.visits else 1.0) * (3.0 if self._news(thing, t) else 1.0)
        if self.noise and t - self.noise[0] < 60 and abs(self.noise[1] - thing.bearing) < 25:  # that may have been this
            keen *= 1.6
        looks = [v for o in self.things.values() if o is thing or _apart(o, thing.bearing, thing.elevation) < BESIDE_DEG for v in o.visits if v > thing.news]
        return keen * WEARY ** sum(math.exp(-(t - v) / TIRES_S) for v in looks) * (0.7 if abs(thing.bearing - facing) < 8 else 1.0)

    def _most_curious(self, t, x):
        """One of the things, the more interesting the likelier. None when it is tired of them all."""
        rows = [(v, thing) for thing in self.things.values() if (v := self.interest(thing, t, x.facing)) > 0.04]
        rows = [row for row in rows if self._news(row[1], t)] or [row for row in rows if row[1] is not self.visited] or rows
        rows = [row for row in rows if row[0] > 0.3 * max(v for v, _ in rows)]
        return self.rng.choices([thing for _, thing in rows], [v for v, _ in rows])[0] if rows else None

    def _wonder(self, thing, t, x):
        """An ear goes there first, then the eyes and a tilted head. It takes its time, and then there is one more thing to it: it comes closer,
        looks again from the other side or at something like it, and sometimes shows what it makes of that. Often it has simply seen enough."""
        new, known = self._news(thing, t), len(thing.visits)
        at, other = self._place("thing", thing.bearing, thing.elevation, t), self._beside(thing, t)
        self.plan.append(Beat(_r("peek" if x.ease < SHY else "inspect", "curious", self.rng.uniform(0.5, 0.8), 0.5 if new else self.rng.uniform(0.03, 0.2), self.rng.uniform(3.0, 6.0), at)))
        ways = dict(enough=0.5 + 0.4 * min(known, 3), closer=1.0, side=1.0, compare=0.3 if other else 0.0, puzzled=0.3 + 1.0 * new,
                    pleased=0.3 + 0.8 * max(0.0, x.valence) + thing.fond)
        way = self.rng.choices(list(ways), list(ways.values()))[0]
        if way == "closer":
            self.plan.append(Beat(_r("lean_in", "curious", self.rng.uniform(0.6, 0.9), 0.25, self.rng.uniform(2.0, 4.0), at)))
        elif way == "side":
            self.plan.append(Beat(_r("tilt", "curious", self.rng.uniform(0.6, 0.85), 0.3, self.rng.uniform(2.0, 4.0), at)))
        elif way == "compare":  # is it like that one?
            there = self._place("thing", other.bearing, other.elevation, t)
            self.plan += [Beat(_r("look", "curious", 0.6, 0.4, self.rng.uniform(0.8, 1.6), there)), Beat(_r("tilt", "curious", 0.6, 0.4, 2.0, at))]
        elif way == "puzzled":
            self.plan.append(Beat(_r("doubt", "suspicious", 0.45, 0.3, 1.5, at)))
        elif way == "pleased":
            self.plan.append(Beat(_r(self.rng.choice(("perk_up", "wiggle")), "delighted", 0.35, 0.45, at=at), likes=thing))

    def _beside(self, thing, t):
        """Another thing not far away, to compare it with."""
        near = [o for o in self.things.values() if o is not thing and FAR_DEG < abs(o.bearing - thing.bearing) < 35 and self.interest(o, t) > 0]
        return self.rng.choice(near) if near else None

    # What the voice may know of it.

    def favourites(self):
        """What it likes most, the best first."""
        return sorted((thing for thing in self.things.values() if thing.fond > 0), key=lambda thing: -thing.fond - 0.1 * len(thing.visits))[:3]

    def account(self, t):
        """A few plain words on what it has been up to by itself in the last minutes. They change only when its pastime has, and seldom."""
        kind = next((d.kind for d in reversed(self.did) if d.kind in SAYS), "")
        if not kind or kind == self.told_kind or t - self.told_at < TELLS_S and self.told:
            return self.told
        lately = [d for d in self.did if t - d.at < 600 and d.kind in SAYS]
        parts = [SAYS[d.kind].format(d.what) + (f", {d.times} times" if d.times > 1 else "") for d in lately[-5:]]
        likes = [f"{thing.what}, {side(thing.bearing)}" for thing in self.favourites()]
        self.told, self.told_at, self.told_kind = "; ".join(parts) + "." + (f" Favourites: {'; '.join(likes)}." if likes else ""), t, kind
        return self.told

    def lately(self, t):
        """[(seconds ago, what)], the latest first, and each thing it likes."""
        did = [(t - d.at, SAYS[d.kind].format(d.what)) for d in reversed(self.did) if d.kind in SAYS][:4]
        return did + [(t - thing.visits[-1], f"like {thing.what}, {side(thing.bearing)}") for thing in self.favourites() if thing.visits]

    def forget(self):
        """Somebody has asked for all of it to be forgotten."""
        self.did.clear()
        self.things.clear()
        self.told, self.told_kind, self.remark = "", "", None


SAYS = dict(dream="daydreamed", wonder="had a good look at {}", nap="nodded off for a moment", company="looked how the person there was getting on",
            walk="had a look round the room", light="watched the light", ears="played with your ears", show="found {} and wanted somebody to see it",
            miss="looked to where somebody had been", whistle="whistled a few notes to yourself", ahem="cleared your throat, because nobody had looked at you for a long time")
