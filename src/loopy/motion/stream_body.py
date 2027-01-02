"""The v70 body in Play: one continuous stream where v62 plays separate plans.

BodyPolicy still decides who may move. This turns what is allowed, which is attention, a staged
request, a standing rule, a model's reaction or Loopy's own judgment, into MotionStream calls on the
writer's own tick. It returns a target like any other source, so every hold, lease and lifecycle move
outranks it.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import math
import random
import re
import time
import traceback
from collections import deque
from contextlib import contextmanager, suppress
from dataclasses import dataclass, fields, replace
from os.path import commonprefix
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

import numpy as np

from loopy.contracts import sound_direction
from loopy.contracts.performance import (
    EVENTS,
    FREEZES,
    KEEP,
    LASTING,
    MAX_SECONDS,
    MOODS,
    SKILLS,
    Performance,
    PerformanceRun,
    Seen,
    StandingRules,
    Step,
    keeps_still,
    whole_words,
)
from loopy.judgment.decide import SHOWN_S as SHOWN_LATELY_S
from loopy.judgment.hat import Wardrobe
from loopy.judgment.meant import by_name
from loopy.judgment.orders import (
    Orders,
    again,
    barked,
    begun,
    explained,
    lasts,
    mentions,
    stills,
)
from loopy.judgment.rules import BEHIND, BY_ITSELF
from loopy.judgment.with_whom import Along, first_look, glance
from loopy.motion.aloud import Aloud
from loopy.motion.assist import GAZE_YAW_MAX
from loopy.motion.bank import HZ
from loopy.motion.body import Pose
from loopy.motion.dance import DANCES as FIGURES
from loopy.motion.expression import FIELDS
from loopy.motion.gentle import soften
from loopy.motion.keeps_looking import (
    Changes,
    Watch,
    about_it,
    asks_of_it,
    look_away,
    shows_it,
    watch_this,
)
from loopy.motion.look_around import Stay, Stop, Sweep, arrived, reach, within
from loopy.motion.mirror import Look
from loopy.motion.motion_stream import (
    COPIES,
    EVERY,
    LOOPING,
    MEANT,
    MUSICAL,
    SCRIPTS,
    Beat,
    MotionStream,
)
from loopy.motion.movement_events import ORDINARY, movement_for_plan
from loopy.perception.attention import Visibility
from loopy.perception.held import IN_HANDS
from loopy.perception.watching import apart, one_to_one
from loopy.sound.body_sounds import BODILY, WITH
from loopy.sound.cheers import Cheers, on_the_beat
from loopy.sound.hum import RATE as HUM_RATE
from loopy.sound.hum import Hummer
from loopy.sound.motors import Expected

LOG = logging.getLogger("loopy.stream_body")
PHASES = ("wait", "start", "continue", "revise", "finish")
DANCES = "groove", "headbang"  # for whoever says "dance"
STATUE = Performance((Step("freeze", until="music_start"),))  # between two rounds of dancing only while there is music
SHIVER_ODDS, SHIVER_S, SHIVER_NEXT_S = .6, (.5, 1.8), (3., 7.)  # in how many of those its ears shiver, how long after it froze, and how long until they may again
QUIETLY = frozenset(SCRIPTS) | {"still", "settle"}  # nobody has to see these to know that they were done
AFFECT_MOOD = dict(calm="calm", curious="curious", joyful="delighted", concerned="tender")
SIZE = dict(small=.15, normal=.5, large=.8, maximum=1.)
TURN = dict(small=.5, normal=1., large=1.4, maximum=1.8)
SEEKS, FOUND = (3., 24., 12.), (0., 45., 0.)  # as ``look_around.LEAN``: the head a little to one side and an ear ahead while it looks for something, and both ears up
NOD_S = .6
LEAVES_S = .7  # so long before nobody permits a held look any more she has turned back by herself, or that would stop her with a jolt
PACE = dict(slow=.15, normal=.5, fast=.9)
TOWARD = dict(left=(30., 0.), right=(-30., 0.), up=(0., -14.), down=(0., 14.))  # yaw, pitch
LEVEL = -9.  # pitch that meets a seated person's eyes
ASIDE_DEG = 25.  # a look to one side ends at least this far to that side of straight ahead
HEARS_S = 3.     # not asked for its judgment this long, it has missed too much of a talk to have one
GONE_S = .2      # not asked for this long: something else moved the body
SORRY = frozenset({"tender", "sad"})  # moods in which a fright is only a wince
SHARP = frozenset({"bang", "clap"})  # the ears tell these from Loopy's own voice
LATE_S, STUCK_S = .02, .1  # a refresh over one tick, and one the eye can see
REST_S, STRIKES = 1., 3  # pause after a failure, and failures in a minute that end the stream
BACK_S, QUICK_S, RETURNS, WELL_S = 20., .01, 2, 600.  # then it tries again after so long, wants its plans this quick, and does that so often in ten minutes or until the next wake
ECHO_S = .5      # Loopy's own sound stays in the room this long
STILL_S, SAG_S, SAG_MOST = .5, 2., 6.  # a head that has not moved for so long stands where it will, how slowly that is believed, and the most of it in degrees
SERVO_S = .2     # the head is this far behind what it was sent, measured on the robot on 25 December 2026
WHIRR_DPS = 150.  # ears that move faster than this can be heard
ALONE_S = 6.     # then look ahead again
LEASH_S = 8.     # a model's lasting reaction needs a fresh word from the model this often
DWELL_S = 1.5    # and every one of its reactions gets this long before attention returns
SILENCE_S = 2.5
QUIET_S = 3.     # two reports of silence closer together than this are about the same one
SIGHT_S = 2.     # a picture taken longer ago than this shows nobody who is there now
STALLS_S, MISSED = 6., 8  # but the camera itself stands still for up to two seconds at times, and then nobody has gone. Other eyes that have got so many pictures since know better
HERE_S = 1.5     # and this long after somebody was last seen, nobody can be asked to look at them
KEPT_S = 40.     # but the head may turn to where they were for as long as this
TAKES_S = .12    # a new step may still show as an earlier clip of the same skill for this long
SOON_S = .5      # her own voice is known so long before it sounds, and by then she has begun to turn to whoever she answers
FIND_S = 1.      # it takes a picture or two to find whoever is there
LAST_WORD_S = .5  # nothing follows a word for this long, so it is whole
VOICED_S = 1.5  # rustling and Loopy's own motors pass for speech. So long after a voice with a pitch it is one
SURE = .8        # from here on a line that the reader takes for a stop is one
FRESH_S, HALF_S = 8., .7  # but when that is longer ago than this, a "go" with nothing after it yet is only heeded after so long
HALF_A_GO = re.compile(r"\bgo\s*$", re.I)
AGAIN_S = 120.   # and a dance that somebody stopped this lately is the one that is to go on
SAME_STOP_S = 10.  # a request to freeze that comes so soon after a stop means that one, and its seconds began there
LATE_ASK_S = 4.  # a request may still be on its way for this long after the words that asked for it
TALKS_S = .6     # somebody who has been heard this lately is still speaking
HUM_S = 1.5, 7.  # she hums on no sooner after the end of a song than this, when the freeze is over, and no later
TALKED_S = 12.   # and for so long after she has spoken herself she makes no noise, as it may have been "I'm so sorry"
SOONEST_S = .25  # a noise that is to be heard on a beat has to be on its way this long before
DOUBT_S = 1.5    # so long the body rests for a stop that only the ear for stops has heard, and then it was one or it was not
IDLE_DOUBT_S = .6  # and so long if there is nothing to stop, unless it was "freeze" or "hold still", which count at rest as well
PATIENT_S = 2.1  # but if the ear is sure the conversation has the last word, and of 20 words it has 19 so long after they were said
SHOWN_S = 5.     # a show that ended this lately has not ended for whoever watched it, while an ear or a look still moves
WHOLE_S = .5     # words that agree with that ear may go on, "stop by the shop", for so long
WORD_S = .6      # it tells of a word this long after its end at the latest
THEN_S = -.7, .5  # a word of the conversation that was said so long after what the ear took for a stop may be that one. Later ones are the next sentence
ABOUT_S = 2.     # and a line that comes later, but seems to have ended no longer than this after a stop that only the ear had, was about that one
ASKED_FOR, BY_HERSELF = (40., 25.), (15., 20.)  # how far from her torso she looks in somebody's hands, in degrees, and how fast, in degrees a second
STAY_OUT = MUSICAL | {"startle", "flinch", "sulk", "daydream", "doze", "wake_start", "scan", "bounce", "take_bow"}  # what she does not do there
GAZES = frozenset({"look", "glance", "follow", "inspect", "double_take", "side_eye", "check_in"})
AT_HER_BACK = 75.  # degrees from her torso. Somebody there she could not see from her place in those hands, and does not turn to
DANCED_S = 3.  # an alarm of the motion sensor so soon after a dance was the dance
FIRST_DPS, FIRST_S, TURNED_DEG = 15., 60., 5.  # once she stands her body turns so slowly for the first time, if that comes within so long, and this is a turn
ASKED_S = 12.    # so long before an order to turn somebody may have said what it is about: "What a view. No, more to the left"
SAME_DEG = 12.   # turned to within this of what she was to watch before, no longer ago than ``decide.SHOWN_S``, it is that again
TOLD_S = 1.4     # and the conversation writes one down so long after it as a rule. Nine in ten come after 1.1 to 1.9 s


def _area(box):
    x0, y0, x1, y1 = box
    return (x1 - x0) * (y1 - y0)


def _between(box, other):
    """From the middle of one box to the middle of another, in shares of the picture."""
    return math.hypot(box[0] + box[2] - other[0] - other[2], box[1] + box[3] - other[1] - other[3]) / 2


def _side(name):
    """1 for somebody on the left, -1 for somebody on the right, 0 for a name that is no side."""
    sides = {"left", "right"} & set(name.casefold().split())
    return 0 if len(sides) != 1 else 1 if "left" in sides else -1


def toward(name, yaw, pitch, turn):
    """(yaw, pitch) of a look left, right, up or down from where the head is now."""
    side, down = TOWARD[name]
    if side:
        yaw = math.copysign(max(math.copysign(yaw, yaw * side) + turn * abs(side), ASIDE_DEG), side)
    return yaw, min(-3., max(-15., pitch)) + turn * down


@dataclass(frozen=True, slots=True)
class Reaction:
    """The fields of the gym's Reaction that move the body or name it."""

    phase: str
    skill: str
    about: str = ""  # a track id, "sound", "speaker", "self" or ""
    bearing: float | None = None  # degrees from the robot's front, positive to Loopy's left
    mood: str = "calm"
    intensity: float = .5
    tempo: float = .5
    hold_s: float = 0.
    note: str = ""


@dataclass(slots=True)
class Doubt:
    """A stop that only the ear for stops has heard so far (``sound.stops``). The body rests at once, and nobody is told before it is
    known whether it was one."""

    since: float
    said: float  # when, in the room
    busy: bool  # whether something was going on that somebody can stop
    dance: str  # the dance of its own that this was
    sure: bool  # enough to be obeyed if nobody writes down what was said
    still: bool = False  # whether it was a word that means something at rest, too
    agreed: float = math.inf  # since when somebody has written it down, as an order
    order: tuple = ()  # and which, as ``_heed`` takes it
    echoed: tuple = ()  # the quick recogniser's line that has the word as well, though it can be read as no order
    cue: tuple | None = None  # where a performance stood


def read_reaction(raw):
    """A model's answer as a Reaction, or None when a model may not ask for that."""
    try:
        r = Reaction(**{f.name: raw[f.name] for f in fields(Reaction) if f.name in raw})
        if r.skill in MUSICAL and r.tempo > 1:
            r = replace(r, tempo=.5)  # beats a minute; the stream takes the pace from the beat it hears
        numbers = (r.intensity, r.tempo, r.hold_s, 0. if r.bearing is None else r.bearing)
        valid = (r.phase in PHASES and r.skill in SKILLS and r.skill != "hold" and r.mood in MOODS
                 and isinstance(r.about, str) and all(type(v) in (int, float) and math.isfinite(v) for v in numbers)
                 and 0 <= r.intensity <= 1 and 0 <= r.tempo <= 1 and 0 <= r.hold_s <= 20 and abs(numbers[3]) <= 180)
    except TypeError:
        return None
    return r if valid else None


class Overrun(RuntimeError):
    """A refresh took long enough to hold up the writer."""


class Ears(Protocol):
    """What hearing must offer to run in Play. Times are the writer's clock. Calls must not block."""

    reports: tuple[str, ...]  # the EVENTS names it can really tell apart

    def beat(self, now: float) -> Beat | None:
        """The next expected beat, or None without music."""

    def heard(self, now: float) -> list[Seen]:
        """Room events since the last call, with ``at`` when they happened."""

    def names(self, now: float) -> list:
        """What sounds turned out to be since the last call: when each began, what it was, how sure that is, and what else it may be."""

    def begun(self) -> list[float]:
        """When something that stands out began, whatever it was, since the last call. Ears may do without."""

    def moved(self, power: float, now: float):
        """How strong the sound of Loopy's own motors should be, so that it is not taken for music. Ears may do without."""

    def forget(self, now: float):
        """Loopy wakes: nothing from before now may be told."""


class Eyes(Protocol):
    """What watching people must offer to run in Play: ``perception.watching.Watching``. Calls must not block."""

    fault: str | None
    picture: tuple[int, float, float, tuple]  # number, when it was taken, the head's yaw then, who was in it. 0 is none

    def events(self, since: float) -> tuple:
        """Nods, shakes and waves first noticed after ``since``, as they are by now. One that goes on is told again."""

    def forget(self, now: float):
        """Loopy wakes: no picture or gesture from before now may be told."""


class People:
    """Keeps a name for each face between pictures, and notices who comes and goes."""

    FORGET_S, VIEW_DEG = 5., 25.

    def __init__(self):
        self.serial, self.sequence = 0, -1
        self.tracks = {}  # id: (seen_at, yaw, pitch), as the stream takes them
        self.sizes, self.born = {}, {}
        self.views = deque(maxlen=60)  # (exposure time, head yaw) of pictures without a face

    def see(self, sequence, at, candidates, head_yaw):
        """Take one picture by its exposure time. Returns the names of events."""
        if sequence <= self.sequence:
            return []
        self.sequence, found = sequence, []
        faces = sorted(candidates, key=lambda c: -c.width * c.height)
        names = one_to_one(((apart((yaw, pitch, 1.), (face.yaw, face.pitch, 1.)),), ident, i)
                           for ident, (_, yaw, pitch) in self.tracks.items() for i, face in enumerate(faces))
        for i, face in enumerate(faces):
            if i not in names:
                self.serial += 1
                names[i] = f"f{self.serial}"
            found.append((names[i], float(face.yaw), float(face.pitch), face.width * face.height))
        return self.know(at, found, head_yaw)

    def lose(self):
        """Forget everybody without calling it a departure, or an arrival when they are found again."""
        for table in (self.tracks, self.sizes, self.born, self.views):
            table.clear()

    def know(self, at, found, head_yaw):
        """Take (name, yaw, pitch, size) of everybody in one picture. Returns the names of events."""
        events, alone = [], not self.tracks
        for ident, yaw, pitch, size in found:
            if ident not in self.born:
                self.born[ident] = at, alone and self._empty(yaw, at) >= 3
            self.tracks[ident], self.sizes[ident] = (at, yaw, pitch), size
            since, new = self.born[ident]
            if new and at - since >= .4:  # one false detection is not a visitor
                self.born[ident] = since, False
                events.append("arrive")
        if not found:
            self.views.append((at, head_yaw))
        for ident, (seen, yaw, _) in list(self.tracks.items()):
            if at - seen > 3. and self._empty(yaw, at) >= 3 and len(self.tracks) == 1:
                events.append("leave")
            elif at - seen <= self.FORGET_S:
                continue
            for table in (self.tracks, self.sizes, self.born):
                del table[ident]
        return events

    def _empty(self, yaw, at):
        """Recent pictures that would have shown a face there. Loopy turning its head is not an arrival."""
        return sum(0 <= at - t <= 2.5 and abs(yaw - head) < self.VIEW_DEG for t, head in self.views)

    def main(self, now, voice=None, current=None):
        """Who to watch: the one speaking, else whoever is already watched, else the nearest."""
        there = [i for i, (seen, *_) in self.tracks.items() if now - seen < HERE_S]
        if voice is not None and len(there) > 1:
            closest = min(there, key=lambda i: abs(self.tracks[i][1] - voice))
            if abs(self.tracks[closest][1] - voice) < 12:
                return closest
        return current if current in there else max(there, key=self.sizes.get, default=None)


class StreamBody:
    """Drives one MotionStream for BodyPolicy. Call everything from the writer's loop."""

    def __init__(self, policy, motion, bank, *, ears: Ears | None = None, eyes: Eyes | None = None, words=None, mind=None, seed=None,
                 clock=time.perf_counter, wants_a_please=False, glide="off", body_sounds="", keeps_looking=False):
        """``mind`` is a ``judgment.mind.LiveMind``: what Loopy does of its own accord. It needs the live eyes. ``glide`` is for ``MotionStream``, and ``body_sounds`` the
        voice in which her sneezes, yawns and the like can be heard, if they can and if they are there (``motion.aloud``). With ``keeps_looking`` she goes on
        looking at what somebody has asked her to watch (``motion.keeps_looking``)."""
        self.policy, self.motion, self.bank, self.senses = policy, motion, bank, (ears, eyes, words, mind)
        self.seed, self.clock, self.rng, self.glide = seed, clock, random.Random(seed), glide
        self.wants_a_please = wants_a_please  # a dance that is barked for waits for her word, because she has a mind of her own about that
        self.people, self.rules = People(), StandingRules()
        self.run = self.effect = None  # the performance, and the request that allows it
        self.ruler = None  # id of the request that set the standing rules, which outlive the turn it was made in
        self.told_to = "", -math.inf  # the last line in which somebody has told it to stop or to hold still, and when
        self.by_rule = self.missed = False  # whether a rule began the performance, and whether nobody could see its last repetition
        self.statue = False  # whether it plays at dancing while there is music and keeping still while there is none
        self.shiver_at = None  # when its ears will shiver in a pose that it only plays at holding, or inf when they will not this time
        self.wanted, self.lacking, self.lacks = None, "", []  # what the engine has refused so far, why the step has not begun, and those that were not shown
        self.cue_at = self.step = None
        self.whom, self.about = {}, ""  # a name in the request with the track of whoever goes by it, and where its step has turned the body
        self.lost = set()  # and those of them who are out of sight, as System 2 has been told
        self.move = self.news = None  # the movement System 2 was told of, and one about to begin
        self.along, self.company, self.owed = Along(), None, None  # going along with somebody: the movement that stands for it, and what is still to be told
        self.spots, self.serial = {}, 0
        self.own = -math.inf, -math.inf  # the latest stretch of Loopy's own sound
        self.voice_until = -math.inf  # and until when it was her voice, for which the head stops dancing
        self.approached = -math.inf
        self.attending, self.met_at, self.led = None, -math.inf, False  # led by a model for now
        self.asked = self.stepped = self.rest_until = -math.inf
        self.played, self.second, self.copied_at = False, 0., -math.inf  # the last: when the latest movement ended that going along has copied
        self.due = self.late = self.total_failures = 0
        self.failures, self.broken, self.fault, self.outcome = [], None, None, None
        self.trial, self.quick, self.tries_at, self.returns = None, 0, math.inf, 0  # how it finds out whether it can take the body back
        self.back_at = -math.inf  # when it last did
        self.stream = self.hat = self.wardrobe = None  # and the hat that she may be wearing, a ``perception.hat.Hat``
        self.hands = None  # a ``perception.held.Held``, which knows whether somebody has her in their hands, if anybody wants to know
        self.taken = self.downs = self.tied = self.feeling = False  # whether her body goes by that, whether they put her down, and whether for that reason her torso is held, or all of her, to feel if she stands
        self.stood = None  # (when, how her body was turned) she stood again, until it has turned for the first time
        self.stream = self._new()
        self._notice_anew(-math.inf)
        self.keeps_looking, self.follows = keeps_looking, ""  # whether she does, and what Robotics ER follows just now
        self.lent = self.lent_view = None  # where Robotics ER looks for now, and as near to it as the head gets
        self.gripped = False  # it was held still there, and nobody has let go of it yet
        self.player = getattr(policy.host, "sound_player", None)  # what plays her little noises, if they are on
        self.cheers = Cheers(self.player and tuple(self.player.cheers.by_name), seed=seed)
        if self.player is not None:
            self.player.cheers.preload()  # so that none has to be read while she dances
        self.offered = None  # (a noise on its way, how it is told), until it is heard
        self.hummer = Hummer(seed=seed)
        if self.player is not None and not self.hummer.available:
            LOG.info("Optional hums.ogg or hums.json missing from %s. Humming disabled.", self.hummer.folder)
        self.tune = self.humming = None  # (since when, its last beat, a task that makes the sound) of a song that she may hum on, and (the performance, its beat) while she does
        self.aloud = Aloud(self, body_sounds) if body_sounds else None
        if self.aloud is not None and self.aloud.lacks:
            LOG.warning("The noises of her body are not supplied. She moves in silence, because this is missing from %s: %s. tools/dev/body_sounds.py makes them", self.aloud.shelf.folder, self.aloud.lacks)
            self.aloud = None
        if self.aloud is not None and mind is not None:
            mind.sounds(self.aloud)
        self.pleased, self.nods_until = False, -math.inf  # it has found what it was looking for, and gives it a nod until then
        self.looks = deque(maxlen=12)  # where its gaze has gone lately, whom or what that was about, and why
        self.been_away = False  # whether it has looked around for somebody, or Robotics ER has led it, and it has not looked at them since
        motion.expression.yaw_limit = GAZE_YAW_MAX  # the engine keeps to less, but for a look around

    def wear(self, hat):
        """She has a hat with a sensor in it: ``hat`` knows whether it is on."""
        self.hat, self.wardrobe = hat, Wardrobe(hat)

    def handle(self, now):
        """Somebody takes her in their hands or puts her down: her torso stays as it is, she looks about a little and slowly, and breathes. Asked on every tick and
        with every reading of the motion sensor, since not every tick comes by here."""
        vel = self.motion.vel
        self.hands.step(now, max(abs(vel.roll), abs(vel.pitch), abs(vel.yaw), abs(vel.body), abs(vel.right), abs(vel.left), *(1000 * abs(v) for v in (vel.x, vel.y, vel.z))) < .05)
        if self.hat is not None and self.hat.hands(now):
            self.hands.only_the_hat(now)
        held = self.hands.on and self.hands.mode == "on"
        if held != self.taken:
            self.taken, self.stood = held, None if held else (now, self.motion.pose.body)
            if held:  # whatever goes on ends where it is
                self.policy.rest("somebody has her in their hands")
                if not self.stream.stopped:
                    self.end(now, "somebody has her in their hands")
            if self.policy.lookout is not None:
                self.policy.lookout.held(now, held)
        downs = held and self.hands.down(now)
        if downs and not self.downs:
            self.policy.rest("somebody is putting her down")
        self.downs = downs
        if self.mind is not None:
            self.mind.carried = held
        if self.stood is not None and (now - self.stood[0] > FIRST_S or abs(self.motion.pose.body - self.stood[1]) > TURNED_DEG and abs(vel.body) < .05):
            self.stood = None
        self.stream.torso_dps = None if self.stood is None else FIRST_DPS

    def moved(self, now):
        """The motion sensor has felt that somebody moved her, or that she has danced."""
        if self.policy.active():
            self.hands.alarm(now, not (self.music or self.humming or self._plays(now) in MUSICAL or now - self.danced_at < DANCED_S), self.hat is not None and self.hat.hands(now))
        self.handle(now)

    def _keep_in_hands(self, now):
        """Before a plan is made: the torso is held, the gaze is on a leash, and now and then all of her rests for a moment, to feel whether she stands."""
        busy = self.run is not None or self.lent is not None or self.policy.effect is not None
        asked = busy or self.called or self.mind is not None and self.mind.judge.whom.asked is not None
        self.stream.leash = (ASKED_FOR if asked else BY_HERSELF) if self.taken else None
        if self.stream.stopped or not (self.taken or self.tied):
            return
        if not self.taken:
            if self.feeling or not self.stream.holding.all():  # or somebody wants her to hold a pose, and that ends by itself
                self.stream.release(FIELDS if self.feeling else ("body",))
                self.tied = self.feeling = False
            return
        watch = self.run if isinstance(self.run, Watch) else None  # she rests from that too, or she would stand for two minutes without knowing it
        rests = self.hands.feels(now) and (not busy or watch is not None and self.policy.effect is None) and now > self.voice_until and self.stream.queued is None and self.stream.status(now)["stage"] in ("rest", "held")  # a doze that somebody has asked for has no end of its own there
        if rests and watch is not None:
            watch.waits(now)
        if rests and not self.stream.holding.all():
            self.stream.hold(now, FIELDS)
        elif self.feeling and not rests:
            self.stream.release([f for f in FIELDS if f != "body"])
        self.feeling = rests
        if not self.stream.holding[FIELDS.index("body")]:
            self.stream.hold(now, ("body",))
        self.tied = True

    def _in_hands(self, reaction):
        """What is left there of something that she would do by herself."""
        if reaction.phase == "start" and (reaction.skill in STAY_OUT or reaction.note == BY_ITSELF):
            return None
        at = self._tracks().get(reaction.about)
        bearing = at[1] if at else reaction.bearing
        if bearing is None or abs((bearing - self.motion.pose.body + 180.) % 360. - 180.) < AT_HER_BACK:
            return reaction
        return replace(reaction, skill="look" if reaction.skill in GAZES else reaction.skill, about="", bearing=None)

    def near(self, where):
        """Those of these places, (yaw, pitch), to which she can look from somebody's hands, or all of them."""
        if not self.taken:
            return where
        out, body = [], self.motion.pose.body
        for yaw, pitch in where:
            yaw = min(body + ASKED_FOR[0], max(body - ASKED_FOR[0], yaw))
            out += [(yaw, pitch)] if not out or abs(out[-1][0] - yaw) > 12. or out[-1][1] != pitch else []
        return out

    def _notice_anew(self, now):
        self.since, (self.ears, self.eyes, self.words, self.mind) = now, self.senses
        self.seen = deque(maxlen=64)  # since the last tick
        self.looked, self.gestures = 0, {}  # what the eyes have told, and each gesture as last told
        self.unnamed = []  # looks at somebody whose track the judgment does not know yet
        self.behind = 0  # how many pictures the face tracker had when they last had one
        self.met = {}  # {(how it is known, name of somebody): when that was last told}
        self.sound, self.voice_at, self.fresh = None, -math.inf, sound_direction.Fresh()  # and the microphone array
        self.whirred = deque(maxlen=64)  # when its own ears were sent somewhere fast enough to be heard
        self.whirr = Expected()  # and how loud all of its motors should be
        self.spoke, self.talking, self.quiet_due, self.quiet_at = [], False, False, -math.inf
        self.last_beat, self.beat, self.music = -math.inf, None, False  # and the ears. ``music`` is somebody else's, still playing
        self.thought, self.thought_at, self.think_in = None, -math.inf, 0  # what its own judgment last said, when that was, and ticks until it is asked again
        self.sought, self.seeking, self.seen_then, self.turned_up, self.aside = None, None, (), False, ""  # which call of somebody unseen it has turned to, the turn itself, who was in view before it, whether it has found them, and on which side
        self.look_by = None  # awake, let go or seeing again, it first looks at whoever is there. By then, if nobody is found
        self.called = False  # somebody has asked it to look at them
        self.back_to = self.with_then = ""  # whom it was with then. After a search or a look around it looks at them first, whoever else is in view
        self.home = None  # (when, yaw, pitch) of whoever it is with, as last seen before it looked around. That takes so long that they are forgotten
        self.said = None, 0, "", -math.inf  # Loopy's own words: the turn, how many have been told, all that sounded, and since when
        self.ahead = ""  # and all that it was going to say in that turn, as far as is known
        self.written = {}  # each line as the quick recogniser last had it
        self.orders, self.stopped_at, self.stopped_by = Orders(), -math.inf, set()  # what people tell its body, when that was a stop, and the lines that hold it now
        self.dancing = False, ()  # whether anybody had asked for the last dance, and the rules that it was danced by
        self.half = None  # (line, words, when they ended, when they came) of what may only be half an order
        self.danced = -math.inf, *self.dancing  # when somebody last stopped a dance with a word, and what it was
        self.went = None  # the line that last made something go on
        self.told_to_watch, self.watched, self.changes, self.compared = -math.inf, None, Changes(), -math.inf  # when somebody last asked her to watch something, the last ``Watch``, and when its picture was last compared
        self.talked_at = -math.inf  # and when anybody last spoke meanwhile, as a song is no reason to go on
        self.meant = -math.inf  # when the last line began that the reader took for a stop
        self.doubt, self.texts = None, {}  # a stop that may not have been one, and each line as ``_obey`` last had it
        self.bidden = None  # the last line in which somebody wanted her still by a plain "stop", though nothing was going on that it could end
        self.wrote = deque(maxlen=32)  # when each of the conversation's last words had been said, as far as can be told
        self.goes_on = None, "", -math.inf  # the step or the dance that went on because it was none, and since when
        self.stops = dict(heard=0, obeyed=0, taken_back=0)  # by the ear for stops
        self.shown_at = self.danced_at = -math.inf  # when it last did something that somebody could stop, and when that was a dance
        self.lag, self.taps, self.tapped, self.voiced_at = math.inf, (), (), -math.inf  # how old a sound is here at the least, the taps now, those last passed on, and when a voice was last plain

    def _new(self):
        stream = MotionStream(self.bank, self.motion.reach, seed=self.seed, clock=self.clock, written=self.motion.written, glide=self.glide)
        stream.epoch = self.stream.epoch + 1 if self.stream else 0  # what was decided for the old one is old here as well
        return stream

    # What BodyPolicy calls.

    @property
    def cues(self):
        """Everything a performance may wait for because something here reports it."""
        found = ["word"] if self.policy.marked_playback is not None else []
        faces = getattr(self.policy.host, "attention", None)
        if faces is not None and faces.fault is None:
            found += ["arrive", "leave"] + ["approach"] * (self.motion.face_movement is not None)
        if self.policy.host.clock() - self.voice_at < 5:
            found += ["speech", "silence"]
        if self.watching:
            found += ["arrive", "leave", "wave"]
        if self.ears is not None and not getattr(self.ears, "fault", None):
            found += ["beat", *self.ears.reports]
        return tuple(name for name in ("word", "beat", *EVENTS) if name in found)

    def check(self, plan):
        """Refuse a plan that would wait for something nobody here notices, or is about somebody who cannot be found."""
        missing = sorted(plan.cues - set(self.cues))
        if missing:
            raise ValueError("Loopy cannot notice " + ", ".join(m.replace("_", " ") for m in missing) + " here")
        for step in (*plan.steps, *(rule.step for rule in plan.rules or ())):
            if step.target == "object" and self._object(step.name) is None:
                raise ValueError(f"Loopy has not seen the {step.name} yet. Call find_object first, or leave the target out")
            if step.target == "person" and self._person(step.name) is None:
                away = self.mind is not None and self.mind.judge.read.watcher.names.goes_by(step.name)
                raise ValueError(f"Loopy cannot find {step.name}" + ", who is out of view. Call follow_person for that name first, and this once she looks at them" * bool(away))
        for step, name in ((step, name) for step in plan.steps for name in plan.keep):
            if step.skill in MEANT and FIELDS[MEANT[step.skill]] in KEEP[name]:
                raise ValueError(f"Loopy cannot {step.skill.replace('_', ' ')} without moving her {name}. Leave {name} out of keep")
        if self.taken and any(step.skill in MUSICAL for step in plan.steps):
            raise ValueError(IN_HANDS)

    def perform(self, plan, effect, now, *, by_rule=False):
        """Start a checked plan. Whatever ran before gives way to it without a stop."""
        heard = all(line[0] != "ear" for line in self.stopped_by)  # of a stop that nobody wrote down System 2 does not know, and cannot mean that one
        if not by_rule and heard and plan.steps and plan.steps[0].skill in FREEZES and 0 <= (gone := now - self.stopped_at) < SAME_STOP_S:
            first = plan.steps[0]  # "Freeze! Hold that for ten seconds": it froze at the word, and System 2 asks for the ten seconds later
            first = replace(first, for_s=first.for_s and max(.2, first.for_s - gone), hold_s=first.hold_s and max(.2, first.hold_s - gone))
            plan = replace(plan, steps=(first, *plan.steps[1:]))
        if self.hatted(now) and isinstance(plan, Performance):  # a look around has views and no steps to soften
            plan = replace(plan, steps=tuple(soften(step) for step in plan.steps))
        if self.watch is not None and self.watch.thing:
            self.policy._take_back_the_gaze()  # or the tracker would have her look there anew on the next tick, and a dance that somebody asks for would be lost
        if self.mind is not None:
            self.mind.scene.order(now, "perform", "", plan.steps)
            if any(step.skill in MUSICAL for step in plan.steps):
                self.mind.enough(False)
        self._drop(now, "a new request")
        self.statue = self.statue and by_rule
        self.run, self.effect, self.outcome, self.by_rule, self.lacks = PerformanceRun(plan, now), effect, None, by_rule, []
        self.about, self.lost = "", set()
        self.whom = {step.name: self._person(step.name) for step in plan.steps if step.target == "person"}
        self._let_go(now)

    def look_around(self, sweep, effect, now):
        """Go from view to view (``look_around.Sweep``), and then back to whoever it is with. Whatever ends a performance ends this."""
        self.perform(sweep.plan, effect, now)
        self.run, self.been_away = sweep, True

    def stay(self, effect, now, request, at=None):
        """An exact look has arrived where somebody wanted it and nobody has said "hold still": she goes on looking there, but not like a
        statue. Whoever stands rigid until her lease runs out looks as if she were stuck. ``at`` is where a thing stands that she is to watch."""
        pose, up, down = at or self.motion.pose, *self.stream.pitches[1]

        def near(yaw, pitch):
            pitch = max(up, min(down, pitch))
            far = max(reach(self.stream, pitch), 0.)
            return max(-far, min(far, yaw)), pitch

        def quiet(now):
            return now - max(self.talked_at if self.watch is not None else self.voiced_at, self.voice_until, -1e9)

        self._drop(now, "a new request")
        if self.keeps_looking:
            effect = self._keep(now, pose, near, quiet, effect, request)
        else:
            self.run = Stay(pose.yaw, pose.pitch, near, quiet, until=effect.expires_at - LEAVES_S, request=request, seed=self.rng.random())
        self.effect, self.outcome, self.by_rule, self.lacks = effect, None, False, []
        self.about, self.lost, self.whom, self.been_away = "", set(), {}, True
        self._let_go(now)

    def _keep(self, now, at, near, quiet, effect=None, request=None):
        """She looks there as ``Watch`` has it, without a lease that would end it. Returns the effect it hangs on, which is none. ``effect`` is of an order to
        turn somewhere, and without one it is the thing that Robotics ER follows."""
        yaw, pitch, kind, thing, until, before = at.yaw, at.pitch, "thing", self.follows, math.inf, self.watched
        if effect is not None:
            until, kind, thing = effect.expires_at - LEAVES_S, "view" if self.told_to_watch > self.policy.issued - ASKED_S else "way", ""
            if before is not None and before.lasting and now - before.since < SHOWN_LATELY_S and abs(before.place[0] - yaw) < SAME_DEG:  # "turn back"
                (yaw, pitch), kind, thing = before.place, before.kind, before.thing
            self.policy.resume_attention()
        self.run = self.watched = Watch(yaw, pitch, near, quiet, lambda now: now - max(self.voice_until, -1e9), kind=kind, until=until, thing=thing, request=request, seed=self.rng.random())
        LOG.info("She keeps looking %.0f degrees aside: a %s", yaw, kind)

    @property
    def watch(self):
        """What she watches for somebody until they release her, as a ``Watch``, or None."""
        return self.run if isinstance(self.run, Watch) and self.run.lasting and self.run.outcome is None else None

    def watches(self, now, target):
        """Whether she looks by herself at what Robotics ER follows (``motion.Motion.step``), because it stands still. She breathes there, and her judgment goes
        on. While it moves the writer goes after it. ``target`` is a ``Face`` where the tracker has it, or None when that has just let go of it."""
        if not self.keeps_looking:
            return False
        watch = self.watch
        if target is None:
            if watch is not None and watch.moves(now):  # it was carried off, and is looked for as ever
                self.leave()
            return self.watch is not None
        if watch is None or watch.thing != self.follows:
            if self._held(now) or self.policy.effect is not None or not self.follows:
                return False
            self.stay(None, now, None, target)
        return self.watch.stands(now, target.yaw, target.pitch)

    def watch_there(self, now, thing, yaw, pitch):
        """She has found what somebody wants her to look at, and the tracker cannot follow it. There it stands all the same."""
        self.follows = thing
        self.stay(None, now, None, SimpleNamespace(yaw=yaw, pitch=pitch))

    def turned(self, by):
        """Somebody has turned her by so many degrees to her left, or has put her elsewhere (None)."""
        if by is not None:
            self.watched.place = self.watched.place[0] - by, self.watched.place[1]
        elif self.watched is not self.run:
            self.watched = None
        if self.mind is not None and self.mind.quick is not None:
            self.mind.quick.shown = None if self.watched is None else self.watched.place[0]

    def look_away(self, now):
        """Somebody releases her from what she watches. The tracker lets go of it too, and she looks at whoever asked."""
        if isinstance(self.run, Watch):
            thing = self.run.thing
            self.leave()
            if thing:
                self.policy._take_back_the_gaze()

    def _keep_looking(self, now, seen=()):
        """On every tick with ``keeps_looking``: what goes on there, who speaks meanwhile, and who comes."""
        watch = self.watch
        if self.mind is not None:
            self.mind.watches = watch is not None
            if (quick := self.mind.quick) is not None and isinstance(self.run, Watch):
                quick.show(self.run.place[0])
        if watch is None:
            return
        talks = bool(self.hears_talk(now)) if self.music else now - self.voiced_at < .2
        if talks:
            self.talked_at = now
        if now - self.compared > 1. and self.policy.frames and max(abs(self.motion.vel.yaw), abs(self.motion.vel.pitch)) < 5.:
            _, picture, there = self.policy.frames[-1]
            self.compared = now
            if self.changes(picture, there[2], there[1]) and now >= watch.back_at:
                watch.changed = now
        voice = self._voice(now)
        known = self.home is not None and (voice is None or abs(voice - self.home[1]) < ASIDE_DEG)  # a television gets no glance
        came = next((ident for ident, (at, *_) in self.people.born.items() if now - at < 2.), None) if any(e.kind == "arrive" for e in seen) else None
        watch.hears(now, now - self.voiced_at < .2 and now > self.voice_until, self.people.tracks[came][1:] if came in self.people.tracks else self.home[1:] if known else None, came is not None)
        watch.spoken(now, now <= self.voice_until or talks and (voice is None or abs(voice - watch.place[0]) > ASIDE_DEG / 2), self.music)  # what a film says is no other talk

    def _to_her(self, words):
        """What somebody has said to her with her name. The judgment may have no more than the end of their line, "do you like, Loopy?"."""
        return next((said for text in reversed(self.texts.values()) if (said := by_name(text)) is not None), None) or by_name(words) or ""

    def _somebody_new_calls(self, now, watch):
        """Whether her name comes from elsewhere than from whoever shows her this or from what she looks at. Then it is no question about that, whatever its words: "Hello Loopy, it's nice to be ashore"."""
        call = self.mind.unseen(now)
        if call is None or not call[3] or call[0] <= (watch.began or now) or self.home is None:
            return False
        if call[2] and (shows := self.mind.judge.read.watcher.names.called(self.with_then)):
            return call[2] != shows
        return min(abs(call[1] - self.home[1]), abs(call[1] - watch.place[0])) > ASIDE_DEG

    def _hears_of_it(self, now, text, new):
        """Somebody's words, as they come: whether they are about what she looks at, ask her to keep to it, or release her."""
        run = self.run if isinstance(self.run, Watch) else None
        if run is not None and about_it(new, run.thing):
            run.of_it = now
        if run is not None and shows_it(text, new, run.thing) and (not self.music or now - self.talked_at < LATE_ASK_S):  # and no words of a song
            run.is_shown(now)
        if watch_this(text, new):
            self._keeps_to_it(now, now)
        elif run is not None and look_away(text, new) and (self.judging is None or self.mind.ours(now - LATE_ASK_S, now)):
            self.look_away(now)

    def _keeps_to_it(self, now, at):
        """Somebody has asked her ``at`` that time to go on looking there."""
        self.told_to_watch = max(self.told_to_watch, at)
        if isinstance(run := self.run, Watch):
            run.is_shown(now, keep=True)
            if not run.lasting:
                run.last("view")

    def _signs(self, now):
        """What the quick decision has found in a line of theirs about hands, eyes and the game on her chest. The plain words have had their say by then, at once and also when it doesn't answer."""
        quick = self.mind.quick
        while quick is not None and quick.signs:
            sign = quick.signs.popleft()
            at = now - max(0., quick.t - sign.ended)
            if quick.mode != "on":
                continue
            if sign.of == "hands" and self.hands is not None:
                self.hands.meant(now, sign.what, at)
            elif sign.of == "eyes" and self.keeps_looking and sign.loopy >= .5:
                if sign.what == "stay":
                    self._keeps_to_it(now, at)
                elif (watch := self.watch) is not None and at > (watch.began or now) and at > self.told_to_watch:
                    self.look_away(now)
            elif sign.of == "game" and (chest := getattr(self.policy.host, "chest", None)) is not None:
                chest.enough(at)

    def leave(self):
        """She need not look there any more, and turns back from there without a stop."""
        if self.staying:
            asked, self.run, self.effect, self.step, self.cue_at = self.effect, None, None, None, None
            if asked is not None and self.policy.effect is asked:
                self.policy.resume_attention()

    def blink(self, now, run, since):
        """One quick small dip of her face from ``since`` on, in the pose in which ``run`` has her stand, for a picture that she has just taken (``runtime.album``).
        Whether she does it: not if anybody wants her to be still or may have said stop, nor once the body is at something else."""
        if (run is None or self.run is not run or run.outcome is not None or self.policy.effect is not self.effect or self.doubt or self.statue or self.lent is not None
                or now - self.stepped > GONE_S or self._held(now) or self.hat is not None and self.hat.still(now)):
            return False
        at, stands = self.policy.measured_poses[-1] if self.policy.measured_poses else (-math.inf, None)
        return self.stream.blink(now, since, stands if now - at < .3 else None)

    @property
    def staying(self):
        """Whether she only goes on looking where somebody has asked her to look, which gives way to whatever else is wanted."""
        return isinstance(self.run, Stay)

    def lend(self, now, pose, yaw, pitch):
        """This tick's pose while Robotics ER looks somewhere. The stream takes the head there, so it goes as smoothly as ever and
        stands still soon enough for a sharp picture. People go on talking meanwhile, so it goes on listening."""
        try:
            # This replaces _tick while the search owns the gaze. Without
            # fresh measurements, exposure() cannot place a still image
            # taken at the new heading, even when the head has stopped.
            self.policy.note_pose(now)
            if self.lent != (yaw, pitch):
                self.leave()
                self.been_away = True
                self.lent, self.lent_view, self.due, self.attending = (yaw, pitch), self.near([within(self.stream, yaw, pitch)])[0], 0, None
                self._let_go(now)
                self._look_far(self._spot(*self.lent_view, now), Stop(*self.lent_view, FOUND if self.pleased else SEEKS), now)
            self._notice(now)
            self._think(now)
            if not self.stream.holding.all() and now >= self.nods_until and arrived(self.motion, *self.lent_view):
                self.stream.hold(now, FIELDS)
            if self.hands is not None:
                self._keep_in_hands(now)
            if self.due <= 0:
                self._refresh(now, pose)
            self.due -= 1
            return Pose(*self.stream.sample(now).tolist())
        except Exception as exc:
            self._fail(now, exc)
            return pose

    def nod_at_it(self, now):
        """There it is! The ears went up on the way to it, and now that the head is there it gives it one short nod."""
        if self.lent is not None:
            self._let_go(now)
            self.pleased, self.due, self.nods_until = True, 0, now + NOD_S
            self.stream.react(now, Reaction("start", "nod", self.stream.far, None, "delighted", .6, tempo=.9), asked="")

    def _look_far(self, about, stop, now):
        self.stream.react(now, Reaction("start", "look", about, None, "curious", tempo=PACE[stop.speed]), asked="")
        self.stream.far, self.stream.queued = about, stop.carry(self.stream.queued)
        self._looks_at(now, about, None, "where somebody wanted it" if self.staying else "a search or a look around" if self.lent is None or getattr(getattr(self.policy.host, "embodied", None), "seeking", False) else "Robotics ER")

    def rule(self, rules, ident, now):
        """Take the standing rules of a request, unless it has none to give. What an old rule has begun ends with it."""
        if rules is None:
            return
        self.rules.set(rules, now)
        self.ruler, self.statue = ident, False
        if self.music and self.rules.wait_for("music_start", now):  # "dance while there is music", and there is some
            self.seen.append(Seen("music_start", now))
        if self.run is not None and self.by_rule:
            self.end(now, "its rule was taken back")

    def revoke(self, ident, now):
        """A request was taken back. That ends its standing rules too, and what they have begun."""
        if ident is not None and ident == self.ruler:
            self.rule((), None, now)

    def lose_model(self, now, reason):
        """The model that leads the body will not go on, so neither does its last movement."""
        if self.led and self.run is None:
            self.end(now, reason)

    def react(self, now, reaction, *, epoch=None, keep=(), why="the model"):
        """A model's reaction, or its own. A person's request, hold or performance has the body first.

        Pass the ``stream.epoch`` read when the decision began. One from before a stop is refused.
        """
        if reaction is not None and self.hatted(now):
            reaction = soften(reaction)
        if (reaction is None or self.run is not None or self._held(now) or self.doubt or now - self.stepped > GONE_S or self._slowing()
                or not self.stream.react(now, reaction, epoch=epoch, keep=keep)):
            return False
        if self.feeling:
            self.hands.put_off(now)
        self.asked, self.due, self.attending, self.led = now, 0, None, True
        if reaction.phase in ("start", "revise"):
            self._looks_at(now, reaction.about, reaction.bearing, why)
        if reaction.phase in ("start", "revise") and not (self.move is not None and self.goes_on[1] == reaction.skill and now - self.goes_on[2] < 1.):
            self._close(now)
            label = dict(skill=reaction.skill, about=self._words(reaction.about, reaction.bearing),
                         mood=reaction.mood, note=reaction.note)
            # Of what it does while nobody needs it System 2 gets an account now and then (``judgment.pastime``) and not every look.
            self.news = None if reaction.note == BY_ITSELF else dict(source="autonomous", intent=label, seconds=self._clip_s())
        return True

    def end(self, now, reason):
        """Stop at once, from the next tick on. Nothing decided or planned before this can play after it, and nothing new begins
        before the body rests.

        How long Loopy then keeps still is not decided here: ``_held`` says so on every tick. See the table of orders in v70/DESIGN.md.
        """
        if self.mind is not None:
            self.mind.halt()
        self._drop(now, reason)
        self._silence()
        try:
            self.stream.release()  # a pose the performance held is not held by anybody now
            self.stream.stop(now)
        except Exception as exc:  # a stop must never fail its caller, which may be revoking a session
            self._fail(now, exc)

    def brake(self, now):
        """This tick's pose while the body comes to rest for somebody else, such as a look that Robotics ER asks for, or because
        somebody may have said stop."""
        if self.doubt:
            self.listen(now)
            self.gripped, self.lent = self.gripped or self.lent is not None, None  # Robotics ER may have been leading the head, and does so again afterwards
        lent = self.effect.expires_at if self.effect is not None else math.inf
        if self.run is not None and (self.policy.effect is not self.effect or now >= lent):
            self._drop(now, "a new request")  # nobody asks for it any more, and until the other is done nobody else would notice
        if not self.stream.stopped:
            if self.run is None and not self.doubt:
                self._drop(now, "something else needed the body")
            if self.doubt:
                self.doubt.cue = self.cue_at
            self.cue_at = self.attending = None  # a performance goes on from the step it is in
            self.stream.stop(now)
            self._hush()
            self._silence()
        try:
            return Pose(*self.stream.sample(now).tolist())
        except Exception as exc:
            self._fail(now, exc)
            return self.motion._brake_target(.02)

    def _drop(self, now, reason):
        if self.run is not None:
            self.run.stop(now, reason)
            self.outcome = self.run.outcome
        if self.move is not None:
            self.policy.movements.interrupt(self.move, reason, now)
        self.run = self.effect = self.cue_at = self.step = self.wanted = self.move = self.news = self.attending = self.owed = None
        self.led, self.lacking = False, ""

    def forget(self, now):
        """A sleep ends the standing rules, and gives a failed stream another chance."""
        self.rule((), None, now)
        self.failures, self.fault, self.trial, self.returns = [], None, None, 0

    def wake(self, now, again=False):
        """Nothing seen, heard or played before this moment counts any more. A sense that failed gets another chance. ``again`` if she is only
        lifted because the link was lost: then a stop is still about what she was doing."""
        show = self.doubt, self.stepped, self.shown_at, self.danced_at, self.dancing, self.danced, self.stopped_by
        self.stream = self._new()
        self._notice_anew(now)
        if self.hands is not None and not again:
            self.hands.forget()
            self.taken = self.downs = self.tied = self.feeling = False
            self.stood = None
        self.people.lose()
        if self.wardrobe is not None:
            self.wardrobe.wake()
        if self.aloud is not None and not again:
            self.aloud.wake()
        with self._or_without("mind"):
            if self.mind is not None:
                enough = again and self.mind.judge.read.watcher.enough
                self.mind.wake(now, self.policy.modes)
                self.mind.enough(enough)
        if again:
            self.doubt, self.stepped, self.shown_at, self.danced_at, self.dancing, self.danced, self.stopped_by = show
        for name in ("ears", "eyes", "words"):
            with self._or_without(name):
                if getattr(self, name) is not None:
                    getattr(self, name).forget(now)

    @contextmanager
    def _or_without(self, name):
        """Deaf, blind or dull until the next wake is better than still."""
        try:
            yield
        except Exception as exc:
            LOG.error("The live %s failed (%s). Motion goes on without them", name, type(exc).__name__)
            setattr(self, name, None)

    def call(self):
        """Somebody wants to be looked at, whatever Loopy was busy with of its own accord."""
        self.look_by, self.think_in, self.called = self.policy.host.clock(), 0, True

    def follow(self, who, name="", for_s=None):
        """Somebody has said whom Loopy should be with (``whom.PICKS``). Returns whether that is so now, and what to say about it.
        Its gaze goes there at once, or when it has finished what it was asked to perform."""
        if self.mind is None or self.thought is None:
            return False, "Loopy cannot see who is there"
        now = self.policy.host.clock()
        if who == "speaker" and (side := self.seek(now, asked=True)):
            return True, f"Nobody is in view there, so Loopy turns towards the voice, {side}. Say where you're looking, and not only that you can't see them"
        lost = self.mind.out_of_view(now, who, name) or (self._kept(name, now) if who == "named" and self._person(name) is None else None)
        if who in ("speaker", "other", "named") and lost and (side := self.seek(now, lost, asked=True)):
            return True, f"{lost[2] or 'That one'} is out of view, so Loopy turns to where they were heard or seen last, {side}. Say where you're looking"
        chosen, words = self.mind.choose(self.policy.host.clock(), who, name, for_s, self._person(name) if who == "named" else None)
        if chosen and who != "by_itself":
            self.call()
        return chosen, words

    def seek(self, now, call=None, asked=False):
        """Somebody whom it does not see has spoken to it, or is wanted: (when, where, who). It turns there, and on to that side if there is no
        face, because the array takes what is behind for what is before, and what is far aside for less. By itself it does so
        once for a call, and again whenever it is ``asked`` to and has not found them. Returns the side in words, or "" when there is no such call."""
        call = call or (self.mind.unseen(now) if self.mind is not None and self.thought is not None else None)
        lookout = self.policy.lookout
        if call is None or lookout is None or self._held(now) or self.taken:
            return ""
        at, bearing, who = call[:3]
        way = bearing - self.motion.pose.yaw
        side = "to her left" if way > 0 else "to her right"
        if self.run is not None or self.policy.effect is not None:
            return self.aside if self.sought == at and self.run is self.seeking else ""  # it is on its way
        if self.sought == at and (self.turned_up or not asked):
            return self.aside
        self.turned_up, self.aside, self.sought, self.seen_then = False, side, at, {name for name, called, *_ in self.mind.here() if not who or called != who}
        edge, where = math.copysign(90., way), []
        for b in (bearing, *([(bearing + edge) / 2] if abs(edge - bearing) > 60. else []), edge):
            stop = lookout.within(b, LEVEL)
            where += [stop] if not where or abs(stop[0] - where[-1][0]) > 12. else []
        self.seeking = Sweep(where, lookout.take, lookout.there, pace="slow")
        self.perform(self.seeking.plan, None, now, by_rule=True)
        self.run, self.been_away = self.seeking, True
        lookout.tell(dict(kind="called_by_somebody_out_of_view", **(dict(who=f"{who}, by the voice") if who else {}), doing=f"turning towards the voice, {side}"), self.policy.host.runtime.snapshot.scope, response=False)
        return side

    @property
    def judging(self):
        """Its judgment, while that has eyes and ears, for whoever wants to know whom something was meant for."""
        return self.mind if self.thought is not None and self.policy.host.clock() - self.thought_at < HEARS_S else None

    def offer_direction(self, bearing, speech, now):
        """A microphone bearing relative to the head, about ten times a second. True when it is Loopy who is heard."""
        self.voice_at = now
        self._note_own(now)
        fresh = self.fresh(bearing, speech)  # also what it hears of Loopy, or that would seem new when Loopy falls silent
        if self._mine(now):
            return True
        if fresh:
            at = now - sound_direction.LATE_S
            roll, pitch, yaw = self._turned(at)
            self.sound = now, yaw + bearing
            if self.mind is not None:
                self.mind.scene.toward(at, self.sound[1], speech, bearing, (pitch, roll))
        if not speech:
            return
        recent = [t for t in self.spoke if now - t < 1.]
        self.spoke, self.quiet_due = [*recent, now], True
        if not recent:
            self.talking = False
        elif not self.talking and now - recent[-1] < .35:  # one reading alone is often a noise
            self.talking = True
            self.seen.append(Seen("speech", now))

    def _turned(self, at):
        """Roll, pitch and yaw that the head really had then, which is where it had been sent ``SERVO_S`` before."""
        sent, pose = self.motion.written, self.motion.pose
        times = [t for t, _ in sent]
        return [float(np.interp(at - SERVO_S, times, [row[FIELDS.index(f)] for _, row in sent])) if sent else getattr(pose, f) for f in ("roll", "pitch", "yaw")]

    def offer_words(self, line, text, now, *, mic_interval=None):
        """All the words of somebody's line so far, from the conversation. They count while there is no quick recogniser.

        A stop always does: that recogniser hears nobody while Loopy itself speaks.
        """
        self._obey(now, ("told", line), text, now - TOLD_S)
        # A word in Loopy's upcoming reply can be missing, e.g. a count
        # that ended at "one". A word in the *next* reply must not fire
        # the old gesture. Only an actual later microphone interval is
        # evidence here. The caption for the request itself can be late.
        run = self.run
        if (mic_interval and text.strip() and isinstance(run, PerformanceRun) and run.index == 0
                and not run.outcome and mic_interval[0] > run.start):
            steps = run.plan.steps
            if (run.phase == "wait" and steps[0].when == "word"
                    or steps[0].skill == "wait_turn" and len(steps) > 1 and steps[1].when == "word"):
                run.stop(now, "the next exchange began before the spoken cue")
        if self.mind is not None:
            with self._or_without("mind"):
                self.mind.scene.words(now, line, text, spare=self.words is not None and self.words.fault is None,
                                      mic_interval=mic_interval)

    def listen(self, now):
        """Take in every stop, and pass on every line that the quick recogniser has changed. Nothing here may log what somebody said."""
        if self.fault:
            self._try_again(now)
        self._note_the_show(now)
        self._flinch(now)
        if self.words is not None:
            self._read(now)
        if self.half and now - self.half[3] > HALF_S:
            half, self.half = self.half[:3], None
            self._obey(now, *half, whole=True)
        self._make_up_its_mind(now)

    def _plays(self, now):
        """The dance or the copy of somebody that the body is at, whoever wanted it, or ""."""
        at = self.stream.status(now)
        return at["skill"] if at["stage"] != "rest" and at["skill"] in MUSICAL | COPIES else ""

    def _note_the_show(self, now):
        plays, held = self._plays(now), self.policy.hold_until > now
        step = self.run.plan.steps[self.run.index] if self.run is not None else None
        waits = not held and (step is not None and step.skill in MUSICAL or self.stream.paused is not None and self.stream.status(now)["skill"] in MUSICAL)
        if plays or waits or self.policy.busy() and not held:
            self.shown_at = now
        if plays in MUSICAL or waits:
            self.danced_at, self.dancing = now, (step is not None, tuple(self.rules.rules))

    def _lately(self, at, now):
        """Whether whoever watches still has that in mind. While the body is in other hands, or the link to it is gone, it is as it was
        on the last tick."""
        return (self.stepped if now - self.stepped > GONE_S else now) - at < SHOWN_S

    def _flinch(self, now):
        """The ear for stops is quick and not always right. Rest first, and understand afterwards."""
        heard = ()
        with self._or_without("ears"):
            heard = getattr(self.ears, "stops", tuple)()
        for stop in heard:
            was, plays = self.doubt, self._plays(now)
            busy = was.busy if was else self._lately(self.shown_at, now)
            if self.policy.hold_until > now or not (busy or stop.sure):  # it rests already, or is only talking and wants to be surer
                continue
            if was:
                was.since, was.sure, was.still = now, was.sure or stop.sure, was.still or stop.word in ("freeze", "hold still")
                if stop.at - was.said > WORD_S:  # a second word. What was written down about the first says nothing of this one
                    was.said = stop.at
            else:
                self.stops["heard"] += 1
                LOG.info("Somebody may have said stop %.2f s ago%s", now - stop.at, "" if busy else ", with nothing to stop")
                self.doubt = Doubt(now, stop.at, busy, plays if plays in MUSICAL else "", stop.sure, stop.word in ("freeze", "hold still"))

    def _make_up_its_mind(self, now):
        """Whether it was a stop. Then it is obeyed like any other, and if not, whatever was going on goes on."""
        doubt = self.doubt
        if doubt is None:
            return
        until = doubt.since + (DOUBT_S if doubt.busy or doubt.still or doubt.order else IDLE_DOUBT_S)
        if (doubt.busy or doubt.still) and (doubt.sure or doubt.echoed):
            until = max(until, doubt.said + PATIENT_S)
        if now - doubt.agreed < WHOLE_S and now < until:
            return
        if doubt.order and doubt.order[0] == self.bidden and self.mind is not None and not self.mind.ours(doubt.said - WORD_S, now):
            self.bidden = None
            return self._go_on(now, "it was said to somebody else")
        since = self.policy.hold_until  # it may have been told in so many words already, or the voice has asked for the same meanwhile. Then the hold is still theirs, and "carry on" ends it
        obey = since <= now or bool(doubt.order) and not self.policy.spoken_hold
        # One other word there is what the ear took for a stop. More are somebody who talks on, and of two voices at once the conversation
        # writes down one. Then the stop may have been the other's, and an ear that was sure is believed.
        others = sum(THEN_S[0] < at - doubt.said < THEN_S[1] for at in self.wrote)
        if obey and not doubt.order and not (doubt.busy and (doubt.sure and others != 1 or doubt.echoed and not others)):
            return self._go_on(now, "the conversation has other words" if others else "nobody has written one down")
        if obey:
            order = doubt.order or (("ear", doubt.since), "stop", True)
            self._heed(now, *order, self.texts.get(order[0], "") if order[0] == self.bidden else "")  # a "stop" does not keep her from turning for a picture that is asked for after it
            if self.policy.spoken_hold:
                self.policy.hold_until = max(self.policy.hold_until, since)
        self.stops["obeyed"] += 1
        self.doubt = None
        LOG.info("It was a stop, %s", "as the words say" if doubt.order else "by the ear alone" if doubt.sure else "by two ears")

    def _go_on(self, now, why):
        """It was no stop. Nobody has to hear that what goes on now stood still for a moment."""
        self.goes_on, self.doubt, self.stopped_at = (self.doubt.cue, self.doubt.dance, now), None, -math.inf
        self.stops["taken_back"] += 1
        LOG.info("It was no stop, and what was going on goes on: %s", why)

    def _read(self, now):
        lines, new = {}, []
        with self._or_without("words"):
            lines = {line.key: line for line in self.words.lines()}
            new = [(("quick", key), line) for key, line in lines.items() if self.written.get(key) != line]
        self.written = lines
        for key, line in new:
            self._obey(now, key, line.words, line.ended)
        with self._or_without("mind"):
            for key, line in new if self.mind is not None else ():
                self.mind.scene.write(key, line.began, line.words, line.ended)

    def _obey(self, now, line, text, ended, whole=False):
        """Do at once what somebody, whoever it is, plainly tells Loopy's body. System 2 hears it too, but only answers a second or two later.

        "Stop" and "wait" are for what somebody has asked of it, or for a dance of its own, also when that has just ended. When there is
        nothing of the kind they may be meant for anybody, so its own judgment answers them. But whoever only wants her still ("please halt for a
        while") gets that, too, though she only moves by herself. They may have her in their hands. ``ended`` is when the last word had been said.
        """
        if not whole:
            self.cheers.told(now, line, text, self.judging is None or self.mind.ours(now - LATE_ASK_S, now))
        if self.hands is not None and not whole:
            self.hands.hear(now, line, text)
        before, heard = self.texts.get(line, ""), line[0] == "quick"
        if text != before and before.startswith(text) or heard and begun(text):  # the last word was held back, or is not whole. Nobody has said less than before
            return
        if not whole and HALF_A_GO.search(text) and FRESH_S < now - self.danced[0] < AGAIN_S:  # or the first word of "go to bed" makes her hop
            self.half = line, text, ended, now
            return
        self.half = None if self.half and self.half[0] == line else self.half
        order, last = self.orders(line, text)
        stands = heard and order == "taken back" and not explained(text)  # "halt", and then "halt still". The order stands
        if stands:
            order = ""
        self.texts = dict([*self.texts.items()][-31:]) | {line: text}
        same = text.rstrip(" .,;!?…") == before.rstrip(" .,;!?…")  # the conversation adds a space or a full stop, and gives a line once more when it is over
        new = "" if same and not heard else text[text.rfind(" ", 0, len(commonprefix((before, text)))) + 1:]
        if new and not heard:
            self.wrote.append(ended)
        if new and self.keeps_looking:
            self._hears_of_it(now, text, new)
        plain = order == "stop" and stills(text) and not self._stoppable(now)
        if plain:
            order = "hold"
        elif line == self.bidden and order in ("", "other"):
            order = order if stands or stills(text) else "taken back"  # "stop", and then "it, you silly turnip"
        elif self.doubt and order not in ("hold", "stop") and mentions(new):
            order = again(text) or order
        if plain or line == self.bidden and order not in ("", "other"):
            self.bidden = line if plain else None
        if self.doubt and (order in ("hold", "stop") or ended > self.doubt.said - WORD_S):  # these are the words that it was about, or some after them
            if order in ("hold", "stop"):  # the body rests already, and what follows may still take it back
                order = "hold" if "hold" in self.doubt.order else order  # "Stop. That's enough"
                self.doubt.agreed, self.doubt.order, self.stopped_at = now, (line, order, last), now if last else -math.inf
                return
            if order in ("release", "dance", "go") or order == "taken back" and (not self.doubt.order or line == self.doubt.order[0]):
                self._go_on(now, "the rest of the line makes it something else")
            elif not self.doubt.order and (mentions(new) or line == self.doubt.echoed):
                if heard and not explained(text):  # two ears have the word, and this one may have the rest of the line wrong. The conversation will tell
                    self.doubt.echoed = line
                else:  # that writes pauses and full stops down, so an order would read like one: "The gulls love you. Stop", but "Okay, I'll stop"
                    self._go_on(now, "the line itself tells why")
        elif (new and not heard and order in ("", "other") and self.policy.spoken_hold and mentions(new)
              and any(by == "ear" and -WORD_S < ended - at < ABOUT_S for by, at in self.stopped_by)):
            order = "go"  # nobody had written that stop down, and it was none
        if plain and self.policy.hold_until <= now:  # she rests at once, and is held when nothing follows that makes it something else
            self.doubt, self.stopped_at = Doubt(now, ended, False, "", False, True, now, (line, order, last)), now if last else -math.inf
            self.told_to = text, now
        elif order:
            self._heed(now, line, order, last, text)
        elif line in self.stopped_by:
            self._lengthen(line)

    def _stoppable(self, now):
        """Whether there is anything that a "stop" would end: what somebody has asked of it, a dance of its own, or a look to and fro."""
        self._note_the_show(now)
        asked = self.mind and self.mind.judge.whom.asked
        return self._lately(self.shown_at, now) or bool(asked) and asked.kind == "each"

    def _lengthen(self, line):
        """"Don't move" holds her at once, and only then somebody says "for two minutes"."""
        if self.policy.spoken_hold:
            self.policy.hold_until = max(self.policy.hold_until, self.told_to[1] + min(MAX_SECONDS, lasts(self.texts.get(line, ""))))

    def _heed(self, now, line, order, last, text=""):
        """``text`` is all of the line, for whoever asks for a dance."""
        self._note_the_show(now)
        asked = self.mind and self.mind.judge.whom.asked
        turns = order == "stop" and asked and asked.kind == "each"  # it has been asked to look to and fro, and that has no other end
        if turns:
            self.mind.judge.whom.asked = None
        dances = self.mind and order == "stop" and self._lately(self.danced_at, now)
        if order in ("hold", "stop") and self._lately(self.danced_at, now):
            self.danced = now, *self.dancing
        when, wanted, rules = self.danced
        goes_on = order == "go" and now - when < AGAIN_S and (wanted or self.music)  # "Stop!" and then "Go!" is about the dance
        if dances or (order in ("release", "dance") or goes_on) and self.mind:  # it is not to begin again a moment later because the song goes on
            self.mind.enough(bool(dances))
        back = order == "taken back" and line == self.went  # "go", and then "go to sleep"
        self.went = line if goes_on or order == "go" and self.policy.spoken_hold else None if back else self.went
        held = line in self.stopped_by
        if order in ("hold", "stop") or back:  # words take the ear's place. Two recognisers may have the same stop
            self.stopped_by = {line, *(by for by in self.stopped_by if self.policy.spoken_hold and by[0] != "ear")}
        elif order == "taken back":  # and if one had it wrong the other's stands: "Loopy, wait. Is somebody there?"
            self.stopped_by.discard(line)
        if order == "hold" or back or order == "stop" and (self._lately(self.shown_at, now) or turns or dances):
            self.policy.keep_still(now)
        elif order == "dance" and self.wants_a_please and barked(text) and not (self.music or self.policy.spoken_hold or now - self.danced_at < AGAIN_S):
            pass  # System 2 has heard how it was said, and lets the body dance if that was meant kindly. In a game or to a song nobody has to ask
        elif order in ("release", "dance", "go") or order == "taken back" and held and not self.stopped_by:
            self.policy.let_go()
            if goes_on and rules and not self.rules.rules:  # the stop ended these too, and in a game it is they that begin the dance
                self.rule(rules, None, now)
            if order == "dance" or goes_on and not self.rules.wait_for("music_start", now):
                self._dance(now, text)
        self.stopped_at = now if order in ("hold", "stop") and last else -math.inf
        self.told_to = (text or dict(hold="hold still").get(order, order), now) if order in ("hold", "stop") else self.told_to  # the ear for stops writes nothing down
        if order in ("hold", "stop"):
            self._lengthen(line)

    def _dance(self, now, text):
        """Dance at once, as large as it goes: to the music if there is some, as long as that lasts, or to a beat of its own, until told to stop.
        System 2 hears it too, and may think of something else."""
        if self._held(now) or self.taken or self.run is not None and self.run.plan.steps[self.run.index].skill in DANCES:
            return
        if self.policy.effect is not None:
            self.policy.resume_attention()
        song = self.music and "until" not in text.lower() and "music_stop" in self.cues
        steps = Step(self.rng.choice(DANCES), "speaker", size="maximum", until="music_stop" if song else "stop"), Step("take_bow", "speaker")
        self.perform(Performance(steps if song else steps[:1], style="delighted", timeout_s=MAX_SECONDS), None, now, by_rule=True)

    def overruled(self, args):
        """Whether somebody has told Loopy to stop since a request was made that only now arrives.

        Nothing has been said since, so it cannot be an answer to that. A request to keep still is always welcome.
        """
        return not keeps_still(args) and self.policy.host.clock() - self.stopped_at < LATE_ASK_S

    # The writer's tick.

    def target(self, now, pose):
        """This tick's pose. When planning fails or falls behind, the plan in hand still leads to rest."""
        if self.lent is not None:
            self.lent, self.pleased, self.gripped = None, False, True
        if self.gripped and not self.stream.stopped:  # only held still where Robotics ER looked. A stop meanwhile keeps it so until it ends
            self._let_go(now)
        if self.been_away and not self.policy.busy():
            self.been_away = False
            self.call()
            self.back_to = self.with_then
        try:
            return self._tick(now, pose)
        except Exception as exc:
            self._fail(now, exc)
        try:
            return Pose(*self.stream.sample(now).tolist())
        except Exception:
            self.motion._start_brake()
            return self.motion._brake_target(.02)

    def _fail(self, now, exc):
        where = traceback.extract_tb(exc.__traceback__)[-1]
        self.broken = f"{type(exc).__name__} at {Path(where.filename).name}:{where.lineno}"
        self.failures = [t for t in self.failures if now - t < 60] + [now]
        self.total_failures += 1
        LOG.error("Motion stream failed (%s), %d in a minute. Settling", self.broken, len(self.failures))
        requested = self.effect is not None
        self._drop(now, "the motion planner failed")
        if requested:
            self.policy.resume_attention()
        self.rest_until, self.late = now + REST_S, 0
        with suppress(Exception):
            self.stream.stop(now)

    def _has_had_enough(self, now):
        """Whether it has come back so often lately that somebody should look at the computer. But an evening is long, and has more than two moments in which that is busy."""
        return self.returns >= RETURNS and now - self.back_at < WELL_S

    def _try_again(self, now):
        """It has given up, as a rule because the computer was too busy. After a pause it plans for nobody, and once three plans in a row were quick
        it takes the body back, from where that stands."""
        if now < self.tries_at or self._has_had_enough(now) or not self.policy.ready() or self.policy.hold_until > now or self.policy.effect is not None:
            return
        self.trial, began, took = self.trial or self._new(), self.clock(), math.inf
        with suppress(Exception):
            self.trial.refresh(now, self.motion.pose)
            took = self.clock() - began
        self.quick = self.quick + 1 if took < QUICK_S else 0
        self.tries_at = now + (EVERY / HZ if self.quick else BACK_S)
        if self.quick == STRIKES:
            self.stream, self.trial, self.failures, self.fault, self.quick, self.returns = self._new(), None, [], None, 0, self.returns + 1 if now - self.back_at < WELL_S else 1
            self.back_at = now
            LOG.info("Motion stream on again, %d of %d times in ten minutes", self.returns, RETURNS)
            self._tell_back(now)

    def _tell_back(self, now):
        provider = self.policy.host.provider
        if provider is not None and hasattr(provider, "enqueue_context"):
            asks = getattr(provider, "silent", False)
            provider.enqueue_context("Your body had given up for a while and stood about like furniture. It's yours again." + " Say so in three or four words." * asks,
                                     provenance=f"body:{self.returns}", response=asks, expires_at=now + 5)

    def _weigh(self, now):
        """How far the head stands from where it was told to be, in pitch, whenever both have been still for half a second. On the robot it stands
        up to four degrees higher, by its weight, its neck stretched out in company and the play in its gears."""
        told = [p[1] for t, p in self.motion.written if now - t < STILL_S]
        there = [p[1] for t, p in itertools.takewhile(lambda row: now - row[0] < STILL_S, reversed(self.policy.measured_poses))]
        if len(told) > 20 and len(there) > 4 and max(np.ptp(told), np.ptp(there)) < 1.:
            off = min(SAG_MOST, max(-SAG_MOST, float(np.mean(there) - np.mean(told))))
            self.stream.sag += (off - self.stream.sag) * EVERY / HZ / SAG_S

    def _tick(self, now, pose):
        away, self.stepped = now - self.stepped > GONE_S, now
        self.policy.note_pose(now)
        if now < self.rest_until:
            if away:
                self.stream.stop(now)
            return Pose(*self.stream.sample(now).tolist())
        if self.broken is not None:
            self.fault = self.broken if len(self.failures) >= STRIKES else None
            self.stream, self.broken = self._new(), None  # the old plan may be half written
            if self.fault:
                self.tries_at = now + BACK_S
                LOG.error("Motion stream off" + (" for ten minutes, or until the next wake" if self._has_had_enough(now) else ""))
                return pose
        if away:
            # Something else moved the body, or nothing did for a while. Start from there, and not with what went on before.
            self.stream.plan = self.stream.queued = self.stream.paused = self.cue_at = self.attending = None
            self.led = False
            self.due = 0
        seen = self._notice(now)
        if self.hands is not None:
            self.handle(now)
        self.stream.voiced, self.stream.gentle = now <= self.voice_until, self.hatted(now) or self.taken
        self._think(now)
        if self.keeps_looking:
            self._keep_looking(now, seen)
        self._govern(now, seen, away)
        with self._or_without("player"):
            self._hum(now)
            self._cheer(now, seen)
        if self.aloud is not None:
            with self._or_without("aloud"):
                self.aloud.step(now)
        self._shiver(now)
        if self.hands is not None:
            self._keep_in_hands(now)
        if self.due <= 0:
            self._refresh(now, pose)
        self.due -= 1
        return Pose(*self.stream.sample(now).tolist())

    def _held(self, now):
        """Someone or something ahead of the stream wants the body still, or for itself."""
        policy = self.policy
        return not policy.active() or policy.hold_until > now or policy.precise_request is not None or self.downs or self.hat is not None and self.hat.still(now) and not self.frozen

    @property
    def frozen(self):
        """Whether it was asked to be still and does nothing else. Hands at her hat don't end that."""
        return self.run is not None and all(step.skill in FREEZES for step in self.run.plan.steps)

    def keeps_still(self, now):
        """The same, or in a game in which she does so while there is no music."""
        return self.frozen or self.statue and not self.music or self._plays_statue(now)

    def hatted(self, now):
        return self.hat is not None and self.hat.worn(now)

    def _slowing(self):
        """A stopped body that has not come to rest yet."""
        vel = self.motion.vel
        return self.stream.stopped and (not self.motion.at_rest() or max(abs(vel.right), abs(vel.left)) > 1.)

    def _let_go(self, now):
        """End a stop and every hold, except on what the performance has to leave alone."""
        self.gripped = False
        kept = () if self.run is None else self.run.plan.kept.difference(KEEP["gaze"])  # leaving the gaze alone lets it go on
        if self.taken:
            kept = {*kept, "body"}
        if self.feeling:
            self.feeling = False
            self.hands.put_off(now)
        self.stream.release([f for f in FIELDS if f not in kept])
        if kept:
            self.stream.hold(now, tuple(kept))

    def _govern(self, now, seen, away=False):
        if self.run is not None and self.policy.effect is not self.effect:
            self.end(now, "a new request")
        if self._held(now):
            if self.run is not None or not self.stream.stopped:
                self.end(now, "interrupted")
            return
        self._heed_rules(now, () if away else seen)
        if self.run is not None:
            self._play(now, seen)
            self._heed_rules(now, seen)  # what ended a dance may be what another rule waits for
        if self.statue and not self.music and self.run is None and self.policy.effect is None:
            self.perform(STATUE, None, now, by_rule=True)
        if self.run is None and self.thought is None:
            self._attend(now)

    def _plays_statue(self, now):
        """Whether she stands still only because the music has stopped, and not because anybody wants her to."""
        if self.run is None:
            at, last = self.stream.status(now), self.mind.log.issued[-1:] if self.mind is not None else ()
            return (at["skill"], at["stage"]) == ("freeze", "held") and bool(last) and (last[0]["skill"], last[0]["note"]) == ("freeze", "music stopped")
        cue, steps = self.run.cue, self.run.plan.steps
        if cue is None or cue.step.skill != "freeze" or cue.phase == "wait":
            return False
        return self.by_rule and self.rules.wait_for("music_start", now) or cue.index > 0 and steps[cue.index - 1].until == "music_stop"

    def _shiver(self, now):
        """In the freeze dance she can hardly hold the pose: now and then her ears give her away. The owner saw them tremble once and wanted that for
        a scare. "Stop!" and "hold that pose" never come here, and they end it on the next tick."""
        if self._held(now) or self.stream.stopped or not self._plays_statue(now):
            self.shiver_at = None
        elif self.shiver_at is None:
            self.shiver_at = now + self.rng.uniform(*SHIVER_S) if self.rng.random() < SHIVER_ODDS else math.inf
        elif now >= self.shiver_at and (self.run is None or self.run.cue.ends_at - now > 1.2) and self.stream.shiver(now):
            self.shiver_at = now + self.rng.uniform(*SHIVER_NEXT_S)

    def _heed_rules(self, now, seen):
        """Begin what somebody has asked for whenever this happens, unless something else has the body. A freeze that a rule has begun gives way."""
        free = self.run is None or self.by_rule and all(s.skill in FREEZES for s in self.run.plan.steps)
        if free and self.policy.effect is None and (plan := self.rules.advance(now, seen)) is not None and not (self.taken and any(s.skill in MUSICAL for s in plan.steps)):
            self.perform(plan, None, now, by_rule=True)

    def _refresh(self, now, pose):
        began = self.clock()
        self._weigh(now)
        rows = self.stream.refresh(now, pose, self._tracks(), self.beat or (self.player and self.humming and self.humming[1]))
        took = self.clock() - began
        self.late = self.late + 1 if took > LATE_S else 0
        if took > STUCK_S or self.late >= STRIKES:
            raise Overrun
        self.due = EVERY
        if self.news is not None and self.wanted is None:
            self._announce(now, rows, pose)

    # A performance.

    def _play(self, now, seen):
        rep = self._rep(now)
        known = len(self.run.history)
        cue = self.run.advance(now, (*seen, Seen("rep", now, step=self.cue_at[0])) if rep else seen)
        for _, index, what in self.run.history[known:]:
            if what == "missed":
                self._miss(self.run.plan.steps[index], "its word was over before its turn", now)
        begun = self.cue_at is not None  # not after something else had the body, as then the same step only goes on
        if self.lacking and (cue is None or (cue.index, cue.phase, cue.since) != self.cue_at and (begun or cue.step is not self.step)):
            self._miss(self.step, self.lacking, now)
            self.wanted = self.news = None
            self.lacking = ""
        if cue is None:
            return self._finish(now)
        if (cue.index, cue.phase, cue.since) != self.cue_at:
            self.cue_at = cue.index, cue.phase, cue.since
            self._enter(cue, now)
        elif rep and cue.step.skill not in LOOPING and cue.step.target != "view":  # a look around knows by itself when it has arrived
            self._ask(cue.step, now)
        if cue.phase == "wait" and self.step is None:
            self._attend(now)  # nothing has begun yet
        if self.move is not None:
            self.move.duration = max(self.move.duration, now - self.move.start + .04)

    def _enter(self, cue, now):
        if cue.phase == "hold":
            self.stream.hold(now, FIELDS)
        elif cue.phase == "move":
            again = self.goes_on[0] == self.cue_at
            if not again:
                self._close(now)
            self.missed = False
            self._ask(cue.step, now)
            if cue.step.target == "view":  # the whole look around has one receipt of its own
                return self._look_far(self.about, cue.step, now)
            if again:
                return
            seconds = self._clip_s() * cue.reps_left if cue.reps_left else cue.ends_at - now
            about = self._words(cue.step.target, None, cue.step.name)
            self.news = dict(source="performance", gesture=cue.step.skill.replace("_", " "), directed=True, seconds=seconds,
                             intent=dict(skill=cue.step.skill, about=about, mood=self._mood()))
        elif self.step is not None and self.step.skill in LASTING and self.step.skill not in FREEZES:
            # Waiting for its next cue, a dance does not go on by itself.
            self._close(now)
            self.stream.react(now, Reaction("finish", self.step.skill))
            self.due = 0

    def _ask(self, step, now):
        self._let_go(now)
        self.step, self.asked, self.played, self.second, self.due, self.wanted, self.lacking = step, now, False, 0., 0, None, ""
        if step.skill in FREEZES:
            self.stream.hold(now, FIELDS)
            return
        keep = self.run.plan.kept
        side = step.name if step.target == "direction" else ""
        aside = side and step.skill in MEANT  # a tilt to the left is no look to the left
        copies, gazes = step.skill == "copy_head", not keep & set(KEEP["gaze"])
        whom = self._aim(step, now) if not aside and (gazes or copies) else ""
        self.about = whom if gazes else ""
        self.wanted = (Reaction("start", step.skill, self.about, None, self._mood(), SIZE[step.size], PACE[step.speed]),
                       dict(keep=tuple(keep), asked=side))
        self._begin(now)
        if copies:
            self.stream.mirror.copy(whom)  # whoever was named, also without a look at them

    def _begin(self, now):
        """No dance begins right after the beat has gone, because the song may be over. Then it is asked for again on every tick."""
        reaction, how = self.wanted
        self.lacking = "the music had just stopped"
        if self.stream.react(now, reaction, **how):
            self.wanted, self.lacking, self.asked, self.due = None, "", now, 0

    def _rep(self, now):
        """Whether the repetition being played has just finished."""
        if self.step is None or self.cue_at is None or self.cue_at[1] != "move" or self.step.skill in FREEZES:
            return False
        if self.wanted is not None:
            self._begin(now)
            return False
        if now - self.asked < TAKES_S:
            return False
        at = self.stream.status(now)
        playing = at["skill"] == self.step.skill and at["stage"] == "play"
        if (self.stream.queued is not None or self.stream.paused is not None) and not playing:
            return False  # it waits for room, or for the music to go on
        again = playing and self.played and at["second"] < self.second - .2  # a loop came round
        if playing:
            self.second = at["second"]
        # A skill without a clip is a gaze move. It is over once the head has arrived.
        over = self.played and not playing or not self.played and at["stage"] == "rest" and now - self.asked > .6
        self.played = playing or self.played
        if over and self.step.skill in SCRIPTS:
            vel = self.motion.vel
            over = not self.stream.script and max(abs(vel.yaw), abs(vel.pitch), abs(vel.body)) < 5
        shown = self.stream.mirror.shown
        if self.step.skill in COPIES and shown > max(self.copied_at, self.cue_at[2]):  # going along with them was the copy
            self.copied_at, self.lacking, self.played, self.asked = shown, "", False, now
            return True
        if over and not self.played and self.step.skill in COPIES:  # it goes on waiting for somebody to do something, and that is no repetition
            if self.step.skill not in LOOPING:
                self._ask(self.step, now)
            self.asked, self.lacking = now, "there was nothing to copy" if self.step.reps else ""
            return False
        if self.played and self.step.skill in COPIES:
            self.lacking = ""
        if over:
            shows = self.step.skill not in QUIETLY and self.bank.clips(self.step.skill)
            unseen = shows and not (self.played and self.stream.seen(self.step.skill))
            self.played, self.asked = False, now
            if unseen and not self.missed:  # nobody saw that one, so once more
                self.missed = True
                self._ask(self.step, now)
                return False
            if unseen:
                self._miss(self.step, "there was no room for it to be seen", now)
            self.missed = False
        return again or over

    def _miss(self, step, reason, now):
        """A step, or one of its repetitions, was not shown. The performance goes on, but it will not have been carried out."""
        self.lacks.append(step.skill.replace("_", " "))
        self._report(step, reason, now)

    def _finish(self, now):
        run, phase = self.run, self.cue_at and self.cue_at[1]
        self.outcome = run.outcome + (" without " + ", ".join(dict.fromkeys(self.lacks))) * bool(self.lacks)
        if run.outcome == "timeout" and phase in (None, "wait"):
            self._report(run.plan.steps[run.index], "its cue never came", now, timed_out=True)
        elif run.outcome == "finished" or self.move is None:
            self._close(now)
        else:
            self.policy.movements.interrupt(self.move, run.outcome, now)
        requested, begun, steps = self.effect, self.step is not None, run.plan.steps
        if self.staying and run.outcome == "finished" and self.policy.lookout is not None:  # or she would have to make up why she looks elsewhere now
            self.policy.lookout.tell(dict(kind="turning_back", why=run.why + ", so you are turning back by yourself"), self.policy.host.runtime.snapshot.scope, response=False)
        if isinstance(run, Watch) and run.thing:
            self.policy._take_back_the_gaze()  # the tracker may still have it, and would have her look there anew
        plays = any(s.until == "music_stop" for s in steps) or self.statue and all(s.skill in FREEZES for s in steps)
        self.statue = self.by_rule and plays and run.outcome == "finished" and self.rules.wait_for("music_start", now)
        self.run = self.effect = self.step = self.move = self.cue_at = self.attending = None
        if run.outcome != "finished" and begun:
            self.end(now, run.outcome)
        else:  # it keeps the pose it ended in, but neither goes on nor wakes what a freeze had covered
            self.stream.react(now, Reaction("finish", self.stream.status(now)["skill"]))
            self._let_go(now)
            self.due = 0
        if requested is not None:
            self.policy.resume_attention()

    # Its own judgment, when nothing else is asked.

    def goes_on_judging(self, now):
        """While an exact movement or the pose it ended in has the body, which may be for twenty seconds. Without this nobody could tell in that time whom
        a line is for, nor what it asks. None of this moves her, since somebody else holds her. Only the quick decision needs it so far."""
        if self.mind is None or self.mind.quick is None or self.mind.quick.mode != "on" or self.broken is not None:
            return
        try:
            self._notice(now)
            self._think(now)
        except Exception as exc:
            self._fail(now, exc)

    def _think(self, now):
        """Ask every 80 ms what Loopy would do of its own accord. It needs to see, so without the live eyes it only attends."""
        if self.mind is None or not self.watching:
            if self.thought is not None:
                self.thought = self.attending = self.stream.carriage = None
                self.stream.hushed = False
                self.stream.mirror.who = ""
            return
        self.think_in -= 1
        if self.think_in >= 0:
            return
        self.think_in = EVERY - 1
        held, said = self._held(now), None
        asked = not held and (self.run is not None or self.policy.effect is not None or self.lent is not None)  # "hold still" is no request with a last pose to it
        with self._or_without("mind"):
            if self.thought is None:
                self.mind.sees_again(now)
            self.mind.scene.speaks(*self._voices(now))
            self.mind.judge.read.watcher.answers = self.motion.expression.env.is_speaking(now + SOON_S)
            said = self.mind.step(now, self.stream, facing=(self.motion.pose.yaw, self.motion.pose.pitch),
                                  modes=self.policy.conversational_state(now)[2], held=held, asked=asked, about=self.about)
        try:
            self._signs(now)
        except Exception as exc:  # each of them is taken off the list before it is looked at, so this one is gone
            LOG.error("Nothing comes of what a line said about hands, eyes or a game (%s)", type(exc).__name__)
        if self.look_by is None and (self.thought is None or self.stream.stopped):
            self.look_by = now + FIND_S
        self.thought, self.thought_at = said, now
        if said is None or self.lent is not None:
            return
        if said.partner in said.tracks and not self.been_away and not self.called:
            self.home, self.with_then = said.tracks[said.partner], self.mind.company.who
        if (watch := self.watch) is not None:
            if self.mind.calls_her(now, watch.began or now, lambda words: asks_of_it(self._to_her(words), watch.thing)) or self._somebody_new_calls(now, watch):
                self.look_away(now)
        elif self.staying and self.mind.calls_her(now, self.policy.issued):
            self.leave()  # and does not go on looking there, as if she had not heard
        elif self.seeking is not None and self.run is self.seeking:
            if self.mind.comes_in(now, self.motion.pose.yaw, self.seen_then):
                self.run.stop(now, "there they are")
                self.turned_up = True
        elif not asked and not held and (call := self.mind.unseen(now)) and call[0] != self.sought and call[3]:
            self.seek(now)
        meant = max((began for (own, began), line in self.mind.meanings.lines.items() if not own and line["act"] == "stop" and line["p"] >= SURE), default=-math.inf)
        if meant > self.meant:  # "chill out", which ``orders`` does not know
            self.meant = meant
            if self.policy.busy():
                self.policy.keep_still(now)
                held = True
        if self.wardrobe is not None:
            self.wardrobe.awake_after_all(now, said.scene)
        mirror = self.stream.mirror
        mirror.who, mirror.strength, mirror.lead = self.mind.company.who, said.strength, said.lead
        self.stream.carriage, self.stream.hushed = said.carriage, said.hush
        self._tell_company(now, said.partner)
        if held or self._slowing():
            return
        if said.reflex is not None:
            kind, bearing, size = said.reflex
            self.stream.reflex(now, "wince" if self.mind.mood in SORRY else kind, bearing=bearing, size=size)
        reaction, why = said.reaction, self.mind.judge.why
        hatted = self.wardrobe(now, said.scene, said.partner) if self.wardrobe is not None and not asked else None
        if self.wardrobe is not None and (fact := self.wardrobe.fact(now)) is not None:
            self.wardrobe.woken = not self.policy.host.hats.say(fact, False)
        if hatted is not None:
            reaction, why = hatted, "a hat"
        elif self.look_by is not None and not (asked and self.called):
            home = self._spot(*self.home[1:], now, f"home{self.home[0]:.2f}") if self.home else ""
            # Whoever asked waits for the answer where they were, unless somebody else has said something to her or been chosen since.
            others = home and self.mind.company.who != self.back_to and self.back_to and self.mind.judge.whom.who in ("", self.back_to)
            who = home if others else said.partner or self._someone(now)[0] or home
            if self.called or reaction is None or reaction.phase != "start" or reaction.about in ("", "self"):  # nothing it has to answer first
                reaction = first_look(who, self._mood()) if who or now >= self.look_by else None
                why = "back to whoever asked" if self.back_to else "called" if self.called else "a first look"
            if reaction is not None:
                self.look_by, self.called, self.back_to = None, False, ""
        if spot := self._on_screen(now, asked or reaction is not None or said.hush):
            reaction, why = glance(spot), "people on a screen"
        if reaction is not None and self.hatted(now):
            reaction = soften(reaction)  # which is also what she remembers having done
            if reaction.phase == "start" and reaction.skill == self._plays(now):  # she had wanted a wilder dance than this sway, and would begin it anew every other second
                reaction = None if reaction.about == self.mind.company.about else replace(reaction, phase="revise")
        if reaction is not None and self.taken:
            reaction = self._in_hands(reaction)
        if reaction is not None and not asked:
            # Sympathy stays with the face it is for, whatever the clip would do with the head.
            keep = ("yaw", "body") if reaction.about and reaction.mood in SORRY else ()
            if self.react(now, reaction, keep=keep, why=why):
                if self.aloud is not None:
                    self.aloud.thought(reaction, self.mind.pastime.offered)
                self.led = False  # it goes on judging, so nothing here takes over after a while
                self.mind.took(now, reaction)
                if hatted is not None:
                    self.look_by, self.back_to = None, ""  # it is about whoever is there, and a first look at them would cut it short
                    if (told := self.wardrobe.done(now)) is not None:
                        self.policy.host.hats.say(*told)
        elif self.move is not None and self.run is None and self.move is not self.company:
            if self.stream.status(now)["stage"] == "rest" and now - self.asked > .3:
                self._close(now)
            else:
                self.move.duration = max(self.move.duration, now - self.move.start + .04)

    def _on_screen(self, now, busy):
        """While she is being shown to people, some of them may be on a laptop that somebody holds up. The eyes look closer then. Returns the
        place of a face there that is worth a glance, or "". What hangs on a wall is looked at by nobody."""
        shown, finds = self.mind.shown(now), getattr(self.eyes, "on_screen", None)
        if finds is None:
            return ""
        self.eyes.closer = shown
        faces = finds(now) if shown else ()
        if busy or self.stream.status(now)["stage"] == "play":
            self.mind.on_screen = len(faces)
            return ""
        near = min(faces, key=lambda f: abs(f[0] - self.motion.pose.yaw), default=None)
        return self._spot(near[0], -near[1], now) if self.mind.sees_on_screen(now, len(faces)) else ""

    def _voices(self, now):
        """(voice, from, until) of whoever has been speaking, as far as voices can be told apart, and the turns of those with whose they were by
        the gallery. It is about half a second behind, and the name one."""
        diarizer = getattr(getattr(self.policy.host, "hub", None), "diarization", None)
        heard = diarizer.recent(now) if diarizer is not None and diarizer.mode == "on" else None
        names = getattr(diarizer, "voice", None)
        self.mind.judge.read.watcher.enrolled = names.gallery.profiles if names is not None else ()
        return [(s.speaker, s.start, s.end) for s in heard.spans] if heard else (), names.says(now) if names is not None and heard else ()

    # Attention, when nothing else is asked.

    def _attend(self, now):
        """Watch whoever is there, with the mood of the conversation in the posture."""
        if self.stream.queued is not None or self._slowing():
            return
        since, busy = now - self.asked, self.stream.status(now)["stage"] != "rest" or self.stream.script
        if self.led and (since < DWELL_S or busy and since < LEASH_S):
            if self.move is not None:
                self.move.duration = max(self.move.duration, now - self.move.start + .04)
            return
        self.led = False
        self._close(now)
        want = self._someone(now), self._mood()
        if want == self.attending:
            return
        self._let_go(now)
        (about, bearing), mood = want
        phase = "revise" if self.attending is not None else "start"
        self.stream.react(now, Reaction(phase, "look", about, bearing, mood))
        self._looks_at(now, about, bearing, "whoever is there")
        self.attending, self.asked, self.due = want, now, 0

    def _someone(self, now):
        """(track id, bearing) to rest the gaze on."""
        policy = self.policy
        if policy.seeking_speaker(now) and not (self.watching and self.people.main(now)):
            face = policy.speaker_target
            return self._spot(face.yaw, face.pitch, now, f"seek{face.seen:.2f}"), None
        if not self.motion.tracking:
            return "", None
        current = self.attending[0][0] if self.attending else None
        who = self.people.main(now, self._voice(now), current)
        if who is not None:
            self.met_at = now
            return who, None
        # A person out of sight for a moment is still where they were.
        return (current or "", None) if now - self.met_at < ALONE_S else ("", 0.)

    def _mood(self):
        if self.run is not None:
            asked = self.run.plan.style.casefold()
            named = next((mood for mood in MOODS if mood in asked), None)
            if named:
                return named
        return AFFECT_MOOD[self.policy.conversational_state(self.policy.host.clock())[1]]

    # Where things are, and who is who.

    def _tracks(self):
        """Everybody and everything the gaze may follow, each as last seen, whoever saw it."""
        known = dict(self.spots)
        for tracks in (self.people.tracks, self.thought.tracks if self.thought else {}):
            known.update({ident: at for ident, at in tracks.items() if ident not in known or at[0] > known[ident][0]})
        return known

    def _person(self, name):
        """The track of the one person here who goes by this name, a real one, a label on System 2's dashboard, whom her judgment calls that, or a side. None for nobody."""
        now = self.policy.host.clock()
        here = {ident: at for ident, at in self.people.tracks.items() if now - at[0] < HERE_S}
        if way := _side(name):
            ident = max(here, key=lambda i: way * here[i][1], default=None)
            return ident if ident is not None and way * here[ident][1] > -12 else None
        find = getattr(getattr(self.policy.host, "perception", None), "person_box", None)
        box, word = find(name) if find else None, name.strip().casefold()
        names = self.mind.judge.read.watcher.names if self.mind is not None else None
        if box is None and word and names is not None and (known := next((i for i in here if names.called(names.get(i, "")).casefold() == word), None)) is not None:
            return known
        if box is None and (kept := self._kept(name, now)):
            ident = min(here, key=lambda i: abs(here[i][1] - kept[1]), default=None)
            return ident if ident is not None and abs(here[ident][1] - kept[1]) < 12 else None
        return box and self._face_at(box, here)

    def _kept(self, name, now):
        """(when, where, who) of somebody whom only the keepsake knows by this name, because it has just got it back, or None."""
        people = getattr(getattr(self.policy.host, "keepsake", None), "people", ())
        p = next((p for p in people if p.name and p.name.casefold() == name.strip().casefold() and now - p.seen < KEPT_S), None)
        return None if p is None or self.mind is not None and self.mind.judge.read.watcher.names.goes_by(p.name) else (round(p.seen, 1), p.yaw, p.name)

    def _face_at(self, box, here):
        """The track of whoever has their face at this place in the picture."""
        faces = [((c.x, c.y, c.x + c.width, c.y + c.height), c.yaw, c.pitch) for c in getattr(self.motion.observation, "candidates", ())]
        if sight := self._sight():
            faces = [(p.head, p.bearing, -p.elevation) for p in sight[3] if p.seen_at == sight[1]]
        near = min(faces, key=lambda f: _between(f[0], box), default=None)
        if near is None or _between(near[0], box) > max(.1, .7 * (box[2] - box[0])):
            return None
        return one_to_one(((apart((yaw, pitch, 1.), (*near[1:], 1.)),), ident, 0) for ident, (_, yaw, pitch) in here.items()).get(0)

    def _spot(self, yaw, pitch, now, name=None):
        """A fixed place as a track, since a bearing alone cannot say how high to look."""
        if name is None:
            self.serial += 1
            name = f"spot{self.serial}"
        if name not in self.spots:
            self.spots = dict([*self.spots.items()][-3:]) | {name: (now, min(GAZE_YAW_MAX, max(-GAZE_YAW_MAX, yaw)), pitch)}
        return name

    def _aim(self, step, now):
        """The track id a step points at, or "" to leave the gaze where it is."""
        pose, k, voice = self.motion.pose, TURN[step.size], self._voice(now)
        stays = self.thought is not None and self.mind.judge.whom.chosen  # then whoever speaks does not matter
        who = self.people.main(now, None if stays else voice, self.thought.partner if self.thought else None)
        if step.target == "speaker" or step.skill == "copy_head" and not step.target:
            if step.skill == "copy_head":  # whoever speaks or is there as it begins, for all of it
                if who:
                    self.whom.setdefault(step.name, who)
                who = self._named(step, now)
            return who or ("" if voice is None else self._spot(voice, LEVEL, now))
        if step.target == "person":
            return self._named(step, now)
        if step.target == "direction":
            if step.name == "ahead":
                return self._spot(0., LEVEL, now)
            return self._spot(*toward(step.name, pose.yaw, pose.pitch, k), now)
        if step.target == "view":
            return self._spot(step.yaw, step.pitch, now)
        if step.target == "away":
            yaw = self.people.tracks[who][1] if who else pose.yaw
            return self._spot(yaw - math.copysign(40., yaw), -5., now)
        if step.target == "sound":
            heard = self.mind and self.mind.scene.where(now, "sound")  # from all that the array said of it, and not its last word alone
            heard = self.sound[1] if heard is None and self.sound and now - self.sound[0] < 10 else heard
            return "" if heard is None else self._spot(heard, LEVEL, now)
        found = self._object(step.name) if step.target == "object" else None
        return self._spot(*found, now) if found else ""

    def _named(self, step, now):
        """The track of whoever a step names, for all of it. System 2 hears once of somebody lost. A name may find them again under
        another track, but a side says only who stood there at first, and Loopy waits for whom it copies. Nobody takes their place."""
        copies, name, names = step.skill == "copy_head", step.name, self.stream.mirror.names
        who = self.whom.get(name) or ""
        seen = max((at for ident, (at, *_) in self._tracks().items() if names.get(ident, ident) == names.get(who, who)), default=-math.inf)
        here = now - seen <= (SIGHT_S if copies else People.FORGET_S)  # an old track of theirs is not told of again while they keep still
        if not here and name and not (who and _side(name)) and (found := self._person(name)):
            self.whom[name], who, here = found, found, True
        if here:
            self.lost.discard(name)
        elif name not in self.lost:
            self.lost.add(name)
            self._report(step, f"{name or 'the person to copy'} is out of sight", now)
        return who if here or copies else ""

    def _object(self, name):
        find = getattr(getattr(self.policy.host, "embodied", None), "object_bearing", None)
        return find(name) if find else None

    def _voice(self, now):
        """The bearing of a voice heard just now, from all that was heard of it, or else from at least three readings that agree."""
        if self.mind is not None and (known := self.mind.scene.where(now, "voice")) is not None:
            return known
        bearings = sorted(h for t, h in self.policy.voice_headings if now - t < 1.5)
        middle = bearings[len(bearings) // 2] if len(bearings) >= 3 else None
        return middle if middle is not None and bearings[-1] - bearings[0] < 24 else None

    def _looks_at(self, now, about, bearing, why):
        """Write down where the gaze goes, for the status, so that somebody can find out later why she looked there."""
        at = self._tracks().get(about)
        yaw, pitch = at[1:] if at else (bearing, None)
        if yaw is None or self.looks and (self.looks[-1]["track"], self.looks[-1]["why"]) == (about, why) and abs(self.looks[-1]["yaw"] - yaw) < 5:
            return
        names = self.mind.judge.read.watcher.names if self.mind is not None else {}
        born = self.people.born.get(about)
        self.looks.append(dict(at=round(now, 2), to=self._words(about, yaw), track=about, who=names.get(about, ""), yaw=round(float(yaw)), pitch=None if pitch is None else round(float(pitch)),
                               known_s=None if born is None else round(now - born[0], 1), why=why))

    def _words(self, about, bearing, name=""):
        """Plain words for System 2. A track id never leaves this module."""
        spot = self.people.tracks.get(about)
        if spot is not None:
            bearing = spot[1]
        words = ((self.mind.called(about) if self.mind else "") or "person" if spot is not None else name or
                 dict(speaker="the speaker", person="person", sound="sound", self="myself").get(about, ""))
        if bearing is None or about == "self":
            return words
        side = "ahead" if abs(bearing) < 12 else "behind me" if abs(bearing) > BEHIND else "left" if bearing > 0 else "right"
        return f"{words}, {side}" if words else side

    # What Play can really notice.

    def _notice(self, now):
        """Everything observed since the last tick, without what Loopy caused."""
        self._note_own(now)
        if max(abs(self.motion.vel.right), abs(self.motion.vel.left)) > WHIRR_DPS:
            self.whirred.append(now)
        self._watch(now)
        if self.quiet_due and self.spoke and now - max(self.spoke[-1], self.own[1]) >= SILENCE_S:
            self.quiet_due, self.quiet_at = False, now
            self.seen.append(Seen("silence", now))
        if self.ears is not None:
            self._hear(now)
        self.listen(now)
        if self.watching:
            self._gestures(now)
        self._listen_to_self(now)
        if self.mind is not None:
            with self._or_without("mind"):
                self.mind.scene.pulse(now, self.beat, self.taps)
        seen = tuple(self.seen)
        self.seen.clear()
        return seen

    def _hear(self, now):
        self.beat, self.taps, heard, harks, names, begun, voice = None, (), (), (), (), (), None
        with self._or_without("ears"):  # a fault of the ears is none of the mind, which goes on without them
            ears = self.ears
            if self.motion.written and hasattr(ears, "moved"):
                at, pose = self.motion.written[-1]
                ears.moved(self.whirr(at, pose), at)
            self.beat, heard = ears.beat(now), [e for e in ears.heard(now) if e.kind in ears.reports]
            if self.mind is not None:
                self.taps, harks, names, voice = ears.taps, ears.harks(), list(ears.names(now)), ears.speaking(now)
                begun = getattr(ears, "begun", tuple)()
        if self.ears is None:
            self.beat, self.taps = None, ()  # nobody would ever say that the song is over
        heard = [e for e in heard if self._new_to_me(e, now)]
        self.seen.extend(heard)
        if self.mind is not None:
            with self._or_without("mind"):
                mirror = self.stream.mirror
                self.voiced_at = self.voiced_at if voice is None else now
                self.lag = min(self.lag, now - harks[-1].at) if harks else self.lag
                for h in harks:  # several may come in one go, and each keeps its place
                    mirror.hear(h.at + self.lag, h.level, h.speech if now - self.voiced_at < VOICED_S else 0., h.rise)
                if self.taps and self.taps != self.tapped:  # Loopy copies the taps that it was told of
                    self.tapped = self.taps
                    mirror.voice.taps = deque((at + self.lag for at in self.taps), mirror.voice.taps.maxlen)
                self.mind.scene.room(harks, voice is not None)
                for at in begun:
                    if not self._mine(at) and not any(0 < at - t < .3 + SERVO_S for t in self.whirred):
                        self.mind.scene.begin(at)
                for e in heard:
                    self.mind.scene.hear(e)
                for sound in names:
                    self.mind.scene.name(*sound)
        if self.beat is not None:
            self.music = self.music or not self._mine(now)  # it may have begun while Loopy spoke
            at = self.beat.at - self.beat.period * math.ceil((self.beat.at - now) / self.beat.period)
            if at > self.last_beat + .5 * self.beat.period:
                self.last_beat = at
                self.seen.append(Seen("beat", at))

    def _new_to_me(self, event, now):
        """Not Loopy's own sound, which the ears take out only for what is short and sharp, and not told already."""
        if event.kind == "silence" and (self.quiet_due or now - self.quiet_at < QUIET_S):
            return False  # the microphone array heard somebody, and tells when they and Loopy have finished
        fresh = event.kind in SHARP or not self._mine(event.at)
        if event.kind == "music_start":
            self.music = self.music or fresh
        elif event.kind == "music_stop":  # told only once, so it must not get lost because Loopy speaks just then
            fresh, self.music = fresh or self.music, False
        return fresh

    def _sight(self):
        """The live eyes' latest picture, or None while they see nothing. Then the face tracker says who is there."""
        if self.eyes is None or self.eyes.fault is not None:
            return None
        picture, other = self.eyes.picture, self.motion.observation
        ago = self.policy.host.clock() - picture[1]
        stalls = ago < STALLS_S and (other is None or other.sequence <= self.behind + MISSED)
        return picture if picture[0] and (ago < SIGHT_S or stalls) else None

    @property
    def watching(self):
        return self._sight() is not None

    def _gestures(self, now):
        """Nods, shakes and waves. A performance hears of each once, as it begins, and Loopy's own judgment for as long as it goes on."""
        events = ()
        with self._or_without("eyes"):
            events = self.eyes.events(self.since)
        for event in events:
            name = event.who, event.kind, event.at
            before = self.gestures.get(name)
            if event == before:
                continue
            self.gestures = dict([*self.gestures.items()][-31:]) | {name: event}
            if self.mind is not None:
                self.mind.scene.gesture(event)
            if event.kind == "wave" and before is None:
                self.seen.append(Seen("wave", event.until))

    def _watch(self, now):
        picture, sight = self.motion.observation, self._sight()
        if sight is not None:
            number, at, yaw, people = sight
            if not self.looked:
                self.people.lose()  # the face tracker's names for the same faces
            if number != self.looked:
                self.looked, self.behind = number, picture.sequence if picture is not None else 0
                found = [(p.id, p.bearing, -p.elevation, _area(p.head)) for p in people if p.seen_at == at]
                self.seen.extend(Seen(kind, at) for kind in self.people.know(at, found, yaw))
                if self.mind is not None:
                    self.mind.scene.see(at, people)
                    self._show_mirror([(p.id, Look(*p.look)) for p in people if p.seen_at == at and p.look], now)
                    self._know_faces(now)
        else:
            if self.looked:
                self.people.lose()  # the eyes stopped, so the face tracker takes over
                self.looked = 0
            if picture is not None and picture.sequence > self.people.sequence:
                at, there = self.policy.exposure(picture.received_at)
                if there is not None and at >= self.since:
                    self.seen.extend(Seen(kind, at) for kind in self.people.see(picture.sequence, at, picture.candidates, there[2]))
        face = self.motion.face_movement
        if face is not None and face.note and "closer" in face.note and face.note_at > self.approached:
            self.approached = face.note_at
            if self.motion.attention.visibility == Visibility.VISIBLE:
                self.seen.append(Seen("approach", face.note_at))

    def _know_faces(self, now):
        """Pass on who somebody here is, each time it is told anew: by the gallery of faces, or because somebody has said so (``host.keepsake``)."""
        host, here = self.policy.host, {ident: at for ident, at in self.people.tracks.items() if now - at[0] < HERE_S}
        galleries, keepsake = [g for g in (getattr(host, "perception", None), getattr(host, "faces", None)) if hasattr(g, "met")], getattr(host, "keepsake", None)
        told = [("face", *row) for gallery in galleries for row in gallery.met() if keepsake is None or not keepsake.hides(now, row[1], row[0])]
        told += [("said", *row) for row in (keepsake.named(now) if keepsake is not None else ())]
        judged = self.mind.judge.read.watcher.names  # who has only just come into view is nobody there yet, and would be told of for nothing
        for how, name, box, at in told:
            if at != self.met.get((how, name)) and (track := self._face_at(box, here)) in judged:
                self.met[how, name] = at
                (self.mind.know if how == "face" else self.mind.introduce)(track, name)
        for number, box in keepsake.numbered(now) if keepsake is not None else ():
            if (track := self._face_at(box, here)) is not None:
                self.mind.dressed(track, number)

    def forget_names(self):
        """Somebody does not want to be known any more. Whoever may still be is told of again at the next look."""
        self.met = {}
        if self.mind is not None:
            self.mind.nameless()

    def _show_mirror(self, looks, now):
        """The mirror knows people by the names the judgment has for them. A track that is new to it waits for the next picture,
        or somebody known would be a stranger."""
        names, looks = self.mind.judge.read.watcher.names, [*self.unnamed, *looks]
        for ident, look in looks:
            if ident in names:
                self.stream.mirror.see(names[ident], look, now)
        self.unnamed = [(ident, look) for ident, look in looks if ident not in names and now - look.at < SIGHT_S]

    def _note_own(self, now):
        """Remember when Loopy's own voice or sound effects were in the room."""
        audio = getattr(self.policy.host, "audio", None)
        voiced, sounds = self.motion.expression.env.is_speaking(now), getattr(audio, "speaker_voiced", False)
        if voiced or sounds:
            self.own = (now if now > self.own[1] else self.own[0]), now + ECHO_S
        if voiced or sounds and now >= getattr(audio, "sounded", (0., -math.inf))[1]:
            self.voice_until = now + ECHO_S

    def hears_talk(self, now):
        """Whether somebody speaks now, or None when there are no ears here that tell a voice from music. A song may be sung, so while one
        plays only somebody who can be told apart from it counts."""
        if self.ears is None or getattr(self.ears, "fault", None) or self.judging is None:
            return None
        return self.mind.judge.read.watcher.talking is not None or not self.music and now - self.voiced_at < TALKS_S

    def _cheer(self, now, seen):
        """A little noise of her own where one fits, on the next beat that it can still reach."""
        for event in seen:
            self.cheers.hears(event)
            if event.kind == "music_stop" and self.player is not None:
                self.player.mixer.fade()  # it was for the song, and in a freeze nobody makes a noise
        if self.player is None:
            return
        self._own_up(now)
        if self._sober(now):
            self._hush()
            return
        at, beat, dancer = self.stream.status(now), self.beat, self.stream.dancer
        dances = at["skill"] in FIGURES and at["stage"] == "play" and beat is not None and not (dancer.soft or dancer.alone)
        behind = getattr(self.ears, "speaker_s", 0.)
        soonest = SOONEST_S + behind
        noise = self.cheers(now, beat, dances, free=self.player.free and self.policy.host.audio.sound_idle(), bows=at["skill"] == "take_bow" and at["stage"] == "play",
                            trick=dancer.trick(now, soonest + .3))
        if noise is None:
            return
        when = on_the_beat(beat, now + soonest) - behind if dances else None
        if self.policy.host.outputs.noise(self.player, noise, when):
            # Which one it was is not said. Told of "a woohoo" the voice shouts it again two seconds later, in one talk out of five.
            self.offered = noise, f"A little shout of joy escaped you a moment ago{', in time with the music' if dances else ''}. Everybody heard it."

    def _sober(self, now):
        """Whether she is to be still, somebody is sad, or there is a conversation going on that a noise would not fit."""
        return self._held(now) or now < self.voice_until + TALKED_S or self.mind is not None and self.mind.downcast

    def _hush(self):
        """No noise of her own is to come out of a body that has just been stopped, not even one that only waits for its beat."""
        if self.player is not None and (self.offered is not None or self.humming is not None):
            self.player.mixer.fade()

    def makes_itself(self, args, sound):
        """Whether this performance begins with a noise that her body makes on its own clock, so that it need not wait for her voice to make one."""
        steps = args.get("perform", {}).get("steps") or ()
        return self.aloud is not None and bool(steps) and BODILY.search(sound) is not None and bool(steps[0].get("noise") or WITH.get(steps[0].get("skill")))

    def _silence(self):
        """Nor one that goes with the movement that has just ended."""
        with self._or_without("aloud"):
            if self.aloud is not None:
                self.aloud.cut()

    def _own_up(self, now):
        """A noise counts once it is heard, and System 2 has to know of it, or it would not know what anybody means who laughs about it. One
        that somebody's voice has kept from its beat never was."""
        how = self.player.mixer.last_outcome
        if self.offered is None or how == "queued":
            return
        (noise, note), self.offered = self.offered, None
        if how not in ("admitted", "played", "yielded"):
            return
        LOG.info("She lets out a little noise: %s", noise)
        if noise != "hum":
            self.cheers.made(now, noise)
        if self.policy.lookout is not None:
            self.policy.lookout.tell(dict(kind="noise_of_your_own", note=note), self.policy.host.runtime.snapshot.scope, response=False)

    def _hum(self, now):
        """When a song that she has danced to is over she stands still for a moment, and then she may go on humming it for some seconds and sway to
        that, instead of taking a bow. Any voice, any word to stop and any new music ends it."""
        if self.player is None:
            return
        if (sung := getattr(self.ears, "tune", lambda: None)()) and self.hummer.available and self.cheers.hums(now):
            last, tune = sung
            self.tune = now, Beat(last, tune.period), asyncio.ensure_future(asyncio.to_thread(self.hummer.hum, tune))
        music = self.music or self.beat is not None
        if self.humming is not None:
            self._hum_on(now, music)
        elif self.tune is not None:
            since, beat, sound = self.tune
            busy = self.run is not None or self.policy.effect is not None or self.rules.rules or self.statue or self._sober(now) or self.cheers.answers(now)
            if music or now - since > HUM_S[1]:
                self.tune = None
            elif not busy and now - since > HUM_S[0] and self.stream.status(now)["skill"] != "freeze" and sound.done() and self.policy.host.audio.sound_idle():
                self.tune, behind, hummed = None, getattr(self.ears, "speaker_s", 0.), sound.result()
                at = on_the_beat(beat, now + SOONEST_S + behind + hummed.first)
                if self.policy.host.outputs.noise(self.player, "hum", at - hummed.first - behind, hummed.samples):
                    seconds = at - hummed.first - now + len(hummed.samples) / HUM_RATE
                    self.perform(Performance((Step("sway", "speaker", for_s=float(round(seconds + 1., 1))),), style="delighted"), None, now, by_rule=True)
                    self.humming = self.run, Beat(at, hummed.beat)
                    self.offered = "hum", "When that song was over you hummed a few bars of it by yourself. Everybody heard it."

    def _hum_on(self, now, music):
        run, beat = self.humming
        if music or self._sober(now) or self.cheers.quiet(now) or self.run is not run:
            self.player.mixer.fade()
        if self.player.free:
            self.humming = None
            if self.run is run:  # not left to end by itself, or she would rest for two seconds, as after a request, while the next song plays
                run.stop(now, "she has hummed enough")
        else:
            self.humming = run, beat._replace(at=on_the_beat(beat, now))

    def _mine(self, at):
        return self.own[0] - .1 <= at <= self.own[1]

    def _listen_to_self(self, now):
        """Loopy's own words, each once, by its place in the turn, when the whole of it has sounded.

        One that may still grow counts after a while in which nothing has followed, unless the text says how it goes on.
        """
        marked = self.policy.marked_playback
        if marked is None:
            return
        playing, (last, told, before, since) = marked.observation(now), self.said
        turn = playing.get("playback_turn")
        if turn not in (None, last):
            self._tell_words(self._whole(before)[told:], since)  # nothing can follow the last word of a turn that is over
            last, told, before, self.ahead = turn, 0, "", ""
        self.ahead = marked.whole(last) or self.ahead  # when it is cut short, nobody else remembers
        text = before if turn is None else playing.get("playback_prior_words", "") + playing["playback_words"]
        since = since if text == before else now
        if since <= now < since + LAST_WORD_S + 1.:  # by then every word has been told
            words = self._whole(text) if now - since >= LAST_WORD_S else whole_words(text, self.ahead)
            self._tell_words(words[told:], since)
            told = max(told, len(words))
        self.said = last, told, text, since
        if turn is not None and self.mind is not None:
            self.mind.scene.say(now, turn, " ".join(text.split()), marked.whole(turn))

    def _whole(self, text):
        """The words of this text, after which no more has sounded. Its last may be the beginning of one that never came."""
        return whole_words(text, self.ahead if len(self.ahead.rstrip()) > len(text.rstrip()) else None)

    def _tell_words(self, words, at):
        if isinstance(self.run, Watch) and words:  # she may still speak of it herself
            now, said = self.policy.host.clock(), " ".join(words)
            if any(about_it(word, self.run.thing) for word in words):
                self.run.of_it = now
            if shows_it(said, said, self.run.thing):
                self.run.is_shown(now)
        self.seen.extend(Seen("word", at, word) for word in words)

    # What System 2 hears about it.

    def _clip_s(self):
        act = self.stream.queued
        return act.clip.seconds / act.rate if act is not None and act.clip is not None else 1.

    def _announce(self, now, rows, pose):
        news, self.news = self.news, None
        seconds, policy = news.pop("seconds"), self.policy
        if (intent := news["intent"])["skill"] in FIGURES:  # by the name of its move, and not by what in the song set it off
            skill, intent["note"] = self.stream.dancer.figure(now, intent["skill"])
            intent["skill"] = intent["skill"] if news.get("directed") else skill  # what somebody asked for keeps its name
        move = movement_for_plan(policy.scope, now, [Pose(*row) for row in rows.tolist()], pose, **news)
        if move is not None and (move.requested or news["intent"]["skill"] not in ORDINARY):
            move.duration = max(.1, seconds)
            self.move = policy.movement = move
            policy.movements.expect(move, now)
            if self.owed and news["intent"]["note"] == self.owed[1]:
                self.company, self.owed = move, None

    def figure(self, now):
        """What it dances just now, in words, or ""."""
        at = self.stream.status(now)
        return self.stream.dancer.figure(now, at["skill"])[1] if at["skill"] in FIGURES and at["stage"] == "play" else ""

    def _tell_company(self, now, who):
        """The body begins to go along with somebody, or invites them, and stops. It is told once it can be seen, unless a gesture is."""
        if news := self.along(self.stream.mirror, now):
            self.owed = news
        if not self.along.goes_on(now):
            self.owed = None
        if self.move is not None and self.move is self.company:
            if self.along.goes_on(now):
                self.move.duration = max(self.move.duration, now - self.move.start + .1)
            else:
                self._close(now)
        if self.owed and self.news is None and self.run is None and (self.move is None or self.move is self.company):
            skill, note = self.owed
            self._close(now)
            self.news = dict(source="autonomous", intent=dict(skill=skill, about=self._words(who, None), mood=self._mood(), note=note), seconds=1.)

    def _close(self, now):
        """The movement System 2 was told of ends here."""
        if self.move is not None:
            self.move.duration, self.move = now - self.move.start, None

    def _report(self, step, reason, now, **options):
        self.policy.movements.reject(self.policy.scope, step.skill.replace("_", " "), reason, now, **options)

    def status(self, now):
        cue = self.run.cue if self.run is not None else None
        took = sorted(self.stream.took)
        return dict(
            fault=self.fault, failures=self.total_failures, performing=cue.step.summary if cue else None,
            step=None if cue is None else dict(number=cue.index + 1, phase=cue.phase), last_outcome=self.outcome,
            standing_rules=len(self.rules.rules), cues=list(self.cues), watching=len(self.people.tracks), looks=list(self.looks),
            stops=dict(self.stops), mind=self.mind and self.mind.status(), words=self.words and self.words.status(),
            refresh_ms=dict(p50=round(1000 * took[len(took) // 2], 1), worst=round(1000 * took[-1], 1)) if took else None,
            **({} if self.hands is None else dict(hands=self.hands.status(now))),
            **{name: value for name, value in self.stream.status(now).items() if name not in ("second", "rate")})
