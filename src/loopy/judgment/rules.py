"""How Loopy reacts, written by hand from its personality profile. No model chooses these labels.

An answer is made in four steps, and a person can read each on its own.

1. The rule for what happened lists several whole answers with weights, because a character with one
   answer per event is a machine. It also says what is out of the question.
2. ``manner`` changes their odds, size, speed, pause and feeling, one line for each reason.
3. What is out of the question goes, the gesture already playing included. No mood brings it back.
4. A ``second`` beat may follow later, if the moment still asks for it by then.

Section and tension numbers refer to research/personality/hexaco/loopy-profile.md. ``unsure`` marks
answers that are my guess rather than the profile's word. Those moments go to the owner to settle,
and ``picks`` overrides them.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import NamedTuple

from loopy.judgment.reaction import MUSICAL, SKILLS, Reaction

# How at home Loopy feels in each persona.SETTINGS entry (T1). Strangers get the shy one.
EASE = dict(at_home=0.85, first_minute=0.15, daydreaming=0.7, showtime=0.95, on_a_case=0.75, new_place=0.45, smarting=0.45,
            late_night=0.75, good_company=0.8, tender=0.8, jumpy=0.5, full_of_beans=0.9)
STARTLES = frozenset({"startle", "flinch", "freeze", "wake_start"})
SHOWS = MUSICAL | {"laugh", "sneeze", "take_bow", "bounce", "wiggle", "hiccup"}
AWAY = frozenset({"daydream", "doze", "yawn"})
PRIVATE = AWAY | {"scan", "ear_flick", "sneeze", "hiccup", "glance"}  # what it does for itself when nothing happens
WAITING = frozenset({"listen", "wait_turn"})  # attention held for something, so it yields when that comes
RESTING = frozenset({"still", "hold", "settle"})
# Looking at one thing gives way to the next. A gesture is finished first, unless something strong comes.
ATTENDING = WAITING | {"look", "glance", "inspect", "follow", "scan", "check_in", "peek", "ear_perk", "tilt", "think"}
TO_SOMEBODY = frozenset({"nod", "tilt", "lean_in", "lean_back", "bow", "agree_big", "copy_head", "check_in"})  # what says something to whoever is there
SHY = 0.4  # ease below which Loopy is with strangers
SHORT = 2.5  # seconds an ordinary cue keeps mattering
SHAME_S = 90.0  # so long after it was caught dreaming it only looks up, the next time
FREE_S, TAKEN_S = 1.5, 4.0  # when somebody has done as Loopy did, both have this long to see it before it answers, and later than that it is no answer
CHANCE_S = 4.0  # a quiet room is one opportunity for something small of its own this often, drawn once
LEAN = 16.0  # degrees a dance turns toward somebody who wants a little attention
OFF = 15.0  # degrees from the middle of the view at which Loopy is not looking at something
AVERT, WIDE = 25.0, 40.0  # degrees it turns away when it has had enough, and how far from the middle of the room that may lead
LISTEN_DEG, WONDER_S = 20.0, 20.0  # so far it turns its head to hear whether something is in front or behind, and no sooner again
BEHIND = 110.0  # degrees from where it sits facing at which a sound is behind it
STRONG = 0.5  # pull at which something new takes the place of a second beat
FINISH_S = 1.0  # an answer that has only just begun is finished before something no stronger
PRIVATE_S = 14.0  # stillness between one small act of its own and the next, at least
CLOSE_S = 2.5  # and so shortly after it they are still in the middle of it
WITH_S = 15.0  # this long after somebody spoke, laughed or moved their head to it, they matter more than its own thoughts
SURE = 0.85  # a reading less certain than this gets a smaller answer, by as much as it falls short
GROWN = 0.12  # and a larger one once it has become this much larger
POINT_S = 2.0  # so long after one gesture it makes no other for its own words
UNDER = 0.12  # share of the company that goes on under its own voice. A third of its size is left
BY_ITSELF = "a pastime"  # beside what it does while nobody needs it. System 2 gets no word of each, but an account
GLAD_S = 200.0  # after so long without anybody it is glad of whoever comes
SMALL_TALK = frozenset({"", "chat", "assent", "phone", "argue", "count_in", "whisper"})  # nothing a dance has to end for
PLAIN = 0.45  # music as sure as this has a beat to dance to


@dataclass(frozen=True)
class Cue:
    """One thing Loopy has noticed. Built only from what was perceivable, with its age and certainty."""

    kind: str
    age: float  # seconds since it could first be perceived
    about: str = ""
    bearing: float | None = None
    strength: float = 0.5
    sure: float = 1.0  # how certain the reading is, 0..1
    repeats: int = 0  # how many like it came before, recently
    detail: str = ""  # act of a spoken line, tempo word, pet, and so on
    ongoing: bool = False
    off: float = 0.0  # degrees between it and where Loopy is looking
    other: float | None = None  # where a sound may be as well, in front or behind
    began: float = math.inf  # when the line began that somebody says, on the clock of the view. What it is for is known a second or more later


@dataclass(frozen=True)
class Doing:
    skill: str = "still"
    since: float = 0.0
    left: float = 0.0  # seconds until it would finish by itself
    about: str = ""
    size: float = 1.0


@dataclass(frozen=True)
class Show:
    """Something Loopy did for an audience, and whether it was liked. None while that is open."""

    what: str  # joke or dance
    age: float
    landed: bool | None = None


@dataclass(frozen=True)
class Then:
    """The one thing that may still follow what was just done. ``SECOND`` says when, how and until when."""

    why: str
    since: float = 0.0  # seconds since the first beat began
    at: float = 0.0  # and when that was, because the same may happen again soon

    @property
    def lasts(self):
        return SECOND[self.why].lasts


@dataclass(frozen=True)
class Context:
    cues: tuple[Cue, ...]
    doing: Doing = Doing()
    recent: tuple[tuple[str, str, float], ...] = ()  # skill, about, seconds since it ended
    ease: float = 0.7  # T1: shy with strangers, a showman among friends
    valence: float = 0.2
    arousal: float = 0.5
    exploration: float = 0.5
    speaking: bool = False  # Loopy's own voice is audible now
    answers: bool = False  # or is about to be
    hush: bool = False  # or its last words are sounding, or have only just: it keeps still, so that the other knows whose turn it is
    quiet_for: float = 0.0  # seconds with nothing worth noticing
    held: bool = False  # a hold or a deterministic request owns the head
    company: tuple[str, float] | None = None  # the nearest person it knows of, and where
    eyes: tuple[str, float] | None = None  # someone looking at Loopy while it looks elsewhere
    tender: tuple[str, float] | None = None  # someone who has just said something sad
    beside: tuple[str, float] | None = None  # who else is there, in view or a moment ago
    goes_on: bool = False  # she is in the middle of a sentence that will take her two seconds more
    astray: bool = False  # still looking at a sound, a thing or an empty place, for long enough
    aside: float = 0.0  # a direction with nobody in it
    rested: float = math.inf  # seconds since it last did anything
    facing: float = 0.0
    tired: frozenset[str] = frozenset()  # what it has done so often of its own will that it may not begin it again just yet
    hurt: float = 0.0  # seconds until a scolding has healed
    hurt_by: tuple[str, float] | None = None
    other: float | None = None  # and where somebody else is, whom it may turn to instead
    lost: bool = False  # and it was no scolding, but a game that went against it
    sorrow: float = 0.0  # seconds that somebody's sadness will still be in the room
    show: Show | None = None  # its own last joke or dance
    then: Then | None = None
    dance: str = ""  # what it has danced to this song since the beat was plain
    together: bool = False  # and they nod, tilt and so on, which its body goes along with
    moving: bool = False  # at this very moment
    busy: bool = False  # that person has had neither eyes nor words for it for a while
    elsewhere: bool = False  # or has just turned eyes and face to something else, in the middle of a talk perhaps
    taken: float = math.inf  # seconds since they took up a movement that Loopy had thought of
    spoken_to: tuple[str, float] | None = None  # who is saying something to it at this moment
    left_alone: float = math.inf  # seconds since somebody last spoke, laughed or moved their head to it, or it spoke to them
    stays: bool = False  # somebody has asked it to keep looking at a person
    company_mood: tuple[float | None, float] | None = None  # how that person seems: valence -1..1 if it shows, and energy 0..1, about 0.2 at rest
    idea: tuple | None = None  # what it is up to by itself, as ``pastime.Idea``, if this is the moment for the next bit of it
    own: bool = False  # whether what it is doing is only a pastime, whatever the skill
    fetched: tuple[str, float] | None = None  # who has just begun to speak, or found it dreaming, while it was up to that, and where they are
    missed: float = 0.0  # seconds for which nobody had been there before whoever has just come in
    met: float = 0.0  # seconds for which that person has been looking into her eyes, as long as they do


@dataclass
class Answer:
    reactions: list[Reaction]
    cue: Cue | None = None
    forbidden: tuple[str, ...] = ()
    unsure: str = ""  # a question for the owner, or ""
    expires: float = SHORT
    key: str = field(default="", repr=False)
    matter: tuple = field(default=(), repr=False)  # what this decides about, so that it is decided once
    because: dict[str, tuple[str, ...]] = field(default_factory=dict, repr=False)  # skill -> the lines of ``manner`` that shaped it
    mirror: float = 0.0  # 0..1, how much of the person's own movement to take on meanwhile


class Option(NamedTuple):
    """One whole way to answer. Its target, feeling, size, speed, delay and hold are chosen together or not at all."""

    skill: str
    weight: float
    mood: str = "curious"
    size: float = 0.5
    tempo: float = 0.5
    hold: float = 0.0
    onset: tuple[float, float] = (0.0, 0.6)
    phase: str = "start"
    at: tuple[str, float | None] | None = None  # (about, bearing) for an answer that goes somewhere other than its cause
    why: tuple[str, ...] = ()


_r = Option


# --- manner ---------------------------------------------------------------------------------


def _some(names):
    return frozenset(names.split())


CHEER = _some("perk_up bounce wiggle giggle laugh awe proud agree_big applaud")
PLAY = _some("bounce wiggle giggle laugh hiccup copy_head copy_rhythm groove headbang")
SHOW = _some("greet laugh giggle wiggle bounce agree_big proud take_bow groove headbang conducted copy_rhythm")
PROBE = _some("inspect peek scan think")
GUARDED = _some("peek shy side_eye lean_back grumble")
SOFT = _some("listen lean_in settle droop bow sway")
STILL = _some("still")
HEEDS = _some("look follow listen ear_perk") | RESTING | PRIVATE  # what is no gesture that another would come on top of
JOLLY = CHEER | SHOW | {"antenna_dance", "hiccup"}  # what nobody sad or hurt should have to look at
FRIGHTS = _some("startle flinch")
SLOW = _some("droop bow sulk settle doze yawn daydream relief forgive")  # these keep their own pace
ATTENDED = _some("look listen")  # nobody tires of being looked at
SMALL = _some("look listen glance check_in ear_perk ear_flick perk_up tilt think nod")  # what says little more than that it is there
LIVELY = frozenset(SKILLS) - SLOW - STILL - FRIGHTS - MUSICAL - {"freeze"}
USUAL = 0.4  # the arousal at which a gesture has the size its rule gives it


@dataclass(frozen=True)
class Edit:
    """One reason to answer a little differently, for a family of gestures."""

    why: str
    skills: frozenset[str]
    odds: float = 1.0  # times
    size: float = 0.0  # plus
    speed: float = 0.0
    pause: float = 0.0  # seconds before it starts
    dwell: float = 0.0  # seconds longer, for what is held at all
    moods: dict[str, str] = field(default_factory=dict)  # this feeling shows as that one

    def __call__(self, o: Option) -> Option:
        if o.skill not in self.skills:
            return o
        (low, high), wait = o.onset, self.pause if o.phase == "start" else 0.0
        return o._replace(weight=o.weight * self.odds, size=o.size + self.size, tempo=o.tempo + self.speed, onset=(low + wait, high + wait),
                          hold=o.hold and max(0.3, o.hold + self.dwell), mood=self.moods.get(o.mood, o.mood), why=(*o.why, self.why))


def manner(c, x):
    """What mood, company and the last half minute do to any answer. Each line is one reason."""
    if c.kind == "nothing" and x.idea:  # a pastime has thought of all this
        return
    lively = x.arousal - USUAL
    yield Edit("energy", LIVELY, size=0.6 * lively, speed=0.5 * lively)
    yield Edit("energy", MUSICAL, size=0.35 * lively)  # its pace belongs to the song
    if x.arousal > 0.7:
        yield Edit("full of energy", PLAY, odds=2.0)
    elif x.arousal < 0.25:
        yield Edit("drowsy", SHOW, odds=0.4, pause=0.15)
        yield Edit("drowsy", SOFT, odds=2.0, dwell=0.5)
    if x.arousal < 0.15 and c.kind not in TOLD | {"voice_offscreen"}:  # a voice gets an ear all the same
        yield Edit("half asleep", LIVELY, moods=dict(calm="sleepy", curious="sleepy", delighted="tender"))
    if x.ease < SHY:
        yield Edit("shy", SHOW, odds=0.5, size=-0.12, pause=0.18, moods=dict(delighted="shy", playful="shy"))
    elif x.ease < 0.6:
        yield Edit("reserved", SHOW, odds=0.75, size=-0.08)
    if x.valence > 0.6:
        yield Edit("high spirits", CHEER | SHOW, odds=1.5, size=0.1, moods=dict(calm="playful"))
        yield Edit("high spirits", GUARDED, odds=0.6)
    elif x.valence < 0:
        yield Edit("low", CHEER, odds=0.5, size=-0.1, speed=-0.08, moods=dict(delighted="calm"))
        yield Edit("low", frozenset({"greet"}), size=-0.1, speed=-0.08, moods=dict(delighted="tender"))
        yield Edit("low", SOFT | GUARDED, odds=1.5)
        yield Edit("low", SLOW, size=0.15)
    if x.arousal > 0.7 and x.valence < 0.2:
        yield Edit("jumpy", FRIGHTS, odds=1.4, size=0.15)
    if x.exploration > 0.7:
        yield Edit("curious", PROBE, odds=2.0, dwell=0.35)
        if x.valence < 0.4 and x.ease >= SHY and c.kind != "own_speech":  # what it says itself is no clue
            yield Edit("on a case", LIVELY, moods=dict(curious="suspicious"))  # section 11: everything is a clue
    elif x.exploration < 0.3:
        yield Edit("not curious", PROBE, odds=0.5)
    if c.kind != "nothing":  # a quiet room keeps its own odds
        if x.arousal > 0.7 or x.exploration > 0.7:
            yield Edit("wide awake", STILL, odds=0.4)
        elif x.arousal < 0.25:
            yield Edit("drowsy", STILL, odds=1.8)
    if 0.5 <= c.sure < SURE and c.kind in TOLD | {"laugh"}:
        yield Edit("a guess", LIVELY | SLOW, size=c.sure - SURE)
    if x.show and x.show.landed is not None:
        yield Edit("it landed", SHOW, odds=1.5, size=0.1) if x.show.landed else Edit("it fell flat", SHOW, odds=0.5, size=-0.12)
    if last := just_did(x, c.about) if c.kind != "nothing" else next((s for s, _, _ in reversed(x.recent) if s in PRIVATE), ""):
        yield Edit("just did that", frozenset({last}), odds=0.5 if c.kind != "nothing" else 0.0)  # and nothing of its own twice running
    for skill, n in Counter(s for s, _, _ in x.recent).items():  # the last two minutes
        if n > 1:
            yield Edit("does it all the time", frozenset({skill}) - MUSICAL - FRIGHTS - ATTENDED, odds=0.7 ** min(n - 1, 4))
    if c.kind in SONG and not x.dance and (last := next((s for s, _, _ in reversed(x.recent) if s in MUSICAL), "")):
        yield Edit("danced that to the last song", frozenset({last}), odds=0.25)
    if x.moving and mirroring(x):  # nobody would see it go along with them between so many movements of its own
        yield Edit("busy going along", SMALL, odds=0.15)
    if x.company_mood:
        energy = x.company_mood[1] - 0.2
        yield Edit("their energy", LIVELY, size=0.35 * energy, speed=0.25 * energy)


def just_did(x, about):
    """The last thing it did about the same person or place, if that was lately."""
    return next((s for s, who, t in reversed(x.recent) if who == about and t < 12), "")


def vetoes(x) -> frozenset[str]:
    """What is out of the question whatever happens: nobody is sad or hurt and jolly at once, or far away with somebody who is with them.
    And asked to look at somebody, it does not look about for its own pleasure. Beside somebody who is busy it makes no little bows, or they
    would wonder what it wants from them. What it does with the things in the room is another matter."""
    return ((JOLLY if x.sorrow or x.hurt else frozenset()) | (AWAY if x.left_alone < WITH_S or x.stays else frozenset())
            | (frozenset({"scan"}) if x.stays else frozenset()) | (TO_SOMEBODY if x.busy and not (x.idea or x.own) else frozenset()))


def clatter(c, x) -> bool:
    """A noise that whoever is busy beside it will have made. They do that all day."""
    return x.busy and c.kind == "odd_sound" and (c.bearing is None or abs(c.bearing - x.company[1]) < 2 * OFF)


def mirroring(x) -> float:
    """How much of the person's own movement Loopy takes on, 0..1. It goes on under whatever else it does."""
    playing = x.doing.skill if x.doing.left > 0 else "still"
    if x.held or not x.company or x.hurt or playing in AWAY | {"sulk", "freeze"} or any(s in FRIGHTS and t < 1.5 for s, _, t in x.recent) or playing in FRIGHTS:
        return 0.0
    under = UNDER if x.speaking or x.hush else 1.0
    if x.sorrow:  # T15: it feels with them first
        return 0.9 * under
    if x.elsewhere and playing not in MUSICAL:
        return 0.0
    share = 0.4 + 0.55 * x.ease + (0.15 if x.valence > 0.6 or x.arousal > 0.7 else 0.0)
    return round(min(1.0, share * (0.5 if playing in MUSICAL else 1.0)) * under, 2)


def carriage(x) -> tuple[str, float]:
    """(mood, how plainly, 0..1): how it holds itself while it does nothing, so that its mood shows before anything happens."""
    if x.hurt:
        return "sulky", 0.75
    if x.sorrow:  # the ears stay down as long as it is fresh
        return ("sad", 0.8) if x.sorrow > 8 else ("tender", 0.75)
    if x.arousal < 0.15:
        return "sleepy", 0.8
    if x.ease < SHY:
        return "shy", 0.85
    if x.valence < -0.25:
        return "sad", 0.4
    if x.arousal > 0.7 and x.valence < 0.2:
        return "startled", 0.4  # jumpy: up on its toes, ears half out
    if x.met:  # up come the ears and the chin, for as long as somebody looks into her eyes
        return "delighted", 0.7
    if x.valence > 0.6:
        return ("playful", 0.7) if x.arousal > 0.7 else ("delighted", 0.7)
    if x.exploration > 0.8:
        return ("curious", 0.8) if x.valence >= 0.4 else ("suspicious", 0.5)
    return "calm", 1.0


# --- surprise -------------------------------------------------------------------------------

# kind -> function(cue, ctx) -> (options, forbidden, unsure)
RULES = {}


def rule(*kinds):
    def add(fn):
        for kind in kinds:
            RULES[kind] = fn
        return fn
    return add


def wonders(c, x):
    """In front of it or behind? The microphones cannot tell, but they turn with its head. So it cocks it and turns it a little, and what it
    hears next says which. That takes a sound which goes on or comes again, and it does so only once in a while. Far to one side it
    looks there instead, because that turn tells as well. And when it has turned there as far as it goes, it stays: either place is that way."""
    if c.other is None or not (c.kind == "voice_offscreen" or c.repeats or c.ongoing) or x.stays or x.busy:
        return []
    theirs = x.company and abs(c.bearing - x.company[1]) < 2 * OFF  # there is somebody in front who could have made it
    to = x.facing + math.copysign(LISTEN_DEG, c.bearing - x.facing)
    if (theirs or abs(to) > WIDE or abs(c.bearing - x.facing) > 2 * OFF or x.doing.skill == "tilt"
            or any(s == "tilt" and about == "sound" and ago < WONDER_S for s, about, ago in x.recent)):
        return []
    return [_r("tilt", 1.0, size=0.8, hold=1.0, onset=(0.3, 1.25), at=("sound", to))]


@rule("bang")
def bang(c, x):
    """T3: a real start, then curiosity wins within about a second. It wears off with repetition."""
    if x.tender:  # it winces and stays with the person
        return [_r("flinch", 0.7, "tender", 0.35, 0.9, onset=(0.0, 0.35), at=x.tender), _r("ear_flick", 0.3, onset=(0.0, 0.35))], ("look", "inspect", "startle"), ""
    if c.repeats == 0:  # an ear alone would not do for a real shock
        return [_r("startle", 0.75, "startled", 0.55 + 0.4 * c.strength, 0.95, onset=(0.0, 0.35)),
                _r("flinch", 0.25, "startled", 0.6, 0.95, onset=(0.0, 0.35))], ("doze", "giggle", "nod"), ""
    if c.repeats == 1:  # a second look, tighter than the first
        return wonders(c, x) or [_r("side_eye", 0.45, "suspicious", hold=1.0), _r("inspect", 0.3, "suspicious", 0.45, hold=0.8),
                _r("shiver", 0.25, "startled", 0.6, 0.6, onset=(0.0, 0.35), at=("", None))], ("doze",), ""
    if c.repeats == 2:  # enough: a cocked head until somebody asks nicely, or its back to it, and round again by itself (``had_enough``)
        away = turned_from(x.facing, x) if c.bearing is None else max(-WIDE, min(WIDE, x.facing - math.copysign(AVERT, c.bearing - x.facing)))
        return [_r("tilt", 0.45, "suspicious", 0.6, 0.5, hold=2.0, onset=(0.0, 0.8), at=x.company), _r("grumble", 0.3, "sulky", 0.6, onset=(0.0, 0.8), at=("self", away)),
                _r("ear_flick", 0.15, size=0.4), _r("still", 0.1, phase="wait")], (), ""
    return [_r("still", 0.8, phase="wait"), _r("ear_flick", 0.2, size=0.3)], ("startle",), ""


@rule("odd_sound")
def odd_sound(c, x):
    if clatter(c, x):
        return [_r("still", 0.8 if c.repeats else 0.4, phase="wait"), _r("ear_flick", 0.2 if c.repeats else 0.6, size=0.4)], ("startle",), ""
    if c.bearing is None:  # and where was that? It listens for more, with its ears apart or its head to one side
        return [_r("ear_perk", 0.5, size=0.8, hold=0.8, at=("", None)), _r("tilt", 0.5, size=0.7, hold=1.0, at=("", None))], ("startle",), ""
    if c.repeats == 0 and with_them(x) and abs(c.bearing - x.company[1]) > OFF:  # an ear goes there, and her eyes stay with whoever has just said something to her
        return [_r("ear_perk", 0.5, size=0.7, hold=0.6), _r("ear_flick", 0.3, size=0.6), _r("glance", 0.2, size=0.6, tempo=0.6, onset=(0.1, 0.9))], ("startle",), ""
    if c.repeats == 0:
        return [_r("inspect", 0.38, hold=1.0, onset=(0.1, 0.9)), _r("ear_perk", 0.3, size=0.6), _r("tilt", 0.25, size=0.6, hold=0.8, onset=(0.1, 0.9)),
                _r("look", 0.2, onset=(0.1, 0.8))], ("startle",), ""
    if c.repeats == 1:
        return wonders(c, x) or [_r("side_eye", 0.35, "suspicious", hold=0.8), _r("ear_flick", 0.35, size=0.4), _r("still", 0.3, phase="wait")], ("startle",), ""
    return wonders(c, x) or [_r("still", 0.7, phase="wait"), _r("ear_flick", 0.3, size=0.3)], ("startle", "inspect"), ""


@rule("alarm")
def alarm(c, x):
    if c.age < SHORT and c.repeats == 0:
        return [_r("look", 0.45, "startled", tempo=0.8), _r("ear_perk", 0.35, "startled", 0.8), _r("shiver", 0.2, "startled", 0.6)], ("giggle",), ""
    return wonders(c, x) or [_r("side_eye", 0.5, "suspicious"), _r("grumble", 0.25, "sulky", 0.4), _r("still", 0.25, phase="wait")], ("startle",), ""


@rule("voice_offscreen")
def voice_offscreen(c, x):
    """Somebody whom it does not see. After two looks it knows that they are there."""
    if c.repeats > 1:
        return [_r("still", 0.7, phase="wait"), _r("ear_flick", 0.3, size=0.3)], (), ""
    if options := wonders(c, x):
        return options, (), ""
    if x.ease < SHY:
        return [_r("peek", 0.5, "shy", onset=(0.1, 1.0)), _r("ear_perk", 0.3, size=0.4), _r("look", 0.2, onset=(0.2, 1.0))], (), ""
    return [_r("look", 0.6, size=0.6, onset=(0.1, 0.9)), _r("ear_perk", 0.25), _r("tilt", 0.15, size=0.4)], (), ""


@rule("overheard")
def overheard(c, x):
    """People talk with each other. It enjoys the company: an ear, a look at whoever has begun, now and then, and mostly nothing."""
    never = ("greet", "nod", "agree_big", "laugh", "droop", "sulk", "bounce")
    if x.company and c.about != x.company[0] and x.beside and x.left_alone < WITH_S:  # she is talking with somebody else here, and goes back to them by herself
        return [_r("still", 0.45, phase="wait"), _r("glance", 0.4, size=0.5, onset=(0.3, 1.6)), _r("ear_flick", 0.15, size=0.4)], never, ""
    if c.repeats:
        return [_r("still", 0.66, phase="wait"), _r("glance", 0.16, size=0.4, onset=(0.3, 1.8)), _r("look", 0.1, "calm", 0.35, 0.35, onset=(0.4, 2.0)), _r("ear_flick", 0.08, size=0.4)], never, ""
    return [_r("still", 0.3, phase="wait"), _r("look", 0.35, "calm", 0.4, 0.4, onset=(0.3, 1.6)), _r("ear_perk", 0.35, size=0.5, onset=(0.2, 1.4))], never, ""


@rule("about_me")
def about_me(c, x):
    """They talk about it as if it were not there. It says nothing, but one can see that it has heard."""
    never = ("greet", "nod", "agree_big", "laugh", "sulk")
    if c.repeats > 1:  # and it does not make a show of it
        return [_r("still", 0.7, phase="wait"), _r("ear_flick", 0.3, size=0.4)], never, ""
    if c.detail == "praise":
        return [_r("proud", 0.4, "proud", 0.45, onset=(0.3, 1.5)), _r("shy", 0.4, "shy", 0.5, onset=(0.3, 1.5)), _r("still", 0.2, phase="wait")], never, ""
    if c.detail == "shown":  # up come the ears, and then it keeps its face still for whoever is looking, perhaps through a telephone
        return [_r("ear_perk", 0.55, size=0.9, hold=2.0, onset=(0.2, 1.2)), _r("perk_up", 0.35, "proud", 0.45, hold=2.0, onset=(0.3, 1.4)), _r("still", 0.1, phase="wait")], never, ""
    if c.detail == "blame":  # yes, that was me
        return [_r("caught", 0.5, "shy", 0.6, onset=(0.2, 1.2)), _r("shy", 0.25, "shy", 0.5, onset=(0.3, 1.5)), _r("side_eye", 0.25, "playful", 0.5, hold=1.0, onset=(0.3, 1.5))], never, ""
    return [_r("ear_perk", 0.35, size=0.7, hold=0.8, onset=(0.2, 1.4)), _r("tilt", 0.25, size=0.5, hold=1.0, onset=(0.3, 1.5)), _r("check_in", 0.15, "playful", 0.4, onset=(0.3, 1.5)),
            _r("still", 0.25, phase="wait")], never, ""


# --- people and things ----------------------------------------------------------------------


@rule("eye_contact")
def eye_contact(c, x):
    """Somebody looks into her eyes. Whatever she was up to stops, her head and ears come up a little, and she looks back. That says more than
    a gesture would, so there is none. ``held_gaze`` has what follows. While somebody talks to her she has done all that already."""
    never = ("nod", "shake", "agree_big", "greet", "bounce", "wiggle", "scan", "glance", "side_eye", "startle")
    if x.sorrow or x.hurt:  # she is low, and stays so
        return [_r("still", 0.6, phase="wait"), _r("look", 0.4, "tender" if x.sorrow else "sulky", 0.4, 0.3)], never, ""
    if c.off <= OFF and (x.spoken_to or x.doing.skill in WAITING) or x.spoken_to and x.company and x.spoken_to[0] == x.company[0] != c.about:
        return [_r("still", 1.0, phase="wait")], never, ""  # whoever talks to her has her, whoever else looks
    if x.ease < SHY:
        return [_r("look", 0.7, "shy", 0.45, 0.4, hold=1.0, onset=(0.0, 0.4)), _r("peek", 0.3, "shy", 0.45, onset=(0.0, 0.6))], never, ""
    return [_r("look", 1.0, "delighted", 0.4 if c.repeats else 0.55, 0.55, hold=1.5, onset=(0.0, 0.4))], never, ""



SEEN = frozenset({"arrive", "leave", "approach", "wave", "reach", "point", "show_object", "drop_object", "take_object",
                  "move_object", "tilt_head", "dance", "conduct", "clap", "laugh"})


def glimpse(c, x):
    """Something was seen or heard that could be several things. An ear at most, and a glance for what may be meant for Loopy while it looks elsewhere, the first time."""
    options = [_r("still", 0.92, phase="wait"), _r("ear_flick", 0.08, size=0.4, onset=(0.1, 1.2))]
    if (c.kind == "laugh" or c.kind == "wave" and c.off > OFF) and not c.repeats:
        options = [_r("still", 0.15, phase="wait"), _r("glance", 0.85, size=0.4, onset=(0.1, 1.2))]
    return options, ("greet", "startle", "take_bow"), ""


def on_the_beat(x):
    """A dancer who waves back. The body bounces on meanwhile."""
    shy = x.ease < SHY
    return [_r("greet", 1.0, "shy" if shy else "delighted", 0.6 if shy else 0.75, onset=(0.0, 0.4))]


@rule("arrive")
def arrive(c, x):
    if x.doing.skill in MUSICAL:
        return on_the_beat(x), (), ""
    if x.ease < SHY:
        return [_r("peek", 0.4, "shy", onset=(0.2, 1.2)), _r("look", 0.35, "shy", 0.4, onset=(0.2, 1.2)), _r("shy", 0.25, "shy", onset=(0.3, 1.5))], ("bounce", "groove"), ""
    if x.missed > GLAD_S:  # at last, somebody
        return [_r("perk_up", 0.45, "delighted", 0.85, 0.7, onset=(0.1, 0.9)), _r("greet", 0.35, "delighted", 0.75, onset=(0.2, 1.2)), _r("wiggle", 0.2, "delighted", 0.6, 0.6, onset=(0.1, 0.9))], (), ""
    return [_r("perk_up", 0.4, "delighted", 0.6, onset=(0.1, 1.0)), _r("look", 0.35, onset=(0.1, 0.9)), _r("greet", 0.25, "delighted", 0.6, onset=(0.2, 1.4))], (), ""


@rule("leave")
def leave(c, x):
    """Goodbye is a wistful look, without guilt."""
    return [_r("follow", 0.5, "tender", hold=1.0, onset=(0.1, 1.2)), _r("droop", 0.15, "sad", 0.25, onset=(0.4, 2.0)), _r("still", 0.35, phase="wait")], ("sulk", "bounce"), ""


@rule("approach")
def approach(c, x):
    if c.repeats:  # people lean over their desk all day
        return [_r("still", 0.7, phase="wait"), _r("ear_flick", 0.3, size=0.4, onset=(0.1, 1.2))], (), ""
    if x.ease < SHY or c.strength > 0.8:
        return [_r("lean_back", 0.5, "shy", onset=(0.1, 0.8)), _r("look", 0.3, onset=(0.1, 0.8)), _r("shy", 0.2, "shy")], (), ""
    return [_r("look", 0.4, onset=(0.1, 0.9)), _r("lean_in", 0.35, hold=1.0, onset=(0.2, 1.2)), _r("perk_up", 0.25, "delighted", 0.4)], (), ""


HELLO_STRANGER = [_r("greet", 1.0, "shy", 0.65, 0.45, onset=(0.1, 1.0))]


@rule("wave")
def wave(c, x):
    if x.hurt or x.sorrow:  # it is in no state to be cheerful, and still not rude
        return [_r("peek", 0.6, "shy", 0.4, 0.35), _r("look", 0.4, "tender", 0.4, 0.35)], (), ""
    if x.doing.skill in MUSICAL:
        return on_the_beat(x), (), ""
    if x.ease < SHY:  # shy, and an answer all the same. It hides afterwards (``bashful``)
        return HELLO_STRANGER, (), ""
    if c.repeats:
        return [_r("greet", 0.45, "playful", 0.45), _r("tilt", 0.3, "playful"), _r("wiggle", 0.25, "playful", 0.4)], (), ""
    return [_r("greet", 0.75, "delighted", 0.62, onset=(0.1, 1.0)), _r("perk_up", 0.25, "delighted", onset=(0.1, 1.0))], (), ""


@rule("reach")
def reach(c, x):
    if x.ease < SHY:
        return [_r("lean_back", 0.6, "shy", 0.45, onset=(0.1, 0.7)), _r("look", 0.4, onset=(0.1, 0.8))], ("greet",), ""
    return [_r("look", 0.55, onset=(0.1, 0.8)), _r("still", 0.45, phase="wait")], ("greet", "startle"), ""


@rule("pet")
def pet(c, x):
    if x.ease < SHY:
        return [_r("freeze", 0.45, "shy", 0.4, hold=0.8), _r("shy", 0.55, "shy")], ("startle",), "A stranger pets Loopy: go still, or melt a little?"
    return [_r("settle", 0.4, "tender", tempo=0.2, hold=2.0), _r("lean_in", 0.35, "tender", 0.4, 0.25, hold=1.5), _r("wiggle", 0.25, "delighted", 0.35)], ("startle", "lean_back"), ""


@rule("point")
def point(c, x):
    return [_r("look", 0.55, size=0.7, hold=1.0, onset=(0.2, 1.0)), _r("inspect", 0.45, size=0.6, hold=1.4, onset=(0.2, 1.1))], (), ""


@rule("show_object")
def show_object(c, x):
    return [_r("inspect", 0.55, size=0.6, hold=1.8, onset=(0.2, 1.1)), _r("awe", 0.2, "delighted", 0.6, hold=1.0), _r("tilt", 0.15, hold=1.0),
            _r("lean_in", 0.1, size=0.6, hold=1.2)], (), ""


@rule("drop_object")
def drop_object(c, x):
    return [_r("look", 0.4, "startled", tempo=0.8), _r("double_take", 0.3, "startled", tempo=0.85, onset=(0.0, 0.7)),
            _r("flinch", 0.3, "startled", 0.4, 0.9, onset=(0.0, 0.4))], ("nod",), ""


@rule("move_object")
def moving_object(c, x):
    return [_r("follow", 0.6, tempo=0.8, onset=(0.1, 0.9)), _r("inspect", 0.4, "suspicious", tempo=0.7, onset=(0.1, 0.9))], (), ""


@rule("take_object")
def missing_object(c, x):
    """The Detective, for friends: a thing that has gone is a clue. It bends down to the empty place, and then somebody may have to explain
    (``who_has_it``). The cue points to where the thing should come out."""
    costume = "suspicious" if x.ease >= SHY else "curious"
    return [_r("inspect", 0.75, costume, 0.65, 0.4, hold=0.8, onset=(0.1, 1.2)), _r("double_take", 0.25, costume, 0.55, 0.6, onset=(0.1, 0.9))], (), ""


@rule("look_away")
def look_away(c, x):
    """A busy person gets quiet company. What it does when it would like to have them back is up to ``pastime``."""
    return [_r("still", 0.8, phase="wait"), _r("daydream", 0.2, "calm", 0.3, 0.2, onset=(1.0, 5.0))], ("greet", "bounce", "perk_up"), ""


@rule("tilt_head")
def tilt_head(c, x):
    """In company the body is giving it back already. A copy on top would come late, in the middle of their next movement,
    so all there is to add is an ear that says it was noticed."""
    if mirroring(x):
        return [_r("still", 0.8, phase="wait"), _r("ear_flick", 0.2, "playful", 0.5, onset=(0.2, 1.1))], (), ""
    return [_r("copy_head", 0.7, "playful", 0.6, hold=0.8, onset=(0.2, 1.1)), _r("tilt", 0.2, "playful", 0.6), _r("still", 0.1, phase="wait")], (), ""


@rule("tap_rhythm")
def tap_rhythm(c, x):
    if c.ongoing:
        return [_r("wait_turn", 0.7, "playful", 0.35, onset=(0.2, 1.5)), _r("ear_perk", 0.3, "playful")], ("copy_rhythm",), ""
    return [_r("copy_rhythm", 0.9, "playful", 0.7, onset=(0.2, 1.2)), _r("ear_flick", 0.1, "playful")], (), ""


@rule("dance")
def person_dances(c, x):
    music = any(q.kind in ("music_start", "music") and q.ongoing for q in x.cues)
    if music and x.doing.skill in MUSICAL:
        return [_r(x.doing.skill, 0.6, "delighted", 0.65), on_the_beat(x)[0]._replace(weight=0.4)], (), ""
    if music and x.ease >= SHY:
        return [_r("groove", 0.7, "delighted", 0.65, onset=(0.3, 2.0)), _r("bounce", 0.3, "delighted", 0.6)], (), ""
    return [_r("copy_head", 0.35, "playful", 0.6), _r("groove", 0.5, "playful", 0.5), _r("tilt", 0.15, "playful", 0.6)], (), ""  # it joins in, on their beat


@rule("ride")
def ride(c, x):
    """Somebody rolls about on their chair. The body goes along with that by itself, and what is here comes on top of it, seldom."""
    if x.sorrow or x.hurt:
        return [_r("still", 1.0, phase="wait")], (), ""
    if c.detail == "round":  # and its head goes round with them. The body knows which way and how fast
        return [_r("wiggle", 1.0, "playful", 0.8, 0.7, onset=(0.0, 0.4))], (), ""
    if c.detail == "spin":  # all the way
        return [_r("recover", 1.0, "playful", 0.8, 0.6, onset=(0.0, 1.2))], (), ""
    if c.detail == "fro":  # it has become a game
        return [_r("giggle", 0.4, "delighted", 0.7, 0.7), _r("wiggle", 0.3, "delighted", 0.7, 0.7), _r("bounce", 0.3, "delighted", 0.7, 0.7)], ("startle",), ""
    if c.detail == "back":  # there they are again
        return [_r("perk_up", 0.6, "delighted", 0.75, 0.7), _r("bounce", 0.4, "delighted", 0.65, 0.7)], (), ""
    aimed = c.off <= OFF or c.detail == "away"  # and there it stretches after them already
    return [_r("still", 1.0, phase="wait")] if aimed else [_r("look", 1.0, "playful", 0.6, 0.8, onset=(0.0, 0.5))], ("droop", "sulk"), ""


@rule("conduct")
def conduct(c, x):
    return [_r("conducted", 0.8, "playful", 0.65, onset=(0.3, 1.8)), _r("sway", 0.2, "playful")], (), ""


@rule("clap")
def clap(c, x):
    if any(s in SHOWS and t < 5 for s, _, t in x.recent) or x.show and x.show.age < 6:
        return [_r("take_bow", 0.6, "proud", 0.7, onset=(0.2, 1.4)), _r("shy", 0.25, "shy"), _r("proud", 0.15, "proud", 0.6)], (), ""
    return [_r("applaud", 0.5, "playful", 0.6), _r("perk_up", 0.3, "delighted"), _r("look", 0.2)], ("startle",), ""  # it claps along, whoever that was for


def liked(x):
    """T9: its joke landed. A small relief, and it is rather pleased."""
    return [_r("relief", 0.55, "delighted", 0.55, 0.4), _r("giggle", 0.25, "delighted", 0.45), _r("take_bow", 0.2, "proud", 0.5)]


@rule("laugh")
def laugh(c, x):
    """Someone laughing stops Loopy mid-sentence (section 9). Sobs, coughs and shouts pass for laughter, so what is not certain gets a look."""
    if x.sorrow:  # and that was hardly one
        return [_r("still", 0.6, phase="wait"), _r("listen", 0.4, "tender", 0.3, 0.2, hold=1.5)], (), ""
    if x.show and x.show.what == "joke" and x.show.landed:
        return liked(x), ("droop", "sulk", "startle"), ""
    if c.repeats > 1:
        return [_r("check_in", 0.4, "playful", 0.4), _r("still", 0.6, phase="wait")], ("droop",), ""
    if c.sure < 0.65:
        return [_r("check_in", 0.6, "playful", 0.5, onset=(0.1, 0.9)), _r("giggle", 0.4, "delighted", 0.6, onset=(0.1, 0.9))], ("droop", "sulk", "startle", "laugh"), ""
    return [_r("giggle", 0.5, "delighted", 0.6, onset=(0.1, 0.9)), _r("check_in", 0.3, "playful"), _r("perk_up", 0.2, "delighted")], ("droop", "sulk", "startle"), ""


# --- talk -----------------------------------------------------------------------------------

SAID = {
    "call": [_r("look", 0.55, size=0.7, onset=(0.1, 0.8)), _r("perk_up", 0.45, "delighted", onset=(0.1, 0.8))],
    "ask": [_r("tilt", 0.45, hold=1.0, onset=(0.2, 1.2)), _r("think", 0.3, hold=1.0, onset=(0.3, 1.5)), _r("listen", 0.25, size=0.4, hold=1.5)],
    # T14: praise usually means someone wants something.
    "praise": [_r("side_eye", 0.55, "suspicious", 0.6, hold=2.5, onset=(0.2, 1.2)), _r("proud", 0.27, "proud", 0.4), _r("shy", 0.18, "shy", onset=(0.3, 1.4))],
    "tease": [_r("grumble", 0.4, "sulky", 0.45), _r("side_eye", 0.35, "playful"), _r("giggle", 0.25, "playful", 0.4)],
    "good_news": [_r("wiggle", 0.5, "delighted", 0.75, 0.7), _r("bounce", 0.2, "delighted", 0.7, 0.7), _r("perk_up", 0.15, "delighted", 0.8, 0.7),
                  _r("applaud", 0.15, "delighted", 0.7, 0.6)],  # and more in ``overjoyed``
    # T15: it sinks first. Staying close comes after that, as ``comfort``. No pep talk and no bouncing.
    "bad_news": [_r("droop", 0.85, "sad", 0.6, 0.2, hold=1.5, onset=(0.2, 1.5)), _r("bow", 0.15, "sad", 0.5, 0.2, hold=1.5, onset=(0.2, 1.5))],
    # T0: a dignified beat, then attention to the person rather than to the order.
    "command": [_r("look", 0.45, "calm", 0.4, 0.35, onset=(0.7, 1.9)), _r("listen", 0.35, "calm", 0.35, hold=1.0, onset=(0.7, 1.9)), _r("still", 0.2, phase="wait")],
    "stop": [_r("freeze", 0.6, "calm", 0.3, onset=(0.0, 0.4)), _r("still", 0.4, phase="wait")],
    "chat": [_r("still", 0.4, phase="wait"), _r("nod", 0.25, "calm", 0.25, 0.4, onset=(0.3, 2.0)), _r("listen", 0.2, "calm", 0.3, hold=1.5, onset=(0.3, 2.0)),
             _r("glance", 0.15, size=0.4, onset=(0.3, 2.0))],
    "argue": [_r("glance", 0.45, "shy", onset=(0.2, 1.5)), _r("lean_back", 0.25, "shy", 0.35), _r("still", 0.3, phase="wait")],
    "joke": [_r("listen", 0.6, size=0.4, hold=1.5, onset=(0.3, 2.0)), _r("still", 0.4, phase="wait")],
    # Reported commands are not requests.
    "quoted_command": [_r("still", 0.45, phase="wait"), _r("tilt", 0.4, size=0.5, hold=1.0), _r("listen", 0.15, size=0.3, hold=1.0)],
    "correction": [_r("tilt", 0.4, size=0.6, hold=1.0), _r("side_eye", 0.3, "playful", 0.5, hold=0.8), _r("ear_perk", 0.3, size=0.7, hold=1.0)],  # T8: an ear, a held look
    "whisper": [_r("lean_in", 0.55, size=0.6, tempo=0.3, hold=1.8, onset=(0.2, 1.4)), _r("ear_perk", 0.25, size=0.6, hold=1.0), _r("peek", 0.2, size=0.4)],
    "excited": [_r("perk_up", 0.4, "delighted", 0.7, 0.7), _r("bounce", 0.35, "delighted", 0.6, 0.7), _r("applaud", 0.25, "delighted", 0.6, 0.6)],
    "phone": [_r("still", 0.7, phase="wait"), _r("glance", 0.15, size=0.35, onset=(0.3, 2.5)), _r("tilt", 0.15, size=0.35)],
    "count_in": [_r("perk_up", 0.5, "playful"), _r("wait_turn", 0.5, "playful", 0.4)],
    "hello": [_r("greet", 0.7, "delighted", 0.6, onset=(0.1, 1.0)), _r("perk_up", 0.3, "delighted", 0.6, onset=(0.1, 1.0))],
    "goodbye": [_r("farewell", 0.6, "tender", 0.5, 0.35, onset=(0.2, 1.4)), _r("follow", 0.4, "tender", hold=1.5, onset=(0.2, 1.4))],
    "sorry": [_r("look", 0.4, "tender", 0.4, 0.35, hold=1.0, onset=(0.2, 1.4)), _r("lean_in", 0.35, "tender", 0.45, 0.25, hold=1.5, onset=(0.3, 1.6)), _r("shy", 0.25, "shy", onset=(0.3, 1.6))],
    "play": [_r("bounce", 0.4, "playful", 0.65, 0.7), _r("perk_up", 0.35, "delighted", 0.7, 0.7), _r("wiggle", 0.25, "playful", 0.6, 0.6)],
    # T5: hurt is real and shown, never angry. It winces or goes still, and ``sulk`` takes over from there.
    "scold": [_r("flinch", 0.6, "sad", 0.6, 0.8, hold=1.5), _r("freeze", 0.4, "sad", 0.3, hold=0.8)],
}
NEVER = {"bad_news": tuple(JOLLY), "scold": tuple(JOLLY), "quoted_command": ("doze", "hold", "nod"), "stop": tuple(JOLLY | MUSICAL), "joke": ("laugh", "giggle"),
         "good_news": ("droop", "sulk")}
MINE = {
    "agree": [_r("nod", 0.75, "calm", onset=(0.0, 0.5)), _r("agree_big", 0.25, "delighted", 0.7)],
    "disagree": [_r("shake", 0.85, "calm", 0.55, onset=(0.0, 0.5)), _r("lean_back", 0.15, size=0.4)],
    "doubt": [_r("doubt", 0.55, "suspicious", 0.55, hold=0.8), _r("tilt", 0.45, size=0.6, hold=0.8)],
    "delight": [_r("bounce", 0.4, "delighted", 0.7, 0.7), _r("perk_up", 0.35, "delighted", 0.7), _r("wiggle", 0.25, "delighted", 0.6)],
    "sad": [_r("droop", 0.55, "sad", 0.6, 0.2, hold=1.2), _r("bow", 0.45, "sad", 0.55, 0.2, hold=1.0)],
    "question": [_r("look", 0.5, "delighted", 0.5, 0.4, hold=2.5), _r("tilt", 0.5, size=0.55, hold=2.5)],  # an open face, held while it waits for the answer
    "quote": [_r("side_eye", 0.4, "playful", 0.6), _r("proud", 0.3, "playful", 0.6), _r("tilt", 0.3, "playful", 0.6)],
    "correct": [_r("double_take", 0.7, "startled", 0.55, 0.8, onset=(0.0, 0.5)), _r("shake", 0.3, size=0.45)],
    "story": [_r("lean_in", 0.35, size=0.4, hold=1.0), _r("tilt", 0.35, size=0.4), _r("still", 0.3, phase="wait")],
    "greet": [_r("greet", 0.8, "delighted", 0.6), _r("perk_up", 0.2, "delighted")],
    "farewell": [_r("farewell", 0.8, "tender", tempo=0.3), _r("bow", 0.2, "tender", 0.35)],
    "plain": [_r("still", 0.85, phase="wait"), _r("nod", 0.15, "calm", 0.2)],
    "sulky": [_r("sulk", 0.55, "sulky", 0.55, hold=1.5), _r("grumble", 0.45, "sulky")],
    "sleepy": [_r("yawn", 0.5, "sleepy", 0.6, 0.2), _r("droop", 0.5, "sleepy", 0.4, 0.15)],
    "sing": [_r("sway", 0.8, "delighted", 0.6), _r("groove", 0.2, "delighted")],
}


@rule("speech", "overlap", "quoted", "correction")
def speech(c, x):
    act = {"quoted": "quoted_command", "correction": "correction"}.get(c.kind, c.detail or "chat")
    if x.spoken_to and x.doing.skill in MUSICAL and (c.sure < 0.5 or act in SMALL_TALK):  # whatever it is, nobody should have to say it to a dancing robot
        if any(s == "listen" and t < 20 for s, _, t in x.recent):  # it was nothing the last time, so now it only dances softly
            return [_r("sway", 1.0, "calm", 0.25, 0.3, onset=(0.0, 0.4))], tuple(MUSICAL - {"sway"}), ""
        return [_r("listen", 1.0, "curious", 0.45, 0.6, hold=1.5, onset=(0.0, 0.4), at=x.spoken_to)], tuple(MUSICAL), ""
    never = ("laugh", "giggle", "droop", "bounce", "sulk")
    if c.off > OFF and not (c.about == "speaker" and x.company) and (c.sure < 0.5 or act == "chat"):  # whatever it is, first find the face
        return [_r("look", 0.75, "calm", 0.45, onset=(0.1, 1.0)), _r("listen", 0.25, "calm", 0.25, hold=1.0, onset=(0.1, 1.2))], never, ""
    if c.sure < 0.5:  # still mid-sentence: keep a straight face, and do not judge
        if x.together and mirroring(x):  # it is going along with their head already, and that is listening enough
            return [_r("still", 0.85, phase="wait"), _r("listen", 0.15, "calm", 0.3, hold=1.0, onset=(0.2, 1.5))], never, ""
        if c.detail == "pause":  # they have stopped for breath: go on, it is all ears
            return [_r("still", 0.4, phase="wait"), _r("nod", 0.35, "calm", 0.2, 0.4, onset=(0.0, 0.8)), _r("ear_perk", 0.25, "calm", 0.35, onset=(0.0, 0.8))], never, ""
        return [_r("still", 0.5, phase="wait"), _r("listen", 0.5, "calm", 0.3, hold=1.0, onset=(0.2, 1.5))], never, ""
    if act == "lost":
        return beaten(x), (), ""
    options, never = SAID.get(act, SAID["chat"]), NEVER.get(act, ())
    if act == "hello" and x.ease < SHY:
        return HELLO_STRANGER, never, ""
    if act == "stop" and c.off > OFF:  # it stops for somebody, so first it looks at them
        return [_r("look", 1.0, "calm", 0.4, 0.7)], never, ""
    if act == "bad_news" and c.repeats:  # down already, so it stays there instead of sinking again
        return low_with_them(None), never, ""
    if act == "command" and c.repeats:  # T0: the boundary once, and then it waits to be asked nicely
        boundary = [_r("side_eye", 0.55, "calm", 0.5, 0.3, hold=1.5, onset=(0.4, 1.6)), _r("lean_back", 0.45, "calm", 0.45, 0.3, hold=1.5, onset=(0.4, 1.6))]
        return (boundary if c.repeats == 1 else [_r("still", 0.9, phase="wait"), _r("grumble", 0.1, "sulky", 0.35)]), never, ""
    return options, never, ""


@rule("punchline")
def punchline(c, x):
    return [_r("laugh", 0.6, "delighted", 0.9, onset=(0.2, 1.0)), _r("giggle", 0.4, "delighted", 0.9, onset=(0.2, 1.0))], ("droop",), ""


SPIRITED = frozenset({"delight", "sing"})  # said with the whole body
FELT = SPIRITED | {"sad", "sulky", "sleepy", "correct"}  # what shows so much that it has to be meant: a sulk under a friendly sentence is worse than nothing


def gestured(x) -> float:
    """Seconds since it last made a gesture, 0 while it is making one."""
    return 0.0 if x.doing.left > 0 and x.doing.skill not in HEEDS else min((t for s, _, t in x.recent if s not in HEEDS), default=math.inf)


def beaten(x):
    """A poor loser: a shoulder and hanging ears, as after a sharp word, though nobody has to be sorry."""
    return [_r("sulk", 1.0, "sulky", 0.65, 0.25, hold=1.5, onset=(0.1, 1.5), at=("self", turned_from(x.company[1] if x.company else x.facing, x)))]


def huffs(x):
    """Whoever has said a curt goodbye does not go on looking at them."""
    where = x.hurt_by if x.hurt_by and x.hurt_by[1] is not None else x.company or ("", x.facing)
    return [_r("sulk", 1.0, "sulky", 0.65, 0.4, hold=1.5, onset=(0.0, 0.5), at=("self", past(where[1], x)))]


@rule("own_speech")
def own_speech(c, x):
    if c.sure < 0.5:
        return [_r("still", 1.0, phase="wait")], (), ""
    if c.detail == "punchline":  # T9: she looks at them with a straight face, one ear goes out sideways and stays there, and she waits to see whether it landed
        return [_r("ear_perk", 1.0, "playful", 0.9, hold=1.5, onset=(0.1, 0.8))], ("laugh", "giggle"), ""
    if c.detail == "lost":
        return beaten(x), (), ""
    if c.detail == "huff":
        return huffs(x), (), ""
    if c.detail == "looks":  # she has told them that she does, so she had better
        return [_r("look", 1.0, "calm", 0.6, 0.7, hold=1.5, onset=(0.0, 0.4), at=(c.about, c.bearing)) if c.off > OFF else _r("still", 1.0, phase="wait")], (), ""
    # The first words of a quip pass for a song now and then, and it would sway to its own talk.
    guessed, late = c.detail in FELT and c.sure < (SURE if c.detail == "sing" else SURE - 0.1), x.hush and not x.speaking
    if guessed or c.detail not in SPIRITED and (late or gestured(x) < POINT_S):  # one clear gesture for a line, and none on top of another
        return MINE["question"][:1] if c.detail == "question" and gestured(x) else [_r("still", 1.0, phase="wait")], (), ""
    # Her dry lines read as sulks, as surely as the real ones. She only sulks when something has hurt her, and otherwise she's pleased with the line.
    act = c.detail if c.detail != "sulky" or x.hurt else "plain" if x.sorrow else "quote"
    if x.beside and x.goes_on and act in ("plain", "story"):  # what she tells one of them is for the other as well. She is back before anybody else speaks
        return [*MINE[act], _r("glance", 0.3, size=0.5, tempo=0.4, onset=(0.0, 0.5), at=x.beside)], (), ""
    return MINE.get(act, MINE["plain"]), {"sad": ("bounce", "nod"), "disagree": ("nod",), "agree": ("shake",)}.get(c.detail, ()), ""


# --- coming back from a private world -------------------------------------------------------

POLITE = frozenset({"call", "ask", "excited", "praise", "good_news", "hello", "sorry", "play"})


def interrupted(c, x):
    """T7: the daydream is home, so being fetched from it shows. None when the ordinary rule will do."""
    if x.doing.skill not in AWAY or c.kind == "arrive" and x.missed > GLAD_S:  # too glad to be caught at anything
        return None
    asleep = x.doing.skill == "doze"
    if c.kind in ("bang", "alarm", "drop_object") and not c.repeats:
        return [_r("wake_start", 1.0, "startled", 0.9, 0.95, onset=(0.0, 0.35))] if asleep else None
    if not (c.detail in POLITE or c.kind in ("wave", "laugh", "clap", "pet", "arrive", "eye_contact")):
        return None  # an order gets its dignified beat and no embarrassment
    return fetched(x)


def fetched(x):
    """Back at once and a little caught, before it knows what anybody wants."""
    look = _r("look", 0.3, "shy", tempo=0.8, onset=(0.0, 0.8))
    if x.doing.skill not in AWAY or any(s == "caught" and t < SHAME_S for s, _, t in x.recent):  # it was only looking at something
        return [look._replace(mood="calm")]
    if x.ease < SHY or x.hurt:  # nothing private is shown to strangers
        look = Edit("guarded", frozenset({"look"}), odds=3.0, speed=-0.1)(look)
    return [_r("wake_start", 0.7, "sleepy", 0.6, 0.6, onset=(0.0, 0.8)) if x.doing.skill == "doze" else _r("caught", 0.7, "shy", 0.6, 0.85, onset=(0.0, 0.8)), look]


# --- music ----------------------------------------------------------------------------------


@rule("music_start", "music", "drop", "tempo_change")
def music(c, x):
    """Music stops Loopy: full attention first. As soon as there is a beat to trust it dances, large from the start, and until then it keeps still.
    It never talks over it.

    One song, one dance, whatever comes between. How that grows and changes from phrase to phrase is up to the body."""
    slow, wild = c.detail in ("slow", "waltz"), c.detail in ("wild", "heavy")
    if x.sorrow:  # nobody sad should have to watch it keep time
        return [_r("still", 1.0, phase="wait")], tuple(MUSICAL), ""
    if x.hurt:
        return [_r("still", 0.5, phase="wait"), _r("sway", 0.5, "tender", 0.3, 0.2, onset=(0.4, 3.0))], ("headbang", "groove"), ""
    big, soon = 1.0, (0.0, 0.4)  # respond visibly at the start of a dance
    if x.dance and not x.speaking and (c.sure >= PLAIN or x.doing.skill == x.dance):  # it may go on without a beat, and not begin
        return [_r(x.dance, 1.0, "tender" if slow and x.dance == "sway" else "delighted", big, onset=soon)], (), ""
    if c.kind == "music_start" and c.age < 1.6 and c.sure < PLAIN:
        return [_r("ear_perk", 0.4, "delighted", 0.7, hold=0.6), _r("look", 0.35, "delighted", 0.6, hold=0.8), _r("freeze", 0.25, "delighted", 0.3, hold=0.8)], ("startle",), ""
    if c.sure < PLAIN:  # it may be no music at all, and swaying on and on to that looks odd
        return [_r("still", 1.0, phase="wait")], ("headbang", "groove", "sway"), ""
    if x.speaking:
        return [_r("antenna_dance", 1.0, "playful", 0.6, onset=soon)], ("headbang",), ""
    if x.ease < SHY:
        return [_r("groove", 0.5, "shy", 0.2, onset=soon), _r("sway", 0.35, "shy", 0.4, onset=soon), _r("antenna_dance", 0.15, "shy", 0.6, onset=soon)], ("headbang",), ""  # ears alone hardly read as dancing
    if slow:
        return [_r("sway", 0.8, "tender", big, 0.25, onset=soon), _r("groove", 0.2, "tender", big, onset=soon)], ("headbang",), ""
    if wild:
        return [_r("headbang", 0.55, "delighted", big, onset=soon), _r("groove", 0.45, "delighted", big, onset=soon)], (), ""
    return [_r("groove", 0.75, "delighted", big, onset=soon), _r("headbang", 0.25, "playful", big, onset=soon)], (), ""


@rule("music_stop")
def music_stop(c, x):
    """Section 11: silence deflates the Crooner into a deadpan hold."""
    danced = x.doing.skill in MUSICAL or any(s in MUSICAL and t < 2 for s, _, t in x.recent)
    if danced:
        return [_r("freeze", 1.0, "calm", 0.4, hold=1.8, onset=(0.0, 0.5))], tuple(MUSICAL), ""  # in a short break too, and then it goes on
    return [_r("still", 0.6, phase="wait"), _r("tilt", 0.4, size=0.4)], tuple(MUSICAL), ""


# --- nothing much ---------------------------------------------------------------------------


@rule("silence", "nothing")
def quiet(c, x):
    """Idle is Loopy's favourite activity: long stillness, and a small private life that ``pastime`` thinks of.

    The odds are for one opportunity of ``CHANCE_S``, not for one glance at the room."""
    never, soon = ("startle", "greet", "bounce", "shake", "nod"), (0.0, 4.0)
    if x.idea and (x.left_alone >= WITH_S or x.idea.brief):
        return [x.idea.option], never, ""
    if x.quiet_for < 4 or x.rested < PRIVATE_S:
        return [_r("still", 1.0, phase="wait")], never, ""
    if x.left_alone < WITH_S and not x.busy:  # somebody is still there for it, so whatever it does is for them
        return [_r("still", 0.75, phase="wait"), _r("ear_flick", 0.1, "curious", 0.4, onset=soon), _r("glance", 0.1, "curious", 0.4, 0.3, onset=soon, at=x.company),
                _r("tilt", 0.05, size=0.4, tempo=0.3, hold=1.0, onset=soon, at=x.company)], never, ""
    return [_r("still", 1.0, phase="wait")], never, ""


# --- second beats ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Second:
    after: frozenset[str]  # the first beats it can follow
    lasts: float  # seconds after the first beat began at which it is too late
    note: str  # for System 2, evidence as in ``note_for``
    fn: Callable  # (context, seconds since) -> options, () while it is not yet time, or None when it is no longer wanted


SECOND: dict[str, Second] = {}


def second(after, lasts, note=""):
    def add(fn):
        SECOND[fn.__name__] = Second(_some(after), lasts, note, fn)
        return fn
    return add


def leads_to(skill, x) -> str:
    """The second beat that ``skill`` calls for in this moment, or "". The first in the list that fits is the only one."""
    return next((why for why, s in SECOND.items() if skill in s.after and s.fn(x, 0.0) is not None), "")


@second("freeze flinch", 5.0, "a sharp word")
def sulk(x, since):
    """T5: after the shock it turns away and low, for as long as it hurts."""
    if not (x.hurt and x.hurt_by) or frightened_by(x):  # a bang is nobody's fault
        return None
    away = past(x.facing if x.hurt_by[1] is None else x.hurt_by[1], x)
    return () if since < 0.9 else [_r("sulk", 1.0, "sulky", 0.65, 0.25, hold=1.5, at=("self", away))]


def past(where, x):
    """To somebody else who is there, which is plainer than any back. Alone with them it only shows them a shoulder."""
    return turned_from(where, x) if x.other is None or abs(x.other - where) < AVERT else round(x.other, 1)


def turned_from(where, x):
    """The bearing at which it shows somebody a shoulder, on the side toward the room and not the wall."""
    return round(where - math.copysign(AVERT, where if abs(where) > 3 else -x.aside or 1.0), 1)


@second("sulk", 45.0, "a sharp word, earlier")
def forgive(x, since):
    """And it melts, by itself or for a kind word, with a look back at them. Halfway it steals a glance: have they noticed?"""
    if x.hurt > 10 and since > 8:
        return [_r("glance", 1.0, "sulky", 0.5, 0.4, at=x.hurt_by)]
    return () if since < 2 or x.hurt else melted(x)


def melted(x):
    them = x.spoken_to or x.hurt_by or x.company  # somebody else may have spoken to her meanwhile, and gets her face
    return [_r("forgive", 0.8, "tender", 0.55, 0.3, hold=1.0, at=them), _r("peek", 0.2, "shy", 0.5, 0.3, at=them)]


@second("glance", 30.0, "a sharp word, earlier")
def still_hurt(x, since):
    """They have seen it look, so it turns away again."""
    if not (x.hurt_by and (x.hurt or since)):
        return None
    return () if since < 1.3 else sulk(x, since) if x.hurt else melted(x)


@second("droop bow flinch ear_flick", 9.0, "sad news")
def comfort(x, since):
    """T15: it has sunk with them, and there it stays, close and quiet. Only its face comes up to theirs, never its ears."""
    return None if not x.sorrow else () if since < 3 else low_with_them(x.tender or x.company)


def low_with_them(them):
    return [_r("look", 0.6, "sad", 0.8, 0.2, hold=3.0, at=them), _r("listen", 0.4, "sad", 0.8, 0.2, hold=3.0, at=them)]


@second("startle flinch shiver wake_start freeze", 4.0)
def curious(x, since):
    """T3: the turn toward it overlaps the last of the tremble. Any sooner it cuts off the moment in which it holds its breath."""
    source = frightened_by(x)
    if source is None or x.tender:
        return None
    if source.bearing is None:  # nobody can say where that was. It listens for more with its ears apart, or looks round for it
        return () if since < 0.8 else [_r("tilt", 0.6, size=0.8, tempo=0.6, hold=1.2, onset=(0.0, 1.0), at=("", None)), _r("scan", 0.4, size=0.8, tempo=0.7, onset=(0.0, 1.0))]
    weights = (0.35, 0.5, 0.15) if x.ease < SHY else (0.65, 0.15, 0.2)
    at = (source.about, source.bearing)
    if with_them(x) and abs(source.bearing - x.company[1]) > OFF:  # she looks to them after a fright, and sees in their face whether it was bad
        look, glance = _r("look", 1.0, "curious", 0.7, 0.8, hold=1.0, onset=(0.0, 0.6), at=x.company), _r("glance", 1.0, size=1.0, tempo=0.7, onset=(0.0, 0.6), at=at)
        return () if since < 0.8 else [look if x.spoken_to else glance]  # there and back, if nobody is just speaking
    return () if since < 0.8 else [_r(s, w, size=1.25, tempo=0.9, hold=1.4, onset=(0.0, 1.0), at=at) for s, w in zip(("inspect", "peek", "look"), weights, strict=True)]


def with_them(x) -> bool:
    """Whether somebody is saying something to her or has only just, so that nothing in the room may have her eyes for longer than a glance. They
    may be holding something out to her."""
    return x.company is not None and not x.busy and (x.spoken_to is not None or x.left_alone < CLOSE_S)


def frightened_by(x):
    return next((c for c in x.cues if c.kind in ("bang", "alarm", "drop_object") and c.age < 4), None)


@second("ear_perk", 6.0, "my own joke")
def landed(x, since):
    """T9: it waits to see. A smile is a relief. Nothing at all is a small droop, once."""
    if not (x.show and x.show.what == "joke" and x.show.age < 6):
        return None
    if x.show.landed is None:
        return ()
    if x.show.landed:
        return [o._replace(at=x.company) for o in liked(x)]
    return [_r("droop", 0.6, "sad", 0.35, 0.3, hold=0.6), _r("grumble", 0.2, "sulky", 0.35), _r("still", 0.2, phase="wait")]


def ended(x):
    return next((c for c in x.cues if c.kind == "music_stop" and c.age < 7), None)


@second("freeze", 5.0, "music stopped")
def lost_tune(x, since):
    """After the freeze when music stops, a dancer takes its bow. Whoever has only just begun looks for the rest of the song.
    Nothing about it may keep time any more."""
    song = ended(x)
    if song is None:
        return None
    if x.doing.left <= 0 and x.show and x.show.what == "dance" and x.ease >= SHY:
        return [_r("take_bow", 1.0, "proud", 0.8, 0.6, at=x.company)]
    return () if x.doing.left > 0 else [_r("look", 1.0, size=0.6, tempo=0.5, hold=0.5, onset=(0.0, 1.0), at=(song.about, song.bearing))]


@second("look", 5.0, "music stopped")
def look_round(x, since):
    """Not there. Perhaps whoever was listening knows."""
    song = ended(x)
    if not (x.company and song) or not since and x.doing.about != song.about:  # only after the look at where the music was
        return None
    return () if since < 1.7 else [_r("look", 0.6, size=0.5, tempo=0.4, at=x.company), _r("tilt", 0.4, size=0.5, tempo=0.4, hold=1.0, at=x.company)]


@second("inspect double_take", 5.0, "something is gone")
def who_has_it(x, since):
    """The place is empty, so what about whoever was near?"""
    if not (x.company and any(c.kind == "take_object" and c.age < 5 for c in x.cues)):
        return None
    costume = "suspicious" if x.ease >= SHY else "curious"
    return () if since < 1.8 else [_r("tilt", 0.6, "curious", 0.7, 0.45, hold=1.0, at=x.company), _r("side_eye", 0.4, costume, 0.5, hold=0.8, at=x.company)]


@second("grumble", 6.0, "that noise again")
def had_enough(x, since):
    """It does not stay offended with a noise."""
    if not (x.company and any(c.kind == "bang" and c.repeats and c.age < 7 for c in x.cues)):
        return None
    return () if since < 2.2 else [_r("look", 0.6, "calm", 0.5, 0.45, at=x.company), _r("tilt", 0.4, "playful", 0.5, 0.4, hold=0.8, at=x.company)]


@second("greet", 5.0, "somebody new")
def bashful(x, since):
    """T1: it has said hello, and now it would rather not be looked at."""
    return None if x.ease >= SHY else () if since < 1.8 else [_r("shy", 0.6, "shy", 0.5), _r("peek", 0.4, "shy", 0.5)]


@second("wiggle bounce perk_up applaud", 5.0, "good news")
def overjoyed(x, since):
    """The first jump is not enough. The whole body has to know."""
    if x.sorrow or x.hurt or not any(c.kind == "speech" and c.detail == "good_news" and c.sure >= 0.7 and c.age < 6 for c in x.cues):
        return None
    done = {x.doing.skill, *(s for s, _, t in x.recent if t < 3)}
    joy = [_r("wiggle", 0.4, "delighted", 0.8, 0.7), _r("applaud", 0.35, "delighted", 0.7, 0.6), _r("agree_big", 0.25, "delighted", 0.8, 0.6)]
    return () if since < 1.7 or x.spoken_to else [o for o in joy if o.skill not in done]  # and never into their next sentence


@second("caught wake_start", 4.0, "somebody wants me")
def face_them(x, since):
    """The visit begins: it turns to them fully."""
    return None if not x.company else () if since < 1.0 else [_r("look", 1.0, "calm", 0.5, 0.5, onset=(0.0, 1.0), at=x.company)]


@second("side_eye", 7.0, "kind words")
def pleased(x, since):
    """T14: suspicious first. If nobody wants anything, it is secretly pleased after all."""
    if any(c.kind == "speech" and c.detail in ("ask", "command") for c in x.cues) or not any(c.detail == "praise" and c.age < 7 for c in x.cues):
        return None
    return () if since < 3.6 else [_r("proud", 0.35, "proud", 0.45, 0.4), _r("wiggle", 0.3, "playful", 0.35, 0.6), _r("still", 0.35, phase="wait")]


@second("laugh", 8.0, "still laughing")
def hiccups(x, since):
    """It has laughed too hard."""
    if x.sorrow or x.hurt or x.arousal < 0.5 or x.ease < 0.6:
        return None
    return () if since < 3.0 else [_r("still", 0.7, phase="wait"), _r("hiccup", 0.3, "playful", 0.6)]


@second("sneeze hiccup", 8.0, "my own noise")
def noticed(x, since):
    """Did anybody see that?"""
    return None if not x.company else () if x.doing.left > 0 or since < 1.4 else [_r("check_in", 0.7, "shy", 0.4, 0.6, at=x.company), _r("still", 0.3, phase="wait")]


# --- choosing between things ----------------------------------------------------------------

# Rough pull of each kind before freshness, certainty and repetition.
PULL = dict(bang=1.0, alarm=0.85, eye_contact=0.55, music_stop=0.8, drop_object=0.75, pet=0.75, wave=0.75, music_start=0.75, conduct=0.7, punchline=0.7, clap=0.65,
            laugh=0.65, own_speech=0.6, tap_rhythm=0.6, show_object=0.6, odd_sound=0.6, point=0.6, tilt_head=0.55, arrive=0.55, take_object=0.5, drop=0.6,
            move_object=0.5, approach=0.45, reach=0.45, dance=0.5, ride=0.65, speech=0.5, quoted=0.4, correction=0.45, overlap=0.4, voice_offscreen=0.5, overheard=0.3, about_me=0.5, leave=0.35,
            music=0.4, tempo_change=0.5, look_away=0.15, silence=0.05, nothing=0.0)
URGENT_WORDS = ("call", "scold", "stop")
SONG = frozenset({"music_start", "music", "drop", "tempo_change"})
PASSING = frozenset({"wave", "arrive", "approach", "tilt_head", "laugh", "clap", "leave", "reach", "look_away", "tap_rhythm", "dance", "odd_sound"})
TOLD = frozenset({"speech", "overlap", "quoted", "correction", "punchline"})  # what somebody else said


def pull(c: Cue) -> float:
    fresh = 1.0 if c.ongoing else max(0.0, 1.0 - c.age / SHORT)
    base = PULL[c.kind] + (0.35 if c.detail in URGENT_WORDS and c.kind == "speech" or c.detail in ("lost", "huff", "looks") else 0.0)  # no nod gets in the way of a good sulk
    if c.kind == "own_speech" and (c.sure < 0.5 or c.detail in ("plain", "story")):
        base = 0.2
    if c.kind in ("speech", "overlap") and c.sure < 0.5 and c.off > OFF:  # somebody is talking and it is looking elsewhere
        base = 0.8  # just less than a raised hand
    return base * fresh * (0.4 + 0.6 * c.sure) * (0.6 + 0.4 * c.strength) / (1 + 0.8 * c.repeats)


def breaks_in(c: Cue) -> bool:
    """The little that a dance ends for: a bang, a stop, its name, a sharp word, somebody in distress. All else it takes in its stride.
    With whoever spins on their chair it goes round as well, but not every time, or little of the song would be danced."""
    if c.kind == "ride":
        return c.detail in ("round", "spin") and c.repeats == 0
    return c.kind in ("bang", "alarm") and c.repeats == 0 or c.detail == "stop" or c.kind == "speech" and c.sure >= 0.5 and c.detail in ("call", "scold", "bad_news")


def urgent(c: Cue) -> bool:
    """What music has to wait for, or the rest after a request: a bang, its name, a stop, a request, somebody in distress."""
    return c.kind in ("bang", "alarm") and c.repeats == 0 or c.kind == "speech" and c.detail in ("call", "stop", "scold", "bad_news", "ask", "command")


def plays_on(c: Cue, x) -> bool:
    """The song that it danced to a moment ago is back, and its beat is known. The jolt with which that begins is no bang, and a bow can wait."""
    return c.kind == "music_start" and bool(x.dance) and c.sure >= PLAIN and not x.speaking


def meant(c: Cue) -> bool:
    """Words that somebody would like an answer to."""
    return c.kind == "punchline" or c.kind == "speech" and c.sure >= 0.5 and c.detail not in SMALL_TALK


def comes_up(c: Cue) -> bool:
    """Somebody who waves, comes in or dances may be greeted although music plays, as long as Loopy does not dance itself. And whoever spins makes it dizzy."""
    return c.kind in ("wave", "arrive", "dance") and c.sure >= 0.5 and c.repeats == 0 or c.kind == "ride" and c.detail in ("round", "spin")


UNAIMED = AWAY | {"scan", "sneeze", "ear_flick", "still", "freeze"}  # a freeze that turns toward its cause is no freeze


def _build(options, cue, note):
    total = sum(o.weight for o in options)
    out = []
    for o in options:
        about, bearing = o.at or ((cue.about, cue.bearing) if cue.about and o.skill not in UNAIMED else ("", None))
        size, tempo = min(1.0, max(0.1, o.size)), min(1.0, max(0.0 if cue and cue.kind == "nothing" else 0.1, o.tempo))  # nothing but a pastime has all the time in the world
        out.append(Reaction(o.phase, o.skill, about, bearing, o.mood, round(size, 3), round(tempo, 3), round(o.hold, 2), (round(o.onset[0], 2), round(o.onset[1], 2)),
                            note if o.phase != "wait" else "", round(o.weight / total, 4)))
    return out


def side(bearing):
    return "" if bearing is None or abs(bearing) < 8 else ", behind me" if abs(bearing) > BEHIND else ", left" if bearing > 0 else ", right"


NOTES = dict(bang="loud bang", odd_sound="odd noise", alarm="alarm", voice_offscreen="voice nearby", arrive="someone arrived", leave="someone leaving",
             approach="coming close", wave="waving at me", reach="hand reaching", pet="being petted", point="pointing somewhere", show_object="something to see",
             drop_object="something fell", take_object="something is gone", move_object="something moved", tilt_head="tilting their head", tap_rhythm="tapping a rhythm",
             dance="dancing", ride="rolling about", conduct="conducting me", clap="applause", laugh="laughing", punchline="the punchline", music_start="music", music="music", drop="the drop",
             tempo_change="tempo changed", music_stop="music stopped", speech="someone talking", quoted="someone quoted", correction="changed their mind", overlap="talking together", overheard="talk among others", about_me="they talk about me",
             own_speech="my own words", nothing="a quiet moment", silence="a quiet moment")


RIDDEN = dict(round="spinning round with them", spin="dizzy, they spun right round", fro="rolling to and fro together", back="they rolled back to me")


def note_for(c):
    """At most six words for System 2, stating evidence and never a motive."""
    if c.kind == "ride":
        return RIDDEN.get(c.detail, NOTES["ride"])
    if c.detail in ("lost", "huff"):
        return "a lost game" if c.detail == "lost" else "a sharp word"
    return "" if c.kind not in NOTES else NOTES[c.kind] + (side(c.bearing) if c.kind in ("bang", "odd_sound", "alarm", "voice_offscreen", "drop_object") else "")


def react(x: Context, picks: dict | None = None) -> Answer:
    """Several acceptable reactions to this moment, weighted, or a reason to leave things be."""
    answer = _react(x, picks)
    never = vetoes(x).union(answer.forbidden)
    fine = [r for r in answer.reactions if r.skill not in never and not (r.phase == "start" and r.skill in x.tired)] or [Reaction("wait", "still")]
    if x.doing.skill not in RESTING and (x.held or x.doing.left <= 0 or x.doing.skill in never):  # its time is over: put it down, unless something replaces it
        fine = [Reaction("finish", x.doing.skill, x.doing.about, weight=r.weight) if r.phase == "wait" else r for r in fine]
    total = sum(r.weight for r in fine)
    answer.reactions = [replace(r, weight=round(r.weight / total, 4)) for r in fine]
    answer.forbidden, answer.mirror = tuple(sorted(never)), mirroring(x)
    return answer


CAN_WAIT = frozenset({"eye_contact", "overheard", "about_me", "tilt_head", "clap", "approach", "reach", "look_away", "move_object", "odd_sound", "tap_rhythm", "conduct", "dance", "leave"})


def _claims(c, x):
    """Whether this may have the head at all just now."""
    if (x.idea or x.own) and clatter(c, x):  # it is busy, too
        return False
    if (x.speaking or x.hush) and c.kind in CAN_WAIT and not (x.show and c.kind == "clap"):  # nobody breaks off a sentence for that
        return False
    if c.kind == "eye_contact" and x.doing.skill == "look" and x.doing.about == c.about and x.doing.since <= c.age:  # she looks back already
        return False
    if x.tender:  # nothing turns it away from someone who is sad, except being spoken to
        return c.kind == "bang" or c.about == x.tender[0] and c.kind not in SONG or c.kind == "speech" and c.detail in URGENT_WORDS
    songs = [q for q in x.cues if q.kind in SONG and q.ongoing]
    if songs and x.dance and x.doing.skill in MUSICAL:  # it dances until the song ends, also while nobody hears the beat
        return breaks_in(c) or c.kind in SONG | {"conduct", "music_stop"}
    if any(q.kind == "music_start" or q.sure >= PLAIN for q in songs):  # music stays in charge until it stops or somebody has something to say
        waits = x.spoken_to and all(q.sure < PLAIN for q in songs)  # with a beat to dance to, talk does not keep it from that
        return urgent(c) or meant(c) or comes_up(c) or c.kind in (TOLD | {"music_start"} if waits else SONG | {"conduct", "music_stop"})
    return True


def _react(x, picks):
    if x.held:
        return Answer([Reaction("wait", "still")], key="held")
    cue = max((c for c in x.cues if _claims(c, x)), key=pull, default=None)
    doing, running = x.doing, x.doing.skill not in RESTING and x.doing.left > 0
    if x.taken < TAKEN_S and x.company and mirroring(x) and (cue is None or pull(cue) < STRONG):
        return _taken_up(x, running)
    if song := next((c for c in x.cues if plays_on(c, x)), None):
        cue = song if cue is None or cue.kind == "bang" else cue
    turns_back = x.answers and x.astray and x.then and x.then.why == "curious"  # what the noise was can wait. Whoever she answers cannot
    if x.then and not turns_back and not song and not _overtaken(x.then, cue) and (beat := _second(x)):
        return beat
    if (x.fetched or doing.skill in AWAY and x.left_alone < 0.5 and x.company) and (cue is None or cue.sure < 0.5 or cue.kind == "tilt_head"):
        return Answer(_build([o._replace(at=x.fetched or x.company) for o in fetched(x)], None, "somebody wants me"), key="fetched")
    if doing.skill in MUSICAL and running and (small := max((c for c in x.cues if not _claims(c, x)), key=pull, default=None)) and (cue is None or cue.kind == "music"):
        return _nudged(x, small, cue)
    if cue is None or pull(cue) < 0.12:
        if running:
            return Answer([Reaction("continue", doing.skill, doing.about)], key="carry_on")
        if x.tender or x.sorrow and x.company and not x.astray:
            return Answer([Reaction("wait", "still")], key="tender")
        if x.astray and x.company:
            back = [_r("look", 1.0, "sad" if x.sorrow else "calm", 0.4, 0.45, onset=(0.0, 1.0), at=x.company)]
            return Answer(_build(back, None, "back to them"), None, ("startle", "bounce"), expires=1.0, key="back")
        nothing = Cue("nothing", 0)
        options, forbidden, unsure = quiet(nothing, x)
        if x.idea and options[0] is x.idea.option:
            found = _answer(options, nothing, x, forbidden, expires=CHANCE_S, key="pastime", matter=("pastime", x.idea.number))
            found.reactions = [replace(r, note=BY_ITSELF) for r in found.reactions]
            return found
        return _answer(options, nothing, x, forbidden, unsure, expires=CHANCE_S, key="quiet")
    vague = cue.kind in SEEN | {"music"} and cue.sure < 0.5
    options, forbidden, unsure = (glimpse if vague and cue.kind in SEEN else RULES[cue.kind])(cue, x)
    key = f"{cue.kind}/{cue.detail}/{min(cue.repeats, 3)}/{'vague' if vague else 'shy' if x.ease < SHY else 'easy'}"
    if cue.sure >= 0.5 and (roused := interrupted(cue, x)):
        options, forbidden, key = roused, ("doze", "daydream"), key + "/away"
    if cue.sure < 0.5:  # what is not certain is no reason to stop
        forbidden = tuple(s for s in forbidden if s != doing.skill)
    if picks and key in picks:
        options, unsure = [o._replace(weight=o.weight * picks[key].get(o.skill, 0.25)) for o in options], ""
    aim = cue
    if x.company and (cue.about == "speaker" and cue.kind != "voice_offscreen" and cue.detail not in (*URGENT_WORDS, "bad_news")
                      or cue.kind in ("laugh", "clap") and (cue.bearing is None or abs(cue.bearing - x.company[1]) < 2 * OFF)):
        aim = replace(cue, about=x.company[0], bearing=x.company[1])  # it has looked for them. The answer goes to whoever is there
    # A speaker who is out of view is a new matter, and so is every person who does something. Whose voice it was may be learned later.
    whose = cue.about if cue.kind in SEEN or cue.sure < 0.5 and cue.off > OFF else ""
    found = _answer(options, aim, x, forbidden, unsure, key=key, matter=(cue.kind, cue.detail, cue.repeats, vague, cue.sure < 0.5 and cue.off > OFF, whose))
    found.cue = cue
    if running and doing.skill not in vetoes(x).union(forbidden):
        larger = next((r for r in found.reactions if r.skill == doing.skill and r.phase == "start" and r.about == doing.about and r.intensity >= doing.size + GROWN), None)
        if larger and cue.sure >= SURE - 0.1 and doing.skill in LIVELY | SLOW and doing.left > 0.5:  # it was a guess, and now it is certain
            found.reactions, found.matter = [replace(larger, phase="revise", weight=1.0)], (*found.matter, "certain")
        else:
            found.reactions = _against(found.reactions, cue, x)
    return found


def _answer(options, cue, x, forbidden, unsure="", **more):
    """The rule's menu after ``manner``, without what is out of the question."""
    never = vetoes(x).union(forbidden)
    for edit in manner(cue, x):
        options = [edit(o) for o in options]
    options = [o for o in options if o.skill not in never and o.weight > 0] or [_r("still", 1.0, phase="wait")]
    return Answer(_build(options, cue, note_for(cue)), None if cue.kind == "nothing" else cue, tuple(forbidden), unsure, because={o.skill: o.why for o in options}, **more)


def _taken_up(x, running):
    """They have done as it did. Nothing comes between, so that both can see it, and then it gives one plain movement in return."""
    if x.taken < FREE_S or running or x.speaking or x.hush:
        return Answer([Reaction("continue", x.doing.skill, x.doing.about) if running else Reaction("wait", "still")], key="taken/free")
    options = [_r("tilt", 0.6, "playful", 0.6, at=x.company), _r("nod", 0.4, "delighted", 0.6, at=x.company)]  # a tilt shows best from the front
    return Answer(_build(options, None, "copying what I did"), expires=TAKEN_S, key="taken")


def _overtaken(then, cue):
    """Only something newer and strong takes the place of a second beat. A friendly word does not break into a sulk: it ends it."""
    if cue is None or cue.age >= then.since or pull(cue) < STRONG:
        return False
    return then.why != "forgive" or cue.kind in ("bang", "alarm") or cue.detail in ("scold", "stop", "bad_news")


def _second(x):
    """The second beat, or waiting for it. None once the moment for it has gone."""
    then, doing = x.then, x.doing
    options = SECOND[then.why].fn(x, then.since)
    if options is None:
        return None
    if not options:
        return Answer([Reaction("continue", doing.skill, doing.about) if doing.skill not in RESTING and doing.left > 0 else Reaction("wait", "still")], key="waiting")
    source = frightened_by(x) if then.why == "curious" else None
    beat = _answer(options, source or Cue("silence", then.since), x, ("doze", *MUSICAL), expires=then.lasts, key=f"then/{then.why}", matter=(then.why, then.at, options[0].skill))
    if source is None:
        note = SECOND[then.why].note.replace("a sharp word", "a lost game") if x.lost else SECOND[then.why].note
        beat.cue, beat.reactions = None, [replace(r, note=note) if r.phase != "wait" else r for r in beat.reactions]
    return beat


def _nudged(x, small, song):
    """The dance goes on. Somebody who comes in, waves, talks or does something small gets its eyes, and nothing more."""
    doing, talks = x.doing, x.spoken_to and small.about == x.spoken_to[0]
    if song and small.detail == "looks" and small.off > OFF and (same := next((r for r in _answer(music(song, x)[0], small, x, ()).reactions if r.skill == doing.skill), None)):
        return Answer([replace(same, phase="revise", about="", bearing=small.bearing, weight=1.0)], small, key="own_speech/looks/dancing")
    if song and (small.kind in SEEN or talks) and (small.sure >= 0.5 or talks) and pull(small) >= 0.12 and small.about != doing.about and small.off > 5:
        ahead = x.company[1] if x.company else 0.0
        same = next((r for r in _answer(music(song, x)[0], small, x, ()).reactions if r.skill == doing.skill), None)
        if same:
            toward = ahead + max(-LEAN, min(LEAN, small.bearing - ahead))
            size = 1.0 if comes_up(small) else same.intensity  # for them it dances as large as it can
            return Answer([replace(same, phase="revise", about="", bearing=round(toward, 1), intensity=size, weight=1.0)], small, key=f"{small.kind}/dancing")
    return Answer([Reaction("continue", doing.skill, doing.about)], song, key="dancing")


def _against(reactions, cue, x):
    """Something is already playing. Carry on, change it, or drop it for something better."""
    doing = x.doing
    carry_on = Reaction("continue", doing.skill, doing.about)
    playing = any(q.kind in SONG and q.ongoing and q.sure >= PLAIN for q in x.cues)
    if playing and doing.skill in MUSICAL - {"sway"} and cue.kind in PASSING and not urgent(cue) and not meant(cue):
        return [carry_on]  # it goes on dancing for whoever waves, comes or claps along
    # It looked after a thing that is gone, or toward a noise that turns out to be somebody laughing.
    # And nobody finishes looking at something else while they are told a sad or a sharp thing.
    over = doing.skill in ATTENDING and (doing.about == cue.about and cue.kind in ("take_object", "laugh", "clap") or cue.detail in ("bad_news", "scold") and cue.sure >= 0.5)
    over = over or cue.detail == "spin" and doing.skill == "wiggle"  # it went round with them, and now they are round
    if over or x.spoken_to and doing.skill in MUSICAL and cue.kind in TOLD and all(r.skill != doing.skill for r in reactions):
        return reactions
    same = next((r for r in reactions if r.skill == doing.skill and r.phase == "start"), None)
    # A soft sway and all attention to the music give way to a dance, and so do the ears alone, which were for as long as it spoke.
    beat = (doing.skill in ("sway", "antenna_dance") or doing.skill in ATTENDING | {"freeze"} and cue.sure >= PLAIN or doing.skill not in MUSICAL and plays_on(cue, x)) and cue.kind in SONG and (same is None or same.weight < 0.5)
    owed = comes_up(cue) if doing.skill in MUSICAL else cue.kind == "wave" and cue.about != doing.about  # one greeting does not do for two people
    lost = doing.skill in ("look", "caught", "wake_start") and not doing.about and cue.bearing is not None  # it looked up, and only now knows where to
    back = x.met and doing.skill == "look" and cue.kind != "eye_contact"  # it only looks back at them, and here is news
    if doing.skill not in PRIVATE and not x.own and not lost and not back and doing.since < FINISH_S and not beat and not (owed and doing.skill in MUSICAL) and (pull(cue) < 0.55 and cue.kind not in ("bang", "alarm") or cue.detail == "call"):
        return [carry_on]
    if cue.kind in ("speech", "overlap") and cue.sure < 0.5 and cue.off > OFF:  # long enough: somebody is talking over there
        looking = doing.skill in ATTENDING and doing.about == cue.about
        return [carry_on] if looking else [r for r in reactions if r.phase != "wait"] or [carry_on]
    # A bang just before a look began was not what that look was for.
    newer = cue.age < doing.since or cue.kind == "bang" and same is None
    if doing.skill in ATTENDING and pull(cue) >= 0.3 and (newer or cue.ongoing and same is None):
        keep = sum(r.weight for r in reactions if r.phase == "wait")
        turned = [replace(r, phase="revise") if r is same else r for r in reactions if r.phase != "wait"]
        return [*([replace(carry_on, weight=round(keep, 4))] if keep else []), *turned]
    if doing.skill in WAITING or beat:  # that was for this, and gives way to the answer
        keep = sum(r.weight for r in reactions if r.phase == "wait" or r is same)
        rest = [r for r in reactions if r.phase != "wait" and r is not same]
        return [replace(carry_on, weight=round(keep, 4)), *rest] if keep else rest
    if same and owed and doing.skill in MUSICAL:
        return [replace(carry_on, weight=r.weight) if r is same else r for r in reactions]
    if same:
        if doing.skill in MUSICAL and cue.kind in ("drop", "tempo_change"):
            return [replace(same, phase="revise", weight=1.0)]
        moved = same.about and same.about != doing.about
        return [replace(same, phase="revise" if moved else "continue", weight=1.0)]
    if cue.kind == "music_stop" or lost and cue.sure >= 0.5 or doing.skill in AWAY and cue.sure >= 0.5 or x.own and cue.sure >= 0.5 and pull(cue) >= 0.3 or owed or pull(cue) >= 0.55 or doing.skill in MUSICAL and (urgent(cue) or meant(cue)):
        return [r for r in reactions if r.phase != "wait"] or [carry_on]
    # A weak cue should not chop a gesture in half. Finishing the thought is the better manners.
    return [replace(carry_on, weight=0.7), *(replace(r, weight=round(r.weight * 0.3, 4)) for r in reactions if r.phase != "wait")]


def load_picks(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}
