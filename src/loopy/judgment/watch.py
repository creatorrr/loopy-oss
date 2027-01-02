"""What a moment holds for Loopy, from one record of facts after another, and one whole answer to it.

``Watcher`` turns facts into cues, ``Reader`` asks the rules about them, and ``Judge`` chooses one answer and sticks to it.
What a line means comes from ``script``: any object with ``persona``, ``modes``, ``speech`` and ``events``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np

from loopy.contracts import jokes
from loopy.contracts.sound_direction import HEARD_S
from loopy.judgment.facts import (
    HALF_VIEW,
    NOD_S,
    NOW_S,
    _plain,
    named,
    regards,
)
from loopy.judgment.feel import KIND_COMPANY, Feelings
from loopy.judgment.held_gaze import STRAYS_S, HeldGaze
from loopy.judgment.meant import ABOUT, ENOUGH, LOOPY, NOT_OURS, Listener, praised
from loopy.judgment.orders import stills
from loopy.judgment.pastime import Pastime
from loopy.judgment.reaction import (
    MUSICAL,
    Reaction,
)
from loopy.judgment.rules import (
    AWAY,
    FRIGHTS,
    PLAIN,
    RESTING,
    SHORT,
    SONG,
    TOLD,
    URGENT_WORDS,
    WONDER_S,
    Answer,
    Context,
    Cue,
    Doing,
    carriage,
    pull,
    react,
    urgent,
    vetoes,
)
from loopy.judgment.sounds import KIND
from loopy.judgment.whom import (
    ABOUT_S,
    GREETING,
    HINT_DEG,
    LATELY_S,
    REST,
    SURE_DEG,
    TALKS,
    TOLD_OFF,
    VOICE,
    Whom,
    Whose,
    plainly,
)
from loopy.judgment.whom import NEW_S as COMING_S
from loopy.judgment.with_whom import Company, Names

FAMILY = {_plain(kind): family for kind, family in KIND.values()}
NAMED = dict(laughter="laugh", applause="clap")
DULL = frozenset({"household", "mechanical", "water", "nature"})  # worth nothing unless loud
STRENGTH = {"very loud": 1.0, "loud": 0.8, "ordinary": 0.5, "quiet": 0.2}
HANDS = frozenset({"wave", "reach", "point", "show_object", "pet", "conduct", "clap", "dance"})  # one person's hands do one of these at a time
HELD = frozenset({"reach", "show_object"})
CLOSE = HELD | {"pet"}
COMES = frozenset({"arrive", "approach"})
ROLLED = COMES | {"leave", "look_away", "tilt_head"}  # what a chair that rolls or spins can look like
BOTH = frozenset({"laugh", "clap"})  # seen as well as heard
TWICE_S = 2.0  # told of by both senses within this time, it is the same laugh
NEW_S = 5.0  # somebody who has been here for longer has not just arrived, and before that coming closer is part of coming in
# What she says when a game has gone against her, and what they say then. "If I lose, I sulk", "Never say you won" and "You win?" are only talk.
OVER = (r"(?:^|[.!?;…—–])(?:(?!\b(?:if|when\w*|once|until|till|unless|before|whether|did|do you|have you|say you|hope|wish|would|could|might|never|nobody)\b)[^.!?;…—–])*?"
        r"\b(?:(?:%s)(?: again| this (?:one|round)| the game)?(?=[^\w?]*$|\s*[.!,;…—–-])%s)")
LOST = re.compile(OVER % (r"i(?:['’]ve| have)? (?:lose|lost)|you(?:['’]ve| have)? (?:win|won)", r"|you beat me|(?:another|one|two|three|four|five) loss(?:es)?\b"), re.I)
# The reader also takes a grumble of hers for a lost game. So it takes a game, somewhere in the last minute of talk.
GAMES = re.compile(r"\b(?:games?|rematch|another round|this round|round (?:one|two|three|four|five|\d)|scores?|points?|(?:my|your|last|first|second|third|next|one more|a|the|good|bad|wrong) guess(?:es)?|guess(?:ed|ing)|"
                   r"quiz|riddles?|rock,? paper|scissors|i spy|tic[- ]tac|chess|noughts|checkers|hangman|charades|trivia|cards|secret word|(?:you|i|we|she|he|loopy)(?:['’](?:ve|ll|d))? (?:win|won|lose|lost)|beat (?:me|you)|"
                   r"winner|loser|cheat\w*|best (?:of|out of) (?:three|five|\d)|twenty questions|freeze dance|guess (?:what (?:i[\'’]m|i am|it is|this is|animal)|who i|which|how many|my|it|again)|guesses|(?:am|['’]m) thinking of (?:an?|some\w+)|"
                   r"heads or tails|(?:it['’]s|its|say|said) (?:heads|tails)|contest|(?:you|i) blinked|i bet you|hide[- ]and[- ]seek|simon says|(?:let['’]?s|wanna|want to) play(?! (?:(?:a|some|the|that|this|my|your) )?(?:song|music|record|album|video|it)\b)|(?:your|whose) turn)\b", re.I)
HUFFS = re.compile(r"^\W*(?:(?:well|fine|okay|ok|right|oh)\W+)*(?:(?:good)?bye\W+then|suit yourself|be (?:like that|that way)|i(?:['’]m| am) (?:not talking to you|sulking|offended))\b", re.I)
LOOKS_AT_YOU = re.compile(  # what she says of herself, and what has to be true then
    r"\bi(?:['’]m| am) (?:(?:now|right|straight|already|definitely|really|still|only|all) )*(?:looking|staring|watching|facing|turned|turning) (?:(?:right|straight|back|only|directly) )*(?:at |to |towards? )?you\b"
    r"|\b(?:my|both|all) eyes (?:are )?(?:(?:right|back|only) )*on you\b|(?:^|[.!?] ?)eyes on you\b|\bi(?:['’]ve| have) (?:got )?(?:my |both )?eyes on you\b", re.I)
PROMISED_S = 8.0  # for so long she stays with them then
MORE_WORDS = 5  # of her sentence are to come, and a glance at whoever else is there is over before it ends
BEAT_S = 2.0  # she turns away so long after her curt goodbye: what was said before may have been a kind goodbye, and its words come up to two seconds late
BEATEN = re.compile(OVER % (r"i win|you(?:['’]ve| have)? (?:lose|lost)", ""), re.I)
SPOKEN = dict(quoted_command="quoted", correction="correction", joke="punchline")
DANCES = frozenset({"groove", "headbang", "sway", "antenna_dance"})
ENCORE_S = 4.0  # a silence so long ends a song
SLOW_BPM = 80  # to a slower one it mostly sways
STOP_S = 0.4  # music has stopped once it has been silent this long, and a rhythm is over
HERE_S = 6.0  # someone seen this lately is still taken to be there
REACH_DEG = 60.0  # beyond this the head cannot bring somebody into the picture properly
SIDE_DEG = 24.0  # as far off as one reading of the direction sensor may be and still mean somebody
OFF_BACK = 18.0  # a person this far from the middle of the view is worth going back to
AWAY_S = 1.7  # a look at a sound, a thing or an empty place, the turn included, before going back to a person
TURN_DPS = 60.0  # how fast its gaze goes from one place to another
ANSWERS_S = 0.6  # and with an answer on its way no look at anything else lasts longer than this, or she would tell it to a wall
ANSWERS_DEG = 12.0  # nor may she stand so far from them
BEYOND_DEG = 10.0  # how far past the place where a moving thing vanished to look for it
REST_S = 2.0  # the last pose of a request is left alone this long
VOICE_S = 1.5  # and as long until the diarizer has told whose voice it is
NAMED_S, VOICED_S = 2.0, 1.0  # and until the gallery of voices has told who that is, from its beginning, and after the end of a short line
WHOSE_S = 1.0  # with several people there, so long to see whose hand holds something up
ALONG_S = 4.0  # somebody who nodded, shook or tilted their head this lately is moving with Loopy, or wants it to move with them
STILL_S = 0.8  # and is at it still, until their head has been quiet for this long
SLIGHT = frozenset({"reach", "approach", "tilt_head", "look_away"})  # what people do all day without meaning Loopy, as they do whatever is not plain to see
GAZED_S = 60.0  # nobody looks into her eyes for longer without a word
CLAPS_S = 3.0  # hands that move together and apart and have made no sound for so long only fidget
PASSING = frozenset({"phone", "argue", "count_in"})  # words for somebody else
TALKS_ON_S = 1.5  # by so long after a line began a scolding is known for one
STRAIGHT = frozenset({*URGENT_WORDS, "bad_news"})  # and those that are answered toward whoever said them, seen or not
RECENT_S = 120.0  # what it did itself this lately it would rather not do again and again
# What it has begun by itself so many times within ``OFTEN_S`` it leaves alone for a while, each time for longer: at once again,
# then after so many seconds. A look is no gesture, and whoever moves or speaks has to be looked at.
OFTEN_S, RESTS, UNTIRING = 300.0, (0.0, 0.0, 2.0, 4.0, 8.0, 15.0, 30.0), frozenset({"look", "follow"})
HUSH, BREATH_S = 0.1, (0.3, 1.2)  # a voice this faint has stopped, and for so long that is only to take breath
LONG_S = 6.0  # a voice that goes on for longer without anybody knowing what it is about may be the singer
HUSH_S = 1.2  # for so long after its own last word Loopy leaves the word to the other
TENDER_S = 5.0  # Loopy stays with someone this long after a sad line has ended
# Who has had neither eyes nor words for Loopy for so long is busy with something else. A look counts for less than a word or a wave.
# Where nobody can tell what their eyes do, a face that only turns past it, for less than ``SEEN_S``, has not looked at all.
LOOK_S, WORD_S, SEEN_S, EYES_S = 2.5, 10.0, 0.5, 0.2  # and eyes that have gone are gone, or it would nod with whoever looks down at their work again
# But whoever nods or tilts their head at Loopy has their eyes anywhere meanwhile. So once their eyes have met, they are with it for so long
# while their head stays turned no farther than this from it. In a deep nod it can seem to for a moment.
FACES_S, TURNED_DEG = 15.0, 12.0
TO_IT = frozenset({"arrive", "wave", "pet", "point", "show_object", "conduct", "dance", "ride"})  # what nobody does who is busy
RESTLESS_DEG = 15.0  # degrees a second that the track of somebody sitting still seems to move
UNHURRIED_S, PAUSES = 1.0, 0.35  # an answer that may take this long to begin does so somewhere in the first third of that time
SHOWS_S = 0.2  # a new gesture can be seen this long after it is asked for, so a pause is that much shorter
NEXT = 0.25  # pull below which something is not worth a turn after a stronger one has been answered
THERE_AND_BACK = frozenset({"glance", "check_in", "ear_flick"})
LOOKS = frozenset({"look", "inspect", "peek", "side_eye", "tilt"})
STRONG = frozenset({"arrive", "wave", "pet", "laugh", "clap", "drop_object"})  # what may turn it to others while it stays with somebody

# Seconds a skill is given before it is put down: until what it says has been said, which the end of a clip may only repeat.
LASTS = dict(startle=1.2, flinch=1.2, ear_flick=0.6, ear_perk=1.2, freeze=0.2, giggle=3.0, nod=2.0, look=1.6, glance=1.4, side_eye=1.8, check_in=1.6, inspect=1.8, think=3.6, listen=3, droop=3,
             shy=3.6, grumble=3, scan=4.5, daydream=5, doze=6, sulk=6, yawn=4, take_bow=4, wait_turn=3, copy_rhythm=2.5, caught=1.4, wake_start=1.6, hiccup=5.0, shiver=2.2, recover=5.0, applaud=3.2, agree_big=2.8,
             bounce=3.2, wiggle=3.2, laugh=3.6, greet=2.8, farewell=3.2, relief=3.2, sneeze=3.2, double_take=2.8, proud=2.8, forgive=3)
LASTS_ELSE, DANCE_S = 2.4, 5.0  # to music, a dance lasts as long as the music
BAR_S = 2.0  # and a greeting only about a bar, because the dance waits for it


def spoken_act(script, begun: float, now: float, own=False, late_s=0.0) -> tuple[str, float]:
    """The kind of line that began at ``begun`` and seconds since its point could be recognised, or "" before then.

    The transcript alone does not say that a line is good news or a quotation. A language model hears
    that on the robot. Here the script says it, but only once the words that settle it have been
    recognised, ``late_s`` after they were said. Nothing else in the path from perception to action reads an ``Event``.
    """
    who = next((s.who for s in script.speech if abs(s.t - begun) < 0.02 and (s.who == "loopy") == own), None)
    for e in script.events:
        known = (e.t if e.evident is None else e.evident) + (0.0 if own else late_s)
        if known > now or not e.text or e.kind not in ("speech", "quoted", "correction", "punchline", "voice_offscreen", "own_speech"):
            continue
        line = max((s.t for s in script.speech if s.who == who and s.t <= e.t + 0.01), default=None)
        if e.about == ("self" if own else who) and line is not None and abs(line - begun) < 0.02:
            return e.text, now - known
    return "", 0.0


def scripted(script, late_s=0.0):
    """What a perfect listener says about a line, for ``Watcher``: (act, seconds since its point, how sure)."""
    return lambda begun, now, own: (*spoken_act(script, begun, now, own, late_s), 0.95 if own else 0.85)


# What the body has been doing ---------------------------------------------------------------------


@dataclass
class Act:
    t: float
    skill: str
    about: str
    end: float
    size: float = 1.0
    over: bool = False  # put down, replaced, or finished by itself
    asked: bool = False  # by System 2


class Body:
    """What the body was asked to do and how that went, from an arena ``Log`` or ``Trace``, whichever is at hand."""

    BEGIN_S = 0.2  # the motion stream shows a new skill this long after taking it, at most

    def __init__(self):
        self.acts, self.used, self.shown = [], 0, 0
        self.asked, self.freed = False, -math.inf  # whether a request from System 2 has the body, and when the last one had been carried out
        self.copied = None  # when somebody last took up a movement that Loopy had thought of
        self.rides, self.rolls = [], ""  # what somebody has done on their chair, with when that was told, and who is rolling about now

    def at(self, t, log, music) -> tuple[Doing, tuple]:
        """``Doing`` and the recently finished skills. ``music`` is whether there is a beat to dance to. ``t`` only ever moves forward."""
        while self.used < len(log.issued) and log.issued[self.used]["t"] <= t:
            r = log.issued[self.used]
            self.used += 1
            if any(a["t"] == r["t"] and a["skill"] == r["skill"] for a in log.admissions):
                self._take(r)
        while self.shown < len(log.doing) and log.doing[self.shown]["t"] <= t:
            r = log.doing[self.shown]
            self.shown += 1
            self.copied = r.get("copied", self.copied)
            self.rides, self.rolls = [*self.rides[-15:], *((r["t"], n) for n in r.get("rides", ()))], r.get("rolls", "")
            asked, self.asked = self.asked, r.get("asked", False)
            if self.asked:
                self._follow(r, new=not asked)
            elif asked:
                self.end(r["t"])
                if not r.get("halted"):  # one that was cut off leaves no last pose to stand for a while
                    self.freed = r["t"]
            elif self.acts and r["t"] > self.acts[-1].t + self.BEGIN_S and r["skill"] == "still" != self.acts[-1].skill:
                self.end(r["t"])
        recent = tuple((a.skill, a.about, t - a.end) for a in self.acts[-60:] if a.end <= t < a.end + RECENT_S)
        a = self.acts[-1] if self.acts else None
        if a is None or a.over:
            return Doing(), recent
        if music and a.skill in MUSICAL:
            a.end = max(a.end, t + SHORT)
        elif music and a.skill == "greet" and not a.asked:
            a.end = min(a.end, a.t + BAR_S)
        return Doing(a.skill, t - a.t, max(0.0, a.end - t), a.about, a.size), recent

    def tired(self, t) -> frozenset[str]:
        """What it may not begin of its own will just now, because it has done that too often lately."""
        ended = {}  # when each of its own acts ended, the latest first
        for a in reversed(self.acts):
            if t - a.t >= OFTEN_S:
                break
            if not a.asked and a.skill not in UNTIRING:
                ended.setdefault(a.skill, []).append(a.end)
        return frozenset(skill for skill, ends in ended.items() if 0 < (rest := RESTS[min(len(ends), len(RESTS) - 1)]) and t - ends[0] < rest)

    def _follow(self, r, new):
        """What is played on request ends when the stream says so."""
        same = not new and self.acts and not self.acts[-1].over and self.acts[-1].skill == r["skill"]
        if not same:
            self.end(r["t"])
            if r["skill"] != "still":
                self.acts.append(Act(r["t"], r["skill"], r["about"], r["t"], asked=True))
        if r["skill"] != "still":
            self.acts[-1].end = r["t"] + r["left"] + SHORT

    def _take(self, r):
        end = r["t"] + LASTS.get(r["skill"], DANCE_S if r["skill"] in MUSICAL else LASTS_ELSE) + r["hold_s"]
        elsewhere = bool(self.acts and r["about"] and self.acts[-1].about and r["about"] != self.acts[-1].about)
        if r["phase"] == "start" or r["phase"] == "revise" and elsewhere:  # the first person has had their answer
            self.end(r["t"])
            self.acts.append(Act(r["t"], r["skill"], r["about"], end, r["intensity"]))
        elif r["phase"] == "revise" and self.acts:
            self.acts[-1].t, self.acts[-1].about, self.acts[-1].end, self.acts[-1].size = r["t"], r["about"], end, r["intensity"]
        elif r["phase"] == "finish":
            self.end(r["t"])

    def end(self, t):
        if self.acts and not self.acts[-1].over:
            self.acts[-1].end, self.acts[-1].over = min(self.acts[-1].end, t), True


# Perceived facts as cues --------------------------------------------------------------------------


def person_signs(s, music, talking, loud=True) -> list[tuple[str, float]]:
    """(cue kind, certainty). A raised hand could be a wave, a pointing finger or a cup held up. ``loud`` is whether there was any noise that hands make."""
    both, raised = "both hands moving together and apart" in s.signs, any(g.startswith("a raised hand") for g in s.signs)
    swings = s.moves.get("swings", 0) if raised else 0
    out = []
    if swings > 1 and music or both and raised:
        out.append(("dance", 0.8 if both else 0.65))
        if not both:
            out.append(("wave", 0.55))  # as likely as not, and one hello is not wrong for a dancer either
    elif both:
        out.append(("clap", 0.6 if loud else 0.4))
    elif swings > 1:
        out.append(("wave", 0.7 if swings < 4 else 0.55))  # a hand that keeps going may well be dancing
    elif raised:
        out.append(("wave", 0.4))
    elif "a hand moving in front" in s.signs:
        out.append(("reach", 0.35))
    if any(g.startswith("head tilted") for g in s.signs):
        out.append(("tilt_head", 0.4 if talking else 0.65))  # people tilt their heads as they talk
    if (growth := s.moves.get("growth", 1)) > 1.25:  # in 90 scenes nobody who stayed put grew by a third, but many by a quarter
        out.append(("approach", 0.7 if growth > 1.32 else 0.35))
    if s.bearing > 25 and "moving left" in s.signs or s.bearing < -25 and "moving right" in s.signs:
        out.append(("leave", 0.65))
    return out


def looks_here(moves) -> float:
    """How much a look is for Loopy: all of it into her eyes, and half of it if only the head points to her, since a screen may stand behind her."""
    here, met = moves["facing"] >= 0.5, moves.get("contact")
    return float(here) if met is None else 1.0 if met > 0 else 0.5 * here


def hand_of(s, kind) -> int:
    """How much a hand of somebody's looks like holding something up, or like reaching out: 3 when it does just that, 2 when it does the other,
    which people do as they talk, and 1 when it is seen at all."""
    up, out = s.moves.get("raised", 0) > 1.05, s.moves.get("reach", 0) > 0.5
    return 3 if (up if kind == "show_object" else out) else 2 if up or out else int("raised" in s.moves or "reach" in s.moves)


@dataclass
class _Seen:
    """Someone or something, through every track id it has had."""

    name: str  # what it looks like: person, car, box and so on
    born: float
    at: float
    bearing: float
    elevation: float
    moved: float = -1e9  # when it last seemed to move by itself
    place: float = 0.0  # where it has been over the last second or so
    way: float = 0.0  # which way it was going then: 1 to the left, -1 to the right
    roll: float | None = None  # how somebody usually holds their head


@dataclass
class _Noted:
    first: float
    last: float
    before: int


class Watcher:
    """Remembers just enough between glances to tell what is new, what repeats and who is who."""

    AGAIN_S = 1.2  # a sign gone this long and back is a new one
    LIKE_S = 15.0  # how long an earlier one still counts as a repeat
    SLIGHT_S = 120.0  # and one that was hardly meant
    SHIFT_DEG = 4.0  # beyond the error of a bearing to something small

    def __init__(self, script, meaning=None, late_s=0.0):
        """``meaning(begun, now, own)`` says what a line is for, as ``scripted`` does. Without one the script says it.
        ``late_s`` is how old a sound is before anybody can hear of it. It is no less sudden for that, so the age of a
        cue counts from then."""
        self.late_s = late_s
        self.meaning, self.feel = meaning or scripted(script), Feelings(script.persona, script.modes)
        self.pastime = Pastime(getattr(script, "seed", 0))  # what it is up to when nobody needs it
        self.held_gaze = HeldGaze(self.pastime, getattr(script, "seed", 0))  # and while somebody looks into its eyes
        self.seen, self.names, self.noted, self.calls, self.body = {}, Names(), {}, {}, Body()
        self.told = {}  # when each laugh and applause began, by the sense that told of it
        self.voices, self.said_by = {}, {}  # whose each voice was last taken to be, and who said each line, by when it began, and whether that is settled
        self.lively = None  # how much the person it is with moves about, 0..1, over the last few seconds
        self.along_at = self.nod_at = self.with_at = -math.inf  # when they last moved their head as people do to somebody, nodded once, or wanted it for anything
        self.answers = False  # whether her own next words are about to sound, which she knows half a second before
        self.turned_at = math.inf  # since when their eyes and their face are elsewhere
        self.moved_at = -math.inf  # and when their head last moved in any way that Loopy's goes along with
        self.people = []  # everybody seen lately
        self.talking, self.voiced_at = None, 0.0  # who is saying something to it now, and when a voice last sounded
        self.whose, self.whom = Whose(), Whom()  # whose a voice is, and whom Loopy is with
        self.sings = False  # whether a song is playing
        self.promised = -math.inf, "", -math.inf  # the line in which she last said that she is looking at somebody, who that is, and since when that is known
        self.both_at = -math.inf  # when two people were last plain to see at once
        self.told_off = False  # whether somebody has just told her to get lost
        self.enrolled = ()  # whom the gallery of voices knows
        self.ballots = {}  # {line: how the clues have voted on who said it, and where to look for whoever is out of view}
        self.unseen = {}  # {name: (when, where)} of whoever has spoken from there, by their voice
        self.minds, self.looks = {}, {}  # {name: until when they are taken to have eyes or words for Loopy}, and since when they look at it
        self.eyes_at = {}  # {name: (when their eyes last met Loopy's, until when their face has stayed there since)}
        self.listener, self.eyes_on = Listener(), {}  # whom each line is meant for, and (line, name): [seconds seen, with their face to Loopy] while they said it
        self.t, self.busy_at = 0.0, 0.0
        self.bpm, self.other_at = None, -math.inf  # the tempo of this song, and when it last went over to another one
        self.dance, self.plain_at, self.played_at = "", math.inf, -math.inf  # what it dances to this song, since when the beat is plain, and when the song was last heard
        self.enough = False  # somebody has told it to stop dancing. That holds for the rest of the song, or until it is asked for a dance
        self.facing, self.near, self.spoke, self.tender = (0.0, 0.0), "", ("", -math.inf), (-math.inf, "speaker", 0.0)

    def see(self, p, log) -> Context:
        before, self.t, self.facing = self.t, p.t, p.facing
        self.gap = p.t - before
        while self.names.joined:
            self._is(*self.names.joined.pop(0))
        music = any(m.kind == "music" and self._heard(m.quiet) < STOP_S for m in p.music)
        doing, recent = self.body.at(p.t, log, any(m.kind == "music" and m.bpm and self._heard(m.quiet) < STOP_S for m in p.music))
        if p.held:
            self.body.end(p.t)
            doing = Doing()
        people = [s for s in p.sights if s.kind == "person"]
        cues = [*self._sights(p, people, music), *self._meets(people)]
        newest = {self.names[s.id]: s for s in sorted(people, key=lambda s: -s.ago)}  # somebody lost and found has two tracks
        people = self.people = list(newest.values())
        self.whom.look(p.t, {self.names[s.id]: s.ago for s in people}, self.names.vain, [self.names[s.id] for s in self.here()])
        self.names.awaited = self.whom.chosen
        near = self._company(people)
        plain = [s.bearing for s in self.here() if s.ago < 1 and s.known > SHORT]
        self.both_at = p.t if len(plain) > 1 and max(plain) - min(plain) > SIDE_DEG / 2 else self.both_at  # a tracker sees somebody twice in one place now and then
        company_mood = self._seems(near, p.t - before)
        cues += self._sounds(p)
        cues = [*self._looked(p, people, cues, music), *self._voices(p, [*people, *self._turned_from()]), *self._tunes(p, near), *self._own(p, near, people)]
        cues = self._minded(p, people, self._rolls(people, [c for c in cues if self._heeds(c)]))
        busy = near is not None and self.names[near.id] in self.whom.busy and not self.whom.asked
        if not busy:
            self._heads(near, cues)
        together = near is not None and p.t - self.along_at < ALONG_S
        if self.talking or any(c.kind in KIND_COMPANY and c.sure >= 0.5 and c.age < 1 for c in cues):
            self.with_at = p.t
        self.with_at = max(self.with_at, self.along_at)
        speaking = any(o["speaking"] for o in p.own)
        if together or speaking or any(pull(c) >= 0.12 for c in cues) or any(not v.quiet for v in p.voices):
            self.busy_at = p.t
        # ``held`` says how long a stop lasts. A request has the body until it is over, and then its last pose stands a while.
        asked = p.orders is not None and p.orders.kind == "perform" and p.orders.steps and p.orders.ago < 0.16
        resting = p.t - self.body.freed < REST_S and not any(urgent(c) and pull(c) > 0.3 for c in cues)
        held = p.held or self.body.asked or bool(asked) or resting
        tender = self._tender(p, cues, people)
        said = " ".join([v.words for v in p.voices] + ([p.orders.text] if p.orders else []))
        self.feel.update(p.t, p.modes, cues, [who for who, s in newest.items() if s.ago < HERE_S], names=self.names, acts=self.body.acts, said=said, huff=self.told_off,
                         company_mood=company_mood, copied=self.body.copied)
        if doing.skill == "sulk":  # it lasts as long as it hurts
            doing = replace(doing, left=max(doing.left, self.feel.hurt_until - p.t))
        self._settle_dance(p, doing, speaking)
        last = self.body.acts[-1] if self.body.acts else None
        answers = speaking or self.answers
        astray = bool(near and not (tender or music or busy) and self._astray(near, together, answers))  # beside somebody busy it stays where it is
        heard_out = doing.skill == "listen" and doing.since > 1 and not tender and all(v.quiet for v in p.voices)
        elsewhere = self._aimed() and (doing.about == self._aimed().about or answers and self.names.get(doing.about) != self.near)
        if heard_out or astray and elsewhere:
            doing = replace(doing, left=0.0)
        looking = [s for s in people if not self.whom.chosen and s.ago < 1 and regards(s.moves) and 12 < self._off(s) and abs(s.bearing) < 50]
        eyes = min(looking, key=lambda s: s.distance, default=None)
        beside = min((s for s in self.here() if near is not None and not (self.whom.asked or tender) and self.names[s.id] != self.near and abs(s.bearing) < REACH_DEG), key=lambda s: s.distance, default=None)
        goes_on = any(o["speaking"] and len((o.get("whole") or "").split()) - len(o["words"].split()) > MORE_WORDS for o in p.own)
        hush = not self.talking and any(o.get("closing") if o["speaking"] else o["ended"] < HUSH_S for o in p.own[-1:])
        tired = self.body.tired(p.t)
        if any(c.kind in SONG and c.ongoing and c.sure >= PLAIN for c in cues):  # nobody tires of dancing while there is a beat
            tired -= MUSICAL
        if any(c.kind == "ride" for c in cues):  # nor of going round with somebody
            tired -= {"wiggle", "recover"}
        if self.enough:
            tired |= MUSICAL
        spoke_at = p.t - min((o["ended"] for o in p.own), default=math.inf)  # whoever says something waits for the answer
        context = Context(tuple(cues), doing, recent, tired=tired, speaking=speaking, hush=hush, quiet_for=p.t - self.busy_at, held=held, company=near and (near.id, near.bearing),
                          eyes=eyes and (eyes.id, eyes.bearing), tender=tender, beside=beside and (beside.id, beside.bearing), goes_on=goes_on, astray=astray, answers=answers, aside=self._aside(near), rested=p.t - min(last.end, p.t) if last else math.inf,
                          facing=p.facing[0], hurt_by=self._where(self.feel.hurt_by, people), other=self._other(self.feel.hurt_by),
                          dance=self.dance, company_mood=company_mood, together=together, busy=busy, spoken_to=self.talking,
                          moving=near is not None and p.t - self.moved_at < STILL_S, taken=math.inf if self.body.copied is None else p.t - self.body.copied,
                          elsewhere=self._elsewhere(near), left_alone=p.t - (self.with_at if doing.skill in AWAY else max(self.with_at, self.nod_at, spoke_at)), stays=self.whom.asked is not None,
                          met=self._met(near),
                          **self.feel.facts())
        context = replace(context, then=self.feel.follow(context, self.body.acts, free=not held))
        idea = self.pastime(p, context, self.body.acts) or self.held_gaze(p, context, self.body.acts)
        own = doing.skill not in RESTING and self.body.acts and self.body.acts[-1] is self.pastime.act
        return replace(context, idea=idea, own=bool(own), fetched=self.pastime.fetched, missed=self.pastime.missed)

    def _heard(self, ago):
        """Seconds since somebody could first hear what happened ``ago`` seconds ago."""
        return max(0.0, ago - self.late_s)

    def _is(self, new, old):
        """Whoever seemed new is somebody known, and what has been said and chosen since is theirs."""
        def name(who):
            return old if who == new else who
        self.whom.joined(new, old)
        self.whose.joined(new, old)
        self.near, self.spoke, self.voices = name(self.near), (name(self.spoke[0]), self.spoke[1]), {v: name(who) for v, who in self.voices.items()}
        self.said_by = {line: (name(who), *more) for line, (who, *more) in self.said_by.items()}

    def _off(self, s):
        """Degrees from the middle of the view to somebody's face. One cut off by the edge of the picture has not been looked at."""
        up = abs(s.elevation + self.facing[1])
        return max(abs(max(-50, min(50, s.bearing)) - self.facing[0]), up, 20.0 * s.cut)

    def here(self):
        """Everybody who is there now, from the left. A tracker sees somebody twice now and then, so two who are in one place and have
        not been seen together just now are one: whoever it is with, or whoever is known."""
        out = []
        mine = self.whom.who or self.near
        for s in sorted(self.people, key=lambda s: (self.names[s.id] != mine, not self.names.called(self.names[s.id]), s.ago)):
            if s.ago < HERE_S and s.known > 1 and not any(max(s.ago, o.ago) > NOW_S and abs(s.bearing - o.bearing) < SIDE_DEG / 2 for o in out):
                out.append(s)
        return sorted(out, key=lambda s: -s.bearing)

    def _turned_from(self):
        """Whoever was there when Loopy turned to something else is there still, and what is said from their place is theirs, whether they
        are in view or not."""
        seen = {self.names[s.id] for s in self.people if s.ago < HERE_S}
        return [replace(s, ago=HERE_S / 2, moves={}, signs=[]) for name, (_, s, vain) in self.names.last.items()
                if s.kind == "person" and name not in seen and vain < 1 and abs(s.bearing - self.facing[0]) > HALF_VIEW - SIDE_DEG / 4]

    def _company(self, people):
        """Whoever was chosen, there or not, or else somebody sad, whoever last had something to say to it, whoever looks into its eyes,
        or the nearest person known. Two at one distance must not take turns."""
        def rank(s):
            who = self.names[s.id]
            far = abs(s.bearing) > REACH_DEG and (who != self.whom.who or s.ago > 1)  # unless it has turned there for them, and sees them
            return s.ago > HERE_S or far, not self.names.somebody(s), who != self.feel.back_to, who != self.whom.who, not s.moves.get("contact"), s.distance * (0.75 if who == self.near else 1.0)
        # Whoever she talks with is there while she looks elsewhere, or she would tell her answer to somebody else who happens to be in view.
        _, last, vain = self.names.last.get(self.whom.who, (0.0, None, 1.0)) if self.whom.talks(self.t) else (0.0, None, 1.0)
        turned = [replace(last, ago=HERE_S / 2, moves={}, signs=[])] if vain < 1 and last.kind == "person" and not any(self.names[s.id] == self.whom.who and s.ago < HERE_S for s in people) else []
        there = [s for s in [*(s for s in people if not turned or self.names[s.id] != self.whom.who), *turned] if self.whom.chosen in ("", self.names[s.id])]
        near = min(there, key=rank, default=None)
        self.near = self.names[near.id] if near else ""
        return near

    def _heeds(self, c):
        """Whether this may have its attention. While it stays with somebody it was asked to stay with, only what is strong may, of
        all that others do. Whoever waves at it is who it is with, if nobody has asked for anything else. Lines have been sorted out before."""
        who, chosen = self.names.get(c.about), self.whom.chosen
        if c.kind in TOLD or who == self.whom.who or who not in self.seen or self.seen[who].name != "person":
            return True
        if c.kind == "wave" and c.sure >= 0.6 and c.age < 1:
            self.whom.greets(who, self.t)
        return not chosen or c.kind in STRONG and c.sure >= 0.5 and c.repeats == 0

    def _minded(self, p, people, cues):
        """``cues`` without what people do while they are busy with something else: all day they tilt their heads, lean over and reach for
        things, and mean nobody by it."""
        speaking = any(o["speaking"] for o in p.own)
        self.looks = {name: self.looks.get(name, p.t) for s in people if (name := self.names[s.id]) and s.ago < 1 and regards(s.moves)}
        for s in people:
            name = self.names[s.id]
            told = (self.talking and self.names.get(self.talking[0]) == name or speaking and name in (self.near, self.whom.who)
                    or any(c.kind in TO_IT and c.sure >= 0.5 and c.age < 1 and self.names.get(c.about) == name for c in cues))
            faces = self._faces(name, s)
            looks = EYES_S if faces or s.moves.get("contact") else LOOK_S if p.t - self.looks.get(name, p.t) >= SEEN_S else 0.0
            lasts = WORD_S if told else looks if faces or name in self.looks else EYES_S if s.ago >= 1 and name not in self.whom.busy else 0.0  # out of sight nobody is seen to be busy
            self.minds[name] = max(self.minds.get(name, p.t + SEEN_S), p.t + lasts)
        self.minds = {name: until for name, until in self.minds.items() if p.t - until < RECENT_S}
        self.whom.busy = frozenset(name for name, until in self.minds.items() if until <= p.t)
        return [c for c in cues if not (c.kind in SLIGHT and self.names.get(c.about) in self.whom.busy)]

    def _faces(self, name, s):
        """Whether somebody whose eyes have met Loopy's still has their face there, though their eyes go up and down as they nod."""
        met, there = self.eyes_at.get(name, (-math.inf, -math.inf))
        if s.ago > 0.5 or s.moves.get("facing", 1) >= 0.5 and s.moves.get("aside", 0) < TURNED_DEG:
            there = self.t if s.moves.get("contact") or self.t - there <= NOD_S else -math.inf
        met = self.t if s.moves.get("contact") else met
        self.eyes_at[name] = met, there
        return self.t - met < FACES_S and self.t - there <= NOD_S

    def _elsewhere(self, near):
        """Whether whoever it is with has eyes and face on something else, for longer than a nod or a shake takes: they think, or look at a
        screen. To copy them then is no company, and her chin would go up and down with every look at the ceiling."""
        moves = near.moves if near is not None and near.ago < 1 else {}
        gone = moves.get("contact") == 0 and moves.get("aside", 0) > TURNED_DEG
        gone = gone or moves.get("facing", 1) < 0.5 and not self.body.rolls  # whoever goes round on a chair shows her their back, and wants her along
        self.turned_at = min(self.turned_at, self.t) if gone else math.inf
        return self.t - self.turned_at > NOD_S

    def _rolls(self, people, cues):
        """``cues`` with what somebody does on their chair, which the body goes along with by itself. While they roll about they neither
        come nor go, and whoever has turned right round has not looked away."""
        rolling = self.body.rolls and self.names.get(self.body.rolls, self.body.rolls)
        out = [c for c in cues if not (rolling and c.kind in ROLLED and self.names.get(c.about, c.about) == rolling)]
        self.with_at = self.t if rolling and rolling == self.near else self.with_at
        for told, n in self.body.rides:
            who = next((s for s in people if self.names[s.id] == self.names.get(n.who, n.who)), None)
            if who is not None and self.t - told < SHORT:
                before = sum(o.what == n.what and o.who == n.who and 0 < told - t < self.LIKE_S for t, o in self.body.rides)
                out.append(Cue("ride", self.t - told, who.id, who.bearing, 0.8, 0.9, before, detail=n.what, off=self._off(who)))
        return out

    def _heads(self, near, cues):
        """Whether they move their head to somebody. A sway is as often the tracker's as theirs, and who laughs or drinks nods too."""
        if near is None or near.ago >= 1:
            return
        tilted = any(c.kind == "tilt_head" and c.about == near.id for c in cues)
        if tilted or {"nodding", "shaking their head", "swaying"} & set(near.signs):
            self.moved_at = self.t
        if "shaking their head" in near.signs or tilted:
            self.along_at = self.t
        elif "nodding" in near.signs and not any(c.kind == "laugh" and c.age < 3 for c in cues):
            _, before = self._note("nod", self.names[near.id], True)
            self.nod_at = self.t
            if before or near.moves.get("nods", 0) >= 2:  # one alone may have been a sip of coffee
                self.along_at = self.t

    def _seems(self, near, gap):
        """(valence, energy) of the person it is with, as far as their head tells. Their words come in as events."""
        moving = near.moves.get("energy") if near and near.ago < 1 else None
        if moving is None:
            self.lively = self.lively if near else None
        else:
            now = min(1.0, max(0.0, 0.2 + (moving - RESTLESS_DEG) / 75))
            self.lively = now if self.lively is None else self.lively + (1 - math.exp(-gap / 3)) * (now - self.lively)
        return None if self.lively is None else (None, self.lively)

    def _where(self, somebody, people):
        """(id, bearing) of a person, as seen now or else as last known."""
        if somebody is None:
            return None
        who = self.names.get(somebody[0], somebody[0])
        return next(((s.id, s.bearing) for s in people if self.names[s.id] == who), somebody)

    def _other(self, somebody):
        """Where the nearest one is who is not ``somebody``, in view or not, or None."""
        name = somebody and self.names.get(somebody[0], somebody[0])
        others = [s for who, (_, s, vain) in self.names.last.items() if who != name and s.kind == "person" and vain < 1 and self.names.somebody(s) and abs(s.bearing) < REACH_DEG]
        return min(others, key=lambda s: s.distance).bearing if name and others else None

    def _aside(self, near):
        """Past the middle of the room from whoever is there, where the mind can wander, and every other time to their other side."""
        at, turn = near.bearing if near else self.facing[0], sum(a.skill in AWAY for a in self.body.acts) % 2
        aside = at - math.copysign(28.0, at or 1.0) * (-1 if turn else 1)
        return round(aside if abs(aside) <= 40 else at - math.copysign(28.0, at), 1)

    def _tender(self, p, cues, people):
        """Who has just said something sad, and still has all of its attention."""
        for c in cues:
            if c.kind == "speech" and c.detail == "bad_news" and c.age < SHORT:
                self.tender = p.t + TENDER_S, c.about, c.bearing
        until, who, bearing = self.tender
        if p.t < until and self.spoke == (self.names.get(who), p.t):  # still talking
            self.tender = until, who, bearing = p.t + TENDER_S, who, bearing
            self.feel.still_sad(self.names.get(who))
        return self._where((who, bearing), people) if p.t < until else None

    def _aimed(self):
        """The last act that left the gaze somewhere."""
        return next((a for a in reversed(self.body.acts) if a.about and a.skill not in THERE_AND_BACK), None)

    def _astray(self, near, together, answers=False):
        """Its last look went to a sound, a thing or an empty place, and has lasted long enough. A daydream may last as it likes, unless somebody moves with it."""
        last = self._aimed()
        if last is None:  # it has never looked at them properly
            return (together or near.cut or near.moves.get("facing", 0) >= .5) and self._off(near) > OFF_BACK  # a face cut off by the picture cannot show that it moves
        who = self.names.get(last.about, last.about)
        there = self.seen.get(who)
        found = AWAY_S + (1.5 if there and there.name == "person" else 0.0)  # and somebody has to be found first
        found += max(0.0, abs(self.facing[0] - near.bearing) - OFF_BACK) / TURN_DPS  # a long way there leaves less time to look
        asked = who == self.spoke[0] or last.about == "speaker" and last.t > self.spoke[1]  # whoever she answers may be somebody else than she is with
        found = min(found, ANSWERS_S) if answers and not asked and last.skill not in FRIGHTS else found
        if last.about in self.pastime.tracks:  # it is where it wants to be, unless somebody wants something. From a look aside it comes back
            wanted = answers or (last.over if last.about.startswith("aside") else together)
            return (wanted or self.t - self.pastime.talked_at < SHORT) and self._off(near) > (ANSWERS_DEG if answers else OFF_BACK)
        if last.about == "self" and not (last.skill in AWAY and (together or last.over)) or last.skill in MUSICAL or self.t - last.t < found or self.t - self.body.freed < REST_S:
            return False
        return who != self.near and self._off(near) > (ANSWERS_DEG if answers else OFF_BACK)

    def _note(self, kind, who, clear):
        """Seconds since this began and how many like it came before."""
        n = self.noted.get((kind, who, clear))
        if n is None or self.t - n.last > self.AGAIN_S:
            before = n.before + 1 if n and self.t - n.last < (self.SLIGHT_S if kind in SLIGHT or not clear else self.LIKE_S) else 0
            n = self.noted[kind, who, clear] = _Noted(self.t, self.t, before)
        n.last = self.t
        return self.t - n.first, n.before

    # Sight

    def _who(self, s, new):
        who = self.names[s.id]
        if who not in self.seen:
            self.seen[who] = _Seen(s.name, self.t - s.known, self.t, s.bearing, s.elevation, place=s.bearing)
        elif new:  # lost and found, perhaps a little to one side
            self.seen[who].place = s.bearing
        return who, self.seen[who]

    def _sights(self, p, people, music):
        out, talking = [], {v.near for v in p.voices if v.quiet < 1}
        loud = any(h.what in ("applause", "a sudden loud noise") and h.ago < CLAPS_S for h in p.sounds)
        tracks = set(self.names)
        self.names.look(p.t, p.sights, p.facing[0])
        for s in p.sights:
            who, known = self._who(s, s.id not in tracks)
            signs = self._person(s, known, person_signs(s, music, s.id in talking, loud)) if s.kind == "person" else self._pet(known) if s.kind == "pet" else self._thing(s, known, p.facing[0])
            for kind, sure in signs if s.ago < 1 or s.kind == "object" else ():
                age, before = self._note(kind, who, sure >= 0.5)
                there = s.bearing + BEYOND_DEG * known.way if kind == "take_object" else s.bearing
                out.append(Cue(kind, age, s.id, there, 0.7 if s.distance < 1.6 else 0.3, sure, before, ongoing=kind == "dance", off=self._off(s)))
            if s.ago < NOW_S:
                known.at, known.bearing, known.elevation = self.t - s.ago, s.bearing, s.elevation
        return out

    def _meets(self, people):
        """Somebody has begun to look into her eyes. It is news once, and who does it is whoever it is with, or else the nearest."""
        here = [s for s in people if s.ago < NOW_S and s.moves.get("contact", 0) > 0]
        if not here:
            return []
        s = min(here, key=lambda s: (self.names[s.id] != self.near, s.distance))
        met = self.noted.get(key := ("eye_contact", self.names[s.id], True))
        if met is None or self.t - met.last > STRAYS_S:
            met = self.noted[key] = _Noted(self.t, self.t, met.before + 1 if met and self.t - met.last < self.LIKE_S else 0)
        met.last = self.t
        return [Cue("eye_contact", self.t - met.first, s.id, s.bearing, 0.7, 0.85, met.before, off=self._off(s))] if self.t - met.first < SHORT else []

    def _met(self, near):
        """For how long whoever it is with has been looking into her eyes. If that goes on without a word, it is something behind her that they look at."""
        news = near and self.noted.get(("eye_contact", self.near, True))
        if not news or news.last < self.t or self.t - max(news.first, self.pastime.talked_at) > GAZED_S:
            return 0.0
        return near.moves.get("contact", 0.0)

    def _looked(self, p, people, cues, music):
        """``cues`` with what only the pictures told. One thing stays one cue, whoever noticed it first: the surer opinion
        counts, and its age is that of the first. The pictures do not say who it is, so it is whoever seems to do most like it."""
        here = [s for s in people if s.ago < 1]
        cues = [replace(c, age=self._since(c.kind, c.age, "ears")) if c.kind in BOTH and c.about == "sound" else c for c in cues]
        for kind, sure in sorted(p.noticed.items(), key=lambda x: x[1]):
            # Hands that clap without a sound are not sure for themselves, but they join in what the pictures are sure of.
            same = [c for c in cues if c.kind == kind and (c.sure >= 0.5 or kind in BOTH and c.about != "sound")]
            who = next((s for c in same for s in here if s.id == c.about), None) or self._most_like(kind, here)
            if kind in HELD and len(here) > 1 and hand_of(who, kind) < 3 and self._note(kind, "", True)[0] < WHOSE_S:
                continue  # one picture shows the thing. Whose hand it is in takes a few
            new = who and 0.8 < self.seen[self.names[who.id]].born > self.t - NEW_S
            if kind in COMES and not (new or who and kind == "approach") or kind == "conduct" and not music:
                continue  # whoever comes would be seen, and without music it is only somebody who talks with their hands
            if kind == "look_away" and who and who.moves.get("facing", 1) >= 0.5:
                continue  # the eyes know better
            kind = "arrive" if kind == "approach" and new else kind
            age, before = self._note(kind, self.names[who.id] if who and kind not in BOTH else "", True)
            age = self._since(kind, age, "pictures") if kind in BOTH else age
            family = next((f for f in (HANDS, COMES) if kind in f), {kind})
            # Whoever else does the same does it for themselves. Only a laugh or applause is one thing, whoever joins in.
            others = [c for c in cues if c.kind in family and (who and c.about == who.id or c in same and (who is None or kind in BOTH))]
            same = [c for c in same if c in others]
            if any(c.kind != kind and c.sure > sure or c.about == "sound" for c in others):
                continue  # and what the ears know is theirs to tell
            where = dict(about=who.id, bearing=who.bearing, off=self._off(who)) if who else dict(bearing=p.facing[0])
            cues = [c for c in cues if c not in others]
            cues.append(Cue(kind, max([age, *(c.age for c in same)]), **where, strength=0.3 if who and who.distance >= 1.6 else 0.7,
                            sure=max([sure, *(c.sure for c in same)]), repeats=before, ongoing=kind == "dance"))
        return cues

    def _since(self, kind, age, sense):
        """How long this laugh or applause has been known. Eyes and ears often tell of the same one, a second apart."""
        began, known = self.t - age, [b for b in self.told.get((kind, sense), []) if self.t - b < self.LIKE_S]
        self.told[kind, sense] = known if any(abs(b - began) < 0.3 for b in known) else [*known, began]
        return max([age, *(self.t - b for (k, by), known in self.told.items() if k == kind and by != sense for b in known if abs(b - began) < TWICE_S)])

    def _most_like(self, kind, here):
        """Whoever has been doing it, or else the one near by who is new, grows, looks away or moves their hands. What touches Loopy comes
        from the nearest. A thing that is held up or reached for has a hand on it, and only of two such hands the nearer counts."""
        def likeness(s):
            before = self.noted.get((kind, self.names[s.id], True))
            goes_on = before is not None and self.t - before.last <= self.AGAIN_S
            like = dict(arrive=self.seen[self.names[s.id]].born, approach=s.moves.get("growth", 1), look_away=-s.moves.get("facing", 1))
            busy, hand = kind in CLOSE or "raised" in s.moves or s.moves.get("reach", 0) > 0.5, hand_of(s, kind) if kind in HELD else 0
            return goes_on and hand > 0, hand, goes_on, s.distance < Company.NEAR_M, like.get(kind, busy), kind not in CLOSE and self.names[s.id] == self.near, -s.distance
        return max(here, key=likeness, default=None)

    def _person(self, s, known, signs):
        roll = s.moves.get("roll", 0.0)
        known.roll = roll if known.roll is None else known.roll + 0.03 * (roll - known.roll)
        if abs(roll - known.roll) < 7:  # some people always hold it a little to one side
            signs = [c for c in signs if c[0] != "tilt_head"]
        if known.born < 0.8 or self.t - known.born > 3:
            return signs
        # Someone new. A new face that only stands there was perhaps here all along.
        outward = abs(s.bearing) > 10 and s.bearing * s.moves.get("drift", 0) > 0
        if any(g.startswith("moving") or g == "coming closer" for g in s.signs) and not outward:
            known.moved = self.t
        near = s.distance < 1.6 and s.known > 0.6
        return [c for c in signs if c[0] != "approach"] + ([("arrive", 0.75)] if known.moved > 0 else [("arrive", 0.4)] if near else [])

    def _pet(self, known):
        return [("arrive", 0.8)] if known.born > 0.8 and self.t - known.born < 3 else []

    def _thing(self, s, known, facing):
        # A small thing is through with its move before it shows as drift. Its box breathes too much to tell
        # near from far, and one cut off by the edge of the picture slides along with the head.
        whole = s.known > 1.2 and abs(s.bearing - facing) < HALF_VIEW - 7
        moving = whole and s.ago < NOW_S and (abs(s.bearing - known.place) > self.SHIFT_DEG or abs(s.moves.get("drift", 0)) > 6)
        known.place += 0.08 * (s.bearing - known.place) if whole else s.bearing - known.place
        if moving:
            known.moved, known.way = self.t, math.copysign(1.0, s.moves.get("drift") or s.bearing - known.place)
        if known.elevation - s.elevation > 5 and known.moved > self.t - 1.5:
            return [("drop_object", 0.7)]
        if s.ago < NOW_S:
            return [("move_object", 0.6)] if moving else []
        gone = s.where != "out of view" and NOW_S <= s.ago < 5 and self.t - s.ago - known.moved < 0.6
        return [("take_object", 0.6)] if gone else []

    # Sound

    def _way(self, bearing):
        """The same place by the short way from where Loopy looks, so that what is straight behind stays on the side to which it has turned."""
        return None if bearing is None else self.facing[0] + (bearing - self.facing[0] + 180) % 360 - 180

    def _wondered(self):
        """Whether its last look after a sound was the tilt that was to tell the front from behind. Then what that sound says next is news."""
        last = next((a for a in reversed(self.body.acts) if a.skill in LOOKS and a.about in ("sound", "speaker")), None)
        return last is not None and last.skill == "tilt" and self.t - last.t < WONDER_S / 2

    def _sounds(self, p):
        out = []
        for h in p.sounds:
            family = "sudden_loud" if h.what == "a sudden loud noise" else FAMILY.get(h.what, "odd")
            if self._heard(h.ago) > SHORT and not (family == "alarm" and h.going) or h.loud == "quiet" and (family in DULL or h.what == "a sound"):
                continue
            kind = NAMED.get(h.what) or ("bang" if family == "sudden_loud" else "alarm" if family == "alarm" else "odd_sound")
            lost = h.loud in ("loud", "very loud") and not h.like_before and h.ago > HEARD_S  # and no answer of the array is still to come
            if h.bearing is None and kind != "bang" and not (kind == "odd_sound" and lost):  # a reflex has answered. A look needs somewhere to go
                continue
            # Nobody can answer a laugh before it is known for one, so its age counts from then, and from here. A bang is as old as it is.
            age = h.known if kind in ("laugh", "clap") and h.known is not None else self._heard(h.ago)
            before = 0 if h.like_before and h.bearing is not None and h.other is None and self._wondered() else h.like_before
            out.append(Cue(kind, age, "sound", self._way(h.bearing), STRENGTH[h.loud], h.sure, before, ongoing=kind == "alarm" and h.going, other=h.other))
        return out

    def _speaker(self, v, people):
        """Who is talking, or where when it is nobody in view. Somebody in view is likelier to be than the direction sensor is
        to be right, so it takes two readings that agree with each other and with nobody to send Loopy looking elsewhere.
        After the second reading, or once the line is over, that is settled: whoever said it may have moved, and somebody else be there.
        Only the gallery of voices opens it again, because it takes a second to know somebody."""
        line = self._line(self.said_by, v)
        whose, settled, voice = self.said_by.get(line, ("", False, ""))
        here = [s for s in people if s.ago < HERE_S]
        voiced = self._by_name(v.name, here)
        mine = v.voice if voiced is None else f"{v.voice} {v.name}"
        done = settled and (voiced is None or voice == mine) or v.quiet and whose and voice == mine  # whose voice it was is told half a second late
        theirs = next((s for s in people if self.names[s.id] == whose), None)
        if done and theirs:
            if not voice and not self._late(v):  # the first line of all is settled before the diarizer has told whose it is
                self._learn(line, v, theirs, here)
            return theirs, None
        if done and voiced is not None and line in self.ballots:
            return None, self.ballots[line]["toward"]
        new = [s for s in here if self._coming(self.names[s.id]) and all(o is s or abs(s.bearing - o.bearing) > SIDE_DEG / 2 for o in here)]  # and no second track of one
        if not settled and len(new) == 1 and GREETING.match(v.words) and (voiced is None or voiced[new[0].id] > 0):  # who has been talking for a while does not say hello, except to whoever comes in
            self.said_by[line] = self.names[new[0].id], True, mine
            return new[0], None
        if not v.quiet:
            self.whose.watch(line, self.gap, {self.names[s.id]: s.moves.get("mouth") for s in here})
        if voiced is not None:
            who, bearing = self._vote(line, v, here, voiced)
            self.said_by[line] = who and self.names[who.id], v.quiet > VOICED_S, mine
            if who:
                self.whose.learn(line, v.voice, self.names[who.id])
            return who, bearing
        lean = {s.id: self._likely(line, v.voice, s, here) for s in here}
        who, bearing = self._heard_from(v, here, lean)
        if who is None and bearing is not None:  # the array is off by 25 degrees now and then, and what is not where it says seems to be behind
            talks = [s for s in here if self._seen_to_talk(line, s, len(here) == 1 and not self._lately(here))]
            who, bearing = (talks[0], None) if len(talks) == 1 and lean[talks[0].id] >= 0 else (None, bearing)
        if who and not self._late(v):  # else it is known for certain in a moment
            self._learn(line, v, who, here)
        if not done and (who or not v.quiet) and (theirs or not whose):  # it stays theirs when they have gone
            self.said_by[line] = who and self.names[who.id], v.again is not None and bool(v.voice or not self.whose.era or v.ago > 2), mine
        return who, bearing

    def _by_name(self, name, here):
        """How much the gallery of voices speaks for each of them and, under "", for somebody who is not here, from -1 to 1. None while it does not
        know the voice. Whoever has no name yet may be them, if nobody else is and they have not been seen somewhere else just now: a face that is
        lost for a moment comes back without its name. A stranger's voice in a song is the singer's, and nobody to look for."""
        if name == "" or name is None and self.sings:
            return None
        called = {s.id: self.names.called(self.names[s.id]) for s in here}
        if name is None:  # somebody whom it does not know
            out = {i: -1.0 if c in self.enrolled else 0.5 for i, c in called.items()}
        elif name in called.values():
            out = {i: 1.0 if c == name else -1.0 for i, c in called.items()}
        else:
            known = self.seen.get(self.names.goes_by(name))
            free = [s.id for s in here if not called[s.id] and (known is None or self.t - known.at > HERE_S or abs(s.bearing - known.bearing) < SIDE_DEG)]
            out = {i: 0.7 if free == [i] else 0.0 if i in free else -1.0 for i in called}
        return out | {"": -1.0 if 1.0 in out.values() else 0.2 if max(out.values(), default=0.0) > 0 else 1.0}

    def _vote(self, line, v, here, voiced):
        """The voice, the lips and the microphones vote, and nobody of them outvotes the two others. For somebody out of view speaks what speaks
        against everybody who is here. Lips that seem still count for half against whoever has this voice and a face that is there to be seen."""
        lips = {s.id: max(self._lips(line, s, len(here) == 1), -0.5 if voiced[s.id] == 1 else -1.0) for s in here}
        ears = {s.id: self._ears(v, s) for s in here}
        sums = {s.id: VOICE * voiced[s.id] + lips[s.id] + ears[s.id] + 0.2 * self._coming(self.names[s.id]) + 0.1 * (self.names[s.id] == self.spoke[0]) for s in here}
        away = VOICE * voiced[""] - max(lips.values(), default=0.0) - max(ears.values(), default=0.0)
        best = max(here, key=lambda s: sums[s.id], default=None)
        found, before = best is not None and sums[best.id] >= away, self.ballots.pop(line, {})
        bearing = None if found else before["toward"] if before.get("side") else self._whereabouts(v)  # as at first, because the head has turned there since
        side = "" if found else before.get("side") or ("left" if bearing > self.facing[0] else "right")
        words = {s.id: self.names.called(self.names[s.id]) or "somebody" for s in here} | {"": "out of view"}
        self.ballots = dict([*self.ballots.items()][-11:]) | {line: dict(
            at=round(line, 2), voice=v.name, by="out of view" if not found else words[best.id], toward=bearing, side=side,
            votes=[(words[i], round(voiced[i], 1), *((round(lips[i], 1), round(ears[i], 1), round(sums[i], 1)) if i else (None, None, round(away, 1)))) for i in words])}
        return (best, None) if found else (None, bearing)

    def _lips(self, line, s, alone):
        """From -1 for lips that keep still while somebody speaks to 1 for whoever is seen to talk."""
        moved = self.whose.moved(line, self.names[s.id])
        if moved is None:
            return 0.5 if self._seen_to_talk(line, s, alone) else 0.0
        return max(-1.0, min(1.0, (2 * moved - REST - TALKS) / (TALKS - REST)))

    def _ears(self, v, s):
        """From -1 for a voice that the microphones put far from them to 1 for one that comes from there. What is to one side is often heard ahead."""
        heard = [b for b in ((v.ears,) if v.ears is not None else (v.bearing, v.again)) if b is not None]
        if not heard:
            return 0.0
        near = max(-1.0, 1 - min(abs((s.bearing - b + 180) % 360 - 180) for b in heard) / SIDE_DEG)
        ahead = v.ahead or v.ears is None and abs(heard[0] - self.facing[0]) < OFF_BACK / 2
        return near / 2 if ahead or v.ears is None and v.again is None else near

    def _whereabouts(self, v):
        """Where to look for somebody who speaks out of view: on the side from which it is heard, where they were last, if that is known, and no
        nearer than the edge of the picture. The array makes little of what is far to one side."""
        heard = None if v.ahead else next((b for b in (v.ears, v.again, v.bearing) if b is not None and abs(b - self.facing[0]) > OFF_BACK / 2), None)
        known = self.seen.get(self.names.goes_by(v.name))
        last = known.bearing if known and self.t - known.at < ABOUT_S and abs(known.bearing - self.facing[0]) > HALF_VIEW - SIDE_DEG / 4 else None
        if last is not None and (heard is None or (last > self.facing[0]) == (heard > self.facing[0])):
            return last
        return self.beyond(self.facing[0] if heard is None else heard)

    def beyond(self, heard):
        """Where to look for somebody who is heard there and not to be seen: past the edge of the picture on that side, or if it is no side at all,
        on the other side of the room from where she looks."""
        off = heard - self.facing[0]
        if abs(off) <= OFF_BACK / 2:
            return self.facing[0] - math.copysign(REACH_DEG, self.facing[0] or 1.0)
        return heard if abs(off) >= HALF_VIEW else self.facing[0] + math.copysign(HALF_VIEW, off)

    def lost(self, name):
        """(when they were last heard or seen, where that was) of somebody who is not here, or None."""
        known = self.seen.get(name)
        rows = [self.unseen[name]] if name in self.unseen else []
        rows += [(known.at, known.bearing)] if known and known.name == "person" and (self.names.called(name) or known.at - known.born > SHORT) else []
        return max(rows, default=None)

    def _seen_to_talk(self, line, s, alone):
        """Whether it is plain to see who says this: their lips move, or they look into her eyes, too little of their lips was seen and
        nobody else has been about. Lips that have kept still so far are somebody who listens, or a call from the next room would pass for theirs."""
        name = self.names[s.id]
        moved, so_far = self.whose.moved(line, name), self.whose.moved(line, name, 0.05)
        if moved is None:
            return alone and s.moves.get("contact", 0) > 0 and (so_far is None or so_far >= REST)
        return moved > TALKS

    def from_a_screen(self):
        """When the newest line for Loopy began, if it comes out of a loudspeaker or everybody in view kept their lips still meanwhile, or None."""
        line = next(iter(reversed(self.listener.lately(self.t, WORD_S))), None)
        moved = [self.whose.moved(began, name) for began, name in self.whose.lips if line is not None and abs(began - line.began) < 0.1]
        still = bool(moved) and all(m is not None and m < REST for m in moved)
        return line.began if line is not None and line.meant.kind == LOOPY and (line.loud or still) else None

    def _certain(self, v, who):
        """Whether they are known by their voice, or both readings say that it came from there."""
        return bool(v.voice) or None not in (v.bearing, v.again) and max(abs(who.bearing - v.bearing), abs(who.bearing - v.again)) < 0.75 * SIDE_DEG

    def _their_side(self, v, who):
        """Whether it is heard from their side, or None before anything is known of that."""
        heard = [b for b in (v.bearing, v.again) if b is not None]
        return any(abs(who.bearing - b) < SIDE_DEG for b in heard) if heard else None

    def _likely(self, line, voice, s, here):
        """Degrees by which this line is likelier theirs than its direction says, by the voice, their lips, and whether they have just come in."""
        name, owner = self.names[s.id], self.whose.owner(voice)
        again = owner not in {"", *(self.names[o.id] for o in here)} and not self.whose.best(name)[0] and self.seen[name].born > self.seen[owner].at
        return self.whose.leaning(line, "" if again else voice, name, new=self._coming(name))  # it may be whoever that was, back again

    def _coming(self, name):
        """Whether they have only just come in."""
        return 0.8 < self.seen[name].born > self.t - COMING_S

    def _lately(self, here):
        """Whether anybody else was about not long ago who is not to be seen now. A tracker sees somebody twice for a moment now and then."""
        return any(s.name == "person" and self.t - s.at < LATELY_S and s.at - s.born > SHORT and all(abs(s.bearing - o.bearing) > SIDE_DEG / 2 for o in here)
                   for name, s in self.seen.items() if name not in {self.names[o.id] for o in here})

    def _learn(self, line, v, who, here):
        """Whose voice that is, where a line leaves no doubt: nobody else is about, or everybody else has another voice, or it came from
        the side where only they are. Whoever is back after a while under a new name is known by their voice."""
        name, owner, others = self.names[who.id], self.whose.owner(v.voice), [s for s in here if s is not who]
        heard = [b for b in (v.bearing, v.again) if b is not None]
        aside = bool(others) and len(heard) == 2 and all(abs(b - self.facing[0]) > OFF_BACK / 2 and abs(who.bearing - b) < 0.75 * SIDE_DEG < SIDE_DEG < abs(s.bearing - b)
                                        for b in heard for s in others)
        plain = all(self.whose.best(self.names[s.id])[0] for s in others) if others else not self._lately(here)
        side = self._their_side(v, who)
        if owner in ("", name) and v.voice and (aside or plain and not owner and (side or side is None and not self.whose.best(name)[0])):
            self.whose.learn(line, v.voice, name)
        elif owner not in ("", name) and not self.whose.best(name)[0] and self.seen[name].born > self.seen[owner].at and not (
                self.names.called(owner) or self.names.called(name)):  # whoever has been met is known by their face
            self.names.join(name, owner)
            self.seen[owner] = self.seen[name]

    def _heard_from(self, v, here, lean):
        """``lean`` says for how many degrees each of them is likelier than their direction, by voice, lips and coming in."""
        heard = [b for b in (v.bearing, v.again) if b is not None]
        if not here or max(lean.values()) < HINT_DEG - SURE_DEG and self._lately(here):  # the voice of somebody who is not in view
            return None, heard[-1] if heard else None
        if not heard:
            best, *others = sorted(here, key=lambda s: -lean[s.id])
            return best if not others or lean[best.id] - lean[others[0].id] > HINT_DEG else None, None
        agreed = len(heard) == 2 and abs(heard[0] - heard[1]) < SIDE_DEG
        # Between two who could both be it, whoever has been talking. When the readings contradict each other they settle nothing.
        lead = SIDE_DEG if len(heard) == 2 and not agreed else 8
        heard = [sum(heard) / 2] if agreed else heard
        gap = {s.id: min(abs(s.bearing - b) for b in heard) - lead * (self.names[s.id] == self.spoke[0]) - 8 * (self.names[s.id] == self.voices.get(v.id)) for s in here}
        ahead = v.voice and abs(heard[0] - self.facing[0]) < OFF_BACK / 2  # what comes from the side is often heard ahead, so then the voice decides
        if ahead:
            gap = {k: min(g, 0.75 * SIDE_DEG) for k, g in gap.items()}
        likely = min(here, key=lambda s: gap[s.id] - lean[s.id])
        best, *others = sorted(gap[s.id] - lean[s.id] for s in here)
        far = gap[likely.id] > 0.75 * SIDE_DEG or not ahead and abs(likely.bearing - heard[0]) > SIDE_DEG  # and so far off it is not whoever spoke last either
        if agreed and far and lean[likely.id] < SURE_DEG - HINT_DEG:
            return None, heard[0]
        if others and others[0] - best < 10 and v.again is None and self._heard(v.ago) < 1.2:  # it could be either: wait for the second reading
            return None, None
        return likely, None

    def _voices(self, p, people):
        out, self.talking, self.told_off = [], None, False
        song = self.sings = any(m.kind == "music" and m.going for m in p.music)
        if p.vocal is None or p.vocal["energy"] > HUSH:
            self.voiced_at = p.t
        breath = BREATH_S[0] < p.t - self.voiced_at < BREATH_S[1]
        self.whom.spoke_at = max([self.whom.spoke_at, *(p.t - o["ended"] for o in p.own)])
        for o in p.own:
            self.listener.says(p.t - o["ago"], p.t - o["ended"], o["words"])
        self.listener.names = tuple(self.names.called(n) for n in {*self.names.said, *self.names.faces.values()})
        for v in p.voices:
            act, since, sure = self.meaning(p.t - v.ago, p.t, False)
            self.whose.begin(v.voice)
            who, bearing = self._speaker(v, people)
            bearing = None if who is None and people and self._late(v) else self._way(bearing)
            if (plain := plainly(v.words, act)) != act:
                act, since, sure = plain, self._first(plain, v, p.t), 0.85
            if act == "lost" and not BEATEN.search(v.words) and not self._plays():
                act = "chat"
            called = self._first("name", v, p.t) if named(v.words) else None
            if who and not v.quiet:
                self.spoke = self.names[who.id], p.t
                self.voices[v.id] = self.names[who.id]
            elif v.name and bearing is not None:
                there = self.names.goes_by(v.name) or v.name
                self.unseen[there] = p.t - v.quiet, bearing
                self.whom.heard(p.t, self._line(self.said_by, v), there, quiet=v.quiet, words=v.words)
            meant = self._meant(v, who, bearing, act, people)
            off, known = self.calls.get("told off", {}), TOLD_OFF.search(v.words)
            if act != "stop" and meant.kind == LOOPY and (known or self._line(off, v) in off):  # the transcript of it may lose a word again
                act, since, sure, self.told_off = "scold", self._first("told off", v, p.t), 0.9, True
            # Whoever complains to her that she looks at somebody else sounds to the reader like two who argue. That must not pass for a talk of theirs, or she stays where she is
            soon = self.whose.era and not v.voice and v.ago < VOICE_S and len(people) > 1 and who and self.names[who.id] != self.whom.who
            if who is None and bearing is None or soon:  # too soon to tell who it is
                continue
            line = self._line(self.said_by, v)
            if who is None:
                heeded = not self.whom.asked or called is not None or act in ("call", "bad_news", "stop")
            elif self.said_by.get(line, ("",))[0] != self.names[who.id]:  # whoever said it has gone, and somebody else is there
                heeded = True
            else:
                heeded = self.whom.hears(p.t, line, self.names[who.id], quiet=v.quiet, act=act, words=v.words, called=called is not None,
                                         facing=who.moves.get("facing", 1) >= 0.5, aside=act in PASSING and not (act == "argue" and meant.kind == LOOPY), meant=meant.kind,
                                         hers=meant.kind == LOOPY or meant.points > -ENOUGH)
                heeded = heeded or act not in ("", "chat") and not self._certain(v, who)  # it may have been meant for Loopy, by whoever it is with
            about, bearing, off = (who.id, who.bearing, self._off(who)) if who else ("speaker", bearing, abs(bearing - self.facing[0]))
            if meant.kind in NOT_OURS and act not in ("stop", "bad_news", *SPOKEN):  # said among others, and no joke. It enjoys the company, and what is about it goes home
                kind = "about_me" if meant.kind == ABOUT else "overheard"
                self.with_at = p.t if v.quiet < 1 else self.with_at  # nobody dozes off in the middle of that
                if (since := self._first(kind, v, p.t)) < SHORT:
                    out.append(Cue(kind, since, about, bearing, 0.5, 0.8, self._note(kind, "all", since == 0)[1], detail=praised(v.told or v.words) if meant.kind == ABOUT else "", off=off))
                continue
            if not heeded:
                continue
            if who and not v.quiet and act not in PASSING and (not song or v.near or v.words) and (act or not song or v.ago < LONG_S):
                self.talking = who.id, who.bearing
                if act != "scold" and v.ago > TALKS_ON_S and p.t - v.ago > self.feel.hurt_at:
                    self.feel.talked_to()
            if v.quiet and act not in STRAIGHT | {"scold", "play"} and BEATEN.search(v.words):  # they may go on: "I win most of these"
                act, since, sure = "lost", self._first("lost", v, p.t), 0.9
            found = v.again is not None and v.other is None and self._wondered()
            unseen = who is None and not v.quiet and act not in STRAIGHT and self._note("voice_found" if found else "voice_offscreen", v.id, True)
            if act:
                again = self.feel.again(act, self.names.get(about, about), p.t - v.ago)
                aside = 0.0 if act == "stop" and stills(v.words) else off  # whoever wants her still does not want her to turn to them first
                out.append(Cue(SPOKEN.get(act, "speech"), since, about, bearing, 0.7, sure, again, detail="" if act in SPOKEN else act, off=aside, began=p.t - v.ago))
            if called is not None and called < SHORT and act in ("", "chat"):  # what else it says is the point of the line
                out.append(Cue("speech", called, about, bearing, 0.7, 0.85, detail="call", off=off, began=p.t - v.ago))
            elif unseen and unseen[0] < SHORT:  # whatever they say, first it has to see them
                out.append(Cue("voice_offscreen", unseen[0], "speaker", bearing, 1.0, 0.8, unseen[1], off=off, other=v.other))
            elif not act and not v.quiet:
                pause = "pause" if breath and who and v.ago > 1.5 and not v.over_me else ""
                out.append(Cue("overlap" if v.over_me else "speech", self._heard(v.ago), about, bearing, 0.7, 0.3, detail=pause, ongoing=True, off=off))
        return out

    def _late(self, v):
        """Whether the gallery of voices has yet to say whose this is. It takes a second or more, and until then nobody is looked for elsewhere
        while somebody is there who may have said it."""
        return bool(self.enrolled) and v.name == "" and (v.quiet < VOICED_S if v.quiet else v.ago < NAMED_S)

    def _meant(self, v, who, bearing, act, people):
        """Whom this line is meant for. Half a sentence goes to one and the next to another, so whatever is said after a pause is weighed for
        itself. If any of it is for Loopy the line is, and otherwise the newest of it counts."""
        parts = [self._weighed(part, who, bearing, act, people) for part in v.parts or (v,)]
        return next((m for m in parts if m.kind == LOOPY), parts[-1])

    def _weighed(self, v, who, bearing, act, people):
        """By its words, by who looks at whom and by the talk before it."""
        line, looks, silent = self._line(self.listener.lines, v), None, v.quiet if v.silent is None else v.silent
        if who:
            seen = self.eyes_on.setdefault((line, self.names[who.id]), [0.0, 0.0])
            if silent < 0.6 and "facing" in who.moves:  # both are known .4 s late. Where they look while the last words are still coming says nothing
                seen[:] = seen[0] + self.gap, seen[1] + self.gap * looks_here(who.moves)
            looks = seen[1] / seen[0] if seen[0] > 0.3 else None
        if len(self.eyes_on) > 64:
            self.eyes_on = dict([*self.eyes_on.items()][-32:])
        here = [s for s in people if s.ago < HERE_S]
        empty = who is None and bearing is not None and not v.name and v.again is not None and abs(self._way(v.again) - self.facing[0]) < HALF_VIEW - SIDE_DEG / 2
        beside = self.t - self.both_at < WORD_S or bool(v.name) and bool(here) and v.name not in {self.names.called(self.names[s.id]) for s in here}
        words = v.told if len(v.told) > 0.6 * len(v.words) else v.words  # quick ears are sooner, and know English only
        return self.listener.hear(line, line, self.t - silent, words, who=self.names[who.id] if who else "", voice=v.voice, looks=looks,
                                  others=len({self.names[s.id] for s in here if s.known > SHORT}) > 1 or self._lately(here) or who is None and bool(v.name and here), seen=bool(here), nobody=empty,
                                  whom=bool(who) and self.names[who.id] == self.whom.who, act=act, hidden=who is None and bearing is not None,
                                  beside=beside, bearing=bearing if who is None and v.name != "" else v.again if v.again is not None else v.bearing)

    def _first(self, what, v, t):
        """Seconds since this was first heard in this line."""
        heard = self.calls.setdefault(what, {})
        return t - heard.setdefault(self._line(heard, v), t)

    def _line(self, known, v):
        """When a line began, as the key it has in ``known``. Ages are rounded."""
        return next((k for k in known if abs(k - self.t + v.ago) < 0.05), self.t - v.ago)

    def _tunes(self, p, near):
        out = []
        crowd = near if near and near.ago < 3 else None
        for m in p.music:
            tapper = [s.id for s in p.sights if s.kind == "person" and s.ago < 1 and m.bearing is not None and abs(s.bearing - m.bearing) < 16]
            if m.bearing is None:
                continue
            if m.kind == "a sound":
                out.append(Cue("odd_sound", self._heard(m.ago), "sound", m.bearing, 0.5, 0.5))
            elif m.kind == "tapping":
                over = m.quiet >= STOP_S  # which counts from when the next tap should have been heard
                out.append(Cue("tap_rhythm", m.quiet - STOP_S if over else self._heard(m.ago), tapper[0] if tapper else "sound", m.bearing, 0.7, 0.8, ongoing=not over))
            elif self._heard(m.quiet) >= STOP_S:
                out.append(Cue("music_stop", self._heard(m.quiet) - STOP_S, "sound", m.bearing, 0.8, 0.9))
            else:
                out += self._song(m, crowd)
        return out

    def _settle_dance(self, p, doing, speaking):
        """The first dance to a plain beat is the one for this song, whatever comes between. A sway that began before was only waiting for it, and the
        ears alone were for the time in which it spoke."""
        songs = [m for m in p.music if m.kind == "music" and self._heard(m.quiet) < STOP_S]
        if not songs and p.t - self.played_at > ENCORE_S:
            self.dance, self.plain_at, self.bpm, self.enough = "", math.inf, None, False
        self.played_at = p.t if songs else self.played_at
        if self.dance == "headbang" and any(m.waltz for m in songs):  # nobody bangs their head to a waltz
            self.dance = ""
        quick = any(m.bpm and m.bpm >= SLOW_BPM and not m.waltz for m in songs)
        if self.dance == "sway" and quick:  # it was counted at half its pace, and is no slow song
            self.dance = ""
        if any(m.bpm for m in songs):
            self.plain_at = min(self.plain_at, p.t)
            if not self.dance and not speaking and doing.skill in DANCES - {"antenna_dance"} and (doing.skill != "sway" or not quick and p.t - doing.since > self.plain_at):
                self.dance = doing.skill

    def _song(self, m, crowd):
        age = self._heard(m.ago)
        pace = "" if m.bpm is None else "waltz" if m.waltz else "slow" if m.bpm < SLOW_BPM else "wild" if m.bpm > 150 else ""
        sure = 0.3 if m.bpm is None else 0.8
        # It looks for where music comes from, then dances for whoever is there, or to the front, and not to a loudspeaker.
        about, bearing = ("sound", m.bearing) if age < 1.6 else (crowd.id, crowd.bearing) if crowd else ("sound", 0.0)
        cues = [Cue("music_start" if age < 1.6 else "music", age, about, bearing, 0.7, sure, detail=pace, ongoing=True)]
        if m.bpm and self.bpm and abs((math.log2(m.bpm / self.bpm) + 0.5) % 1 - 0.5) > 0.1:  # twice as fast is the same song, counted otherwise
            self.bpm, self.other_at = m.bpm, self.t
        if self.t - self.other_at < SHORT:  # told once, and not for as long as the song goes on
            cues.append(Cue("tempo_change", self.t - self.other_at, about, bearing, 0.7, 0.6, detail=pace))
        if m.dropped is not None and self._heard(m.dropped) < SHORT:
            cues.append(Cue("drop", self._heard(m.dropped), about, bearing, 0.7, 0.8, detail=pace))
        self.bpm = self.bpm or m.bpm
        return cues

    def _own(self, p, near, people=()):
        """Its own words are known the moment they sound. It speaks to whoever is nearest."""
        out, near = [], near if near and near.ago < 3 else None
        for n, o in enumerate(p.own):
            act, since, sure = self.meaning(p.t - o["ago"], p.t, True)
            whole = o.get("whole") or ("" if o["speaking"] else o["words"])  # she may go on: "You win some"
            if LOST.search(o["words"]) and LOST.search(whole):
                act, since, sure = "lost", self._first("lost", SimpleNamespace(ago=o["ago"]), p.t), 0.95
            before = "".join(x["words"] + " " for x in p.own[:n])
            if joke := jokes.told(before + (whole or o["words"])):  # she knows her own. The reader finds few of them, and takes others for a sulk
                act, sure = "punchline" if joke == "over" and not o["speaking"] else "plain", 0.95
                since = self._first(act, SimpleNamespace(ago=o["ago"]), p.t)
            if act == "lost" and not LOST.search(whole or o["words"]) and not self._plays():
                act = "sad"
            line = SimpleNamespace(ago=o["ago"])
            if HUFFS.search(whole or o["words"]) and o["ago"] > BEAT_S and not self.sings and not any(what == "goodbye" and -SHORT < p.t - o["ago"] - began < WORD_S for (what, _), lines in self.feel.lines.items() for began in lines):
                act, since, sure = "huff", self._first("huff", line, p.t), 0.95
            about, bearing, off = near.id if near else "self", near.bearing if near else None, 0.0
            if LOOKS_AT_YOU.search(whole or o["words"]) and (found := self._promise(p.t - o["ago"], people)):
                act, since, sure, (about, bearing) = "looks", self._first("looks", line, p.t), 0.95, found
                off = abs(bearing - self.facing[0])
            if act or o["speaking"]:
                out.append(Cue("own_speech", since if act else o["ago"], about, bearing, 0.7, sure if act else 0.3, detail=act, off=off))
        return out

    def _plays(self):
        """Whether anybody has spoken of a game in the last minute, so that there is one to lose."""
        return any(GAMES.search(words) for words in (*(x.words for x in self.listener.lines.values() if self.t - x.ended < 60), *(words for _, ended, words in self.listener.own if self.t - ended < 60)))

    def _promise(self, began, people):
        """Whom she tells that she is looking at them: whoever has asked for that or spoken last. From now on it is them, unless somebody has chosen
        for her. Returns their track, or "" if she does not see them, and where they are."""
        if began < self.promised[0] - 0.1:
            return None
        if began > self.promised[0] + 0.1:
            self.promised = began, self.whom.asker(self.t) or self.whom.who, self.t
            if self.promised[1] and not self.whom.asked:
                self.whom.choose("one", self.promised[1], self.t, PROMISED_S)
        who = self.promised[1]
        there = next(((s.id, s.bearing) for s in people if self.names[s.id] == who and s.ago < HERE_S), None)
        return there or ((last := self.lost(who)) and ("", last[1])) or None


# The answer at one moment -------------------------------------------------------------------------


class Reader:
    """Feed it every quick view in order. The same views and the same log always give the same answers."""

    def __init__(self, script, picks: dict | None = None, meaning=None, late_s=0.0):
        self.watcher, self.picks = Watcher(script, meaning, late_s), picks

    def __call__(self, p, log) -> tuple[Context, Answer]:
        context = left = self.watcher.see(p, log)
        first = answer = react(context, self.picks)
        while self._over(answer, self.watcher.body.acts, p.t):  # answered already, so the next thing gets its turn
            rest = tuple(c for c in left.cues if c is not answer.cue and pull(c) >= NEXT)
            if answer.cue is None or not rest:
                never = vetoes(context)
                return context, replace(first, reactions=[settled(context.doing, never)], forbidden=tuple(never.union(first.forbidden) - ({context.doing.skill} - never)))
            left = replace(left, cues=rest)
            answer = react(left, self.picks)
        return context, answer

    def _over(self, answer, acts, t):
        """This has been answered already, or it is too late to answer it."""
        starts = [r for r in answer.reactions if r.phase in ("start", "revise")]
        if not starts or answer.key.startswith("then/"):
            return False
        skills, cue, name = {r.skill for r in starts}, answer.cue, self.watcher.names
        if skills & MUSICAL and cue and cue.ongoing:  # a dance may pick up again after an interruption
            return False
        if cue is None:
            return answer.key not in ("back", "pastime") and any(a.skill in skills and t - a.end < answer.expires and a is not self.watcher.pastime.act for a in acts)
        if not cue.ongoing and cue.age > max(r.onset[1] for r in starts):
            return True
        # Something meant for one person was no answer to another, nor was looking at the wrong one.
        whom = {name.get(r.about, r.about) for r in starts}
        return any(a.skill in skills and a.t >= t - cue.age - 0.05 and (name.get(a.about, a.about) in whom or not a.about) for a in acts)


def due(answer: Answer, r: Reaction) -> bool:
    """Whether an answer may begin now, or its pause has yet to pass."""
    return r.phase != "start" or answer.cue is None or answer.cue.age + SHOWS_S >= r.onset[0]


def so_far(answer: Answer, doing: Doing) -> list[Reaction]:
    """The answers for this very moment. While one is still pausing, the right thing to do is nothing new."""
    early = sum(r.weight for r in answer.reactions if not due(answer, r))
    now = [r for r in answer.reactions if due(answer, r)]
    return now if not early else [*now, replace(settled(doing, answer.forbidden), weight=round(early, 4))]


def settled(doing: Doing, never=()) -> Reaction:
    """Nothing new: rest, carry on, or put down what has had its time or is out of the question."""
    if doing.skill in RESTING:
        return Reaction("wait", "still")
    return Reaction("continue" if doing.left > 0 and doing.skill not in never else "finish", doing.skill, doing.about)


# The controller -----------------------------------------------------------------------------------


class Judge:
    """Chooses one of the rules' answers for each new thing, once, and then leaves it alone."""

    privileged = True  # for ``spoken_act`` alone

    @property
    def whom(self):
        return self.read.watcher.whom

    def __init__(self, picks: dict | None = None, late_s=0.0):
        """``late_s`` is for ``Watcher``."""
        self.picks, self.late_s = picks, late_s

    def reset(self, situation, meaning=None):
        self.read, self.rng = Reader(situation, self.picks, meaning, self.late_s), np.random.default_rng(situation.seed)
        self.tracks, self.decided, self.cues, self.mirror, self.carriage, self.hush = {}, {}, (), 0.0, None, False
        self.why = ""  # which rule the latest answer comes from, for whoever looks into it later
        self.later = None  # (matter, answer) while the pause before an answer has yet to pass

    def decide(self, obs):
        if obs.quick is None:
            return []
        p = obs.quick.scene
        context, answer = self.read(p, obs.log)
        if mirror := getattr(obs, "mirror", None):
            mirror.names = self.read.watcher.names  # who is who is settled here for everybody
        self._track(p)
        self.cues, self.mirror, self.carriage, self.hush, self.why = context.cues, answer.mirror, carriage(context), context.hush, answer.key
        chosen = self._decide(answer, context, p.t)
        return [(obs.quick.seen_at, chosen)] if chosen.phase in ("start", "revise", "finish") else []

    def _decide(self, answer, context, t):
        """One whole answer to each new thing. It is drawn once, and one that begins with a pause is kept until then."""
        matter, rest = answer.matter or answer.key, settled(context.doing, answer.forbidden)
        (waiting, chosen), self.later = self.later or (None, None), None
        if chosen and waiting == matter:  # nothing else has come up meanwhile
            now = next((r for r in answer.reactions if r.about == chosen.about), chosen)
            chosen = replace(chosen, bearing=now.bearing) if chosen.skill not in answer.forbidden else rest
        elif self._known(answer, matter, t, context.doing.skill):
            self.decided.pop(waiting, None)  # a pause that something else broke into was no answer
            return rest
        else:
            self.decided.pop(waiting, None)
            chosen = self._choose(answer)
            if len(answer.reactions) > 1 or chosen.phase not in ("wait", "continue"):  # there was a choice
                whom = self._name(chosen.about) if chosen.phase in ("start", "revise") else ""
                self.decided = {k: v for k, v in self.decided.items() if v[1] > t}  # what has run its time decides nothing any more
                self.decided[matter] = self._began(answer, t), t + answer.expires, context.doing.skill if chosen.phase == "continue" else "", whom
        if due(answer, chosen):
            return chosen
        self.later = matter, chosen
        return rest

    def _choose(self, answer):
        weights = np.array([r.weight for r in answer.reactions])
        chosen = answer.reactions[int(self.rng.choice(len(weights), p=weights / weights.sum()))]
        early, late = chosen.onset
        if chosen.phase != "start" or late - early < UNHURRIED_S:
            return chosen
        return replace(chosen, onset=(round(early + PAUSES * self.rng.random() * (late - early), 2), late))  # nobody answers after the same pause every time

    def _name(self, about):
        return self.read.watcher.names.get(about, about)

    @staticmethod
    def _began(answer, t):
        return 0.0 if answer.cue is None or answer.cue.ongoing else t - answer.cue.age

    def _known(self, answer, matter, t, doing):
        """Has this been decided? Finishing something first is a decision only for as long as that lasts, and an answer
        that went to one person does not settle what another is owed."""
        if matter not in self.decided:
            return False
        began, until, during, whom = self.decided[matter]
        whose = {self._name(r.about) for r in answer.reactions if r.phase in ("start", "revise")}
        return abs(began - self._began(answer, t)) < 0.3 and t < until and during in ("", doing) and (not whom or not whose or whom in whose)

    def _track(self, p):
        names, seen = self.read.watcher.names, self.read.watcher.seen
        self.tracks = {ident: at for ident, at in self.tracks.items() if "~" not in ident} | self.read.watcher.pastime.tracks
        for s in p.sights:
            known, alias = seen[names[s.id]], [i for i, who in names.items() if who == names[s.id]]
            if s.kind == "object" and s.ago > 0.5 and p.t - s.ago - known.moved < 0.6:  # look for it where it was going
                self.tracks.update(dict.fromkeys(alias, (p.t, s.bearing + BEYOND_DEG * known.way, -s.elevation)))
                continue
            new = p.t - s.ago, s.bearing, -s.elevation
            for ident in alias:  # the engine may know them by an older track
                old = self.tracks.get(ident)
                if old is None or new[0] > old[0] and old[1:] != new[1:]:  # ``ago`` is rounded, so an old sighting must not look a little newer
                    self.tracks[ident] = new
