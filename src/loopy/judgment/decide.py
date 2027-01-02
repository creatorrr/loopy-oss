"""One quick decision about every line that is said near Loopy, and about every sentence of her own: for whom it is, what is to be done at once, how it was meant.

    state = moment(talk, words, ..)     all that is known when a word has come, and nothing that comes later
    QUESTIONS, HER_QUESTIONS, ABOUT     what a small model on the net is asked about it, everything in one go
    read(answers), read_hers(answers)   a ``Decision``, or None if they are not whole
    quick = Quick(decider, "shadow")    keeps up with the lines of a ``meant.Listener`` and writes down what it would have made of them
    Quick(decider, "on")                also has a word in ``meant``, and has ``deeds``: looks for the body, at once
    Quick(decider, .., feel="shadow")   asks with every line what it does to her, see ``mood``, and also after something that no line tells (``event``)
    quick.signs                         whether a line tells that somebody takes her in their hands, what her eyes are to stay on, or that a game is over, whatever words it had. For the body

It says what a line means and never moves anything itself. ``providers.decide.Decider`` does the asking. Where no answer comes in time, or
none that is sure enough, ``meant`` and the voice's own helper judge as before.
"""

from __future__ import annotations

import logging
import math
import re
from collections import deque
from dataclasses import dataclass, replace

from loopy.judgment import mood
from loopy.judgment.happened import Happened
from loopy.judgment.meant import ABOUT as ABOUT_HER
from loopy.judgment.meant import (
    ENOUGH,
    LOOPY,
    NOT_OURS,
    OTHERS,
    UNCLEAR,
    Meant,
    answered,
)

LOG = logging.getLogger("loopy.decide")
LINES = 8  # of the talk before it go along
SIDE_DEG = 12.  # a voice nearer to the middle of her view than this comes from in front

ABOUT = """Loopy is a small desk robot with a voice, a head and body that turn, and two antennas for ears. She cannot walk, and she has no arms.
People talk with her, with each other, on the telephone and to themselves, and a television may be on. "talk" is what was said before, the oldest
line first, "last_line" is what has just been said, and "now" is what her senses tell. Judge only the last line. The words were
written down by a machine as they were spoken, so some are wrong, and a line that is not finished may break off anywhere."""

VERBS = {
    "none": "only listen, or answer in words. So it is for most lines, and always if the line is not for her or only speaks of an action",
    "look": "turn head or body somewhere, further, back or the other way, or look for somebody or something in the room",
    "move": "another movement they ask for: dance, nod, wave, bow, laugh, shiver, a sad face, ears up or down, do it again",
    "think": "look something up on the internet, such as weather, news and facts that change, or work out something longer, such as a dance or a game of her own",
    "memory": "keep something in mind for another day, or say what was said or seen on another day",
    "myself": "go to sleep or to bed, wake up, be quiet, speak louder or softer, leave them alone for a while",
    "stop": "stop, freeze, hold still, or be free to move again",
}
WAYS = {
    "voice": "to whoever says this: they call her from where she does not look, or say look at me, over here, look for me",
    "other": "to another person or thing that the speaker points to or names",
    "left": "to her own left",
    "right": "to her own right",
    "around": "round the room, behind her, turn around, search everywhere",
    "back": "back to where she looked before",
    "ahead": "straight ahead, or she stays as she is",
}
FAR = (  # in even steps. What they are in degrees stands in ``DEGREES``
    "a hair, a touch, a tiny bit",
    "a bit, a little, slightly, a bit more",
    "no word for how far, or halfway",
    "a quarter turn, to the side, a lot, much further",
    "as far as she can: all the way, half a turn, a full turn, turn around",
)
DEGREES = (6., 14., 30., 60., 120.)
MOVEMENTS = {"nod": "", "shake": "shake her head", "wave": "wave, greet with an ear", "dance": "", "look_up": "look or tilt up", "look_down": "look down",
             "tilt": "tilt or cock her head", "other": "anything else, several movements, or none"}
TONE = {"neutral": "", "teasing": "joking, sarcastic or playful, whatever the words say", "correcting": "puts right what she said, did or understood, without being cross. A plain order is neutral",
        "scolding": "really cross with her", "praise": "means it kindly: praise, thanks, affection", "sad": "tells of something sad or bad that happened to them"}

QUESTIONS = {
    # Every word about looks and who goes first, that was put here, made the answers worse (147 made-up lines: 18 wrong with it, 3 without)
    "for_whom": dict(type="choice", instructions="For whom is the last line?", criteria={
        "loopy": "said to Loopy, with or without her name: an answer to what she said, a question or an order for her, a remark that goes on with their talk with her",
        "about_her": "about Loopy, but said to somebody else",
        "others": "for somebody else in the room, into a telephone, to oneself, read or sung aloud, or out of a television"}),
    "verb": dict(type="choice", instructions="What does the last line ask of Loopy, beyond an answer in words? Only what is asked of her in it, or what goes on from an order just before.", criteria=VERBS),
    "way": dict(type="choice", instructions="If the last line asks Loopy to turn or to look somewhere, which way? Left and right are her own, unless the speaker says my left or my right: "
                "that is the other side for her. 'No, the other way' is the opposite of what she has just done.", criteria=WAYS),
    "far": dict(type="score", instructions="If the last line asks Loopy to turn or look to a side, how far?", criteria=FAR),
    "mended": dict(type="choice", instructions="Does the last line put right the turn that Loopy has just made?", criteria={
        "no": "no: a new wish, or she is to go on further the same way, or back to where she was",
        "wrong_side": "she has turned to the wrong side: no, the other way, I said right",
        "too_far": "she has turned too far: too much, less, not that far, half of that, back a little"}),
    "movement": dict(type="choice", instructions="If the last line asks Loopy for a movement that is no turn and no look to a side, which one?", criteria=MOVEMENTS),
    "plain": dict(type="noul", instructions="The last line asks for one plain thing that needs no planning: no story, no manner such as slowly or like a cat, no 'when' or 'until', and no second thing after it."),
    "tone": dict(type="choice", instructions="How is the last line meant?", criteria=TONE),
    "takes_back": dict(type="noul", instructions="With the last line the speaker cancels, ends, corrects or replaces something that they have asked Loopy to do: never mind, "
                       "forget it, no, the other way, the red one I mean."),
    "wrong_name": dict(type="noul", instructions="The speaker says that Loopy has called somebody by a wrong name or taken them for somebody else. "
                       "'Not me' or 'not her' about where she should look is not that, nor is a thing she took for another."),
}
# Asked along with those of Gemini alone, since the small model has not learned them. ``Quick.signs`` passes on what comes of it, and nothing else hangs on it
ALSO = {
    "hands": dict(type="choice", instructions="Loopy is a thing that people can pick up and carry about. Does the speaker say in the last line that they, or somebody, take hold of Loopy herself or set her down, just now or in a moment?", criteria={
        "no": "no, as in most lines: nobody touches her, she is to hold still, turn or dance by herself, it is about another thing or person, about her hat or her head alone, about another day, or only a manner of speaking",
        "takes": "somebody is about to lift, hold, carry, move, shift or turn all of her, does it now, or asks her whether they may",
        "puts_down": "somebody sets her down, or is about to: there you go, back on your desk"}),
    "eyes": dict(type="choice", instructions="What does the last line want of Loopy's eyes?", criteria={
        "no": "nothing, or no more than a turn of the head: look left, look at me, look at her, look around, look it up",
        "stay": "that she looks at a thing, a picture, a screen or a view and goes on looking: they show her something, want her to watch it, or ask what she thinks of it as she looks",
        "release": "that she need no longer look at what she was shown: that was all, you may look away now, look at me again"}),
    "game": dict(type="choice", instructions="Loopy plays a guessing game with people: she asks yes-or-no questions to find a word that they can see and she can't. What does the last line do to that game?", criteria={
        "goes_on": "it goes on, or the line is about something else: an answer to a question of hers, a hint, a laugh, not yet, almost, try again",
        "over": "they end it: she has found the word or is close enough, or they have had enough, give up on her or want to do something else"}),
}
NOTHING = {"hands": "no", "eyes": "no", "game": "goes_on"}  # what most lines are
HER_QUESTIONS = {
    "verb": dict(type="choice", instructions="The last line is Loopy's own. Does she say in it that she does something now, or will at once, that needs more than words? A manner of speaking, "
                 "a joke, what she did before, what she cannot do and an offer that waits for a yes are none.", criteria=VERBS | {
        "none": "only words: an answer, a joke, a figure of speech, something past, or an offer",
        "think": "look something up on the internet, check a fact, see what the weather is. 'Let me look' after such a question is this, and not look"}),
    "way": dict(QUESTIONS["way"], instructions="If Loopy says in the last line that she turns or looks somewhere now, which way? Take from the talk before what was asked of her."),
}


@dataclass(frozen=True)
class Decision:
    kind: str = UNCLEAR  # as ``meant.Meant.kind``
    loopy: float = 0.  # how likely it is for her
    verb: str = "none"
    sure: float = 0.  # and that this is what is asked
    way: str = "ahead"
    way_sure: float = 0.
    degrees: float = 30.
    tone: str = "neutral"
    takes_back: bool = False
    wrong_name: bool = False
    movement: str = "other"
    move_sure: float = 0.  # that it is this one, and that it is a plain wish
    mended: str = "no"
    plain: float = 0.  # that it is one plain thing, and no second one after it


KINDS = {"loopy": LOOPY, "about_her": ABOUT_HER, "others": OTHERS}
_NUMBERS = {w: n for n, w in enumerate("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), 1)}
_TENS = {w: 10 * n for n, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_DEGREES = re.compile(r"(\d+(?:\.\d+)?|[a-z]+(?:[- ][a-z]+)?)[- ]*(?:degrees?\b|°)", re.I)


def said_degrees(words):
    """A number of degrees that somebody says, or None. Nobody has to guess at it, so no model is asked."""
    if not (m := _DEGREES.search(words)):
        return None
    # "Fifteen degrees left. Actually, make it thirty." The last number
    # changes this angle only when no other action or quantity intervenes.
    tail = re.sub(r"^[,.! ]*(?:(?:to (?:the |your )?)?(?:left|right)\b)?[,.! ]*", "", words[m.end():].lower())
    if (change := _REVISE.fullmatch(tail)) and (new := short_number(change[1])):
        return float(new)
    if m[1][0].isdigit():
        return float(m[1])
    parts = re.split(r"[- ]", m[1].lower())
    if "hundred" in parts:
        return 100.
    known = [_TENS.get(w) or _NUMBERS.get(w) for w in parts]
    return float(sum(n for n in known if n)) if known[-1] else None


_OFFSET = re.compile(r"(?:and |now )?(?:back by (.+?)(?: degrees?)?|(.+?) more(?: degrees?)?)(?: please)?[.!]*", re.I)
_REVISE = re.compile(r"(?:(?:no|actually|wait|sorry)[,!. ]+)*make it (.+?)(?: degrees?)?(?: please)?[.!]*", re.I)


def turn_offset(words):
    """Only for a left/right turn already chosen by the quick decision.

    'Five more' and 'back by fifteen' give a distance from where she
    is now. Neither is a request to return to an earlier angle.
    """
    match = _OFFSET.fullmatch(" ".join(words.lower().replace(",", " ").split()))
    if not match:
        return None
    return short_number(match[1] or match[2])


def short_number(number):
    """A small number in digits or English words, as heard by either recogniser."""
    if re.fullmatch(r"\d{1,2}(?:\.\d+)?", number):
        return float(number)
    parts = re.split(r"[- ]", number)
    if len(parts) == 1:
        return _TENS.get(number) or _NUMBERS.get(number)
    if len(parts) == 2 and parts[0] in _TENS and 0 < _NUMBERS.get(parts[1], 0) < 10:
        return _TENS[parts[0]] + _NUMBERS[parts[1]]
    return None


_VIEW = re.compile(
    r"(?<!\w)(?:(?:is|are|was|were) there|(?:can|do|did) you (?:see|spot|notice)|"
    r"what(?:['’]s| is| are| can you see| do you see)|who(?:['’]s| is| are)|"
    r"क्या .{1,65}(?:है|दिख)|दिख रहा|दिख रही)(?!\w)",
    re.I,
)
_LOOK_FOR = re.compile(
    r"(?<!\w)(?:find|locate|search|point (?:to|at)|show me|look (?:at|for|around|to|left|right|up|down)|"
    r"turn|face me|follow|where|ढूँढो|ढूंढो|खोजो|कहाँ|कहां)(?!\w)",
    re.I,
)


def current_view(words):
    """A question about the camera image, with no request to go looking."""
    return bool(_VIEW.search(words) and not _LOOK_FOR.search(words))


_PITCH = re.compile(r"(?:(?:\b(?:look|turn|tilt|degrees?)\b|°)\s*(?:straight |a little |back |further |farther )?(?:up|down)\b"
                    r"|\b(?:look|turn|tilt)\s+(?:upward|downward)s?\b|(?:ऊपर|नीचे) देखो)", re.I)
_YAW = re.compile(r"(?<!\w)(?:left|right|बाएँ|बाएं|बायें|दाएँ|दाएं|दायें|लेफ्ट|राइट|ba+ye?i?n?|da+ye?i?n?)(?!\w)", re.I)
_ROLL = re.compile(r"\b(?:tilt|cock your head)\b", re.I)
_TURN = re.compile(r"\b(?:look|turn|face|rotate|point)\b", re.I)
_SIDE_AGAIN = re.compile(r"\W*(?:(?:and|then|now|no|please|to|the|your)\W+)*(?:left|right|other side)"
                         r"(?:\W+(?:again|please|now))?\W*", re.I)


def vertical_only(words):
    """A pitch request gives no authority for a yaw correction."""
    # SIDED also includes continuations like "again" and "back". They
    # don't change the axis of "look up again" to an old left turn.
    return bool(_PITCH.search(words)) and not _YAW.search(words)


def sideways_tilt(words):
    """A sideways tilt asks for roll. Leave a separate turn in the same line available."""
    return bool(_ROLL.search(words) and not _TURN.search(words) and not _PITCH.search(words))


def far(probabilities):
    """Degrees for how likely each step of ``FAR`` is. The mean goes by degrees, not by steps, and only over the likeliest step and its neighbours."""
    p = [probabilities.get(str(i), 0.) for i in range(len(FAR))]
    best = max(range(len(p)), key=p.__getitem__)
    near = range(max(0, best - 1), min(len(p), best + 2))
    return sum(p[i] * DEGREES[i] for i in near) / max(1e-9, sum(p[i] for i in near))


def where(way, degrees, mended, now, before, *, said=None, limit=66., voice=0.):
    """Where her head should come to rest, left positive, or "other" if that needs eyes. ``now`` and ``before`` are where it is and where it was before its
    last turn, ``voice`` where the voice comes from, and ``said`` a number of degrees that they said themselves. All of it is counted here and not by a model."""
    if way in ("other", "around"):
        return way
    if way in ("back", "ahead", "voice"):
        return dict(back=before, ahead=0., voice=voice)[way] if mended != "too_far" or way != "back" else (now + before) / 2
    side, turned = 1 if way == "left" else -1, now - before
    if mended == "too_far" and turned and said is None:  # less than that, but never past where she came from
        return now - (turned / 2 if degrees > 20 else max(-abs(turned) / 2, min(abs(turned) / 2, degrees * (1 if turned > 0 else -1))))
    start = before if mended == "wrong_side" and side * turned < 0 else now
    return max(-limit, min(limit, start + side * (degrees if said is None else said)))


def read(answers, words=""):
    """A Decision from the answers to ``QUESTIONS``, as ``providers.decide`` gives them, or None if they are not whole."""
    if not answers or answers.keys() != QUESTIONS.keys():
        return None
    whom, verb, way = (answers[k]["probabilities"] for k in ("for_whom", "verb", "way"))
    kind, v, w = (max(p, key=p.get) for p in (whom, verb, way))
    said = said_degrees(words)
    return Decision(KINDS[kind], whom["loopy"], v, verb[v], w, way[w], far(answers["far"]["probabilities"]) if said is None else said, answers["tone"]["choice"],
                    *(answers[k]["noul"] >= .5 for k in ("takes_back", "wrong_name")), answers["movement"]["choice"],
                    min(answers["movement"]["probabilities"][answers["movement"]["choice"]], answers["plain"]["noul"] + .2), answers["mended"]["choice"], answers["plain"]["noul"])


def read_hers(answers):
    """The same for a line of her own: what she says that she does now."""
    if not answers or answers.keys() != HER_QUESTIONS.keys():
        return None
    verb, way = (answers[k]["probabilities"] for k in ("verb", "way"))
    v, w = max(verb, key=verb.get), max(way, key=way.get)
    return Decision(LOOPY, 1., v, verb[v], w, way[w])


def place(bearing):
    """A direction in words, as she sees it. Her left is positive."""
    return "in front of her" if abs(bearing) < SIDE_DEG else f"{abs(bearing):.0f} degrees to her {'left' if bearing > 0 else 'right'}"


def moment(talk, words, *, who="", over=True, looks=None, bearing=None, hidden=False, people=None, doing="", ago=None, facing=None, turned=None, asked=False, lately=()):
    """What the model is told. ``talk`` is [(who, words)], ``who`` whatever the speaker is called, ``looks`` how much of the time they
    looked at her, ``bearing`` where the voice comes from, ``hidden`` whether nobody is to be seen there, ``people`` how many are in view,
    ``facing`` where she looks, ``turned`` where she looked before her last turn, ``asked`` whether somebody wanted that, and ``lately`` what has just happened, by ``happened.Happened``."""
    now = {}
    if people is not None:
        now["people_in_view"] = people
    if bearing is not None:
        now["voice_comes_from"] = place(bearing) + (", where she sees nobody" if hidden else "")
    elif hidden:
        now["voice_comes_from"] = "somebody she does not see"
    if looks is not None and not hidden:
        now["speaker_looks"] = "at Loopy" if looks > .6 else "elsewhere" if looks < .35 else "now at Loopy, now elsewhere"
    if doing:
        now["loopy_is"] = doing
    if ago is not None:
        now["loopy_last_spoke"] = f"{ago:.0f} seconds ago" if ago < 90 else "minutes ago"
    if facing is not None:
        now["loopy_looks"] = "straight ahead" if abs(facing) < 3 else f"{abs(facing):.0f} degrees to her {'left' if facing > 0 else 'right'}"
        if turned is not None and abs(facing - turned) > 5:
            now["loopy_has_just"] = f"turned {'left' if facing > turned else 'right'}" + (", because she was asked to" if asked else "")
    if lately:
        now["just_happened"] = [f"{who} {what}" for who, what in lately]
    return dict(talk=[f"{name}: {said}" for name, said in talk[-LINES:]], last_line=dict(who=who or "somebody", words=words, finished=over), now=now)


SURE, SURE_HERS = .6, .8  # from which something is done. What she says of herself is mostly a manner of speaking
RATHER, HERS = .5, .6  # from the first on a line is rather for her than not, and nothing holds her voice back. From the second on it is hers
# Below that the rules judge, unless it is a plain no: how likely it is, as a logarithm of the odds, so much for each of their points, and a lead for her, come to
# less than nothing. On recorded and made-up talk the rules alone judged about one line in five wrongly, and both together about one in ten.
# Of 206 replies that GPT-Live really began after a line for somebody else in 130 made-up talks they let through 95 and 85
RULES, FOR_HER = .3, 1.5
WAITS_S = .4  # and so long her voice waits for an answer that is on its way
AGAIN_S = .25  # a line that grows is not asked about more often
OLD_S = 5.  # nobody needs to know any more what a line was that ended longer ago
OVER_S = .55  # without a voice for so long a line is over, as far as a look goes. What comes after that may still turn it round. While somebody speaks the listener
# is .42 s behind already: at .4 it takes nearly every unfinished line for a finished one, at .55 about one in three, and last words wait .05 s longer
LOST_S = .9  # an answer that has not come by then never will. The last words of a line are asked about once more
SETTLES_S = .7  # and a line that breaks off, or does not say which side, has to stay as it is for so long. Its words come in a second after they were said
SIDED = re.compile(r"(?<!\w)(?:left|right|(?:other|wrong) (?:way|side|one)|more|further|farther|again|back|same|बाएँ|बाएं|बायें|दाएँ|दाएं|दायें|लेफ्ट|राइट|दूसरी|और"
                   r"|ba+ye?i?n?|da+ye?i?n?|dusri|aur)(?!\w)", re.I)
# A correction can be split across two local lines. "Left, no" gives
# neither side authority, even if the decision model predicts the rest.
OPEN = re.compile(r"(?:(?<!\w)(?:to|towards?|above|behind|near|the|your|my|a|an|of|and|or|at|in|on|for|with|you|can|could|will|look|turn|face|find|see|watch|follow|over|that|this"
                  r"|no|wait|actually|i mean|scratch that|मेरी|अपने|की|के|को|नहीं|नही|रुको|असल में)|[,–—-])\W*$", re.I)
LATE_S = 3.5  # and for a look or a nod it is too late after this
FURTHER_DEG, FURTHER_S = 8., 2.  # "turn left", and then "ten degrees": from such a difference on, and for so long, a look that has begun is put right
MOOD_S = 1.  # the log tells no sooner of another mood
TURNED_S = 15.  # a turn is there to be put right for so long
SHOWN_S = 180.  # and "turn back" means what she was asked to look at, for so long after she has left it
STILL_S, SWAYS_DEG = .3, 6.  # so long she looks at one place before that is where she looks, and so much she sways there
AT_ONCE = {"look": {"left", "right", "around", "voice", "back", "ahead"}, "move": {"nod", "shake", "wave", "look_up", "look_down", "tilt"}}
IN_CHARGE = {"left", "right", "voice", "back", "ahead"}  # and this it does itself while it is on. Whoever looks round the room has to say what was there, so that is the helper's
TO_A_SONG = {"voice"}  # and this while music plays. A turn ends a dance, and "turn to the right" may be the song: 11 of 30 made-up lines in the manner of songs set her off, five of them with a turn, and the helper hears that they are sung


@dataclass(frozen=True)
class Deed:
    """Something for the body to do at once."""
    verb: str
    what: str  # a way or a movement
    to: float | None  # where her head should come to rest, left positive, for a turn by degrees
    line: tuple  # whose line it follows, theirs or hers, and when that began
    late: float  # seconds since its last word
    at: float = 0.  # when it was made
    again: bool = False  # the same look as before, but not so far or further, now that the rest of the line is there
    words: str = ""  # all that the line had by then
    relative: float | None = None  # a fresh left/right turn, in degrees, before it reaches the writer


@dataclass(frozen=True)
class Sign:
    """What one of the questions of ``ALSO`` has found in a line that is over."""
    of: str  # "hands", "eyes" or "game"
    what: str
    ended: float  # when the line was over, on the clock of the listener
    loopy: float  # how likely it was for her


@dataclass
class _Asked:
    words: str
    over: bool
    at: float
    twice: bool = False


def _look_words(words):
    """Leave the direction, distance and any correction, including a change of mind.

    Two transcribers can place the break differently. One may have just
    "right" after a pause, the other "Look to the right." Both cover the
    same instant. A second reading of "the other side" can even reverse the
    decision once the first turn is under way.
    """
    words = " ".join(re.sub(r"[,!?.।…]", " ", words.casefold()).split())
    return re.sub(r"^(?:(?:loopy|please|can you|could you|look|turn|to|the|your) )+", "", words).removesuffix(" please")


class Quick:
    """The quick decision beside the rules (``shadow``), or before them (``on``). In the shadow nothing but the log knows that it is there."""

    def __init__(self, decider, mode="shadow", feel="off"):
        self.decider, self.mode, self.feel, self.mood = decider, mode, feel, mood.Mood()
        self.second = mood.Second(self.mood) if feel == "on" else None  # for ``feel.Feelings``
        self.questions = QUESTIONS | (ALSO if getattr(decider, "ANYTHING", False) else {}) | ({} if feel == "off" else mood.QUESTIONS)
        self.private = tuple  # called for more names that stay in this house: whoever she remembers may be spoken of without being here
        self.kept = None  # a ``mood.Kept``, if she has a book for the moments of her life
        self.heard = lambda at: True  # whether everybody who is here now was here then, too
        self.called = lambda who: ""  # what somebody is called, for the log and for her moments, which stay in this house as well
        self.wake()

    def wake(self):
        self.asked, self.known, self.told, self.done, self.since, self.ruled, self.waiting, self.names = {}, {}, {}, {}, {}, {}, deque(maxlen=8), []
        self.happened, self.counts = Happened(), dict(lines=0, same=0, hers=0, deeds=0)
        self.signs, self.signed = deque(maxlen=8), {}  # what a line says of hands and eyes, and which lines have said so
        self.held = self.for_them = self.song = False  # whether somebody wants her to stay as she is, whether her last turn was asked for, and whether music plays
        self.voices, self.helped = {}, -math.inf  # whose face goes with a voice, and until when what was said has been answered with a look by the helper
        self.t, self.lines, self.asked_for = 0., {}, False
        self.felt_when = None  # when the news came for which she last did not feel fine
        self.touches, self.felt, self.felt_at = {}, mood.Felt(0., mood.REST, "", "", "fine"), -math.inf  # what each line does to her, and the mood that the log has last told of
        self.mood.wake()
        if self.kept is not None:
            self.kept.wake()
        if self.second is not None:
            self.second.lines, self.second.ended = {}, {}
        self.facing, self.rest, self.turned, self.turned_at, self.moved_at = 0., 0., 0., -1e9, -1e9  # where she looks, where she last kept still, and where before that
        self.shown, self.shown_at = None, -1e9  # and where the thing or the place is that somebody last asked her to look at, and until when, if anybody keeps count (``show``)

    def _look(self, t, facing, asked=False):
        if abs(facing - self.facing) > .5:
            if t - self.moved_at > STILL_S:
                self.asked_for = False
            self.moved_at = t
        self.asked_for |= asked
        self.facing = facing
        if t - self.moved_at > STILL_S and abs(facing - self.rest) > SWAYS_DEG:
            self.turned, self.rest, self.turned_at, self.for_them = self.rest, facing, t, self.asked_for

    def show(self, facing):
        """Somebody has asked her to look there, and she does just now. "Back" is that place for a while."""
        self.shown, self.shown_at = facing, self.t

    def _before(self, t):
        """Where she looked before the turn that she is at or has just made, or where she looks now if there is none."""
        return self.rest if abs(self.facing - self.rest) > SWAYS_DEG else self.turned if t - self.turned_at < TURNED_S else self.facing

    def step(self, t, listener, own, *, facing=0., people=0, doing="", held=False, asked=False, song=False):
        """Take in what has been answered and ask about what is new. ``t`` and the lines are on the clock of the ``listener``. While she is ``held``, by a
        "freeze" or in a look that was asked for, nothing that she says herself moves her: "I'm looking left now" would turn her further each time.
        ``asked`` is whether a request has the body, and ``song`` whether music plays."""
        self._look(t, facing, asked or held)
        self.t, self.held, self.song, self.lines, self.listener = t, held, song, listener.lines, listener
        for key, words, answers, ms in self.decider.answers():
            if key[0] == "event":
                self._touched(t, key, answers)
            elif (asked := self.asked.get(key)) is not None:
                if key[0] == "room":
                    self._sign(key, words, answers, asked.over)
                    every, answers = answers, {k: a for k, a in answers.items() if k in QUESTIONS}
                if self.feel != "off" and key[0] == "room":
                    self.touches[key] = every
                    if self.second is not None and (line := listener.lines.get(key[1])) is not None:
                        self.second.judged(line, answers | self.touches[key], asked.at, asked.over)
                decision = read(answers, words) if key[0] == "room" else read_hers(answers)
                if decision is not None:
                    self.known[key] = decision, words, ms, t, asked.over
        for began, line in listener.lines.items():
            if t - line.ended < OLD_S and re.search(r"\w", line.words):
                self._line(t, ("room", began), line, listener, people, doing)
        for o in own:
            if (whole := o.get("whole")) and re.search(r"\w", whole) and o["ended"] < OLD_S:
                self._ask(t, self._hers(t - o["ago"], whole), whole, True, lambda whole=whole, at=t - o["ago"]: moment(self._talk(listener, at), self._bare(whole, listener), who="Loopy"), HER_QUESTIONS)
        for old in (self.asked, self.known, self.told, self.done, self.since, self.ruled, self.touches, self.signed):
            for key in [k for k in old if t - k[1] > 60.]:
                del old[key]
        for key in tuple(self.known):
            self._made_of(t, key, listener)
        if self.feel != "off":
            self._tell_mood(t)

    def _sign(self, key, words, answers, over):
        """Once for each line that is over: "let me get you" is about her hands, and "let me get you a ladder" is not."""
        if not over or (line := self.lines.get(key[1])) is None or self.signed.get(key) == words:
            return
        for of in ALSO:
            p = answers[of]["probabilities"] if of in answers else {NOTHING[of]: 1.}
            if (what := max(p, key=p.get)) != NOTHING[of] and p[what] >= SURE:
                self.signed[key] = words
                self.signs.append(Sign(of, what, line.ended, answers["for_whom"]["probabilities"]["loopy"]))
                LOG.info("A line at %.1f, %s: %s %.2f", key[1], of, what, p[what])

    def event(self, t, what):
        """Something has happened that no line tells: a song ends, somebody comes in. What that does to her is asked by itself."""
        if self.feel != "off":
            self.decider.ask(("event", t), what, dict(moment(self._talk(self.listener, t), ""), happened=what), mood.AFTER)

    def _touched(self, t, key, answers, who="", when=None):
        """``who`` it was of, and ``when``. What is said to somebody else is neither kind nor mean to her, nor fun with her: "I love you" between two people, or a telephone that is shouted at."""
        because = answers["because"]["probabilities"]
        if (others := answers["for_whom"]["probabilities"]["others"] if "for_whom" in answers else 0.) > .5:
            because = {c: p * (1 - others) if c in ("kind_to_her", "mean_to_her", "in_fun") else p for c, p in because.items()}
        self.mood.touch(t, key, because, mood.strength(answers), who, when)

    def _tell_mood(self, t):
        """In the log, when it has changed. Not in what goes to the net, since it has names, and her next mood would hang on her last one."""
        felt = self.mood.at(t)
        if self.kept is not None:
            try:
                self.kept.step(t, felt)
            except Exception as wrong:
                LOG.error("No more moments are written (%s)", type(wrong).__name__)
                self.kept = None
        if (felt.word, felt.because, felt.whom) != (self.felt.word, self.felt.because, self.felt.whom) and (felt.word, self.felt.word) != ("fine", "fine") and t - self.felt_at > MOOD_S:
            self.felt, self.felt_at = felt, t
            self.felt_when = self.felt_when if felt.word == "fine" else self._news(felt.because)
            self.happened.note("she", str(felt), t)
            LOG.info("Her mood at %.1f: %s, pleased %.2f, stirred %.2f%s", t, felt.word, felt.pleased, felt.stirred, f", {felt.because}" if felt.because else "")

    def _line(self, t, key, line, listener, people, doing):
        over = t - line.ended > OVER_S
        who = self._who(line)
        ago = next((max(0., line.began - ended) for _, ended, _ in reversed(listener.own) if ended < line.began + .3), None)
        self._ask(t, key, line.words, over, lambda: moment(
            self._talk(listener, line.began), self._bare(line.words, listener), who=self._name(who), over=over, looks=line.looks, bearing=None if line.bearing is None else line.bearing - self.facing,
            hidden=line.hidden, people=people, doing=doing, ago=ago, facing=self.facing, turned=self._before(t), asked=self.for_them, lately=[(who, self._bare(what, listener)) for who, what in self.happened.lately(t)]), self.questions)

    def _hers(self, began, whole):
        """The key of a sentence of hers. When it began is told in hundredths of a second, and not quite the same each time. Two may begin at once, when their words come together, and
        with one key for both each would be news after the other on every tick, and asked about again."""
        return next((k for k in self.since if k[0] == "hers" and k[2] == whole and abs(k[1] - began) < .06), ("hers", round(began, 2), whole))

    def _ask(self, t, key, words, over, state, questions):
        if self.since.get(key, ("",))[0] != words:
            self.since[key] = words, t
        was = self.asked.get(key)
        same, known = was is not None and (was.words, was.over) == (words, over), self.known.get(key)
        lost = same and over and not was.twice and t - was.at > LOST_S and (known is None or known[1] != words or not known[4])
        if same and not lost or was is not None and not over and t - was.at < AGAIN_S:
            return
        if self.decider.ask(key, words, state(), questions):
            self.asked[key] = _Asked(words, over, t, lost)

    def _who(self, line):
        """Who says it, by the face or else by the voice. While she looks elsewhere there is only the voice, and it is still the one she has just talked with."""
        if line.who and line.voice:
            self.voices[line.voice] = line.who
        return line.who or self.voices.get(line.voice) or line.voice.rpartition("-")[2]

    def _name(self, who):
        """One letter for each of them, in the order in which they were first heard."""
        if who and who not in self.names:
            self.names.append(who)
        return f"person {self.names.index(who) + 1}" if who else ""

    def _bare(self, words, listener):
        """Without the names of people she knows: whom she has seen since she woke up and can name, and whoever is enrolled or in her book, also when they are not there.
        A letter stands for each. Every other name goes along with the words."""
        for n, name in enumerate(sorted({n for n in (*listener.names, *self.private()) if n})):
            words = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", chr(65 + n % 26), words, flags=re.I)
        return words

    def _talk(self, listener, before):
        rows = [(x.began, self._name(self._who(x)) or "somebody", x.words) for x in listener.lines.values() if x.began < before - .05 and x.words]
        rows += [(began, "Loopy", words) for began, _, words in listener.own if began < before - .05 and words]
        return [(who, self._bare(words, listener)) for _, who, words in sorted(rows)]

    def _answer(self, line):
        """What is known of a line, unless it has grown to more than twice as much since. "Can" says nothing about what came after it. Its first word may be
        gone again, since the transcript and the ears do not always agree where a line begins."""
        if (known := self.known.get(("room", line.began))) is None:
            return None
        words, then = line.words.split(), known[1].split()
        return known[0] if 2 * sum(w in then for w in words) >= len(words) else None

    def meant(self, line, meant):
        """What a line counts as, for ``meant.Listener``. The rules alone do not hold her voice back from a line that is rather for her than not, nor drop what is
        asked for in it. A plain no of the decision keeps her voice back and nothing else: the line stays open, so that her body does what it always has, and a
        look is dropped as said to others only if the rules say so too. Between the two, and without an answer, the rules go on as before."""
        if self.mode != "on":
            return meant
        self.ruled["room", line.began] = meant
        if (d := self._answer(line)) is None:
            return meant
        why, p = (*meant.why, "decided"), max(.001, d.loopy)
        if p >= HERS or p >= RATHER and meant.kind == LOOPY:
            return Meant(LOOPY, max(meant.points, ENOUGH), why)
        if p >= RATHER:
            return Meant(UNCLEAR, max(ENOUGH / 3, min(meant.points, ENOUGH)), why)
        doubt = math.log(p / (1 - p)) + RULES * meant.points + getattr(self.decider, "FOR_HER", FOR_HER) < 0  # that lead was fitted to Gemini's chances
        return Meant(UNCLEAR, -ENOUGH, why) if doubt and meant.kind not in NOT_OURS else meant

    def pending(self, line):
        """Whether an answer about this line may still come, so that her voice should wait for a moment."""
        asked = self.asked.get(("room", line.began)) if self.mode == "on" and self.decider.up else None
        return asked is not None and self.t - asked.at < WAITS_S and self._answer(line) is None

    def looked_during(self, what, began, passed_on):
        """A delayed caption can include the request and several later lines addressed to others.

        Match the latest local look belonging to that microphone interval, even
        when the short claim on its direction has expired. A failed look has
        already given its place back in came_to_nothing.
        """
        if what not in {"left", "right"}:
            return False
        looks = [(at, way) for (who, start), (verb, way, at, _, _) in self.done.items()
                 if who == "room" and verb == "look" and began - OVER_S <= start < passed_on and at >= began]
        return bool(looks) and max(looks)[1] == what

    def helper_looks(self, what, passed_on):
        """The helper is about to turn her eyes somewhere, for what was said until ``passed_on``. Returns False if she has already looked for that very line, or
        there. In "look left, or rather right" the rest came after she had begun, and may be plain to the helper alone. A person by name and a thing are its own
        business, and then ``what`` is None."""
        key = "room", max((k for k in self.lines if k < passed_on), default=None)
        if what is not None:
            verb, before, at, to, words = self.done.get(key, (None,) * 5)
            if verb and (what == before or len(self.lines[key[1]].words.split()) <= len(words.split())) or not self._free(what, "helper", self.t):
                return False
            self.done.pop(key, None)
        self.helped = passed_on
        return True

    def _free(self, what, by, t):
        """Whether nobody has just turned her there. Whoever calls her eyes to themselves may be somebody else each time."""
        return what == "voice" or self.happened.claim(("look", what), by, t)

    def came_to_nothing(self, deed):
        """The body could not do it, so the helper may."""
        self.done.pop(deed.line, None)
        self.happened.undone((deed.verb, deed.what))

    def _made_of(self, t, key, listener):
        """Once for every line that is over: write down what was made of it, and hand on what is to be done."""
        decision, words, ms, at, over = self.known[key]
        hers, line = key[0] == "hers", listener.lines.get(key[1])
        if not over or self.told.get(key) == words or not hers and (line is None or line.words != words):
            return
        if not hers and t - self.since[key][1] < SETTLES_S and (OPEN.search(words) or decision.verb == "look" and decision.way in ("left", "right") and not SIDED.search(words)):
            return  # "look to your": it would have to guess, and in made-up talks it guessed the wrong side three times of eight
        self.told[key] = words
        if key in self.touches and not mood.loudspeaker(line):
            self._touched(t, key, self.touches[key], self.called(self._who(line)), line.ended)
        late = t - (line.ended if line else key[1])
        sure = decision.sure >= (SURE_HERS if hers else SURE) and decision.loopy >= .5
        deed = self._deed(key, decision, line, t, late) if sure else None
        if not hers:
            ruled = self.ruled.get(key, line.meant)
            rules = f"rules {ruled.kind} {ruled.points:.1f}" + (f", both {line.meant.kind} {line.meant.points:.1f}" if self.mode == "on" else "")
        self.counts["hers" if hers else "lines"] += 1
        if not hers:
            self.counts["same"] += answered(line) == (decision.loopy >= .5)
        LOG.info("%s at %.1f: %s%s %.2f%s%s, %.0f ms, %.1f s after the last word%s", "Her own words" if hers else "A line", key[1], "" if hers else f"for her {decision.loopy:.2f} ({rules}), ",
                 decision.verb, decision.sure, f" {decision.way} {decision.way_sure:.2f}" if decision.verb == "look" else f" {decision.movement} {decision.move_sure:.2f}" if decision.verb == "move" else "",
                 "" if decision.tone == "neutral" else f", {decision.tone}", ms, late, f". Would {deed.verb} {deed.what}" + (f" to {deed.to:.0f}" if deed.to is not None else "") if deed else "")
        if deed is not None and self.mode == "on" and not hers and deed.what in (TO_A_SONG if self.song else IN_CHARGE) and decision.plain >= SURE and not OPEN.search(words):  # everything else is only
            # written down, and a line that breaks off at "could you face" is the helper's, who hears the rest of it. Here it could only be guessed at
            self.waiting.append(deed)

    def _revised_target(self, line, what):
        """'Actually, make it thirty' may be the start of a second local line.

        Preserve the first turn's origin. Only the same speaker can revise
        that angle, immediately after it and in the same direction.
        """
        change = _REVISE.fullmatch(line.words.lower().strip())
        if not change or not (new := short_number(change[1])):
            return None
        key = max((k for k in self.lines if k < line.began), default=None)
        earlier = self.lines.get(key)
        if not earlier or not 0 <= line.began - earlier.ended < FURTHER_S or line.by(earlier) is not True:
            return None
        done = self.done.get(("room", key))
        if not done:
            # The first clause may have ended before the local decision
            # was certain. The second has already been admitted as a turn.
            # Use its explicit distance instead of a model estimate.
            sides = set(re.findall(r"\b(?:left|right)\b", earlier.words.lower()))
            if (earlier.meant.kind == LOOPY and sides == {what} and said_degrees(earlier.words)
                    and key >= self.helped and not any(d.line == ("room", key) for d in self.waiting)):
                return where(what, new, "no", self.facing, self.facing)
            return None
        if done[:2] != ("look", what) or done[3] is None or abs(done[3]) >= 66:
            # A clipped target doesn't tell us where the turn began.
            return None
        old = said_degrees(done[4])
        if not old:
            return None
        origin = done[3] - (old if what == "left" else -old)
        return where(what, new, "no", origin, origin)

    def _continues_tilt(self, line):
        # A short "to the right" after a tilt can otherwise start a yaw
        # just before the requested roll. Defer to the full movement call.
        # Never infer a new movement or carry a request to another speaker.
        if not _SIDE_AGAIN.fullmatch(line.words):
            return sideways_tilt(line.words)
        before = (earlier for earlier in self.lines.values() if earlier.began < line.began)
        for earlier in sorted(before, key=lambda r: r.began, reverse=True):
            if (not 0 <= line.began - earlier.ended < OLD_S
                    or earlier.meant.kind != LOOPY or line.by(earlier) is not True):
                return False
            if not _SIDE_AGAIN.fullmatch(earlier.words):
                return sideways_tilt(earlier.words)
            line = earlier
        return False

    def _deed(self, key, d, line, t, late):
        what = d.way if d.verb == "look" else d.movement
        if line and d.verb == "look" and (current_view(line.words) or vertical_only(line.words) or self._continues_tilt(line)):
            # Quick's look answers contain yaw only. Even "back" can
            # become a sizeable turn after "look ten degrees down".
            # A question about what is visible asks for no turn at all.
            return None
        if what not in AT_ONCE.get(d.verb, ()) or d.verb == "move" and d.move_sure < .8 or key[0] == "hers" and (self.held or what not in ("left", "right", "around", "voice")):
            return None  # which needs the helper, or was no wish for a movement
        if late > LATE_S or d.verb == "look" and d.way_sure < SURE:  # "look to your": the word that counts is still on its way
            return None
        to = relative = None
        if d.verb == "look" and what in ("left", "right", "back", "ahead"):
            before = self._before(t)
            if what == "back" and self.shown is not None and t - self.shown_at < SHOWN_S and d.mended != "too_far" and abs(self.facing - self.shown) > SIDE_DEG:
                before = self.shown  # she may have looked about by herself meanwhile, and they mean the thing that they asked her to watch
            now = before if key in self.done else self.facing  # they have gone on in the same breath: "left, I mean the right side"
            asked = self.asked_for if abs(self.facing - self.rest) > SWAYS_DEG else self.for_them  # nobody puts right what she did by herself. After a turn of her
            # own "the harp stands on the right" counts from where she looks now, and not from where she looked before
            mend = d.mended if asked or key in self.done else "no"
            to = where(what, 30. if key[0] == "hers" else d.degrees, mend, now, before)
            if key[0] == "room" and what in ("left", "right") and key not in self.done:
                offset = turn_offset(line.words)
                if (revised := self._revised_target(line, what)) is not None:
                    to = revised
                elif offset is not None:
                    relative = offset
                    to = where(what, offset, "no", now, before)
                elif mend == "no":
                    relative = d.degrees
        return Deed(d.verb, what, to, key, late, t, words=line.words if line else "", relative=relative)

    def _recut_look(self, deed):
        """A later caption can move the end of an executed request onto the next line."""
        source, start = deed.line
        if source != "room" or deed.verb != "look" or deed.what not in ("left", "right"):
            return False
        previous = max((at for at in self.lines if at < start), default=None)
        done = self.done.get(("room", previous))
        if not done or done[:2] != ("look", deed.what) or start > done[2]:
            return False

        def words(text):
            # The listener can preserve the vocative on either fragment.
            return [w for w in re.findall(r"\w+", text.casefold()) if w != "loopy"]

        # Two lines such as "Loopy look left" and "Loopy nod for me" may
        # be cut anew as "Loopy. Look" and "left. Loopy." Check that the
        # first line actually lost those words. A repeat, a correction or
        # a new angle is a new decision.
        prefix, rest = words(self.lines[previous].words), words(deed.words)
        return bool(prefix and deed.what in rest and prefix + rest == words(done[4]))

    def deeds(self, t):
        """Where the body should look now. A line for which the helper has already turned her is done."""
        out = []
        while self.waiting:
            deed = self.waiting.popleft()
            if deed.late + t - deed.at > LATE_S:
                continue  # nobody was there to do it, as when the line to the voice was gone
            before = self.done.get(deed.line)
            if before is None and self._recut_look(deed):
                continue
            if before and deed.verb == before[0] == "look" and _look_words(deed.words) == _look_words(before[4]):
                continue
            if before is not None and before[:2] == (deed.verb, deed.what):
                # A second recogniser can change the punctuation, spelling
                # and estimated angle. Only more words can refine this look.
                if len(deed.words.split()) <= len(before[4].split()):
                    continue
                if deed.to is None or before[3] is None or abs(deed.to - before[3]) < FURTHER_DEG or t - before[2] > FURTHER_S:
                    continue
                deed = replace(deed, again=True)
            if deed.line[1] < self.helped or not self._free(deed.what, deed.line[0], t):
                continue
            if before is None and deed.relative is not None:
                # Another speaker can turn her while the request waits for
                # a caption. A relative ten degrees right must still be right.
                # A correction or a return to a previous target stays absolute.
                goal = where(deed.what, deed.relative, "no", self.facing, self.facing)
                toward = max if deed.what == "left" else min
                deed = replace(deed, to=toward(self.facing, goal))
            self.done[deed.line] = deed.verb, deed.what, before[2] if deed.again else t, deed.to, deed.words
            self.counts["deeds"] += 1
            out.append(deed)
        return out

    def _news(self, cause):
        """When somebody's news of that kind came, or None if it is no news of theirs."""
        return self.mood.when.get(cause) if cause in mood.THEIRS else None

    def why(self, t):
        """Her mood in words, for whoever asks. If it comes from news that one of them has told her, whoever was not there then hears only how she feels."""
        felt, knows = self.mood.at(t), lambda when: when is None or self.heard(when)
        if felt.word != "fine":
            return str(felt if knows(self._news(felt.because)) else felt._replace(because=""))
        was = next((n.what for n in reversed(self.happened.notes) if n.who == "she" and n.what.startswith("feels ") and "feels fine" not in n.what), "")
        return str(felt) + (was.replace("feels ", ", and a moment ago she felt ", 1) if knows(self.felt_when) else "")

    def status(self):
        felt = {} if self.feel == "off" else dict(feel=dict(mode=self.feel, **dict(zip(mood.Felt._fields, self.mood.at(self.t), strict=True)) | dict(whom=""), **(self.second.counts if self.second else {})))
        return dict(mode=self.mode, **self.counts, **felt, **self.decider.status())
