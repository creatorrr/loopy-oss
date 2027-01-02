"""Whose a voice is, and whom Loopy is with: whoever somebody has chosen for it, or else whoever last had something to say to it.

``Whose`` ties each voice that the diarizer tells apart to one of the people in view. ``Whom`` takes in every line with whoever
said it and keeps one name (of ``with_whom.Names``), which gaze, following, company and mirroring all go by. The gym has no
diarizer, and there a voice is only where it comes from. Nothing here moves anything or knows a track.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from loopy.judgment.meant import LOOPY, NOT_OURS

PICKS = ("speaker", "other", "left", "middle", "right", "nearest", "named", "talking", "each", "by_itself")
SURE_DEG = 50.0  # a voice that is known to be somebody's counts for more than a direction, which often says ahead of what comes from the side
HINT_DEG = 8.0  # and lips, or having just come in, for so much
REST, MOVES = 0.6, 1.0  # how much lips move that say nothing, and that talk. See ``watching.Person.mouth``
TALKS = 0.8  # over a whole line, with the breath between its words. Whoever is seen to talk so is not somebody out of view
LIPS_S, NEW_S = 0.6, 6.0  # so long they have to be seen, and so long somebody has only just come in
LATELY_S = 60.0  # whoever was here so lately may have said something without being in view
ABOUT_S = 600.0  # and whoever is known by their voice, or is looked for, for so long
# Where the gallery of voices knows a voice, three clues vote on who speaks: that, lips that move, and where the microphones put it. Each says from
# -1 to 1 how much it speaks for somebody. The voice is the best of them, since lips are often not to be seen, and counts for more than either of the
# others, but not than both. "Straight ahead" is what the array says of much that is to one side, and counts for half.
VOICE = 1.6
WANTED = re.compile(r"\b(?:(?:look|turn|face|talk|come|listen|pay attention)(?:ing|ed)?(?: \w+)? (?:at|to|towards?|with) me|(?:face|watch|follow|look for|find) me|stay with me|(?:look|turn) (?:over )?here|over here|i['’]?(?:m| am) (?:over |right )?here)\b", re.I)
ASKS = re.compile(r"\b(?:me|us|her|him|them|one|both|follow|stay|look)\b", re.I)
GREETING = re.compile(r"\W*(?:hi|hiya|hello|howdy|namaste|good (?:morning|afternoon|evening))\b", re.I)
# "No, it's a harp" and "Wait, no, I was asking about the anchor" put something right. With a sharp word in it that is a scolding after all.
CORRECTS = re.compile(
    r"\W*(?:(?:oh|ah|um|uh|well|okay|ok|wait|sorry|hey|actually|loopy)\W+)*(?:"
    r"no\W+(?:(?:no|oh|wait|sorry|actually|loopy)\W+)*(?:(?:the )?(?!you)\w+(?: is| was| are| were|['’](?:s|re))\b|i (?:said|asked)\b)"
    r"|(?:no\W+)*(?:not (?:that|this)\b.*\b(?:other|want\w*|meant?)\b|i(?: was|['’]m| am)?(?: just| only)? (?:asking|talking|kidding|joking|wondering|meant?|want(?:ed)?)\b))", re.I)
INSULTS = (r"bad|naughty|stupid|dumb|useless|terrible|awful|horrible|rude|annoying|disappoint\w*|hate|ruin\w*|br[eo]ke?n?|fault|disaster|mess|shut up|ridiculous|not (?:okay|ok|cool|nice|funny|fair|acceptable)|"
           r"nasty|gross|cruel|careless|disgusting|pathetic|rubbish|unacceptable|unbelievable|uncalled|shame\w*|behave|wrong of|(?:is|was|so|very|really|['’]s) mean")
SHARP = re.compile(rf"\b(?:{INSULTS}|enough|told you|never|again|always|supposed|listening|don['’]?t|stop|said (?:no|quiet)|ask(?:ed|ing) you (?:to|not)|talking (?:here|to you))\b", re.I)
# Whoever has her in their hands says what they do with her: "I am setting you on the ledge", "I am turning you over". The reader may hear a scolding in the one
# and teasing in the other, and she must not flinch or sulk while somebody sets her down. "I'll put you in the blender" and "I'm turning you into a teapot" stay what they are.
_CARRY = r"(?:lift|pick|mov|carr[iy]|hold|held|turn|rotat|put|set|plac|tak|took|bring|brought|shift|slid|tilt|lower|rais)"
CARRIES = re.compile(
    r"(?:\b(?:i|i['’]?(?:m|ll|ve|d)|we|we['’]?(?:re|ll|ve|d)|let me|lemme|let['’]?s|let us|gonna|going to|(?:he|she|they)(?:['’](?:s|re|ll))?)\b(?:\W+(?!not\b)\w+){0,4}?\W*\b"
    rf"{_CARRY}\w*|(?:^|[^\w\s'’]|\b(?:okay|ok|now|just|and|so)\b)\s*{_CARRY}\w*ing(?: \w+)?)\W+(?:you|her|loopy)\b"
    r"(?!\W+(?:(?:back|right|straight|all|up|down|over)\W+)*(?:off|out|away|into|apart|through|seriously|responsible|accountable|for (?:granted|a fool)|"
    r"(?:in|on|to|with|under|at) (?:(?:the|a|that|my|your) )?(?:\w+ )?(?:bin|trash|garbage|rubbish|dump|dustbin|drawer|closet|cupboard|box|basement|oven|sale|ebay|shop|store|toaster|blender|scrap\w*|recycl\w*)))"
    r"|\byou(?:['’]?re| are) going back (?:down|up|over|on)\b|\b(?:back|down|up) (?:you go|on (?:the|your) \w+ with you)\b", re.I)
MOCKS = re.compile(rf"\b(?:{INSULTS}|idiot|moron|loser|ugly|fat|heavy|lazy|haha\w*|silly|clumsy|toaster)\b", re.I)
# Told to get lost she is told off, whatever tone the reader hears in that. Not if they tell of somebody who did, nor with "don't" before it.
TOLD_OFF = re.compile(r"(?:^|[.!?,;:…—–-]|\b(?:loopy|robot|and)\b)[\s.,!]*(?:(?:loopy|robot|just|oh|ah|okay|ok|well|now|so|no|hey|please|and|then|yeah|you can|why don['’]t you|(?:can|could|will|would) you)\b[\s.,!]*)*"
                      r"(?:(?:fuck|piss|bugger|sod|buzz|naff|eff) off|get lost(?! in\b)|"
                      r"go away|go to hell|(?:fuck|screw) you|leave me alone|get out of (?:here|my (?:face|sight|way)))\b", re.I)
UNWANTED = re.compile(r"\b(?:don't|do not|stop|quit|not|never|no need to|why)\b", re.I)
MISSED = re.compile(r"\bwhy (?:(?:aren|don|won|can|didn|haven)['’]?t you|are you not|do you not|did you not|do you never|have you not)\b(?![^.!?]*\b(?:stop|quit)\b)[^.!?]*$", re.I)  # but this misses her eyes, and "why are you talking to me" does not


def plainly(words, act) -> str:
    """What a line is for when its words leave no doubt, or else ``act``. Somebody who misses Loopy's face does not scold, however it
    sounds, nor does "No, I was asking something else" or whoever says that they lift, move or put her down, and "Hi, Loopy" is a greeting and not only its name."""
    found = WANTED.search(words)
    if found and act != "stop" and (MISSED.search(words[:found.start()]) or not UNWANTED.search(words[:found.start()])):
        return "call"
    if act in ("scold", "tease") and CARRIES.search(words) and not MOCKS.search(words):
        return "chat"
    if act == "scold" and CORRECTS.match(words) and not SHARP.search(words):
        return "correction"
    return "hello" if act in ("", "chat", "call") and GREETING.match(words) else act


class Whose:
    """Which of the people in view a voice belongs to, as far as earlier lines and their lips tell. Directions are ``Watcher``'s."""

    def __init__(self):
        self.era, self.votes = "", {}  # (voice, name): how often that was plain
        self.counted = set()  # and in which lines
        self.lips = {}  # (line, name): [seconds seen, how much they moved]

    def begin(self, voice):
        """The diarizer begins to count anew when it has missed some sound, and then nobody's voice is known."""
        if voice and (era := voice.partition("-")[0]) != self.era:
            self.era, self.votes = era, {}

    def owner(self, voice):
        """Whose voice this is, or "". Nobody has two."""
        mine = sorted(((n, name) for (v, name), n in self.votes.items() if v == voice), reverse=True)
        return mine[0][1] if mine and (len(mine) == 1 or mine[0][0] >= 2 * mine[1][0]) and self.best(mine[0][1])[1] == voice else ""

    def best(self, name):
        """(how often, which) voice was plainly theirs."""
        return max(((n, v) for (v, who), n in self.votes.items() if who == name), default=(0.0, ""))

    def watch(self, line, gap, here):
        """Their lips while somebody speaks. ``here`` is {name: how much they move, or None}."""
        for name, mouth in here.items():
            if mouth is not None:
                row = self.lips.setdefault((line, name), [0.0, 0.0])
                row[:] = row[0] + gap, row[1] + gap * mouth
        if len(self.lips) > 64:
            self.lips = dict([*self.lips.items()][-32:])

    def moved(self, line, name, least=LIPS_S):
        """How much their lips moved during this line, or None when they were not seen for long enough."""
        seen, much = self.lips.get((line, name), (0.0, 0.0))
        return much / seen if seen >= least else None

    def joined(self, new, old):
        """Whoever seemed new is somebody known."""
        votes, self.votes = self.votes, {}
        for (voice, name), n in votes.items():
            key = voice, old if name == new else name
            self.votes[key] = self.votes.get(key, 0.0) + n

    def leaning(self, line, voice, name, *, new=False):
        """Degrees by which this line is likelier theirs than its direction says. Below nothing it is less likely."""
        owner, mouth, known = self.owner(voice), self.moved(line, name), self.best(name)[1]
        # Whoever comes and goes under several names has one voice, and then it is nobody's by the count, and still theirs.
        lean = 0.0 if not voice else SURE_DEG if owner == name or not owner and known == voice else -SURE_DEG if owner or known else 0.0
        lean += 0.0 if mouth is None else -HINT_DEG if mouth < REST else HINT_DEG / 2 if mouth > MOVES else 0.0
        return lean + HINT_DEG * new

    def learn(self, line, voice, name, weight=1.0):
        """This line was plainly theirs. Somebody whose voice is well known has no other."""
        most, known = self.best(name)
        if voice and (line, voice) not in self.counted and (known == voice or most < 3):
            self.counted.add((line, voice))
            self.votes[voice, name] = self.votes.get((voice, name), 0.0) + weight


@dataclass
class Asked:
    """What somebody has asked for: one person, ``each`` in turn, or whoever is ``talking``."""

    kind: str
    until: float = math.inf


class Whom:
    TALK_S = 4.0  # a line that begins this soon after somebody else's, with nothing from Loopy in between, is meant for them
    SPEAK_S = 0.6  # nobody is turned to for less, unless they greet it or call it
    STAY_S = 3.0  # and nobody else is, so soon after
    TURN_S = 5.0  # each of them has this long, when it is to look at them in turn
    GONE_S = 3.0  # of looking in vain, and whoever was chosen is out of sight
    WAIT_S = 20.0  # and so long it waits there for them, before it chooses for itself again
    FAR_S = 40.0  # or this long, if they are somewhere it does not look, chosen or not: it only has a look round the room
    LATE_S = 2.5  # what was said longer ago than this is no reason to turn to anybody now
    LINE_S, ASKED_S = 20.0, 12.0
    WITH_S = 12.0  # whoever has said something to her is who she talks with for so long, and what others say to each other meanwhile does not take her away
    ANSWERS_S = 15.0  # counted from her answer, if that came so soon
    WEIGHED_S = 1.5  # nor what nobody can place, before its words are there
    TURNED_S = 8.0  # and for so long she does not give them up because she cannot find them: she may have turned aside herself

    def __init__(self):
        self.who, self.since = "", -math.inf
        self.asked: Asked | None = None
        self.lines = {}  # when a line began: [who said it, when they last spoke, the words, whether it was for nobody here]
        self.moved = {}  # which line has made it go over to whom. Each does so once, or again when it turns out to be somebody else's
        self.spoke_at = -math.inf  # when Loopy itself last spoke
        self.seen, self.missing = -math.inf, False  # when ``who`` was last seen, and whether Loopy looks for whoever was chosen in vain
        self.came = None  # (the line that took her to ``who``, whom she was with before, and when that one had last said something to her)
        self.said_at = -math.inf  # when ``who`` last said something that was for Loopy
        self.returned = None, False  # the line because of which she went back, and whether she has gone over for it once more since
        self.busy = frozenset()  # everybody here who has eyes and words for something else just now

    @property
    def chosen(self):
        """The name of whoever it has been asked to stay with just now, or "" while it goes by itself."""
        return self.who if self.asked and self.asked.kind != "talking" else ""

    def talks(self, t):
        """Whether whoever she is with has said something to her lately, or she to them."""
        return t - (self.spoke_at if self.said_at < self.spoke_at < self.said_at + self.ANSWERS_S else self.said_at) < self.WITH_S

    def go(self, who, t):
        if who != self.who:
            self.who, self.since, self.seen, self.missing, self.said_at = who, t, t, False, -math.inf

    def joined(self, new, old):
        """Whoever seemed new is somebody known."""
        self.came = self.came and (self.came[0], old if self.came[1] == new else self.came[1], self.came[2])
        self.who, self.moved = old if self.who == new else self.who, {line: old if who == new else who for line, who in self.moved.items()}
        for row in self.lines.values():
            row[0] = old if row[0] == new else row[0]

    def choose(self, kind, who, t, for_s=None):
        """``who`` may be "" for what is no one person. ``by_itself`` ends a choice, and it stays where it is until something happens."""
        self.asked = None if kind == "by_itself" else Asked(kind, math.inf if for_s is None else t + for_s)
        self.missing = False
        if who:
            self.go(who, t)
        self.since = t

    def look(self, t, here, vain, order=()):
        """``here`` is {name: seconds since they were seen}, ``vain`` says how long it has looked for somebody in vain, and ``order`` is
        everybody who is there now, from the left."""
        if self.asked and t >= self.asked.until:
            self.asked = None
        if self.asked and self.asked.kind == "each":
            if order and (self.who not in order or t - self.since >= self.TURN_S):
                self.go(order[(order.index(self.who) + 1) % len(order) if self.who in order else 0], t)
            return
        if not self.who:
            return
        looked, self.seen = vain(self.who), max(self.seen, t - here.get(self.who, math.inf))
        self.missing = bool(self.chosen) and looked > self.GONE_S
        if looked > (self.WAIT_S if self.chosen else self.TURNED_S if self.talks(t) else self.GONE_S) or t - self.seen > self.FAR_S:
            self.asked = None if self.chosen else self.asked
            self.who, self.missing = "", False

    def hears(self, t, line, who, *, quiet, act="", words="", called=False, facing=True, aside=False, meant="", hers=True):
        """Take in what somebody in view says, as often as it is looked at. Returns whether it is for Loopy, or so strong that it
        is answered all the same. Whoever greets it, calls it or speaks to it is who it is with from then on.

        ``aside`` is for words that are plainly for nobody here, such as into a telephone, ``meant`` whom they are for, by ``meant.weigh``, and ``hers`` is
        False if the quick decision says that they are not for her, though nobody can say for whom. One of two may ask her something,
        and the other tells that one what they think of it. Her answer still belongs to whoever has asked."""
        self.lines = {k: row for k, row in self.lines.items() if t - row[1] < self.LINE_S}
        self.lines[line] = [who, t - quiet, words, aside]
        if not hers and self.came and self.came[0] == line and self.who == who and t - self.came[2] < self.WITH_S and not self.asked and self.returned[0] != line:
            _, before, said_at = self.came  # it was not for her after all, so she goes back to whom she was talking with
            self.go(before, t)
            self.said_at, self.came, self.returned = said_at, None, (line, False)
        meant = meant if words else ""  # a voice is heard before its words, and without them nobody knows that it is for her
        calls = act == "call" or facing and (act == "hello" or called)
        theirs = meant in NOT_OURS or meant != LOOPY and any(w != who and not alone and began < line and max(line - self.TALK_S, self.spoke_at) < last for began, (w, last, _, alone) in self.lines.items())
        if self.who not in ("", who) and self.talks(t) and (not hers or meant != LOOPY and (t - self.spoke_at < self.STAY_S or t - line < self.WEIGHED_S)):
            theirs = True
        if self.chosen:
            return who == self.chosen or calls or act in ("bad_news", "stop")
        new, long, wrong = quiet < self.LATE_S and self.moved.get(line) != who, t - line >= self.SPEAK_S, line in self.moved
        new |= quiet < self.LATE_S and self.returned == (line, False) and meant == LOOPY and hers and self.who != who  # and with all of its words it is for her
        if self.asked:  # whoever is talking
            over = long
        else:
            over = calls or wrong or not self.who or long and not (aside or theirs or not facing) and t - self.since >= self.STAY_S
        if new and over:
            self.moved[line], self.returned = who, (line, True) if self.returned[0] == line else self.returned
            self.came = (line, self.who, self.said_at) if self.who not in ("", who) else None
            self.go(who, t)
        if who == self.who and (meant == LOOPY or calls):
            self.said_at = max(self.said_at, t - quiet)
        if act == "scold" and hers and meant not in NOT_OURS and t - line >= self.WEIGHED_S:  # a sharp word is felt from whomever it comes, though she stays with whom she talks with
            return True
        return who == self.who or act in ("bad_news", "good_news", "punchline", "stop")

    def greets(self, who, t):
        """Somebody waves at it."""
        if not self.asked:
            self.go(who, t)

    def heard(self, t, line, who, *, quiet, words=""):
        """The same from somebody out of view, who is known by their voice. Loopy is with nobody whom it does not see, but they may be who asks."""
        self.lines[line] = [who, t - quiet, words, False]

    def asker(self, t):
        """Who has just asked it to look at somebody, or else spoken last. "" when that is not known. A request takes a few seconds."""
        lately = sorted((bool(ASKS.search(words)), last, who) for who, last, words, _ in self.lines.values() if t - last < self.ASKED_S)
        return lately[-1][2] if lately else ""


def from_left(names):
    """Who is there, from the left, in words. ``names`` are what they are called, "" for whoever nobody has named."""
    sides = {1: ("the only one there",), 2: ("the one on the left", "the one on the right")}.get(
        len(names), ("the one on the left", *(["the one in the middle"] if len(names) == 3 else [f"number {k} from the left" for k in range(2, len(names))]), "the one on the right"))
    return [name or side for name, side in zip(names, sides, strict=True)] if names else []


def pick(kind, here, whom, t, name=""):
    """The one person that these words mean, as (name, why not). ``here`` lists (name, what they are called, bearing, distance) from the left."""
    names = [who for who, *_ in here]
    asker, called = whom.asker(t), " and ".join(from_left([known for _, known, *_ in here]))
    if not here:
        return "", "Nobody is in view"
    if kind == "named":
        wanted = set(name.casefold().split())
        found = [who for who, known, *_ in here if wanted and wanted <= set(known.casefold().split())]
        return (found[0], "") if len(found) == 1 else ("", f"No face here is known as {name}. In view, from the left: {called}")
    if kind == "nearest":
        return min(here, key=lambda h: h[3])[0], ""
    if kind == "speaker":
        found = [asker] if asker in names else names if len(names) == 1 else []
    elif kind == "other":
        found = [n for n in names if n != (asker if asker in names else whom.who)]
        found = [n for n in found if n != whom.who] or found if len(found) > 1 else found
    elif kind == "middle":
        found = names[1:2] if len(names) == 3 else []
    else:  # somebody alone is on a side only if they are
        way = 1 if kind == "left" else -1
        end = here[0] if way > 0 else here[-1]
        found = [end[0]] if len(here) > 1 or way * end[2] > 0 else []
    if len(found) == 1:
        return found[0], ""
    if len(here) == 1:
        return "", "Only one person is in view"
    why = {"speaker": "It is not clear who said that", "other": "More than one person could be meant"}.get(kind, "Nobody is there")
    return "", f"{why}. In view, from the left: {called}"
