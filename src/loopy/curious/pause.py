"""Whether a silence is a real pause, in which Loopy may come out with something of her own. ``why_not(facts, talk, now)`` says what speaks against it, or "".

Where it can't tell, it says no: to break into a thought is worse than never to have asked. Most long silences of a talk are not for her. People look for a word, take their leave, listen to a telephone or carry out what
they have just announced. So little is left, and her eyes and ears still have a say in that.
"""

from __future__ import annotations

import math
import re
from typing import NamedTuple

from loopy.providers.her_will import HUSHED_S, HUSHES, SAD, SAD_S
from loopy.providers.talk_notes import LOOPY, spoken

PAUSE_S, OVER_S = 18., 75.  # nobody has made a sound for so long. And after longer than that it's no pause of a talk any more: they read or work, and she daydreams
TALKED = 4  # lines of the last minutes at least, or there was no talk that could pause
LATELY_S = 240.
DOING_S, LEAVING_S = 60., 180.  # what they have said they would do takes so long, and whoever has said good night is on their way
FILLS = re.compile(r"(?:\b(?:u[hm]+|e[hr]+m*|h+m+|m+h?m*|so|and|but|or|because|cause|let me (?:see|think)|you know|for example|what else)|,|-|–|—|\.\.\.|…)\W*$", re.I)
TRAILS = re.compile(r"\b(?:like|well|the|a|to|of|my|i|is|i (?:think|mean|guess))\s*$", re.I)  # "Then a tuba is what it is." has an end, and "what a goose needs is" has none
NODS = re.compile(r"^\W*(?:m+[ -]?h?m+|uh-?huh)\W*$", re.I)  # which is a yes
DOING = re.compile(r"\b(?:hold on|hang on|wait|one (?:second|sec|moment|minute)|(?:give me|just) a (?:second|sec|moment|minute)|let me (?!see\b)\w+|(?:have|need|want|got|like) to think|(?:i['’]m|i am) (?:\w+ )?(?:thinking|trying|looking|reading|writing|watching|cooking|making|counting|listening)|tip of my tongue|(?:i['’]ll|i will) be (?:right )?(?:there|with you)|on hold|hello(?=\?)|be (?:right )?back|(?:can|could|would) you (?:stop|hold|wait)|i(?:['’]ll| will|['’]m (?:going to|gonna)) (?:just |quickly )?(?:get|grab|"
                   r"go|fix|put|do|try|check|look|find|make|show)|where(?:['’]s| is| did i))\b", re.I)
LEAVING = re.compile(r"\b(?:good ?night|good ?bye|bye|see you|(?:go|get|going|off) to (?:bed|sleep|work)|(?:have|need|got|gotta) (?:to )?(?:go|leave|run|work|sleep|focus|concentrate|call|take)|(?:my|a|the|this|your) (?:phone )?(?:call|meeting)|working|deadline|on the phone)\b", re.I)


class Facts(NamedTuple):
    """What is known just now. What nobody can tell is as if it spoke against it."""
    engaged: bool = False
    silent_s: float = 0.  # since anybody made a sound, she included
    awake_s: float = 0.
    here: frozenset = frozenset()  # the names of those who are surely there
    strangers: bool = True
    busy: bool = True  # whoever is there has had neither eyes nor words for her for a while
    phone: bool = False
    low: bool = False  # somebody is sad, or was cross with her
    held: bool = False  # she is in somebody's hands, or has been told to keep still
    music: bool = False
    taken: bool = False  # a game, a dance, a picture, or anything else that she or the app has begun


def asks(text):
    return text.rstrip(" \"”’)").endswith("?")


def rests_until(talk):
    """Until when she keeps to herself, by what people have said. ``talk`` is [(when, who, words)]."""
    ends = [at + (HUSHED_S if HUSHES.search(text) else SAD_S) for at, who, text in talk if who != LOOPY and (HUSHES.search(text) or SAD.search(text))]
    return max(ends, default=-math.inf)


def why_not(facts, talk, now):
    if not facts.engaged:
        return "nobody is talking with her"
    if not facts.here or facts.strangers:
        return "she doesn't know who is there"
    for wrong, why in ((facts.phone, "somebody is on the telephone"), (facts.low, "somebody is sad or cross"), (facts.held, "she is held"), (facts.music, "there's music"), (facts.taken, "something is going on"), (facts.busy, "they are busy")):
        if wrong:
            return why
    if facts.silent_s < PAUSE_S:
        return "it isn't quiet"
    if facts.silent_s > OVER_S:
        return "the talk is over"
    lately = [(at, who, " ".join(spoken(text).split())) for at, who, text in talk if now - at < LATELY_S]
    if sum(bool(text) for _, _, text in lately) < TALKED:
        return "nobody has been talking"
    if now < rests_until(talk):
        return "they want quiet, or somebody was sad"
    if any(DOING.search(text) for at, who, text in lately if who != LOOPY and now - at < DOING_S):
        return "they are doing something"
    if any(LEAVING.search(text) for at, _, text in lately if now - at < LEAVING_S):
        return "they are leaving, or have a call"
    said = next((text for _, who, text in reversed(lately) if who != LOOPY), "")
    if not said or (FILLS.search(said) or TRAILS.search(said)) and not NODS.search(said):  # or nobody could make out what it was
        return "somebody is in the middle of a thought"
    return "a question is open" if asks(lately[-1][2]) else ""
