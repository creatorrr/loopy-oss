"""What she makes of her hat being put on, admired, laughed at and taken away: one small movement, and then at most one remark.

    wardrobe = Wardrobe(hat)
    act = wardrobe(now, scene, partner)    the ``Reaction`` for this moment, or None. Asked at every look of the judgment
    wardrobe.done(now)                     the body has begun it. Returns (what to tell the voice, whether it may speak up), or None
    wardrobe.awake_after_all(now, scene)   takes back a sleep that waits for the hat, when somebody says so
    wardrobe.fact(now)                     what the voice has to know about a hat that she wore already when she woke, or None

She cannot see the hat and does not know what it looks like until somebody says so, which is for the voice to remember. That it lies on her head
she feels, as anybody would. Nothing here mentions a sensor. While somebody's hands are at it she keeps still (``perception/hat``), and that is
the first half of every answer.
"""

from __future__ import annotations

import re
from collections import deque

from loopy.judgment.reaction import Reaction
from loopy.perception.hat import HANDS_S

HAT = re.compile(r"\b(hats?|caps?|beanie|crown|santa|helmet|try (this|it) on|put (this|it|something) on)\b", re.I)
LIKES = re.compile(r"\b(suits?|cute|adorable|lovely|beautiful|gorgeous|great|amazing|handsome|elegant|fancy|good on you|love)\b", re.I)
MOCKS = re.compile(r"\b(ridiculous|silly|stupid|goofy|ugly|look at (you|her)|funny)\b", re.I)
STAYS = re.compile(r"\b(stay (awake|up)|(don.?t|do not) (go to |have to |need to |want you to |fall )?a?sleep(?! (with|in)\b)|chang\w+ my mind)\b", re.I)
ASKED_S = 45.  # a hat that was spoken of so shortly before did not come without asking
LATE_S = 9.  # what she has not answered by then she lets pass
LAUGHS_S = 12.  # a laugh so soon after the hat went on is about the hat
AGAIN_S = 180.  # a hat that comes back sooner than this is no news, and gets no remark
ONCE_S = 60.  # between two answers to people who talk about it
MANNERS = "Say one short thing about it, or nothing. Don't explain how you know. You can't see it: unless somebody has said what kind it is, you don't know."


class Wardrobe:
    def __init__(self, hat):
        self.hat = hat
        self.spoke, self.answered = deque(maxlen=16), float("-inf")  # when people have spoken of a hat, and when she last answered that
        self.changes = deque(maxlen=8)  # (when, "on" or "off") of all that was news
        self.due = None  # (when, kind) of what she has not answered yet
        self.kind, self.woken = None, True
        self.up_since = float("-inf")  # and when she last was up without being on her way to bed

    def wake(self):
        self.due, self.woken = None, True

    def fact(self, now):
        if not self.woken or self.hat.state(now) == "unknown" or self.hat.hands(now):
            return None
        self.woken = False
        if not self.hat.on:
            return None
        self.hat.told = True
        return dict(kind="your_hat", now="It is on your head.", what="It was there already when you woke.", delivery="No need to mention it.")

    def awake_after_all(self, now, scene):
        """Her voice would only say that it is glad, and a minute later she would fall asleep in the middle of a sentence."""
        if not self.hat.waited_for:
            self.up_since = now
        elif any(now - v.quiet > self.up_since and STAYS.search(v.words) for v in scene.voices):
            self.hat.waited_for = False

    def __call__(self, now, scene, partner):
        lines = [(now - v.quiet, v.words) for v in scene.voices if v.quiet < HANDS_S + 2.]
        self.spoke += [at for at, words in lines + [(now - o["ago"], o["words"]) for o in scene.own] if HAT.search(words)]
        if (news := self.hat.news(now)) and not self.hat.waited_for and now - self.hat.since < LATE_S:
            before = [at for at, what in self.changes if what == news]
            self.changes.append((now, news))
            since = self.hat.since
            kind = "taken" if news == "off" else "asked" if any(since - ASKED_S < at < since for at in self.spoke) else "unasked"
            self.woken = False
            self.due = now, "again" if before and now - before[-1] < AGAIN_S else kind
        if self.due is None and self.hat.on and self.hat.worn(now) and now - self.answered > ONCE_S and (kind := self._opinion(now, scene, lines)):
            self.due = now, kind
        if self.due is None or now - self.due[0] > LATE_S + 3.:
            self.due = None
            return None
        self.kind = self.due[1]
        return ACTS[self.kind](partner)

    def _opinion(self, now, scene, lines):
        """What people make of it, if they do."""
        put_on = next((at for at, what in reversed(self.changes) if what == "on"), None)
        for at, words in lines:
            if put_on is None or at < put_on or not (HAT.search(words) or at - put_on < LAUGHS_S):
                continue
            if MOCKS.search(words):
                return "mocked"
            if LIKES.search(words):
                return "liked"
        if put_on is not None and now - put_on < LAUGHS_S and any(s.what == "laughter" and s.ago < 1.5 for s in scene.sounds):
            return "mocked"
        return None

    def done(self, now):
        kind, self.due = self.kind, None
        if kind in ("liked", "mocked"):
            self.answered = now
            return None  # they have said something, and she answers that anyway
        words, speaks = TELLS[kind]
        now_is = "It is on your head now." if self.hat.on else "It is off your head."
        return dict(kind="your_hat", now=now_is, what=words, delivery=MANNERS if speaks else "No need to mention it."), speaks


def _act(skill, mood, intensity, tempo, note, about=True):
    return lambda partner: Reaction("start", skill, partner if about else "", None, mood, intensity, tempo, note=note)


ACTS = dict(
    asked=_act("perk_up", "proud", .8, .5, "wears a hat, and was asked"),
    unasked=_act("side_eye", "suspicious", 1., .2, "a hat, and nobody asked her"),
    liked=_act("wiggle", "delighted", .6, .4, "shows off the hat"),
    mocked=_act("droop", "sulky", .5, .3, "they laughed at the hat"),
    taken=_act("droop", "sad", .4, .2, "the hat is gone"),
    again=_act("ear_flick", "calm", .4, .4, "the hat again"),
)
# What the voice is told once the body has answered, and whether it may say something of its own accord.
TELLS = dict(
    asked=("Somebody has put a hat on you. They spoke of it first. You kept still for it, and now your ears are up.", True),
    unasked=("Somebody has put a hat on your head without a word. You kept still, and now you look at them sideways. You had not said yes.", True),
    taken=("Somebody has taken your hat away. You were not done with it.", True),
    again=("Somebody moves your hat on and off.", False),
)
