"""The little noises that Loopy makes of her own accord to music: "woohoo" when a song comes crashing in, "ooh" when one begins that she
likes, "yay" with her bow. And whether she hums on when the song is over (``sound.hum``).

They are shouts of her own voice, recorded beforehand (``assets/sound/cheers``, an optional local collection,
omitted here), because the app can play those on the beat. The live voice
shouts just as well, but only two seconds after it is asked. There are few of them, never over anybody, and none at night or for a while
after somebody has asked for quiet.

    cheers.hears(event)                         every ``Seen`` of the ears
    cheers.told(now, line, text, ours)          every line that somebody says, as it grows
    cheers(now, beat, dances, bows, trick)      the noise for this moment, or None
    cheers.made(now, noise)                     if it was really played
    cheers.hums(now)                            whether she hums on now that a song is over
"""

from __future__ import annotations

import logging
import math
import random
import re
from collections import deque

from loopy.contracts.wall import wall

LOG = logging.getLogger("loopy.cheers")

# What suits which moment. The library may have less.
NOISES = dict(drop=("woohoo", "whoo", "whoa"), again=("ha", "whoo", "hey"), trick=("hey", "whoo", "yeah"), liked=("ooh", "mmm"),
              over=("yay", "phew", "woohoo", "tada"), won=("yay", "tada", "woohoo"))
ODDS = dict(drop=1., again=.7, trick=.6, liked=.6, over=.8, won=1.)
HUMS = .6  # how often she hums on after a song. Else she takes a bow
MOST, SMALL = 3, 2  # in one song, beside the one with her bow, and how many of these to a break of her own, or none would be left for a big moment
APART_S = 12.  # between two of them
MANY, LONG_S = 5, 180.  # and no more than so many in so long, whatever a game of stops and starts may offer
TIRES, TIRES_S = 12, 1200.  # whoever has music on for hours has fewer and fewer: as many as this in so long, and there would be none
SURE = .45  # a beat less sure than this may only be carried on, and the song may be over
LIKES = 100., 150.  # beats a minute: what she likes best is a groove, neither slow nor hectic
KNOWS = 6, 16  # beats that she has danced when she shows it
DANCED_S = 15.  # a song danced for less than this is not worth a cheer at its end
FROZE_S = 1., 10.  # as long as a freeze is, after which the music goes on
OVER_S = 6.  # a bow that comes later than this after the music has another reason
NEXT_S = 4.  # a silence so long ends a song (``watch.ENCORE_S``)
WAKES, SLEEPS = 8, 22  # o'clock
QUIET_S = 1800.  # for so long after somebody has asked for quiet
ANSWERS_S = 8.  # after the last word that somebody has said to her she may be about to answer, and nobody knows yet how sad it was
WON_S = 4.  # she waits for whoever says so to finish, but this long after it was said it is no answer any more

# All of these are looked for in one clause at a time, without what people put before and after it.
_CLAUSE = re.compile(r"[.!?,;:\u0964]+")
_AROUND = re.compile(r"^(?:(?:hey|loopy|please|okay|ok|yes|yeah|yay|wow|oh|ha|haha|and|so|but|now|alright|fine|damn|i think|i guess|looks like) )+|(?: (?:loopy|please|now))+$")
_QUIET = re.compile(r"(?<!don't )(?<!never )\b(?:(?:be|keep|stay)(?: (?:it|very|really|more|a (?:bit|little)))* (?:quiet\w*|silent|down)|quieter|quiet down|(?:not so|too) loud|less noise|"
                    r"(?:no|stop|enough|without|not now)(?: (?:the|with|making|doing|those|these|that|your|any|more|all))* (?:noises?|sounds|(?<=that )sound|woo ?hoos?|humming|whistling|shouting|yelling|cheering|singing)|"
                    r"(?:stop|quit|don't|do not|never)(?: you)?(?: ever)? (?:hum|whistle|shout|yell|cheer|sing|make (?:(?:any|that|those|so much) )?(?:noises?|sounds?))|"
                    r"lower your voice|tone it down|shh+|shush|shut up|chup|चुप|शांत|(?:baby|everybody|she|he)(?:'s| is) (?:asleep|sleeping)|i'm on (?:a|the) (?:call|phone))\b|^(?:quiet|silence|hush)$")
_LOUD = re.compile(r"\b(?:make (?:some )?noise|(?:you (?:can|may)|go ahead and) (?:be loud|cheer|shout|sing|hum|whistle|make noises?)|(?:hum|whistle|cheer|sing) (?:again|along|for (?:me|us)|something|a (?:tune|song)))\b")
_WON = re.compile(r"^(?:you(?:'ve| have)? (?:(?:totally|really|just) )?(?:(?:won|win)(?: again)?|did it|nailed it|got me|beat me)(?: (?:this|that) (?:time|one|round))?|loopy (?:wins|won)|(?:very )?well done|bravo|point for (?:you|loopy)|"
                  r"you're the (?:winner|champion|best dancer))$")  # as a whole, for "if you win" is no praise, and neither is "you won't"


def _clauses(text):
    return [_AROUND.sub("", c.strip()) for c in _CLAUSE.split(text.lower().replace("\u2019", "'"))]


class Cheers:
    def __init__(self, noises=None, seed=None, clock=wall):
        """``noises`` are the names there are, all of them by default. ``clock`` says what time of the day it is."""
        self.noises, self.rng, self.clock = noises, random.Random(seed), clock
        self.quiet_until, self.praised = -math.inf, -math.inf  # and when somebody said that she had won
        self.recent, self.times = deque(maxlen=4), deque(maxlen=TIRES)  # what the last ones were, and when
        self.spoken = -math.inf  # when somebody last said a word to her
        self.lines = {}  # what each line had in it the last time: words for quiet, for noise, and of praise
        self.tried, self.count, self.small = deque(maxlen=32), 0, 0  # the moments that she has thought about, how often she has cheered in this song, and how often that was to a break
        self.why = ""  # what the last one was for
        self.at = self.stopped = self.drop = -math.inf  # when she last danced, when the music last fell silent, and when it last came crashing in
        self.began, self.danced, self.before, self.beats = -math.inf, 0., 0., 0.  # since when the music has gone on, the seconds she has danced since, those before the last silence, and the beats

    @property
    def night(self):
        return not WAKES <= self.clock().hour < SLEEPS

    def hears(self, event):
        if event.kind == "music_stop":
            self.stopped = event.at

    def told(self, now, line, text, ours=True):
        """``ours`` is whether it may have been meant for Loopy. Quiet anybody may ask for."""
        self.spoken = now if ours and text.strip() else self.spoken
        clauses, was = _clauses(text), self.lines.get(line, (0, 0, 0))
        quiet = sum(bool(_QUIET.search(c)) for c in clauses)
        says = quiet, sum(bool(_LOUD.search(c)) for c in clauses) - quiet, sum(bool(_WON.match(c)) for c in clauses)
        self.lines = dict([*self.lines.items()][-15:]) | {line: says}
        if says[0] > was[0]:
            self.quiet_until = now + QUIET_S
            LOG.info("Somebody wants it quiet, so she makes no noises for %d minutes", QUIET_S / 60)
        elif says[1] > was[1]:
            self.quiet_until = -math.inf
        elif ours and says[2] > was[2]:
            self.praised = now
        elif says[2] < was[2]:  # "you won" has become "you won't"
            self.praised = -math.inf

    def __call__(self, now, beat, dances, *, free=True, bows=False, trick=None):
        """``dances`` is whether she dances to a beat that she hears, ``free`` whether nobody speaks and nothing sounds already, ``bows`` whether
        she takes her bow, and ``trick`` what she shows off with in this phrase, if she does."""
        if dances:
            self._dance(now, beat)
        why = self._reason(now, beat, dances, bows, trick) if free and (now - self.praised < WON_S or not self.answers(now)) else None
        ends = why in ("over", "won")  # these come once, when all is over
        if why is None or not self.may(now) or not ends and self.count >= MOST or why == "trick" and self.small >= SMALL:
            return None
        names = [n for n in NOISES[why] if self.noises is None or n in self.noises]
        if not names or self.rng.random() >= ODDS[why] * (1 if ends else 1 - self._lately(now, TIRES_S) / TIRES):
            return None
        self.why = why
        return self.rng.choice([n for n in names if n not in self.recent] or [n for n in names if n != self.recent[-1]] or names)

    def quiet(self, now):
        """Whether it is no time for noises at all."""
        return now < self.quiet_until or self.night

    def answers(self, now):
        """Whether she may be about to answer somebody."""
        return now - self.spoken < ANSWERS_S

    def may(self, now):
        return not (self._lately(now, LONG_S) >= MANY or self.times and now - self.times[-1] < APART_S or self.quiet(now))

    def _lately(self, now, seconds):
        return sum(now - t < seconds for t in self.times)

    def hums(self, now):
        """Whether she hums on after the song that has just ended, if she danced to it until then and nobody had stopped her."""
        return self.danced > DANCED_S and self.stopped - self.at < 3. and not self.quiet(now) and self._once("hums", self.stopped) and self.rng.random() < HUMS

    def _dance(self, now, beat):
        if self.began <= self.stopped < now - .5 or self.at == -math.inf:  # it begins, or goes on after a silence
            self.count, self.small = (0, 0) if now - self.stopped > NEXT_S else (self.count, self.small)
            self.began, self.before, self.danced, self.beats = now, self.danced, 0., 0.
        gone = min(.5, now - self.at)
        self.at, self.danced, self.beats = now, self.danced + gone, self.beats + gone / beat.period

    def _once(self, *moment):
        """Each is thought about once, whatever comes of it."""
        if moment in self.tried:
            return False
        self.tried.append(moment)
        return True

    def _reason(self, now, beat, dances, bows, trick):
        if now - self.praised < WON_S:
            self.praised = -math.inf
            return "won"
        if bows and self.danced > DANCED_S and now - self.stopped < OVER_S and self._once("over", self.stopped):
            return "over"
        if not dances or beat.sure < SURE:
            return None
        if beat.drop > self.drop:
            new, self.drop = now - beat.drop < 2 and self.beats > 1, beat.drop
            if new:
                return "drop"
        if FROZE_S[0] < self.began - self.stopped < FROZE_S[1] and self.beats > 4 and self.before > DANCED_S / 2 and self._once("again", self.stopped):
            return "again"
        if KNOWS[0] <= self.beats < KNOWS[1] and LIKES[0] <= 60 / beat.period <= LIKES[1] and self._once("liked", self.began):
            return "liked"
        return "trick" if trick is not None and self._once("trick", trick) else None

    def made(self, now, noise):
        self.times.append(now)
        self.recent.append(noise)
        self.count, self.small = self.count + 1, self.small + (self.why == "trick")


def on_the_beat(beat, soonest):
    """The first beat that is not before ``soonest``."""
    return beat.at + beat.period * max(0, math.ceil((soonest - beat.at) / beat.period - 1e-6))
