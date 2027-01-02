"""What somebody has asked her to watch, with ``--keeps-looking on``: "look at the lighthouse", "what a view", "keep looking at the kite".

    Watch       she goes on looking there, alive, until somebody releases her. A thing is where Robotics ER and the tracker last had it
    Changes     whether anything changes in what she looks at
    watch_this, look_away, about_it, shows_it    what the words that come one by one say of it
    asks_of_it  whether what somebody says to her by name is about that, or calls her away from it

The tracker may lose a thing that stands where it stood, and the camera may be silent for two seconds. Neither is a reason to turn away from what somebody
is showing her. A ``StreamBody`` plays a ``Watch`` as it plays a ``Stay``, so every stop, hold and newer request ends it on the next tick.
"""

from __future__ import annotations

import math
import random
import re

import numpy as np

from loopy.motion.look_around import Rest, Stay

# "Look at the lighthouse", but not "look at me", "look at your left" or "look at what she is doing", which ask for no lasting look at anything.
_WATCH = re.compile(r"\b(?:keep (?:on )?(?:looking|watching)|keep your eyes on|(?:don't|do not) (?:look|turn) away|(?:the|your|my|a) (?:\w+ )?view\b|out (?:of )?(?:the|that|this) window|look outside|"
                    r"(?:look(?: over| out| closely)?|have a look|take a look) at (?:the|this|that|these|those|it|my|our)\b|watch (?:this|that|the|it|these|those)\b)", re.I)
_AWAY = re.compile(r"\b(?:look (?:back )?(?:at|to) me|look (?:over )?here(?! at\b)|you (?:can|may) (?:look away|stop (?:looking|watching)|turn away)|look away|stop (?:looking|watching|staring)|"
                   r"(?:don't|do not) (?:have|need) to (?:look|watch|keep (?:looking|watching)))\b", re.I)
# What before these words makes no wish of them: "don't look at that", "I look at the clock", and "when you look at me", which is told and not asked.
_NOT = re.compile(r"(?:n't|n’t|\bnot|\bnever|\bshe|\bhe|\bthey|\bi)(?: ever| just)?\s*$", re.I)
_TOLD = re.compile(r"(?:\bwhen(?:ever)? you|\bif you|\bdid you|\bdo you|\bwhy \w+ you|\byou always|\bbefore you|\buntil i say)(?: ever| just)?\s*$", re.I)
# Whoever uses one of these still speaks of what is there, or may.
_ABOUT = re.compile(r"\b(?:look\w*|see|saw|seen|seeing|watch\w*|view|picture|screen|window|it|its|it's|that|that's|this|these|those|there|one|ones|number|which|colou?rs?|think|like|prefer|pretty|beautiful)\b", re.I)
# And whoever shows her something says one of these before long, but seldom in a talk of other things, in which "it", "that" and "think" are everywhere.
_SHOWS = re.compile(r"\b(?:look(?:s|ing)? at|this|these|those|which|number|another|next one|picture|photo|screen|view|watch(?:ing)?|colou?rs?|pretty|beautiful)\b|(?<!\S)(?:ये|यह|इस|इसे|इसको|इसका|देखो|देख|रंग|नंबर)(?!\S)", re.I)
# What somebody says to her by name while she watches is a question about that, or else they want her: "Loopy, do you know what it takes to be a walrus?"
_ASKS = re.compile(r"\b(?:(?<!\bi )(?<!\byou )look(?:s|ing)? (?:at )?(?:the|this|that|these|those|it|there|like)|see (?:it|this|that|the|them|there|any\w*)|watch\w*|view|picture|photo|screen|window|which|number|colou?rs?|prefer|pretty|beautiful|"
                   r"(?:think|like|love|want|about|of) (?:it|this|that|these|those|them)|what(?:'s| is| are| about) (?:it|this|that|these|those|there)|you think$)\b|(?<!\S)(?:ये|यह|इस|देखो|रंग|नंबर)(?!\S)", re.I)


def _fresh(what, text, new):
    """The places in ``text`` that end in its ``new`` last words, so that a line that grows counts only once."""
    return [m for m in what.finditer(text.replace("’", "'")) if m.end() > len(text) - len(new)]


def watch_this(text, new):
    return any(not _NOT.search(text[:m.start()]) for m in _fresh(_WATCH, text, new))


def look_away(text, new):
    """Whether these words release her eyes."""
    return any(not _NOT.search(text[:m.start()]) and not _TOLD.search(text[:m.start()]) for m in _fresh(_AWAY, text, new))


def about_it(text, thing=""):
    """Whether somebody still speaks of what she looks at, a thing of that name for one."""
    return bool(_ABOUT.search(text)) or _names(text, thing)


def _names(text, thing):
    return bool({w for w in re.findall(r"\w+", thing.casefold()) if len(w) > 2} & set(re.findall(r"\w+", text.casefold())))


def shows_it(text, new, thing=""):
    """Whether its newest words show her something, or speak of the thing by its name."""
    return bool(_fresh(_SHOWS, text, new)) or _names(new, thing)


def asks_of_it(text, thing=""):
    return bool(_ASKS.search(text)) or _names(text, thing)


class Watch(Stay):
    """She goes on looking there. ``kind`` is a "thing", which may move, a "view", or only a "way", from which she comes back by herself as from a ``Stay``."""

    LASTS_S = dict(way=Stay.QUIET_S, thing=(55., 70.), view=(110., 140.))  # without a word or a change. Whoever shows her a view may say nothing for more than a minute
    PAUSE_S, OF_IT_S, MOST_S = 1.2, 8., 30.  # she turns back in no sentence of her own, nor so soon after anybody has spoken of what is there, but at last after so much more
    GLANCE_S, SELDOM_S, GLANCE_DPS, ASIDE_DEG = (.8, 1.3), (14., 26.), 45., 15.  # whoever begins to speak may get a glance, so long, this seldom, if they are so far aside
    FAR_DEG, NEAR_DEG, STANDS_S = 7., 2., 1.2  # a thing that is this far from its place has moved, and it stands again when it keeps within the second for so long
    ELSE_S = dict(way=math.inf, thing=20., view=45.)  # when people, she included, have spoken for so long without a word that shows her anything, the talk has gone on without it
    WORTH_S = 15.  # each word that does is worth so much of that
    BIDDEN_S = 30.  # and so much more after "keep looking"
    MOVES_ON_S = 60.  # something changes in nearly every picture of a room in which somebody sits, so that keeps her there only for so much longer in silence
    LONGEST_S = 300.  # and whatever goes on there, nobody wants her to look past them for longer, unless they say it again
    SONG_S = 15.  # she would dance to a song, so it calls her away when nobody has shown her anything for so long since it began
    AGAIN_S = 30.  # she asks Robotics ER about a thing that is lost at once, and then ever more seldom, down to this

    def __init__(self, yaw, pitch, near, quiet, silent, *, kind, until=math.inf, thing="", request=None, seed=None):
        """``silent(now)`` is for how long she has not spoken herself, and ``until`` when a plain "way" is over if nobody speaks of it."""
        super().__init__(yaw, pitch, near, quiet, until=until, request=request, seed=seed)
        self.rng, self.near, self.silent = random.Random(seed), near, silent
        self.place, self.thing = (yaw, pitch), thing
        self.beside, self.side, self.linger = False, self.rng.choice((-1., 1.)), self.rng.uniform(*self.LINGER_S)
        self.of_it = self.changed = self.moved = -math.inf  # when anybody last spoke of it, when anything changed there, and when the thing last moved
        self.glances, self.back_at, self.talks, self.hushed = -math.inf, -math.inf, False, -math.inf  # when she may glance at somebody again, when she is back, whether they speak, and since when not
        self.elsewhere, self.shown, self.sung, self.ticked = 0., -math.inf, math.inf, math.inf  # for how long they have spoken of other things, when somebody last showed her something, since when a song plays, and the last tick
        self.bidden = -math.inf  # when somebody last said that she is to look there
        self.asks, self.ask_at = 0, -math.inf  # how often ER has been asked in vain, and when it may be again
        self.last(kind)
        self.plan.steps = (self._rest(yaw, pitch),)

    def last(self, kind):
        self.kind, self.quiet_s = kind, self.rng.uniform(*self.LASTS_S[kind])

    @property
    def lasting(self):
        return self.kind != "way"

    def _rest(self, yaw, pitch, speed="slow"):
        return Rest(*self.near(yaw, pitch), tuple(self.rng.uniform(*r) for r in self.LEAN), speed)

    def _over(self, now):
        """Why she turns back now, or ""."""
        quiet = min(now - self.began, self.quiet(now))
        if min(quiet, max(now - self.changed, quiet - self.MOVES_ON_S)) > self.quiet_s:
            return "you had looked there for a while and nobody said any more"
        if self.elsewhere > self.ELSE_S[self.kind] and self.silent(now) > self.PAUSE_S:
            return "they had gone on to speak of something else"
        if self.lasting and now - max(self.began, self.bidden) > self.LONGEST_S and self.silent(now) > self.PAUSE_S:
            return "you had looked there for a very long time"
        if self.lasting and now - max(self.sung, self.shown) > self.SONG_S and self.silent(now) > self.PAUSE_S:
            return "there was music"
        if not self.lasting and now >= self.until and self.silent(now) > self.PAUSE_S and (now - self.of_it > self.OF_IT_S or now >= self.until + self.MOST_S):
            return "you had looked there for as long as you do when somebody asks"
        return ""

    def advance(self, now, seen=()):
        """The Cue as it is now, or None once it is over. There is one step, which is another one from time to time."""
        if self.began is None:
            self.began = self.since = now
            self.glances = now + self.rng.uniform(*self.SELDOM_S) / 2
        if self.outcome is None and (why := self._over(now)):
            self.outcome, self.why = "finished", why
        elif self.outcome is None and now - self.since > self.linger:
            (yaw, pitch), back, self.beside = self.place, now < self.back_at, not self.beside
            if self.beside:
                aside, up = (self.rng.uniform(*r) for r in self.ABOUT)
                yaw, pitch, self.side = yaw + self.side * aside, pitch + self.rng.choice((-1., 1.)) * up, -self.side if self.rng.random() < .7 else self.side
            self._go(now, self._rest(yaw, pitch, "normal" if back else "slow"), self.rng.uniform(*(self.ABOUT_S if self.beside else self.LINGER_S)))
        return self.cue

    def _go(self, now, step, linger):
        self.plan.steps, self.since, self.linger = (step,), now, linger

    def waits(self, now):
        """All of her rests for a moment, to feel whether she stands. She looks about again when that is over."""
        self.linger = max(self.linger, now - self.since + .3)

    def hears(self, now, talks, where, comes=False):
        """Whether somebody ``talks`` now, and ``where`` they are, or None. Whoever begins gets a glance now and then, as does somebody who ``comes`` into view, and she
        goes back to what they show her."""
        begins, self.talks = comes or talks and not self.talks and now - self.hushed > self.PAUSE_S, talks
        self.hushed = now if talks else self.hushed
        if begins and where is not None and now >= self.glances and now - self.moved > 3. and abs(where[0] - self.place[0]) > self.ASIDE_DEG:
            step, seconds = self._rest(*where, "normal"), self.rng.uniform(*self.GLANCE_S)
            way = abs(step.yaw - self.plan.steps[0].yaw) / self.GLANCE_DPS
            self._go(now, step, way + seconds)
            self.beside, self.back_at, self.glances = True, now + 2 * way + seconds + 1., now + self.rng.uniform(*self.SELDOM_S)

    def spoken(self, now, aside, music):
        """On every tick: whether anybody speaks ``aside`` from it, she included, and whether a song plays."""
        self.elsewhere, self.ticked = self.elsewhere + aside * min(.1, max(0., now - self.ticked)), now
        self.sung = min(self.sung, now) if music else math.inf

    def is_shown(self, now, keep=False):
        """Somebody still shows it to her, or has said that she is to ``keep`` looking."""
        self.bidden = now if keep else self.bidden
        self.shown, self.elsewhere = now, -self.BIDDEN_S if keep else min(self.elsewhere, max(0., self.elsewhere - self.WORTH_S))

    def moves(self, now):
        return now - self.moved < self.STANDS_S

    def stands(self, now, yaw, pitch):
        """The tracker has the thing there now. Whether it stands about where she looks, or else the writer has to go after it."""
        if now < self.back_at:  # with her head on its way the tracker is wrong by some degrees
            return True
        off = max(abs(yaw - self.place[0]), abs(pitch - self.place[1]))
        if off > (self.NEAR_DEG if self.moves(now) else self.FAR_DEG):
            self.place, self.moved, self.changed = (yaw, pitch), now, now
            self.linger, self.beside = 0., True  # and when it stands again she looks at the very place first
        elif off > self.NEAR_DEG:
            self.place = tuple(old + .004 * (new - old) for old, new in zip(self.place, (yaw, pitch), strict=True))  # a tick's share: it was not quite where she thought
        return not self.moves(now)

    def asked(self, now):
        """ER is asked about it now."""
        self.ask_at, self.asks = now + min(self.AGAIN_S, 2. * 2 ** self.asks), self.asks + 1


class Changes:
    """Compares one small picture with the one before, after undoing the head's own turn. A room that stands still has no more than its noise."""

    WIDE, HIGH, SEES = 64, 36, (73., 41.)  # pixels, and the degrees that they show
    LEVELS, CELLS = 14., 3  # so much darker or brighter, in so many of the 98 cells. Somebody is nearly always in view, so that happens in many of the
    # seconds in which she looks aside. So this may keep her there for a while, and decides nothing else

    def __init__(self):
        self.was = self.at = None

    def __call__(self, picture, yaw, pitch):
        import cv2

        small, was, at = cv2.resize(picture, (self.WIDE, self.HIGH), interpolation=cv2.INTER_AREA).mean(2).astype(np.float32), self.was, self.at
        self.was, self.at = small, (yaw, pitch)
        if was is None or max(abs(yaw - at[0]), abs(pitch - at[1])) > 8.:
            return False
        right, down = (yaw - at[0]) * self.WIDE / self.SEES[0], (at[1] - pitch) * self.HIGH / self.SEES[1]  # what stood in the middle is there now
        off = small - cv2.warpAffine(was, np.float32([[1, 0, right], [0, 1, down]]), (self.WIDE, self.HIGH), borderMode=cv2.BORDER_REPLICATE)
        cells = off[4:-4, 4:-4].reshape(7, 4, 14, 4).mean((1, 3))
        return int((abs(cells - np.median(cells)) > self.LEVELS).sum()) >= self.CELLS
