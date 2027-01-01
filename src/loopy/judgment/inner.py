"""What Loopy wants without saying it. In a pause a model that has seen the last minute is asked whether there is one wish. Mostly there is none.

    inner = Inner(thinker, "write")
    inner.step(t, spoke_at, quiet, minute)      quiet: whether nothing moves her and nobody has asked for anything. minute() gives what is put to the model, and the places in it
    inner.now(t)                                the last wish, for a minute. It is written into the one log, and nowhere else
    Inner(thinker, "look").look(t, facing)      where she would like to look now, once, and seldom

A wish is no fact: nothing is remembered because of it, and it never comes into her book. She doesn't speak of it by herself either. Asked what she is thinking, she can tell
the truth. Small movements are no wishes, since her body does those by itself.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from typing import NamedTuple

LOG = logging.getLogger("loopy.inner")
PAUSE_S, LONG_S = 6., 45.  # nobody has said anything for so long, and once more when it has become so long
APART_S = 20.  # nobody is asked more often than this
LASTS_S = 60.  # and then a wish is gone
LOOKS_S = 120.  # from one look of her own to the next
NEAR_DEG, FAR_DEG = 8., 60.  # what is no farther from where she looks than this she is looking at, and farther than that no wish turns her
NOTHING = "nothing"
VERBS = ("look", "think", "look_up", "memory", "say_later", "leave_be", NOTHING)

ABOUT = """You are the inner voice of Loopy, a small robot on a desk. She is dry, warm, curious, proud, a tiny bit of an asshole, and nobody's assistant.
You get her last minute: what was said, what her eyes and ears told her, how she feels, and what she has wished for lately. Just now it is quiet.
Is there something that she WANTS now, really, that she has not said and that nobody has asked for? It comes from something left open that minute: a thing shown too briefly, a question dropped, somebody who sounds
different from before, something that doesn't add up, a rematch owed, a face she would like to see just then, somebody who would rather be left alone.
Then to_myself is that wish as she would think it, in one sentence of at most 14 words: what she wants to do or find out, with the person or the thing in it, and with her in it. Dry, a little greedy or proud or fond, never cute. For the size of it, from other days:
"I want another look at that harp before I say anything more about it." "I'd like to see her face when he finds the walrus." "I want my rematch, and I want it to be about boats." "She's stopped drumming. I'll keep the joke." "I want to know what he whistles when he thinks I'm asleep."
A plain question that anybody would ask is too little. A comeback, a verdict or a joke about a word is none: those are things to say, and she has said enough. What any robot would want is none: to nod, dance, listen, help, learn, be nicer, apologise, or do what she was asked anyway.
What she has wished for lately is not wished for again, in no other words either. A noise that nobody minds is no reason, nor is an odd word: a machine has written them down, and some are wrong.
What her eyes and ears tell is sure. What people say may be a joke. If the two don't fit, she wonders, and believes her eyes. A wish settles nothing: it never says who somebody is or what is true, and it is never "I want to remember". No self-pity, no poetry.
She can look at somebody or something, think something over, look something up, look into her memory, ask or say something later, or leave somebody in peace. She has no arms and no wheels.
open: the thing left open in that minute, in at most 12 words, or empty.
much: how much she wants it. 0 not at all, 1 a passing thought, 2 she would like to, 3 it won't let her go. In most minutes it is 0 or 1.
verb: what she would do about it. where: only with look, the one of "places" where she would look."""
MUCH = 2  # less than this is no wish


def form(places):
    """How the answer has to look. She can only wish to look where there is something, so nobody has to guess where that is."""
    fields = dict(open=dict(type="string"), much=dict(type="integer", enum=[0, 1, 2, 3]), to_myself=dict(type="string"), verb=dict(type="string", enum=list(VERBS)), where=dict(type="string", enum=[*places, NOTHING]))
    return dict(type="object", additionalProperties=False, required=list(fields), properties=fields)


class Wish(NamedTuple):
    at: float
    words: str
    because: str
    verb: str
    where: str = ""
    much: int = MUCH


def read(answer, t, places=(), much=MUCH):
    """A ``Wish``, or None if she wants nothing or not enough."""
    words = " ".join(str(answer.get("to_myself", "")).split())
    verb, where = answer.get("verb"), answer.get("where")
    if not isinstance(answer.get("much"), int) or answer["much"] < much or not words or len(words) > 140 or verb not in VERBS or verb == NOTHING:
        return None
    return Wish(t, words, " ".join(str(answer.get("open", "")).split())[:120], verb, where if verb == "look" and where in places else "", answer["much"])


class Inner:
    def __init__(self, thinker, mode="write"):
        self.thinker, self.mode = thinker, mode
        self.heard = lambda at: True  # whether everybody who is here now was here then, too
        self.wake()

    def wake(self):
        self.wish, self.lately, self.places, self.asked, self.asked_at = None, deque(maxlen=4), {}, None, -math.inf
        self.t, self.rests, self.of = 0., (), ()  # and when that was said on which the wish rests, for the next one and for this one
        self.quiet_at, self.looked_at, self.counts = -math.inf, -math.inf, dict(wishes=0, looks=0)

    def step(self, t, spoke_at, quiet, minute, note=lambda words: None):
        """Take in what she has wished for, and ask if there is a pause. Once when it begins, and once more when it has become long."""
        for (_, at), _, answer, _ in self.thinker.answers():
            wish = read(answer, t, self.places)
            if wish is not None and t - at < LASTS_S:
                self.wish, self.of = wish, self.rests
                self.lately.append(wish.words)
                self.counts["wishes"] += 1
                note(f"wants, and has not said it: {wish.words}")
                LOG.info("She has a wish of her own at %.1f, to %s", t, wish.verb)
        self.t, self.quiet_at = t, t if quiet else self.quiet_at
        silent = t - spoke_at
        pause = spoke_at, silent > LONG_S
        if quiet and silent > PAUSE_S and pause != self.asked and t - self.asked_at > APART_S:
            state, places, *rests = minute()
            if state is not None and self.thinker.ask(("wish", t), "", state, form(places)):
                self.asked, self.asked_at, self.places, self.rests = pause, t, places, tuple(*rests)

    def now(self, t):
        """The wish that she still has. It may be about a surprise that somebody has told her of, so there is none while anybody is here who has not heard what it comes from."""
        return self.wish if self._fresh(t) and all(self.heard(at) for at in self.of) else None

    def _fresh(self, t):
        return self.wish is not None and t - self.wish.at < LASTS_S

    def look(self, t, facing):
        """(degrees to turn, her left positive, "up" or "down", or None, and the wish) if she would like to look somewhere now and may. She may only once for each wish."""
        wish = self.now(t)
        if self.mode != "look" or wish is None or not wish.where or t - self.quiet_at > .3 or t - self.looked_at < LOOKS_S:
            return None
        to = self.places.get(wish.where)
        self.wish = wish._replace(where="")
        if to is None or not isinstance(to, str) and abs(to - facing) < NEAR_DEG:
            return None  # she is looking there
        self.looked_at = t
        self.counts["looks"] += 1
        return to if isinstance(to, str) else max(-FAR_DEG, min(FAR_DEG, to)) - facing, wish

    def status(self):
        """With the words of the wish, as long as there is one. The recording of a visit has them from here, for whoever wants to say later which of them were her."""
        wish = self.wish if self._fresh(self.t) else None
        return dict(mode=self.mode, **self.counts, wish=wish and wish._asdict(), **self.thinker.status())
