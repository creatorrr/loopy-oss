"""How Loopy feels, and the few things it has not forgotten. One small state, updated once per quick view.

The live controller and the label replay both run it over the same views and the same record of what the
body did, so both always feel the same. It says how things feel and never what to do: ``rules`` does that.

Valence (-1..1), arousal and exploration (0..1) are moved by what happens and drift back to the setting
Loopy is in. Ease (0..1) belongs to the company. Somebody new is met with reserve and becomes a friend
over about a minute of kindness (T1). A scolding hurts and heals by itself within half a minute (T5), and a lost game as long.
"""

from __future__ import annotations

import math
import re

from loopy.judgment.reaction import MUSICAL
from loopy.judgment.rules import EASE, SONG, SURE, Show, Then, leads_to

BACK_S = (20.0, 10.0, 15.0)  # valence, arousal and exploration need about this long to settle again
HURT_S, LEAST_HURT_S = 26.0, 5.0  # a sulk ends by itself, or sooner for a kind word or when they simply talk on, but not at once
HUFF_S = 8.0  # told to get lost, or after a curt goodbye of her own, she turns away for so long at the most
LEAST_LOST_S = 19.0  # and after a lost game it is played out to beyond the stolen glance, whatever they talk about
MELTS_S = 3.0  # but whoever turns to her with something nice, or wants something of her, has her back at once. A sharp word is felt for so long all the same
GRIEF_S = 18.0  # somebody's bad news is still in the room this long after they last spoke of it
RESERVE = 0.5  # share of the usual ease that somebody new starts with
WARM, WARM_S = 0.07, 0.003  # ease gained by one kind act, and by a second of quiet company
VOICE_S = 8.0  # an unseen voice counts as company this long
LANDS_S, FLOPS_S = 6.0, 3.2  # a laugh this soon is for the joke. Without one by then it has fallen flat
REPEAT_S = 20.0
CATCHING_S = 10.0  # somebody's mood is catching: Loopy goes with it by about two thirds in this time
BEFORE = dict(smarting=(10.0, 0.0), tender=(0.0, 10.0))  # what a scene opens with, by its setting: seconds of hurt, of somebody's sadness
KIND_COMPANY = frozenset({"wave", "laugh", "clap", "pet", "tilt_head", "dance", "ride"})
KIND_WORDS = frozenset({"praise", "good_news", "excited", "sorry", "hello", "play"})
TO_HER = frozenset({"praise", "sorry", "hello", "play", "ask", "call", "command", "pet", "wave"})  # what nobody should get a shoulder for. Whoever cheers or laughs may have won
SPOKEN = frozenset({"speech", "overlap", "quoted", "correction"})
CHILD = re.compile(r"\b(child|children|kid|kids|toddler|little one|(she|he)('s| is) (three|four|five|six|seven|eight|nine))\b", re.I)

# Where an event pulls valence, arousal and exploration (None: nowhere), and how much of the way at once.
MOVES = dict(
    wave=(0.7, 0.6, None, 0.25), laugh=(0.8, 0.7, None, 0.35), clap=(0.9, 0.8, None, 0.4), pet=(0.7, 0.25, None, 0.35), dance=(0.8, 0.8, None, 0.3), ride=(0.9, 0.85, None, 0.3),
    hello=(0.6, 0.6, None, 0.3), goodbye=(-0.1, 0.3, None, 0.25), sorry=(0.5, 0.3, None, 0.4), play=(0.8, 0.8, None, 0.4),
    praise=(0.6, 0.5, None, 0.25), good_news=(0.9, 0.85, None, 0.6), excited=(0.8, 0.85, None, 0.5), punchline=(0.8, 0.65, None, 0.35),
    music_start=(0.8, 0.7, None, 0.35), drop=(0.9, 0.95, None, 0.5), music_stop=(0.1, 0.3, None, 0.3),
    bang=(-0.2, 0.95, 0.7, 0.55), alarm=(-0.4, 0.8, None, 0.4), drop_object=(None, 0.8, 0.8, 0.35),
    odd_sound=(None, 0.55, 0.85, 0.25), take_object=(None, 0.55, 0.95, 0.35), show_object=(0.6, 0.6, 0.9, 0.4), arrive=(None, 0.6, 0.7, 0.25), whisper=(None, 0.3, 0.8, 0.3),
    leave=(-0.2, 0.3, None, 0.25), argue=(-0.3, 0.5, None, 0.2), tease=(0.1, 0.6, None, 0.2), command=(-0.2, 0.4, 0.3, 0.25),
    bad_news=(-0.7, 0.2, 0.2, 0.85), scold=(-0.8, 0.3, 0.2, 0.85),  # another person's sadness goes straight in (T15)
    copied=(0.9, 0.75, None, 0.4), landed=(0.9, 0.75, None, 0.4), flopped=(-0.2, 0.35, 0.3, 0.3), bored=(None, 0.25, 0.15, 0.25),
)


class Feelings:
    def __init__(self, persona: str, modes):
        self.home, self.mood, self.usual = tuple(modes), list(modes), EASE[persona]
        self.known, self.ease = {}, self.usual  # name -> how familiar they are. ``ease`` is with the least familiar one here
        self.t, self.began, self.lines, self.voice_at = 0.0, {}, {}, -math.inf
        self.hurt_until, self.grief_until = BEFORE.get(persona, (0.0, 0.0))
        self.hurt_at, self.hurt_by, self.grief_of = 0.0, None, ""
        self.least, self.lost = LEAST_HURT_S, False  # how long it hurts at least, and whether it is only for a lost game
        self.show, self.led, self.then = None, None, None
        self.child, self.copied, self.huff = False, None, False
        # For ``mood.Second``, if the feeling is on: whether that hurt is for a sharp word, when somebody's sadness began, and her mood before either
        self.scolded, self.grief_at, self.was, self.second = False, -math.inf, self.mood, None

    def update(self, t, modes, cues, here, *, names=None, acts=(), said="", company_mood=None, copied=None, huff=False):
        """``here`` holds the names of the people around, ``names`` the name behind each track id a cue may carry,
        ``acts`` what the body did, newest last, ``said`` any words that may tell who is here, and ``company_mood``
        how the nearest person seems (valence or None, energy). ``copied`` is when somebody last did as Loopy had just done, and ``huff``
        whether a sharp word told it to get lost."""
        gap, self.t, self.huff, names = t - self.t, t, huff, names or {}
        if tuple(modes) != self.home:  # System 2 has said how it feels now
            self.home = tuple(modes)
            self._pull((*self.home, 0.7))
        self._settle(gap, any(c.kind in SONG and c.ongoing for c in cues))
        if company_mood:  # liveliness is catching. Somebody who only sits there does not make it tired
            valence, energy = company_mood
            self._pull((valence, max(energy, self.mood[1]), None, 1 - math.exp(-gap / CATCHING_S)))
        fresh = [c for c in cues if c.sure >= 0.5 and self._new(c, names.get(c.about, c.about))]
        self._meet(gap, here, fresh, names, said)
        for c in fresh:
            self._happen(c, names.get(c.about, c.about))
        if copied != self.copied:  # nothing is better company than being followed
            self.copied = copied
            self._pull(MOVES["copied"])
        self._judge_show(fresh, acts)
        if self.second is not None:
            self.second(self)

    def _pull(self, move):
        *goals, share = move
        self.mood = [m if goal is None else m + share * (goal - m) for m, goal in zip(self.mood, goals, strict=True)]

    def _settle(self, gap, music):
        lift = (0.25, 0.2, 0.0) if music else (0.0, 0.0, 0.0)
        self.mood = [m + (1 - math.exp(-gap / slow)) * (min(1.0, home + up) - m) for m, home, up, slow in zip(self.mood, self.home, lift, BACK_S, strict=True)]

    def _new(self, c, who):
        """Whether this view is the first to show it. A line stays the same line when its speaker is found out later."""
        key, began = (c.kind, c.detail, "" if c.kind in SPOKEN else who), self.t - c.age
        before, self.began[key] = self.began.get(key, -math.inf), began
        return began > before + 0.5

    # Company

    def _meet(self, gap, here, fresh, names, said):
        for who in here:
            self.known.setdefault(who, self.ease)  # whoever only comes into view was here all along
            self.known[who] = min(0.95, self.known[who] + WARM_S * gap)
        for c in fresh:
            if c.kind == "voice_offscreen":
                self.known["speaker"] = min(self.known.get("speaker", 1.0), RESERVE * self.usual)
            elif c.kind == "arrive" and c.sure >= 0.7:
                who = names.get(c.about, c.about)
                self.known[who] = min(self.known.get(who, 1.0), RESERVE * self.usual)
        if any(c.about == "speaker" for c in fresh):
            self.voice_at = self.t
        if self.child or said and CHILD.search(said):  # children get the full show at once
            self.child = True
            self.known.update(dict.fromkeys(here, 0.95))
        present = [*here, *(["speaker"] if self.t - self.voice_at < VOICE_S and "speaker" in self.known else [])]
        self.ease = min((self.known[who] for who in present), default=self.ease)

    def _warm(self, who, by):
        for name in [who] if who in self.known else list(self.known):  # a laugh from nowhere is everybody's
            self.known[name] = min(0.95, max(0.05, self.known[name] + by))

    # Events

    def _happen(self, c, who):
        what, was = c.detail if c.kind in SPOKEN and c.detail else c.kind, self.mood
        if what in MOVES and c.kind != "own_speech":
            *goals, share = MOVES[what]
            self._pull((*goals, share * min(1.0, c.sure / SURE) / (1 + c.repeats)))
        if c.repeats > 1:  # the same again bores it
            self._pull(MOVES["bored"])
        lost = c.detail == "lost" and c.age < 1 and not (self.lost and self.hurt_until > self.t)  # once for a game, however often anybody says so
        huff = c.detail == "huff" and c.age < 1 and not self.hurt_until > self.t or what == "scold" and self.huff
        if what == "scold" or lost or huff:
            self.hurt_at, self.hurt_until, self.hurt_by, self.lost = self.t, self.t + (HUFF_S if huff else HURT_S), (c.about, c.bearing), lost
            self.scolded, self.was = not lost and not huff, was
            self.least = LEAST_LOST_S if self.lost else LEAST_HURT_S
            self._warm(who, 0.0 if self.lost else -0.12)
        elif what == "bad_news":
            self.grieves(who)
            self.was = was
        elif what == "laugh" and self.grief_until > self.t and c.sure < SURE - 0.1:  # sobs pass for laughter
            pass
        elif what in KIND_COMPANY | KIND_WORDS or what in ("ask", "call") and self.hurt_until > self.t:  # being spoken to nicely mends it too
            self._warm(who, WARM / (1 + c.repeats))
            self._gives_way(what, c.began)
            self._mends()
            if what in ("laugh", "good_news", "excited"):
                self.grief_until = min(self.grief_until, self.t)
        elif what in TO_HER and self.hurt_until > self.t and not self.scolded:  # an order right after a sharp word is no kindness
            self._gives_way(what, c.began)
            self._mends()

    def _gives_way(self, what, began):
        """Her head must not hang over a game while somebody turns to her with something nice or wants something of her.
        What they had begun to say before it hurt is not about that."""
        if what in TO_HER and began > self.hurt_at and (not self.scolded or what in KIND_WORDS):
            self.least = min(self.least, MELTS_S if self.scolded else 0.0)

    def grieves(self, who):
        self.grief_until, self.grief_of, self.grief_at = self.t + GRIEF_S, who, self.t

    def hurts(self, about, bearing):
        """A sharp word that only the quick decision has understood. By then the moment for a wince is over."""
        self.hurt_at, self.hurt_until, self.hurt_by, self.lost, self.scolded, self.least = self.t, self.t + HURT_S, (about, bearing), False, True, LEAST_HURT_S

    def _mends(self):
        self.hurt_until = min(self.hurt_until, max(self.t, self.hurt_at + self.least))

    def talked_to(self):
        """They go on talking to it as if nothing had been. Then it cannot have been so bad."""
        if self.hurt_by:
            self._mends()

    def still_sad(self, who):
        """They are still talking about it."""
        if self.grief_until > self.t and who == self.grief_of:
            self.grief_until = self.t + GRIEF_S

    def again(self, act, who, began) -> int:
        """How many times this person has said this kind of thing lately, before the line that began at ``began``."""
        lines = self.lines.setdefault((act, who), [])
        if not any(abs(b - began) < 0.3 for b in lines):
            lines.append(began)
        return sum(began - REPEAT_S < b < began - 0.3 for b in lines)

    def _judge_show(self, fresh, acts):
        """Its own joke or dance, and whether anybody liked it (T9)."""
        if any(c.kind == "own_speech" and c.detail == "punchline" for c in fresh):
            self.show = Show("joke", 0.0), self.t
        danced = next((a for a in reversed(acts) if a.skill in MUSICAL and a.over and a.end <= self.t < a.end + 0.5 and a.end - a.t > 3), None)
        if danced and not (self.show and self.show[0].what == "dance" and self.show[1] >= danced.end):
            self.show = Show("dance", 0.0), danced.end
        if self.show is None:
            return
        show, at = self.show
        if show.landed is None and self.t - at < LANDS_S and any(c.kind in ("laugh", "clap") or c.detail in KIND_WORDS for c in fresh):
            self._pull(MOVES["landed"])
            self.show = Show(show.what, 0.0, True), at
        elif show.landed is None and show.what == "joke" and self.t - at > FLOPS_S:
            self._pull(MOVES["flopped"])
            self.show = Show(show.what, 0.0, False), at

    # What the rules are told

    @property
    def back_to(self) -> str:
        """Whom to return to after any distraction."""
        return self.grief_of if self.grief_until > self.t else ""

    def facts(self) -> dict:
        """The fields of ``rules.Context`` that are feelings and memories."""
        show = Show(self.show[0].what, self.t - self.show[1], self.show[0].landed) if self.show and self.t - self.show[1] < 12 else None
        valence, arousal, exploration = self.mood
        return dict(valence=valence, arousal=arousal, exploration=exploration, ease=self.ease,
                    hurt=max(0.0, self.hurt_until - self.t), lost=self.lost, sorrow=max(0.0, self.grief_until - self.t), show=show)

    def follow(self, context, acts, free) -> Then | None:
        """The second beat still to come, if the last thing the body did leads to one. A stop or a request ends it."""
        last = acts[-1] if acts else None
        if not free:
            self.led, self.then = last, None
        elif last is not self.led:
            why = leads_to(last.skill, context) if last and not last.asked else ""
            self.led, self.then = last, why and Then(why) or None
        if self.then and self.t - last.t > self.then.lasts:
            self.then = None
        return Then(self.then.why, self.t - last.t, last.t) if self.then else None
