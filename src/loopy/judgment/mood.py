"""How Loopy feels, because of what, and of whom. The quick decision says what each line does to her, and it fades by itself.

    mood = Mood()
    mood.touch(t, key, probabilities, strong, "Ada")    what the answers to ``QUESTIONS`` say about one line, or about something that no line tells
    felt = mood.at(t)                                   pleased -1 to 1, stirred 0 to 1, because, whom, and a word for it
    second = Second(mood)                               for ``feel.Feelings``: puts a wrong hurt or sorrow of the rules right, and picks among the moods that they have
    kept = Kept(add, learn, who)                        a moment of her life for each time that the feeling clearly leaves its rest

A rated scale of how pleased she is said next to nothing: a plain insult got the middle of it. What a line is to her, one of ten
things, is told apart well. So that is what is asked, and how much each is worth to her is written here.

Nothing here moves her, and nothing here makes a movement larger or smaller.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from typing import NamedTuple

LOG = logging.getLogger("loopy.mood")
CAUSES = {
    "nothing": "nothing in particular: an ordinary question, order, remark or answer, or something that is not about her",
    "kind_to_her": "somebody is kind to her: praise, thanks, an apology, a welcome, affection",
    "in_fun": "somebody teases her, jokes or laughs with her, plays or dances with her, also rudely if it is in fun",
    "mean_to_her": "somebody is mean to her and means it, despises her or sends her away in earnest",
    "she_failed": "she has lost a game, was wrong, or her joke fell flat",
    "she_won": "she has won a game, was right, or made them laugh",
    "their_sorrow": "somebody here is sad, hurt or has bad news of their own",
    "their_joy": "somebody here has good news or is very happy",
    "music": "music that she likes",
    "alone": "nobody is there, or nobody heeds her",
}
# That she is thick-skinned and likes to be teased is not said, because then an insult was taken for fun
QUESTIONS = {
    "because": dict(type="choice", instructions="What about the last line touches Loopy's mood most?", criteria=CAUSES),
    "strong": dict(type="score", instructions="How strongly does the last line touch Loopy's mood?", criteria=("not at all", "a little", "clearly", "very much")),
}
AFTER = {k: dict(q, instructions=q["instructions"].replace("the last line", 'what has just happened ("happened")')) for k, q in QUESTIONS.items()}  # when no line tells of it

WORTH = dict(kind_to_her=(.8, .2), in_fun=(.7, .4), mean_to_her=(-1., .5), she_failed=(-.45, .2), she_won=(.8, .5), their_sorrow=(-.3, -.1), their_joy=(.9, .6), music=(.6, .5),
             alone=(-.3, -.15), fright=(-.2, .7))  # how pleased it makes her, and how much more or less stirred than she is at rest. The last one the ears know by themselves
REST = .3  # how stirred she is when nothing is the matter
FADES_S = dict.fromkeys(WORTH, 25.) | dict(their_sorrow=90., fright=6.)  # nobody is all right again a minute after she has heard of a death
CLEARLY = 1.6  # as strong as this, on the scale of 0 to 3, a touch counts in full
HURT, SORRY, PUT_OUT, GLAD = .6, .4, -.15, .3  # so much of a cause, or so pleased, is that mood
STAYS = .6  # of somebody's sorrow, when they say thank you or laugh through it. She is not delighted with whoever has just told her of a death
SOFTENS, SOOTHED = .35, .5  # to somebody who is as hurt as this, a kind word is worth so much. Then she is no longer hurt, and not yet glad
LEAST = .15  # less of a cause than this is none
WHY = dict(kind_to_her="{who} was kind to {her}", in_fun="{who} was having fun with {her}", mean_to_her="{who} was mean to {her} and meant it", she_failed="{she} lost, or got something wrong",
           she_won="{she} won, or got something right", their_sorrow="something sad has happened to {who}", their_joy="{who} had good news", music="there was music", alone="nobody was there for {her}", fright="something banged")
THEIRS = frozenset({"their_sorrow", "their_joy"})  # somebody's own news, which is theirs to tell. That Ada was mean to her she may tell anybody
OF_WORD = {"tender": "their_sorrow", "hurt": "mean_to_her", "startled": "fright"}


def loudspeaker(line):
    """Whether nobody in the room has said it, as far as her ears can tell. "Silence, you bucket of bolts" out of a television is the same words."""
    return line.nobody or line.loud


def strength(answers):
    """The mean of the scale of ``strong``, 0 to 3."""
    return sum(int(k) * p for k, p in answers["strong"]["probabilities"].items())


class Felt(NamedTuple):
    pleased: float
    stirred: float
    because: str  # one of ``WORTH``, or ""
    whom: str
    word: str  # fine, glad, put out, hurt, tender or startled

    def why(self, me=False):
        """In words. ``me`` is how she says it herself."""
        return WHY[self.because].format(who=self.whom or "somebody", her="me" if me else "her", she="I" if me else "she") if self.because else ""

    def __str__(self):
        return f"feels {self.word}" + (f", because {self.why()}" if self.because and self.word != "fine" else "")


class Mood:
    """Every cause with how much of it there still is. A new touch takes the place of the old ones by as much as it counts, and an ordinary line of nothing."""

    carried = False  # whether somebody has her in their hands. Then nobody can tell her that she is alone

    def __init__(self):
        self.wake()

    def wake(self):
        self.t, self.much, self.whom, self.sore, self.before = 0., dict.fromkeys(WORTH, 0.), {}, (0., 0.), (None, None, None, None, None)
        self.when = {}  # {cause: when that was}

    def _faded(self, t):
        return {c: 0. if self.carried and c == "alone" else a * math.exp(-max(0., t - self.t) / FADES_S[c]) for c, a in self.much.items()}

    def touch(self, t, key, chances, strong=3., whom="", when=None):
        """``key`` is the line's: when that has grown it counts once, as it is now. ``when`` it was said, if that was before ``t``."""
        if key is not None and self.before[0] == key:
            _, self.much, self.whom, self.sore, self.when = self.before
        self.before = key, self.much, self.whom, self.sore, self.when
        self.much, self.whom, self.when, self.t = self._faded(t), dict(self.whom), dict(self.when), t
        size = min(1., strong / CLEARLY)
        chances = {c: p for c, p in chances.items() if c != "alone"} if self.carried else chances
        new = {c: size * chances.get(c, 0.) for c in WORTH}
        sore = self.sore[0] * math.exp(-max(0., t - self.sore[1]) / FADES_S["mean_to_her"])  # which one kind word does not wipe out
        if sore > SOFTENS:
            new["kind_to_her"] *= SOOTHED
        self.sore = max(sore, new["mean_to_her"]), t
        takes = {c: size * p for c, p in chances.items() if c not in ("nothing", "fright")}  # a bang makes her forget nothing
        left = 1 - min(1., sum(takes.values()))
        grief = 1 - min(1., sum(p * (1 if c in ("their_sorrow", "their_joy") else 1 - STAYS) for c, p in takes.items()))  # only good news ends a sorrow at once
        for c in ("kind_to_her", "in_fun", "she_won", "music"):
            new[c] *= 1 - grief * self.much["their_sorrow"]
        for c in WORTH:
            stays = grief if c == "their_sorrow" else left
            if new[c] > stays * self.much[c]:
                self.whom[c], self.when[c] = whom, t if when is None else when
            self.much[c] = stays * self.much[c] + new[c]

    def at(self, t):
        much = self._faded(t)
        pleased, stirred = (sum(a * WORTH[c][i] for c, a in much.items()) for i in (0, 1))
        word = ("startled" if much["fright"] > .5 else "tender" if much["their_sorrow"] > SORRY else "hurt" if much["mean_to_her"] > HURT else "put out" if pleased < PUT_OUT
                else "glad" if pleased > GLAD else "fine")
        because = OF_WORD.get(word) or max(much, key=lambda c: much[c] * (abs(WORTH[c][0]) + .1))
        because = because if much[because] > LEAST else ""
        return Felt(round(max(-1., min(1., pleased)), 2), round(max(0., min(1., REST + stirred)), 2), because, self.whom.get(because, ""), word)


# With the rules of today. They know a sharp word sooner, by the reader of lines, and the quick decision knows better what was meant by it.

MEANT, HARMLESS = .7, .35  # so likely it was, or was not, for a mood of the rules to begin or to end
CROSS, OTHERS = .5, .6  # nor does a hurt end while they are likely to be cross with her, or a sorrow while they sound sad. How it sounds counts only if it is not so likely for others
SAME_S = .2  # the reader of lines and the quick decision were asked about the same words, if the one was so shortly before the other
FOR_IT_S = 4.  # a mood of the rules belongs to a line that began so long before it at the most, or so long before that line's end
LOW = frozenset({"hurt", "put out", "tender"})
JOLLY = frozenset({"delighted", "playful"})
PLAIN = frozenset({"calm", "curious"})


class Second:
    """A second opinion for ``feel.Feelings``, while the feeling is on. It ends a hurt or a sorrow that was none, begins one that the rules have missed, and has a word in how she
    holds herself. Being told to get lost and a lost game stay as they are: a huff and a sulk belong to her then, also in fun."""

    def __init__(self, mood):
        self.mood, self.lines, self.ended, self.counts = mood, {}, {}, dict(ended=0, begun=0)

    def judged(self, line, answers, asked, whole=True):
        """What one ``meant.Line`` does to her, as soon as that is known, and ``asked`` is when it was put to the decision. Half a line may end a mood that the rules have
        from these very words, and begins none."""
        because, tone, whom = (answers[k]["probabilities"] for k in ("because", "tone", "for_whom"))
        heard = whom["others"] < OTHERS
        mean, sorrow = because["mean_to_her"], because["their_sorrow"]
        begins = whole and strength(answers) > CLEARLY and not loudspeaker(line)
        news = asked, max(mean / HARMLESS, heard * tone["scolding"] / CROSS), max(mean, sorrow, heard * tone["sad"]) / HARMLESS
        said = self.lines[line.began][0] if line.began in self.lines else []
        self.lines = {k: v for k, v in self.lines.items() if line.began - k < 60} | {line.began: (
            [*said[-7:], news], line.ended, begins and mean > MEANT and whom["others"] < .5, begins and sorrow > MEANT, line.who or "speaker", line.bearing)}

    def __call__(self, feel):
        """After the rules have felt what they feel."""
        for began, (said, ended, hurts, grieves, about, bearing) in self.lines.items():
            if feel.t - ended > 2 * FOR_IT_S:
                continue

            def wrong(what, at, until, n, began=began, ended=ended, said=said):  # and every answer about these words has to say so, since they differ from one to the next
                heard = [row[n] for row in said if row[0] > at - SAME_S]
                if until > feel.t and began - .5 < at < ended + FOR_IT_S and heard and max(heard) < 1:
                    self.ended[what], feel.mood = at, list(feel.was)
                    self._count("ended", what)
                    return True

            def missed(what, at, until, began=began, ended=ended):  # not once more when it has faded, but if half of the line had ended it
                if until <= feel.t and (not began - .5 < at < ended + FOR_IT_S or self.ended.get(what) == at):
                    self._count("begun", what)
                    return True
            if feel.scolded and wrong("hurt", feel.hurt_at, feel.hurt_until, 1):
                feel.hurt_until = feel.t
            elif hurts and missed("hurt", feel.hurt_at, feel.hurt_until):
                feel.hurts(about, bearing)
            if wrong("sorrow", feel.grief_at, feel.grief_until, 2):
                feel.grief_until = feel.t
            elif grieves and missed("sorrow", feel.grief_at, feel.grief_until):
                feel.grieves(about)

    def _count(self, what, mood):
        self.counts[what] += 1
        LOG.info("The feeling has %s a %s of the rules", what, mood)

    def carriage(self, t, theirs):
        """How she holds herself while she does nothing. Fright, sleep, shyness and somebody's eyes stay the rules' business, and so does good cheer that nothing speaks against."""
        word = self.mood.at(t).word
        return ("delighted", .7) if word == "glad" and theirs[0] in PLAIN else ("calm", 1.) if word in LOW and theirs[0] in JOLLY else theirs  # as ``rules.carriage`` has them


# What stays of it

BEGINS, ENDS, MORE = .38, .15, .03  # so far from its rest the feeling is worth a moment, and so near it that is over. After each one it takes so much more to be another
FILLS_S = 60.  # so often she looks for moments that others have written down, such as those with a picture
GOES_ON_S = 20.  # and brought up to date so often while it lasts, since nobody says when Play ends or the power goes
SETTLED_S, MOST = 4., 12  # a moment is written down when it is so old, and there are no more than this in one day of hers


class Kept:
    """A moment of her life for each time that the feeling clearly leaves its rest. ``add`` and ``learn`` are those of ``book.moment.Moments``, and ``later`` takes work for the
    disk, which is done in its order. ``around()`` gives (names, whether anybody else is there, who may hear it), and ``ahead()`` the wall clock less the clock of ``step``.
    It writes how it felt and why. What happened is written by whoever knows that, while she sleeps."""

    def __init__(self, add, learn, later, around, ahead, bare=None):
        """``bare(since)`` lists (name, when it began) of the moments that somebody else has added since then, without how it felt."""
        self.add, self.learn, self.later, self.around, self.ahead, self.bare = add, learn, later, around, ahead, bare
        self.one, self.count, self.wall, self.film, self.filled = None, 0, 0., deque(maxlen=200), 0.

    def wake(self):
        """A new day. Whatever was still going on ended with the last one."""
        self._over()
        self.count = 0

    @staticmethod
    def far(felt):
        """How far the feeling is from its rest, 0 to 1. Somebody's sorrow counts as much as a hurt, though it is not her own."""
        return min(1., max(abs(felt.pleased), .8 * (felt.word == "tender")) + .2 * abs(felt.stirred - REST))

    def step(self, t, felt):
        far, self.wall = self.far(felt), t + self.ahead()
        if not self.film or self.wall - self.film[-1][0] > 1.:
            self.film.append((self.wall, felt))
        if self.bare is not None and self.wall - self.filled > FILLS_S:
            self.filled = self.wall
            self.later(lambda film=tuple(self.film): self._fill(film))
        if self.one is not None and (far < ENDS or self.one["felt"].pleased * felt.pleased < 0 and far > ENDS + .1 and felt.because != self.one["felt"].because):  # it is over, or has turned into its opposite
            self._over()
        if self.one is None:
            if far < BEGINS + MORE * self.count or not felt.because or self.count >= MOST:
                return
            who, strangers, hear = self.around()
            self.one, self.count = dict(began=self.wall, far=0., felt=felt, about=dict(who=who, strangers=strangers, hear=hear), id=None, written=0.), self.count + 1
        if far > self.one["far"]:
            self.one.update(far=far, felt=felt)
        if self.wall - self.one["written"] > GOES_ON_S if self.one["written"] else self.wall - self.one["began"] > SETTLED_S:
            self._write()

    def _fill(self, film):
        for ident, began in self.bare(film[0][0]):
            at, felt = min(film, key=lambda row: abs(row[0] - began))
            if abs(at - began) < 2.:
                self.learn(ident, pleased=felt.pleased, stirred=felt.stirred, because=felt.why(me=True))

    def _over(self):
        if self.one is not None:
            self._write()
            self.one = None

    def _write(self):
        """At its beginning, so that it is there whatever comes, and once more at its end, with how it felt at its strongest."""
        one, felt = self.one, self.one["felt"]
        parts = dict(ended=self.wall, pleased=felt.pleased, stirred=felt.stirred, because=felt.why(me=True))
        known, one["written"] = one["written"], self.wall
        if known:
            self.later(lambda: self.learn(one["id"], over=True, **parts))
        else:
            self.later(lambda: one.update(id=self.add(began=one["began"], **one["about"], **parts)))
