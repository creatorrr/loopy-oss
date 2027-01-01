"""Loopy goes quiet over something that deserves more than a quick line, and comes back with what she thinks, for ``--deep-thought on``.

    deep = DeepThought(Thinker(key), SmallModel(key), memory=host.memory, names=lambda: ("Ada", "Bruno"))    one for the whole of Play
    deep.wish(provider, cap, question, look)      her backend asks for it. What it gets back at once is only that she's thinking
    deep.step(provider)                           at every look of the provider: her body, a sign of life, and the thought once somebody wants to hear it
    deep.woke(provider)                           a new connection. The thought goes on if only the line broke, and is over if she has slept
    deep.comes_back(provider)                     prepared only: a thought that nobody had time for, for a quiet moment much later. Nothing calls it yet

A call that is open would stop everything else that GPT-Live passes on, so it is answered at once and the thought goes to the voice by itself, as notes to herself. Meanwhile her body
does what it does when she is with her own thoughts, and looks back at whoever begins to speak. What people say while she thinks is weighed by a small model: whether they still wait for it, have
gone on to something else, or don't want it any more. A thought that nobody waits for is kept, and the voice knows of it, for whoever asks.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from loopy.book.shelf import ANYONE
from loopy.judgment.orders import found
from loopy.providers.gpt_context import APPEND_BYTES, excerpt
from loopy.providers.thoughts import LONGEST_S, Names

LOG = logging.getLogger("loopy.thought")
APART_S = 600.  # nobody has asked her to think, so it is no more often than this
PAUSE_S = 4.  # sooner than this no thought comes, however quick it was. Her body has only just looked away
AWAY_S = 6.  # and once she has, she stays there for so long, unless somebody speaks: her head needs three seconds to get there
SIGN_S = 10.  # nobody has heard from her for so long
QUIET_S, OWN_S = 1., .7  # and she comes out with it when nobody has said anything for so long, she neither
KEEPS_S = 45.  # a thought that has found no gap in the talk by then waits for another day
BACK_S, LINES = 420., 30  # how much of the talk she thinks about
WEIGHS_S = 4.  # by then the small model has said whether they still wait
REMEMBERS_S, FITS, AT_MOST = 1.5, .45, 3
POSE_S = 24.
RIPE_S = 900.
USD = 1.  # in one run of the app, which is some thirty thoughts. A television that asks what she thinks would never come to an end
BEFORE_S = 25.  # what people said so shortly before belongs to what they want from her now
MARK = "[YOUR THOUGHT]"
ASKED = re.compile(  # whoever says one of these wants her to think, or asks for more than a quick line
    r"(?<!\w)(?:think (?:about|over|hard|again|of (?:it|this|that)|(?:it|this|that) (?:over|through))|have a (?:real |proper |good )?think|(?:real|proper|deep) thought|ponder|mull|chew on|sleep on it|take your time|no rush|honest(?:ly)?|truthfully"
    r"|what do you (?:really |actually )?(?:think|make of)|do you (?:really )?think|your (?:opinion|view|take|advice)|riddle|puzzle|brain ?teaser|(?:should|shall) (?:i|we|he|she|they)|would you rather|what would you do|you decide|figure (?:it|this|that)? ?out)(?!\w)", re.I)
LEAVE = re.compile(  # as a sentence of its own. "It doesn't matter to the anchor" and "I'd never forget that foghorn" add something to the question, and those the small model weighs
    r"(?:^|[.!?,;–—])\s*(?:(?:oh|ah|no|nah|well|actually|okay|ok|hey|loopy|just|please|you know what|it)\W+)*(?:(?:be quiet|shut up|hush|(?:stop|enough) thinking)(?!\w)"
    r"|(?:never ?mind|forget (?:it|about it|that)|don['’]?t (?:bother|worry about it)|(?:doesn['’]?t|does not) matter|leave it|drop it)(?:\W+(?:loopy|then|now|any ?more|anyway|please|okay|ok|after all|thanks?|thank you))*\s*(?:$|[.!?,;–—]))", re.I)

STOP = re.compile(r"(?<!\w)(?:stop|freeze|enough|ruko|bas|रुको|बस)(?!\w)", re.I)

# Told that there is no answer yet, she would say so into her own silence
UNDER_WAY = "She is thinking it over. What she comes to goes to her by itself, seconds from now. Say only: You've gone quiet over it, and that's all right. Stay quiet until it comes to you."
ONE = "She is still thinking about something else, and has one head. This comes after it, by itself. Say only: One thing at a time, this one is next."
ENOUGH = "She has other things to think about. Say only: Answer this at once, with the first thing you think, in a line."
SIGN = "You've gone quiet over “{asked}”, and they may wonder. Two to six words, half to yourself, of what you keep getting stuck on. No answer yet, and not that you're thinking."
CAME = MARK + " Over “{asked}” you've come to this, in notes to yourself: {thought}"
TELL = ("That thought has just come to you. Say it now, two or three sentences of your own: where you come down, then why, the way it struck you. Not the notes word for word, not that you've been thinking, and no question "
        "whether that helps.")
HERSELF = "That thought has just come to you, on what you wondered about yourself. Nobody has asked, so say one sentence of it, half to yourself, in your own words, or nothing."
MEANWHILE = " They've said more meanwhile, so let it answer that."
NOTHING = "You've thought about “{asked}” and nothing has come of it. Say so now, short and unbothered, and what makes it hard if you know. Make nothing up. You may come back to it."
KEPT = MARK + " They had gone on to something else by then, so you've said nothing of it. Keep it. It's yours if they come back to it or ask, and not a word of it before."
PRIVATE = MARK + " Somebody has come in since, and what you were thinking over was for fewer ears. You've let it go: not a word of it, nor that there was something. Asked again when you're alone with them, think it over again."
LET_GO = MARK + " They don't want “{asked}” thought about any more. You've let it go. Say nothing of it unless they ask."

WEIGH = """Loopy, a small robot, has gone quiet to think about a question. You get the question and what people have said since, and what she answered to that. Words may be misheard.
wants: "waiting" if they still want to hear what she thinks. So it is if they add something to the question, wait, ask whether she is still there, tell her to take her time, or make a noise. Also if you can't tell.
"elsewhere" if they have gone on to another subject, or want something else of her that has nothing to do with the question. "dropped" if they have taken the question back or answered it to their own content."""
WANTS = dict(type="object", additionalProperties=False, required=["wants"], properties=dict(wants=dict(type="string", enum=["waiting", "elsewhere", "dropped"])))


@dataclass(eq=False)
class Question:
    asked: str
    cap: object  # the turn it came from, on the connection it came by
    until: int
    began: float
    wake: tuple
    look: bool = False
    task: object = None
    thought: object = None  # once it has come
    over: float | None = None  # when it had come, or nothing had
    wants: str = "waiting"
    weighed: str = ""  # what people had said when that was weighed
    weighing: object = None
    signed: bool = False
    posed: float | None = None  # since when her body has been away with it
    private: bool = False  # whether something is in it that she remembers for some ears only


@dataclass
class Kept:
    asked: str
    thought: object
    at: float


@dataclass
class DeepThought:
    thinker: object
    small: object = None  # a ``talk_notes.SmallModel``. Without it everybody still waits
    memory: object = None
    names: object = tuple  # called for whoever may be spoken of
    now: Question | None = None
    next: tuple | None = None
    unasked_at: float = -math.inf
    kept: deque = field(default_factory=lambda: deque(maxlen=4))
    counts: dict = field(default_factory=lambda: dict(asked=0, herself=0, told=0, kept=0, private=0, dropped=0, nothing=0, refused=0))

    # What comes from the provider.

    def wish(self, p, cap, question, look=False):
        """What her backend hears at once."""
        now, asked = p.clock(), " ".join(question.split())
        if self.now is not None and (self.now.cap is cap or same(asked, self.now.asked)):
            return dict(accepted=True, status="pending", result=UNDER_WAY)
        wants = " ".join(c.text for c in p.functions.turns if c.hers is None and c is not cap and 0 <= cap.at - c.at < BEFORE_S) + f" {cap.text}"  # people's own words. Her helper writes "should she" by itself
        spent = getattr(self.thinker, "usd", 0.) >= USD
        if spent or cap.hers is not None or not ASKED.search(wants):
            if spent or now - self.unasked_at < APART_S or self.now is not None:
                self.counts["refused"] += 1
                return dict(accepted=False, status="not_now", result=ENOUGH)
            self.unasked_at = now
            self.counts["herself"] += 1
        if self.now is not None:
            self.next = (cap, asked, look)
            return dict(accepted=True, status="pending", result=ONE)
        self._begin(p, cap, asked, look)
        return dict(accepted=True, status="pending", result=UNDER_WAY)

    def _begin(self, p, cap, asked, look):
        self.counts["asked"] += 1
        q = self.now = Question(asked, cap, cap.end, p.clock(), p.config.talk, look)
        try:
            talk = talk_of(p, cap)
        except Exception as wrong:  # then she thinks about the bare question
            LOG.warning("The talk cannot be read for a thought (%s)", type(wrong).__name__)
            talk = [("somebody", cap.text)]
        q.task = asyncio.create_task(self._think(q, talk, self._picture(p) if look else None), name="deep thought")
        LOG.info("She goes quiet to think")
        p._note("helper", "she goes quiet to think something over")

    async def _think(self, q, talk, picture):
        try:
            async with asyncio.timeout(LONGEST_S):
                return await self.thinker.think(q.asked, talk=talk, knows=await self._remembers(q), picture=picture and await asyncio.to_thread(smaller, picture), names=self.names())
        except Exception as wrong:  # what was asked is nobody's business, nor a log's
            LOG.warning("Nothing came of a thought (%s)", type(wrong).__name__)
            return None

    async def _remembers(self, q):
        """What her own pages have on it, of what everybody here may hear. Her store takes too long for this."""
        if self.memory is None:
            return []
        try:
            async with asyncio.timeout(REMEMBERS_S):
                fits = await asyncio.to_thread(self.memory.shelf.find, q.asked, self.memory.room(self.memory.clock()))
        except TimeoutError:
            return []
        lines = [line for fit, line in fits if fit >= FITS][:AT_MOST]
        q.private = any(line.hear != ANYONE for line in lines)
        return [self.memory.told(line) for line in lines]

    def _may_hear(self, p, q):
        """Whether it may be said before everybody who is here now. Somebody may have come in since something in it was told in confidence, or since she remembered what is for some ears
        only. Between a question and the call for a thought there may be ten seconds, and somebody may come in just then."""
        told = [q.began] * q.private + [row["at"] for row in self.memory.turns if row["secret"] and row["at"] > q.began - BACK_S] if self.memory is not None else []
        mind = p.judging()
        return not told or mind is not None and all(mind._heard(at - mind.began) for at in told)

    @staticmethod
    def _picture(p):
        frame = p._snapshot()
        return frame and frame.jpeg

    # What goes on.

    def step(self, p):
        """Whatever goes wrong here ends the thought and nothing else."""
        if self.now is None:
            return
        try:
            self._step(p, self.now, p.clock())
        except Exception as wrong:
            LOG.error("Her thought is over (%s)", type(wrong).__name__)
            self.forget(kept=False)

    def _step(self, p, q, now):
        if q.task.done() and q.over is None:
            q.thought, q.over = None if q.task.cancelled() else q.task.result(), now
        said = p.functions.since(q.cap, q.until)[1].strip()
        if LEAVE.search(said) or STOP.search(said) and "stop" in found(said)[0]:  # a "wait" may only be the beginning of more
            return self._ends(p, "dropped")
        self._body(p, q, now)
        quiet = p.silent and now - p._last_sent_voice > QUIET_S and now - p._last_remote_voice > OWN_S
        if said != q.weighed and re.search(r"\w", said) and not p.captions.get("user"):
            if q.weighing is None and self.small is not None:
                q.weighing = asyncio.create_task(self._weigh(q, said, said_since(p, q)), name="weighs a thought")
            if self.small is not None:
                return
        if q.wants == "dropped":
            return self._ends(p, "dropped")
        if q.over is None:
            if quiet and not q.signed and q.wants == "waiting" and q.cap.hers is None and now - max(q.began, p._last_remote_voice) > SIGN_S:
                q.signed = True
                if self._may_hear(p, q):
                    p.enqueue_context(SIGN.format(asked=excerpt(q.asked, 120)), provenance=f"thought:sign:{q.began:.2f}", response=True, applicable=lambda: self.now is q and q.over is None, expires_at=now + 1)
            return
        if not self._may_hear(p, q):
            return self._ends(p, "private")
        if q.wants == "elsewhere" or now - q.over > KEEPS_S:
            return self._ends(p, "kept")
        if quiet and now - q.began > PAUSE_S and not (self.away and now - q.posed < AWAY_S):
            self._ends(p, "told")

    async def _weigh(self, q, said, since):
        try:
            async with asyncio.timeout(WEIGHS_S):
                hide = Names(self.names()).hide
                answer = await self.small(WEIGH, hide(f"The question: {q.asked}\nSince then:\n{since or said}"), WANTS)
                q.wants = answer["wants"] if answer.get("wants") in WANTS["properties"]["wants"]["enum"] else "waiting"
        except Exception as wrong:
            LOG.warning("Nobody could tell whether they still wait (%s)", type(wrong).__name__)
            q.wants = "waiting"
        q.weighed, q.weighing = said, None

    def _ends(self, p, how):
        """She comes back from it: with it, or keeping it to herself, or without."""
        q, self.now, now = self.now, None, p.clock()
        self._back(p, q)
        q.task.cancel()
        if q.weighing is not None:
            q.weighing.cancel()
        how = "nothing" if q.thought is None and how in ("told", "kept") else how
        self.counts[how] += 1
        LOG.info("Her thought is %s after %.1f s", how, now - q.began)
        asked = excerpt(q.asked, 120)
        came = q.thought and CAME.format(asked=asked, thought=q.thought.words)
        if how == "told":
            p._append("thinking", excerpt(came, APPEND_BYTES))
            p.enqueue_context(HERSELF if q.cap.hers is not None else TELL + MEANWHILE * bool(q.weighed), provenance=f"thought:{q.began:.2f}", response=True, expires_at=now + 20)
        elif how == "kept":
            self.kept.append(Kept(q.asked, q.thought, now))
            p._append("thinking", excerpt(came, APPEND_BYTES))
            p._append("thinking", KEPT)
        elif how == "private":
            p._append("thinking", PRIVATE)
        elif how == "nothing" and q.wants == "waiting" and q.cap.hers is None:
            p.enqueue_context(NOTHING.format(asked=asked), provenance=f"thought:{q.began:.2f}", response=True, expires_at=now + 20)
        elif q.cap.hers is None:
            p._append("thinking", LET_GO.format(asked=asked))
        if self.next is not None:
            (cap, asked, look), self.next = self.next, None
            if how != "dropped":
                self._begin(p, cap, asked, look)

    # Her body.

    def _body(self, p, q, now):
        """Away with her eyes while she thinks, as in any pause of hers, and back to whoever speaks. Nothing at all while she is to keep still, is shown something, dances or searches."""
        if q.posed is None and q.over is None and p.silent and not p.captions.get("user"):
            q.posed, mind = math.inf, p.judging()
            if p.body_context is not None and not getattr(mind, "watches", False) and not p._busy(now) and p.body_context(now).get("body") != "still requested" and p._moves_herself("perform", POSE, now):
                q.posed = now
        elif q.posed is not None and q.posed < math.inf and (mind := p.judging()) is not None and mind.somebody_since(q.posed):
            self._back(p, q)

    def yields(self):
        """Somebody has asked for a movement. From now on her body is theirs, what becomes of it is told, and the end of her thought doesn't break it off."""
        if self.now is not None:
            self.now.posed = math.inf

    def _back(self, p, q):
        if q.posed is not None and q.posed < math.inf and p.clock() - q.posed < POSE_S and p.body_context(p.clock()).get("body") != "still requested":
            p._moves_herself("body_action", dict(action="release"), p.clock())
        q.posed = math.inf

    @property
    def away(self):
        """Whether her body is away with a thought. Nobody has asked for that, so the voice need not hear of it."""
        return self.now is not None and self.now.posed is not None and self.now.posed < math.inf

    # What outlasts a connection.

    def woke(self, p):
        q = self.now
        if q is None:
            return
        if q.wake != p.config.talk:
            self.forget(kept=False)
            return
        q.cap, q.until, q.posed, q.weighed = p.resumed_turn(q.asked, q.cap.hers), 0, math.inf, ""

    def forget(self, kept=True):
        """She has slept, or somebody wants something forgotten, and nobody weighs which of it."""
        q, self.now, self.next = self.now, None, None
        for task in (q.task, q.weighing) if q is not None else ():
            if task is not None:
                task.cancel()
        if kept:
            self.kept.clear()

    def comes_back(self, p):
        """Prepared only. "I've been thinking about what you said": the words for ``Will.offer`` or whoever else gives her a moment. Whoever calls this has to see to it that everybody who
        is here then was here when it was said (``mind._heard``)."""
        ripe = next((k for k in self.kept if p.clock() - k.at > RIPE_S), None)
        if ripe is None:
            return ""
        self.kept.remove(ripe)
        return f"Something has gone on in you since you were asked “{excerpt(ripe.asked, 100)}”: {ripe.thought.words}. If this is the moment for it, come out with it in a sentence, as people do who've been chewing on a thing."

    def status(self):
        return dict(self.counts, thinking=self.now is not None, **self.thinker.status())

    async def close(self):
        self.forget()
        await self.thinker.close()
        if self.small is not None:
            await self.small.close()


# Up over their heads first, then the whole of her drifts aside and stays, with one ear sunk. After ten seconds the other one sinks, and she drifts back
POSE = dict(style="calm", steps=[dict(skill="look", target="direction", name="up", speed="slow"), dict(skill="daydream", target="away", speed="slow", for_s=POSE_S - 2)])


def same(a, b):
    """Whether two questions are one."""
    a, b = (set(re.findall(r"\w{3,}", x.casefold())) for x in (a, b))
    return bool(a & b) and len(a & b) >= .6 * min(len(a), len(b))


def smaller(jpeg):
    picture = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
    return jpeg if picture is None else cv2.imencode(".jpg", picture)[1].tobytes()


def talk_of(p, cap):
    """[(who, words)] of the last minutes, without what people said to each other, nor what one of them told her while another who is here now was not."""
    talk, mind, now = p.reminder.talk if p.reminder is not None else None, p.judging(), p.clock()
    heard = getattr(mind, "_heard", None)
    rows = [(t.who, t.text) for t in (talk.turns if talk is not None else ()) if now - t.at < BACK_S and not t.aside and (heard is None or heard(t.at - mind.began))][-LINES:]
    return rows if not cap.text.strip() or any(cap.text.split() == words.split() for _, words in rows[-3:]) else [*rows, ("somebody", cap.text)]


def said_since(p, q):
    """The same of what has been said since she began to think, for whoever weighs it."""
    talk = p.reminder.talk if p.reminder is not None else None
    return "\n".join(f"{t.who or 'somebody'}: {t.text}" for t in (talk.turns if talk is not None else ()) if t.at > q.began + .5)
