"""What Loopy wants herself, for ``--will on``: when a wish is hers and nobody else's, what of it may be done now, and when she has a moment for one.

    will = Will(provider, seed)
    will.turn(request)          a turn of her own for something she passes on when nobody has asked for anything, or None if it answers somebody
    will.why_not(call, now)     what speaks against doing that now, for her helper, or ""
    will.tame(call)             the same call, no larger and no longer than what somebody does by the way
    will.offer(now)             now and then, in a quiet moment, the words that leave that moment to her, or ""

GPT-Live hands something over by itself while it talks, when that is what the talk leads to. It never did in a silence, and it always did when the app
told it that the moment was its own (28 December 2026). So the app only says when, and she says what.
"""

from __future__ import annotations

import math
import re
from collections import deque
from random import Random

from loopy.contracts import performance as stage
from loopy.judgment.meant import LOOPY, NEARLY, NOT_OURS
from loopy.providers import gpt_tools
from loopy.providers.errands import TRIES

REPLY_MS = 8000  # what she passes on so soon after their words, or after her own answer to them, is for them
QUIET_S = 25.  # nobody has said a word for so long, she neither
FIRST_S, APART_S = 100., (170., 340.)  # after waking, and between two things she does of her own accord
MOVES_APART_S = 75.  # between two movements at the least, however the second came about
COMPANY_S = 300.  # somebody who was seen or heard so lately is still there. With nobody there her body has enough to do by itself
FOR_HER = 2.  # points of the judgment from which something may have been asked of her, whatever others have said since. A plain wish without her name can have as little as 2.2
TALK_S = 8.  # so long after people have said something to each other she keeps still
LOOKS_S, LASTS_S = 3., 9.  # how long she looks at something that caught her eye, and the longest that anything of hers goes on
TIMES = 4  # and the most often that she repeats a movement
MINDS_S = 12.  # who says so soon after something she did of her own accord that she should stop or be quiet has had enough of it
MINDS = re.compile(r"(?<!\w)(?:stop|quit|don['’]?t (?:do|now|start)|please don['’]?t|not (?:now|again)|enough|quiet|shush|shh+|hush|shut up|leave (?:it|that|me|us)|sit still|keep still|hold still|settle down|"
                   r"calm down|cut (?:it|that) out|knock it off|can you not|do you mind|(?:i['’]?m|we['’]?re) (?:trying|working)|annoying|distracting)(?!\w)", re.I)
HUSHES = re.compile(  # whoever says that wants to hear nothing for a while, and nobody has to say it twice. "I'll be quiet now" is about themselves
    r"(?<!i['’]ll )(?<!i will )(?<!we['’]ll )(?<!\w)(?:(?:be|keep|stay) (?:\w+ )?(?:quiet|silent)|(?<!be )quiet(?=\W*(?:now|please|loopy|$))|shush|shh+|hush|silence|shut up|stop talking|no (?:more )?talking|not a (?:word|sound|peep)"
    r"|don['’]?t (?:talk|speak|say (?:anything|a word)|disturb|interrupt)|leave (?:me|us) (?:alone|be|in peace)|(?:have|need|got|trying|want) to (?:concentrate|focus|sleep)|(?:is|are|['’]s|fallen|fell) (?:asleep|sleeping))(?!\w)", re.I)
SAD = re.compile(  # the rules count somebody's grief for 18 seconds, and only if the reader of lines has found it. Where these words were not meant so, she hums a little later
    r"(?<!\w)(?:died|dying|passed away|funeral|cancer|miscarriage|hospital|broke up|(?:has |he |she |they )left me|divorce|got fired|laid off|(?:didn['’]?t|did not) (?:take|want) me|didn['’]?t get (?:it|the job|in)"
    r"|(?:been|was|am|i['’]?m|started) crying|(?:not|\w+n['’]?t) (?:been )?a good day|(?:bad|awful|terrible|horrible|worst|rough) (?:day|news|week)|(?:don['’]?t|do not) (?:want|feel like) (?:to talk|talking)"
    r"|(?:sit|be) here (?:for )?a (?:bit|while)|i miss (?:him|her|them)|so sad|heartbroken|depressed|lonely)(?!\w)", re.I)
HUSHED_S, SAD_S = 1200., 900.  # so long after that no moment is hers, nor for so long after somebody here was sad
AMONG_S = 60.  # nor so soon after people have talked with each other: they draw a breath, or listen to a telephone
LOOKS_OUT = 6  # so many questions to the world outside in an hour
OFFER = ("It's quiet and nobody needs you, so this moment is yours. What have you been wanting to do? {some} Take the first thing that really tugs at you, {lately}and "
         "mutter two to six words about it, the way people do who think they're alone: what draws you, and never the name of a movement or anything that sounds like an order "
         "or a question to somebody in the room. Delegate it to your helper in the same breath. Nobody has asked, so tell nobody about it afterwards.")
FOR_HERSELF = "You wanted to know this yourself, and nobody has asked. Two or three words of yours about it, half to yourself, or nothing."
WHERE = "She hasn't been there yet, so say where it is: call find_object once more, with the side and about how many degrees from the middle it has in the picture. If it isn't in the picture, let it go."
LET_GO = "Nothing came of it, and she let it go. Nothing is open. Stay quiet."
AGAIN = "A while ago you wanted this, and it's still open: “{wish}”. How far it got: {far}. Try it another way now, if you still care."
LET_IT_GO = ("It's quiet. A while ago you wanted this for yourself: “{wish}”. It won't come to anything ({far}). So you're done with it: two to six words of yours about that, "
             "half to yourself, dry and not sad. Delegate nothing.")
MENTIONED = "Something they mentioned, that you'd like to know how it ended or what it really is."
SOME = (  # where a wish may come from. Another one each time, and none twice before all have had their turn, or it is the same little wiggle for life
    "Something in your picture that you haven't made sense of yet, up close.",
    MENTIONED,
    "Something your body has been itching for all this time.",
    "Something from your own affairs that can be checked on out here.",
    "Something at the edge of your view, or past it.",
    "Something you've wondered about for days and could find out.",
    "A tune that's still going round in there.",
    "The thing in this room that you trust least.",
    "A better view, from higher up, lower down or further round.",
    "Something nobody is meant to see you do.",
)


KEEPS = "rng", "moved", "next", "asked_out", "patience", "some", "did", "rests", "confided"  # what outlives a lost connection. A new one would else begin the evening anew


class Will:
    def __init__(self, provider, seed=0):
        self.provider, self.rng = provider, Random(f"will {seed}")
        self.moved, self.next, self.asked_out = -math.inf, None, deque(maxlen=LOOKS_OUT)  # her last movement, and when a moment may next be hers
        self.lines = deque(maxlen=200)  # when each thing she said began and was over, on the connection's clock. A story that she acts out has many
        self.patience = 1.  # so many times as long are the pauses between them today. It grows when somebody minds
        self.acted = self.taken_up = self.missing = None  # when she last did something of her own accord, the errand that a moment was offered for, and a thing that she has just looked for in vain
        self.tried = ""  # the last wish that was refused once
        self.some = []  # where a wish may still come from
        self.did = deque(maxlen=3)  # her last wishes in her own words
        self.count, self.told = 0, -math.inf  # and when the app last brought something up that somebody waits for
        self.rests, self.confided = -math.inf, False  # until when no moment is hers, whatever else, and whether she has been told something in confidence
        self.seed, errands = seed, getattr(provider, "errands", None)
        if errands is not None:
            if (before := errands.will) is not None:
                vars(self).update({name: getattr(before, name) for name in KEEPS})
                self.next = self.next if before.seed == seed else None  # she has slept, so the first one waits as after any wake
            errands.will = self

    def brought_up(self, now):
        """The app has just told her to answer somebody, or to do something for them."""
        self.told = (now - (self.provider._started_at or now)) * 1000

    def said(self, start, end, text):
        self.lines.append((start, end, " ".join(text.split())))

    def _until(self, offset):
        """Until when something is an answer to whoever spoke last before this moment."""
        turn = next((c for c in reversed(self.provider.functions.turns) if c.start <= offset), None)
        if turn is None:
            return self.told + REPLY_MS
        until = turn.end
        now = self.provider.captions.get("model")
        for start, end, *_ in sorted([*self.lines, *([(now.start, now.end)] if now else [])]):
            if start < offset and turn.start < start <= until + REPLY_MS:
                until = max(until, end)
        return max(until, self.told) + REPLY_MS

    def turn(self, request):
        if request.utterance or request.offset <= self._until(request.offset) or self._owes(request):
            return None
        self.count += 1
        return self.provider.own_turn(request, self.words(request.offset), self.count)

    def _owes(self, request):
        """Whether something that somebody asked of her body has not come yet, as after "tell me a story, and nod at the end"."""
        functions = self.provider.functions
        turn = next((c for c in reversed(functions.turns) if c.start <= request.offset), None)
        return turn is not None and gpt_tools.ASKS.search(gpt_tools.spoken(turn.text)) is not None and not any(r is not request and r.called and r.offset >= turn.start for r in functions.requests.values())

    def words(self, offset):
        """What she has just said to herself."""
        now = self.provider.captions.get("model")
        lines = [*self.lines, *([(now.start, now.end, now.text)] if now else [])]
        return next((text.strip() for start, end, text in reversed(lines) if start < offset + 4000 and end > offset - 4000), "")

    def _held(self, now):
        body = self.provider.body_context
        return body is not None and body(now).get("body") == "still requested"

    def _others(self, now, for_s=TALK_S):
        """Whether people talk with each other, or somebody is speaking."""
        mind = self.provider.judging()
        line = mind and mind.meant()
        return now - self.provider._last_sent_voice < 1. or bool(line) and line[1] in NOT_OURS and now - line[4] < for_s

    def why_not(self, call, now):
        name, args = call
        mind = self.provider.judging()
        if name == "whereabouts" and args.get("town"):
            return "that is for people to say"  # or a daydream of the sea puts her there, with its weather, for days
        if name == "where_is":
            return "that is for people to ask"  # the pictures of a home go to a model for it, and everybody there has said yes to that only for questions of their own
        if name in gpt_tools.LOOKS_UP:
            return "" if name == "think_back" or len(self.asked_out) < LOOKS_OUT or now - self.asked_out[0] > 3600 else "she has looked up enough for now"
        if name == "keep_in_mind" and args.get("action") == "thing":
            return ""
        if name == "chest" and args.get("what") == "draw":
            return ""
        if name not in gpt_tools.MOVES or args.get("purpose", "request") != "request" or gpt_tools.holds_still(call):
            return "that is for people to say"  # to stop, to let go of a hold, to sleep, to forget
        if self._held(now):
            return "she has been asked to keep still"
        if self._others(now):
            return "people are talking"
        if self.provider._busy(now):
            return "she is moving already"
        if mind is not None and mind.downcast:
            return "it isn't the moment for it"
        return "she has only just moved of her own accord" if now - max(self.moved, getattr(self.provider, "_own_look", -math.inf)) < MOVES_APART_S else ""

    def breaks_hold(self, cap, request, call, now):
        """Whether this would end a hold that somebody has asked for, although they said nothing of moving and it was she who came to speak of it."""
        spoke = any(cap.end - 500 < start < request.offset for start, *_ in self.lines) or (own := self.provider.captions.get("model")) is not None and cap.end - 500 < own.start < request.offset
        return call[0] in gpt_tools.MOVES and spoke and self._held(now) and not gpt_tools.ASKS.search(gpt_tools.spoken(cap.text))

    def only_her_idea(self, cap, request, call):
        """Whether nobody wanted this movement of her: it only comes of what people here say among themselves, as a rule once she has chimed in. When one of them has to go
        after the goose, or to turn the wheel, she stays where she is. What somebody asks of her, or says to her just before, doesn't count as such."""
        mind = self.provider.judging()
        own = self.provider.captions.get("model")
        spoke = any(cap.start < start < request.offset for start, *_ in self.lines) or own is not None and cap.start < own.start < request.offset
        if call[0] not in gpt_tools.MOVES or mind is None or len(mind.here()) < 2 or (line := mind.meant()) is None:
            return False
        if (most := self.provider._for_her(request.offset - gpt_tools.HEARD_MS, request.offset)) is not None and most >= FOR_HER:
            return False  # "Loopy, give us your best lighthouse!" was for her, whatever the others have said to each other since
        if line[2] <= NEARLY:  # so it was in made-up talks of two for 6 of 15 movements that nobody had asked her for, and for none of 17 that somebody had
            return True
        return spoke and line[1] != LOOPY and not gpt_tools.ASKS.search(gpt_tools.spoken(cap.text))

    @staticmethod
    def tame(call):
        """Nothing that lasts until somebody lets go of it: a look comes back by itself, and a dance is over after some seconds. A thing that has caught
        her eye gets a look and no search, which would follow it from then on."""
        name, args = call
        way, _, side = args.get("movement", "").partition("_")
        if name == "find_object":
            way, side, args = "look", args.get("side", ""), dict(degrees=args.get("degrees", 25), subject=args["subject"], speed="normal")
        if way in ("look", "tilt") and side:
            degrees = args.get("degrees", 25)
            size = args["size"] if "degrees" not in args else "small" if degrees < 15 else "normal" if degrees < 40 else "large"
            steps = [dict(skill=way, target="direction", name=side, hold_s=LOOKS_S, speed=args["speed"], size=size)]
        elif name == "find_object":
            steps = [dict(skill="inspect", target="object", name=args["subject"][:60])]
        elif not (steps := args.get("perform", {}).get("steps")):
            return call
        steps = [{**{k: v for k, v in step.items() if k != "until"}, "for_s": LASTS_S} if step.get("until") else step for step in steps]
        most = dict(for_s=LASTS_S, hold_s=LASTS_S, count=TIMES)
        steps = [{k: min(v, most[k]) if k in most and v else v for k, v in step.items()} for step in steps]
        steps = [step | dict(size="normal") if step.get("size") in ("large", "maximum") else step for step in steps]
        plan = stage.read_performance(dict(steps=steps, style=args.get("perform", {}).get("style", "")))
        return "direct_body", dict({k: v for k, v in args.items() if k in ("with_sound", "correction")}, purpose="request", instruction=plan.summary, perform=plan.data())

    @property
    def apart(self):
        return self.rng.uniform(*APART_S) * self.patience

    def refused(self, cap, why, call=("", {})):
        """What her helper hears when the body or the world outside won't. It may try something else once. After that the wish stays open."""
        again, self.tried = why and self.tried != cap.ident, cap.ident
        errands, thing = self.provider.errands, next((s["name"] for s in call[1].get("perform", {}).get("steps", ()) if s.get("target") == "object"), "")
        if errands is not None and self.taken_up is None and thing and cap.hers and not self.confided:  # and if another function brings it, ``done`` ends it
            self.missing = errands.begin(cap.hers, "find_object", dict(subject=thing), hers=True, wake=self.provider.config.talk[1], private=self._private(f"{cap.hers} {thing}"))
            errands.missed(self.missing, "it wasn't to be seen from here")
        if again and thing:  # without a side it came to nothing in 4 of 4 tries, and with one it was done in 6 of 7
            return WHERE
        return f"{why} If another function comes near to what she wants, call that one now. Else let it go." if again else LET_GO

    def _private(self, words):
        outside = self.provider.outside
        return outside is None or bool(outside.private_in(dict(question=words)))

    def forgot(self):
        """They want something forgotten, so none of her last wishes is brought up again either."""
        self.did.clear()
        self.taken_up = self.missing = None

    def heard(self, cap):
        """Somebody has spoken. Do they mind what she has just done of her own accord, or want quiet, or tell her something that is for nobody else?"""
        from loopy.book.memory import CONFIDED
        self.confided = self.confided or CONFIDED.search(cap.text) is not None
        if HUSHES.search(cap.text):
            self.rests = max(self.rests, cap.at + HUSHED_S)
        if SAD.search(cap.text):
            self.rests = max(self.rests, cap.at + SAD_S)
        if self.acted is not None and cap.at - self.acted < MINDS_S and MINDS.search(cap.text):
            self.patience, self.acted = min(8., 2 * self.patience), None
            self.next = max(self.next or 0., cap.at + self.apart)

    def done(self, call, cap, now):
        self.next, self.acted = now + self.apart, now
        for errand in filter(None, (self.taken_up, self.missing)):
            newest = self.provider.errands.open[-1] if self.provider.errands.open else None
            if call[0] in gpt_tools.LOOKS_UP and newest is errand:
                continue  # it is on its way once more
            if call[0] in gpt_tools.LOOKS_UP and newest is not None:
                newest.tries = errand.tries
            self.provider.errands.over(errand)
        self.taken_up = self.missing = None
        if call[0] in gpt_tools.MOVES:
            self.moved = now
        if call[0] in gpt_tools.OUTSIDE:
            self.asked_out.append(now)
        if cap.hers:
            self.did.append(cap.hers)

    def offer(self, now):
        p, mind = self.provider, self.provider.judging()
        if self.next is None:
            self.next = p._started_at + FIRST_S * self.rng.uniform(1., 1.6)
        if mind is not None and mind.downcast:
            self.rests = max(self.rests, now + SAD_S)
        if now < max(self.next, self.rests) or not p.silent or mind is None:
            return ""
        spoke = max(p._last_sent_voice, p._last_remote_voice)
        there = bool(mind.here()) or now - p._last_sent_voice < COMPANY_S
        if now - spoke < QUIET_S or not there or self._held(now) or p._busy(now) or self._others(now, AMONG_S) or any(r.pending or not (r.finished or r.called) for r in p.functions.requests.values()):
            return ""
        self.next, self.taken_up = now + self.apart, None
        if p.errands is not None and (errand := p.errands.oldest()) is not None:
            told = dict(wish=errand.wish, far=errand.far)
            if errand.tries >= TRIES:
                p.errands.over(errand)
                return LET_IT_GO.format(**told)
            errand.tries, self.taken_up = errand.tries + 1, errand
            return OFFER.format(some=AGAIN.format(**told), lately="")
        inner = getattr(mind, "inner", None)  # what she has just been wishing for without saying so, if somebody keeps that
        wish = inner.now(now - mind.began) if inner is not None else None
        if self.confided:  # what they mentioned may be just that, and somebody else may be there by now
            self.some = [one for one in self.some if one != MENTIONED]
        self.some = self.some or self.rng.sample(some := [one for one in SOME if one != MENTIONED or not self.confided], len(some))
        some = f"A moment ago you thought: “{wish.words}”" if wish is not None else self.some.pop()
        lately = f"nothing like {' or '.join(f'“{w[:60]}”' for w in self.did)} again, " if self.did else ""
        return OFFER.format(some=some, lately=lately)
