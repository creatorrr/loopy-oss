"""The pictures that Loopy takes because she wants them herself, for ``--own-pictures on``. ``runtime.album`` takes them, and here is whether, how often, and how people hear of it.

    snaps = Snaps(photographer)
    snaps.why_not(now, "walrus hat")        what speaks against one of her own just now, for her, or ""
    snaps.ready(stands)                     what she is told once she holds still, and whether she has to speak before it is taken
    snaps.refused(words)                    whether somebody would rather not
    snaps.step(now)                         four times a second: a moment that might be worth one, and a picture that she has announced and nobody has passed on

She decides what is worth it. She sees the camera and passes her wish on like any other. She asks nobody, and tells everybody: nothing is taken before she has said so in words of hers, and
whoever has never met her hears that it is a picture. After that there are two seconds, and any "no" in them, or a hand before a face, ends it. What was said just before the shutter and is written
down only after it still counts (``Photographer._see``).

A few in an evening, some minutes apart, and none twice of the same thing. None while somebody is sad, cross, on the telephone, getting changed or telling her something in confidence, and none for the
rest of the evening once somebody has said that they want no pictures, unless they ask for one themselves.
"""

from __future__ import annotations

import math
import re

from loopy.providers.talk_notes import LOOPY, alike, gist

MOST, APART_S = 4, 240.  # in a visit, and from one to the next
MINDED_S = 900.  # so long none of her own after somebody has said no to one
CHANGES_S = 420.  # and none for so long after somebody spoke of getting changed
REGRETS_S = 25.  # and so soon after one that nobody has asked for a plain "not now" takes it out again. Nobody had agreed to it
SAID_S = 12.  # what she has said so shortly before is the announcement of this one
BEGINS_S, STRANGER_S = 1.2, 2.5  # so long after that they have at the least before the second begins in which it is taken
WAITS_S = 3.5  # she has said that she takes one, and nobody has passed that on
NUDGE_S, NUDGES, NUDGED_S = 200., 4, 15.  # from one nudge to the next, how many in a visit, and for how long what she says then is about it
IN_VIEW_S = 3.
HIDES, HIDES_S = .45, .35  # a palm so near to the middle of a face, in heights of a head, hides it, and is meant to if it stays there so long

A_PICTURE = re.compile(r"\b(?:pictures?|photos?|photograph\w*|pics?|snapshots?|portraits?|selfies?|album|camera)\b", re.I)
NO = re.compile(
    r"(?<!\w)(?:no|nope|nah|not (?:now|me|this|today|yet|again|really|like this|in this|with)|(?:please )?don['’]?t|do not|stop|wait|later|maybe later|rather not|leave (?:it|that|me|us)|never ?mind"
    r"|put (?:it|that|the camera) (?:away|down)|नहीं|मत|रुको|nahi|nahin|mat|ruko)(?!\w)", re.I)
FINE = re.compile(  # and most sentences with a "don't" are about something else
    r"(?<!\w)(?:no (?:problem|worries|way|doubt|wonder|idea|one|need to (?:ask|worry))|don['’]?t (?:move|worry|blink|mind|laugh|ask|wait|stop)|why not|not (?:bad|at all)|stop (?:laughing|moving|giggling|blinking|it,? you)|can['’]?t wait|wait (?:for (?:me|it|us)|till|until)"
    r"|wait,? did you|(?:why )?don['’]?t (?:you|we)(?= \w)|don['’]?t (?:know|remember|see|understand) (?:what|where|when|who|why|how|which|(?:if|whether|that) (?:you|he|she|they|we|it))|you don['’]?t (?:know|(?:have|need) to (?:ask|say|tell|warn)))(?!\w)", re.I)
NO_MORE = re.compile(
    r"\bno (?:more )?(?:pictures?|photos?|pics)\b|(?<!why )\b(?:do not|don['’]?t|stop|quit) (?:\w+ ){0,2}(?:photograph(?:ing)?|film(?:ing)?|tak(?:e|ing) (?:one|some|any|(?:(?:a|any|another|my|our|her|his|more|the) )?(?:more )?(?:pictures?|photos?|pics?|selfies?)))\b|\bwithout (?:a |any )?(?:pictures?|photos?)\b"
    r"|\b(?:do not|don['’]?t) (?:want|like) (?:\w+ ){0,4}(?:pictures?|photos?)\b", re.I)
WANTS_ONE = re.compile(  # "get one from the barrel" is none
    r"(?<!can['’]t )(?<!cannot )(?<!never )\b(?:(?:take|get|do|shoot|one more|another)\b[^.!?]{0,25}\b(?:picture|photo|pic|selfie)|(?:take|shoot) (?:one|another)(?=\W*$|\W*[.!?]| (?:more|now|please|of (?:me|us|this|that|him|her|them|every\w+)|with)\b))\b", re.I)
REGRETS = re.compile(  # what is taken out never comes back. So "no, no, the walrus ate that one" and "the captain said, no, the goose needs one" are none
    r"\bnot now\b|\bnot (?:that|this) one\b|^\W*(?:(?:oh|ah|please|loopy)\W+)*no(?:\W+(?:no|loopy|please))+\W*$|\bno\W+(?:please|not|don['’]?t(?! (?:know|think|worry|mind|you|move|need|have|stop)\b))\b|(?<!\bi )\bdon['’]?t(?=\W*$|\W*[.!?]| (?:keep|do (?:that|it)|take (?:it|that|this|me|us|one|my|any|a (?:picture|photo)|pictures?|photos?)\b))"
    r"|\bdelete (?:it|that|this)\b|\bi['’]d rather not\b|\bi (?:do not|don['’]?t) want (?:that|it|this|to be)\b", re.I)
CHANGES = re.compile(
    r"\b(?:get(?:ting)? (?:changed|dressed|undressed)|chang(?:e|ing) (?:my |his |her |our |into |out of )?(?:my |his |her )?(?:clothes|shirt|trousers|pants|pajamas|pyjamas|dress|bra)|(?:take|taking|took|pull|pulling|put|putting) (?:off |on )?"
    r"(?:my|his|her|some) (?:\w+ )?(?:clothes|shirt|trousers|pants|pajamas|pyjamas|dress|bra|underwear)|naked|undress\w*|in (?:my|his|her) (?:underwear|bra|towel|bath ?robe)|out of the shower|don['’]?t look)\b", re.I)
SHOWS = re.compile(
    r"\b(?:look at (?:this|that|me|him|her|us|what|these)|check (?:this|it|me) out|ta-?da+|how do i look|do you like (?:it|my|this|that|these)|i['’]m holding (?:it|this|that|these|him|her|up)|(?:is (?:it|this|that)|am i) (?:good|okay|all right) like (?:this|that)|can you see (?:it|this|that|my)|what do you think (?:of|about) (?:this|my|these|it|the)|(?:i|we) (?:just )?(?:got|made|bought|brought|baked|knitted) "
    r"(?:you|us|myself|this|these|a|an|some)|this is (?:my|our|your) (?:new|friend|sister|brother|mother|mom|mum|father|dad|cat|dog)|guess what this is)\b", re.I)
SAYS_SO = re.compile(  # she herself, aloud
    r"\bi(?:['’]m| am) (?:just )?(?:taking|getting|keeping|going to take|gonna take)\b[^.!?]{0,30}\b(?:picture|photo|pic|portrait)\b|\b(?:i want|i['’]d like|let me (?:take|get|have)|i['’]ll (?:take|get|have)|i need)\b[^.!?]{0,30}\b(?:picture|photo|pic|portrait)\b"
    r"|\b(?:this|that|one|it)\b[^.!?]{0,14}\b(?:for|goes in(?:to)?) (?:the|my) album\b|\bhold (?:on|still|that|it)\b.{0,30}\b(?:i want|i['’]m (?:taking|keeping|having)|i['’]ll (?:take|have|keep)) (?:this|that)\b", re.I | re.S)
HOLD = re.compile(r"\b(?:hold (?:on|still|that|it)|don['’]t move|(?:stay|keep (?:him|her|it|them|that|this)) (?:there|like that|still|put|up)|(?:i want|i['’]ll take|i['’]m (?:taking|keeping)) (?:this|that|it))\b", re.I)
SOME_DAY = re.compile(r"\b(?:if|when|whenever|later|tomorrow|next time|one day|some ?day|unless|before|can['’]t|couldn['’]t|won['’]t|already|earlier|didn['’]t|haven['’]t)\b", re.I)
ABOUT_IT = re.compile(rf"{HOLD.pattern}|{A_PICTURE.pattern}|\b(?:this|that) one\b|\bsmile\b|\bcheese\b|\bfreeze\b|\bkeep(?:ing)? (?:this|that)\b", re.I)
OF = re.compile(r"\bof (?:the |your |my |his |her |a |an |this |that |these |you )?([\w'’ -]{3,40})", re.I)
SMALL = frozenset("picture photo pic one thing nice good moment album face smile look evening visit guest hold still take want this that now somebody someone people person new first last best funny little big old".split())

# For her, and for whoever passes her wish on.
ENOUGH = "you've had your own pictures for this evening"
JUST_NOW = "you've taken one only just now, and leave some minutes between two"
HAS_IT = "you've got one of that already, from this very visit"
WRONG_MOMENT = "it isn't the moment for one"
NOBODY_WANTS = "somebody here doesn't want any"
LET_GO = "Not taken: {why}. Nothing is open. Stay quiet."
GIVES_UP = "Let it go in two or three words of your own, or say nothing. Don't explain."
HOLDS = "You're holding still, and your shutter goes as soon as you're quiet. They know, since you've said so. Add a word or a count if you like. Then be quiet: you see it some seconds later."
SAY_IT = "Tell them in a few words of your own that you're taking a picture. It's news and no question. It's taken when you stop talking, with a small shutter of yours. If you say nothing, there's none. Then be quiet: you see it some seconds later."
STRANGER = "Somebody here has never met you and can't know what you're up to. Tell them, plainly and in your own way, that you're about to take a picture with your camera, for your album. It's news and no question. It's taken when you stop talking, and if you say nothing, there's none."
OWN = "You're holding still for the picture that you want."
TAKEN_BACK = dict(kind="your_camera", now="The picture you've just taken is out of your album again: they'd rather not.", delivery="Say so kindly, in a few words.")
LEFT_ALONE = dict(kind="your_camera", now="You've taken no picture: they'd rather not.", delivery="Let it go, kindly, in two or three words, or say nothing.")
TOLD_NOBODY = dict(kind="your_camera", now="You've taken no picture, because you've told nobody that you would. Leave it.")
UNHEARD = dict(kind="your_camera", now="You've taken no picture, because nobody has heard you say that you would. If you still want one when they've finished, say so again.")
SHOWN = "Somebody is showing you something, or themselves."
NUDGE = "If you want a picture of this, take it: say so in a few words of your own, like somebody who can't help it, and delegate that in the same breath. Nobody has to say yes. If you don't want one, say nothing."


class Snaps:
    def __init__(self, photographer):
        self.photographer, self.host = photographer, photographer.host
        self.taken, self.had = [], []  # when she has taken one of her own, and the words for what they were of
        self.rests = -math.inf  # until when somebody wants none
        self.nudged, self.nudges, self.worth = -math.inf, 0, ()  # and the reasons that there were for one
        self.heard, self.promised, self.passed_on = photographer.host.talk.count, None, -math.inf  # what she has announced, as (when, words), and when a wish of hers last came
        self.said, self.about, self.must_speak = "", "", False
        self.last = "", -math.inf  # the newest picture of her own, and when that was
        self.hidden = {}  # {who: since when a hand has been before their face}

    # Whether.

    def why_not(self, now, about=""):
        turns = self.host.talk.turns
        asked = max((t.n for t in turns if t.who != LOOPY and WANTS_ONE.search(t.text) and not NO_MORE.search(t.text)), default=-1)
        if any(t.n > asked and t.who != LOOPY and NO_MORE.search(t.text) for t in turns) or now < self.rests:
            return NOBODY_WANTS
        if len(self.taken) >= MOST:
            return ENOUGH
        if self.wrong_moment(now):
            return WRONG_MOMENT
        if self._has(about):
            return HAS_IT
        return JUST_NOW if self.taken and now - self.taken[-1] < APART_S else ""

    def wrong_moment(self, now):
        """Whether somebody is sad or cross, tells her something in confidence, is on the telephone, or gets changed: which of that, for the log, or ""."""
        from loopy.runtime.chest import on_a_call

        mind = getattr(self.host.body_policy, "judging", None)
        if mind is None or mind.carried:
            return "she's being carried"
        if any(now - t.at < CHANGES_S and t.who != LOOPY and CHANGES.search(t.text) for t in self.host.talk.turns):
            return "somebody gets changed"
        return "somebody is sad or cross, or has told her something" if self.photographer.rough(now) else "somebody is on the telephone" * (hasattr(mind, "telephoning") and on_a_call(mind, now))

    def _words(self, about):
        names = {w for name in self.photographer.known() for w in gist(name)}
        return [w for w in gist(about) if w not in SMALL and w not in names][:8]  # it is to be two words, and each is held against all the others

    def _has(self, about):
        """Whether she has one of that from this visit, also if somebody has asked for it."""
        album = self.photographer.album
        lines = [m.what for m in album if m.id in {ident for ident, _ in self.photographer.mine}]
        had = [*self.had, *(w for line in lines for w in self._words(line))]
        return any(alike(w, other) for w in self._words(about) for other in had)

    # How people hear of it.

    def stranger(self, now):
        """Whether somebody is in view whom she has never met."""
        known = {n.casefold() for n in self.photographer.known()}
        return any(p.met and now - p.seen < IN_VIEW_S and p.by != "gallery" and (p.name or "").casefold() not in known for p in self.host.keepsake.people)

    def announced(self, now):
        """What she has said about it by herself just now, or ""."""
        own = getattr(self.host.provider, "captions", {}).get("model")
        turn = next((t for t in reversed(self.host.talk.turns) if t.who == LOOPY), None)
        words = own.text if own is not None else turn.text if turn is not None and now - turn.at < SAID_S else ""
        return words if ABOUT_IT.search(words) and not words.rstrip().endswith("?") and self.tells(words, now) else ""

    def was_heard(self, now):
        """Whether what she has announced has come to its end aloud. In company or in somebody's pause the beginning of a reply waits, and may be dropped."""
        return next((self.tells(t.text, now) for t in reversed(self.host.talk.turns) if t.who == LOOPY and self.photographer.began - t.at < SAID_S and ABOUT_IT.search(t.text)), False)

    def tells(self, words, now):
        """Whether whoever is there understands by these words what is coming."""
        return len(re.findall(r"\w+", words)) > 1 and (not self.stranger(now) or A_PICTURE.search(words) is not None)

    def begins(self, now, about):
        """A wish of hers is taken on."""
        self.said, self.about, self.promised, self.hidden = self.announced(now), about, None, {}
        self.must_speak = not self.said
        self.photographer.host.hers.begins(now, "a picture")

    def ready(self, stands):
        """(what she is told as she stands there, whether that is an occasion to speak)."""
        delivery = HOLDS if not self.must_speak else STRANGER if self.stranger(self.host.clock()) else SAY_IT
        return dict(kind=stands["kind"], now=OWN, delivery=delivery), self.must_speak

    @property
    def time_to_object(self):
        """How long she waits after her own words before the pictures count."""
        return STRANGER_S if self.stranger(self.host.clock()) else BEGINS_S

    # What ends it.

    @staticmethod
    def refused(words):
        """Whether anybody has said no, to whomever. "Don't move!" and "no problem" are none."""
        return NO.search(FINE.sub(" ", words)) is not None

    def hides(self, now):
        """Whether somebody holds a hand before their face."""
        eyes = getattr(getattr(self.host.body_policy, "stream", None), "eyes", None)  # a ``perception.watching.Watching``, and none without a camera
        there = eyes.people() if eyes is not None and eyes.fault is None else ()
        close = {p.id for p in there if any(palm and math.hypot(*palm) < HIDES for palm in p.palms)}
        self.hidden = {who: self.hidden.get(who, now) for who in close}
        return any(now - since >= HIDES_S for since in self.hidden.values())

    def over(self, now, taken=""):
        """It was ``taken`` and has that name in the album, or somebody has said no to it."""
        if taken:
            self.taken.append(now)
            self.last = taken, now
            self.had += self._words(self.about) or self._words(self.said)
        else:
            self.rests = now + MINDED_S

    # The app's own part.

    def step(self, now):
        talk = self.host.talk
        new, self.heard = [t for t in talk.turns if t.n > self.heard], talk.count
        for turn in new:
            if turn.who == LOOPY:
                self._promises(turn)
            elif now - self.last[1] < REGRETS_S and self.last[0] in self.photographer.album.rows and REGRETS.search(turn.text):
                self.over(now)
                self.photographer.take_back(self.last[0])
            elif self.refused(turn.text):
                self.promised = None
                if REGRETS.search(turn.text):
                    self.photographer.worth = None  # "Look at my armour! Not now, my visor": no occasion any more
            elif turn.who != LOOPY and SHOWS.search(turn.text) and not turn.aside:
                self.photographer.worth_it(SHOWN)
        if self.promised is not None and now - self.promised[0] > WAITS_S:
            (at, words), self.promised = self.promised, None
            own = getattr(self.host.provider, "own_picture", None)
            if self.passed_on < at - 2. and own is not None and not self.photographer.busy:
                of = OF.search(words)
                own("people" if any(p.met and now - p.seen < IN_VIEW_S for p in self.host.keepsake.people) else "thing", of[1].strip() if of else "")

    def _promises(self, turn):
        """She has said that she takes one. If nobody passes that on it is taken all the same, or it would be an empty promise."""
        about_it = SAYS_SO.search(turn.text) or turn.at - self.nudged < NUDGED_S and HOLD.search(turn.text)
        if about_it and not SOME_DAY.search(turn.text) and not turn.text.rstrip().endswith("?") and not turn.cut and not self.photographer.busy and turn.at - self.photographer.done > SAID_S:
            self.promised = turn.at, turn.text

    def may_nudge(self, now, why):
        """Whether she is told of a moment that might be worth one. For most reasons once."""
        return self.nudges < NUDGES and now - self.nudged > NUDGE_S and (why == SHOWN or why not in self.worth) and not self.why_not(now)

    def nudge(self, now, why):
        self.nudged, self.nudges, self.worth = now, self.nudges + 1, (*self.worth, *([] if why == SHOWN else [why]))
