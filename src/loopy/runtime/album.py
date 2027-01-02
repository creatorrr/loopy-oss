"""Taking pictures for her album while she is awake, and looking at one of them again.

    photographer = Photographer(host, album, exposure=policy.exposure)
    photographer.offer_frame(frame, received_at=.., sequence=..)     every camera picture. It keeps none but those of a burst
    photographer.wish("take", "people", body=.., called_off=..)      what somebody has asked for, or has said yes to
    await photographer.run("think_back", dict(question=".."))        as ``book.memory.Memory.run``, with the picture if there is one of that
    await photographer.attend()                                      for as long as Play runs: whether a moment is worth a picture

A picture is taken because somebody asks for it, or says yes when she asks. She may ask once in a visit, for a first hat, somebody new or a game that she has won, and never
while somebody is sad, cross or telling her something in confidence. One yes is enough for everybody: it is about the moment. With ``--own-pictures on`` she asks nobody and takes one
when she wants it: ``wish("hers", ..)``, see ``runtime.snaps``.

If not everybody who is there is before her camera she turns to where they are (``perception/framing.py``), as in any look around, stands there, and looks back afterwards. She counts
down as she likes, or not at all. The body holds still the way it does for anybody who asks for that, and once she is quiet and her head has come to rest, a second of what the
camera brings anyway is kept, and the best of it becomes the picture (``perception/best_shot.py``). The others are gone at once. At the end of that second her shutter goes
(``sound/click.py``), so that everybody knows that this was it, and with it she blinks: a quick small dip of her face, from which on no picture counts. If somebody has told her to
keep still there is the shutter alone. Then she sees the picture in the camera's place, and what she says about it is its line. Names are those that this computer knows by the face.
"""

from __future__ import annotations

import asyncio
import copy
import functools
import itertools
import logging
import math
import re
import time

import numpy as np

from loopy.book.album import NEWEST, OF_PICTURES, SURELY, Album, and_
from loopy.book.memory import GONE, ON_ITS_WAY, SECRET_S
from loopy.book.night import odd
from loopy.book.shelf import ANYONE, Shelf
from loopy.judgment.orders import found
from loopy.judgment.watch import BEATEN, LOST
from loopy.motion.look_around import Stop, Sweep
from loopy.perception import framing
from loopy.perception.best_shot import STILL_DPS, Finder, Shot, choose
from loopy.providers import gpt_tools
from loopy.providers.gpt_context import encode
from loopy.providers.talk_notes import LOOPY, TURNS, gist, spoken
from loopy.runtime.runtime import State
from loopy.runtime.snaps import (
    GIVES_UP,
    LEFT_ALONE,
    LET_GO,
    NUDGE,
    TAKEN_BACK,
    TOLD_NOBODY,
    UNHEARD,
    Snaps,
)
from loopy.sound.click import click

LOG = logging.getLogger("loopy.album")
HOLD_S = 20.  # the longest the body waits for the picture
BEGINS_S, COUNTS_S = 3.5, 7.  # so long she may take to begin to count, and to count
AFTER_S, GOES_ON_S, COUNTS_ON_S = 2., 1., 2.5  # and to begin, if she was still saying something else when she was told, and to go on if that was no count yet, or one that has stopped before its end
CLICK_S, ON_S, APART_S, SHOTS = 1., .1, .045, 24  # seconds of pictures before the shutter is heard and after it, since a smile outlasts it a little, how far apart, and at most so many
MOVED_DEG, UNSURE_S = .25, .03  # from the shutter on a picture is none if her head has moved by so much so soon after it, since nobody knows to a hundredth of a second when it was taken
LEAD_S, BLINKED_S = .05, 1.  # her neck is told so long before the shutter to blink, since it answers no sooner than that, and so long after it that is over in any case
LOST_S = 4.  # and nobody waits longer for them
RESTS_S, SETTLES_S = .25, 3.  # her head has come to rest when it was still for so long, and nobody waits longer for that
DOUBT_S, DOUBTS = 4., 3  # nor for whether that was a stop, which the quick ear is not sure of before the words are written down, nor more often than that
STANDS_S = 25.  # and she stands turned to somebody no longer than this
LEFT_S = 2.  # whoever was in the picture and has not been seen for so long has left it
GIVE_DEG = 1., 3.  # so near to the rim nobody is worth a turn, and still less so a second one
ROOM_DEG = 6.  # nor to make room for somebody who has to come closer
FRESH_S = .4  # a camera that has brought nothing for so long stands still
EARS = 0., 26., 14.  # as in the middle of ``look_around.LEAN``, with the head upright, or the picture would be askew
MOVES_CLOSER_S, COMES_S = 3., 1.  # so much more time to talk she has if she has to ask somebody to come closer, and so long she waits for them after that
CLICK, OVER_TALK_S = "click", 2.  # people say "cheese" just then
STOPPED_S = 30.  # as long as a stop may hold her
ASKS_S = 1.  # whoever wants it is so long where they have asked from, though nobody sees them there
NEAR_S = 20.  # nobody is there for a picture if nobody has been in view for so long
VIEW_S = 8.  # whoever was in view so shortly before it is on the picture, if that has so many faces
SEES_S, SHOWS_S = 1.3, 4.  # the camera's track takes two pictures a second, so she has seen one by then, and how long it stands there
LATE_S = 5.  # and so late comes what somebody has said before it was taken
LINE_S = 14.  # what she says so soon after she has seen it is its line
LONGEST = 160  # letters of it
PLAIN, AGAIN_S = .8, 120.  # a picture that fits so well, or that they are talking about already, is the answer, and her store need not be asked
SOON_S = 60.  # "forget that" may mean a picture that is so new
LATELY_S = 180.  # and "that picture" one that was taken or looked at so lately
TWICE_S = 15.  # who says "not that one" again so soon means the same one
MEANT = .6  # so well a picture has to fit before it is taken out, as in ``book.memory``
WORTH_S = 45.  # a moment is worth asking for so long
AWAKE_S, QUIET_S = 20., 1.5
HAT_S = 13.  # so long after a hat went on there are hands at her head, and then she has her remark about it. A question just before that would be left hanging
ROUGH, ROUGH_S = frozenset({"bad_news", "scold", "argue"}), 900.  # a sad evening isn't over because somebody has begun a game. Nor is one with a confidence
SAYS_NO = re.compile(r"\b(?:no|not|don['’]?t|never|stop|without)\b[^.!?]{0,30}\b(?:picture|photo|camera)s?\b", re.I)
COUNTED = re.compile(r"\b(?:one|two|three|smile|cheese)\b", re.I)
STOPS_AT = re.compile(r"^(?!.*\bone\b).*(?:\bthree|(?<!you )(?<!the )(?<!us )\btwo)\W*$", re.I | re.S)  # somebody has talked into it, or she draws it out, and "one" is still to come
COUNTDOWN = re.compile(r"\b(?:three\W+two|two\W+one|one\W+two)\b", re.I)  # and nothing else, as in "that's a good one"
A_PICTURE = re.compile(r"\b(?:picture|photo|photograph|snapshot|selfie)s?\b", re.I)
WISHED = re.compile(rf"{A_PICTURE.pattern}|\b(?:one more|another one)\b", re.I)
OF_ME = re.compile(r"\bof (?:just |only )?me\b(?=\W*$|\W*[.!?]|,? (?:please|now|loopy|will|would|can|could|in|on|wearing|with (?:my|this|the|that))\b)", re.I)
STILL = "direct_body", {k: v for k, v in gpt_tools.normalize("perform", dict(steps=[dict(skill="freeze", for_s=HOLD_S)]))[1].items() if k != "correction"}  # which is for the voice, and the body refuses it
GOES_ON = gpt_tools.normalize("body_action", dict(action="release"))
NOW = "You're holding still and about to take the picture they want."
TURNED = "You're turning so that everybody is in, and about to take the picture they want."
APART = "You're about to take the picture they want, but they don't all fit in. Out of it: {who}."
COUNT = "Count down in a few words of your own, or say nothing. It's taken when you stop talking, with a small shutter of yours. Then be quiet: you see it some seconds later, and until then nothing has gone wrong."
CLOSER = "First tell them that once, your own way: they have to move closer together. Then count down in a few words. It's taken when you stop talking, with a small shutter of yours. Then be quiet."
SOMEBODY_LEFT = dict(kind="your_camera", now="Somebody has just walked out of the picture, so you've taken none.", delivery="Say so in a few words. If they still want it, they can ask again.")
SHY = dict(kind="your_camera", now="You've taken no picture. Somebody has come into view who has asked to be forgotten.", delivery="Say so kindly, in a few words.")
LOOK = "Say its line for the album out loud: one dry sentence of your own, at most twelve words, about what is funny in it. Nothing before or after it, and no question."
OLD_PHOTO = "Tell what they wanted, short, as somebody who looks at an old photo. Say nobody's name but those here."
BACK = "The picture is on your camera for a moment. It is from then, not now. " + OLD_PHOTO
ATTACHED = "Look at the attached photo from that day. " + OLD_PHOTO
GUESTS = "Say that lightly, in a few words of your own: whoever wants to see it can ask them. Not what or who is in it, not even that you mustn't say."
UNSURE = "Say lightly that you'd like to see for certain who's asking first, so they can come where you see them. Not what or who is in it."
WHICH = "No picture is gone yet. Ask which one they mean, and what is on it."
STILL_THERE = "The picture is still in her album. If they mean that, call keep_in_mind again with forget and: that picture. "
ASKS_MORE = re.compile(r"\b(?:who|what|why|how|when|which)\b", re.I)  # which a picture alone may not answer
COUNTING = frozenset("zero one two three four five six seven eight nine ten and a the ready steady set go now click snap flash cheese smile say hold still okay ok right alright so there we done got it that's "
                     "one more another again fine perfect hm mm oh ah here everybody everyone taken".split())
MAYBE = "It may not be what they meant: then say that you haven't got it. "
ASK = "If you'd like a picture of this for your album, ask them once whether you may, in a few words of your own. Anything but a clear yes is a no, and then you let it be for today. Or say nothing."


class Card:
    """A picture that stands in the camera's place for a moment, as ``gpt_keepsake.Reminder`` shows it. When she has begun to speak she has seen it, and it doesn't come back."""

    def __init__(self, photographer, jpeg, showing=None):
        self.photographer, self.jpeg, self.showing = photographer, jpeg, showing

    @property
    def revision(self):
        return self.photographer.revision if self.showing is None or self.showing() else None

    def card(self, _now):
        return None


class Pose(Sweep):
    """She looks to where everybody is in a picture and stands there until she is let go. Then she looks back to where she was. A look around with one view, for the body:
    whatever ends one ends this, and nothing new is in how she moves."""

    def __init__(self, view, back, there):
        super().__init__([view, back], self._stand, there, pace="quick")
        self._go([view, back])
        self.standing, self.on = None, None  # since when she stands there, and what lets her go on

    def _go(self, where):
        self.plan.steps = tuple(Stop(yaw, pitch, EARS, "fast") for yaw, pitch in where)

    def _stand(self, now, done):
        if self.index == len(self.plan.steps) - 1:
            return done(self)
        self.standing, self.on = now, done

    def advance(self, now, seen=()):
        if self.standing is not None and now - self.standing > STANDS_S:
            self.free(now)
        return super().advance(now, seen)

    def free(self, now, view=None):
        """To the other ``view``, if somebody has come, or else back."""
        if self.outcome is not None:
            return
        steps = [(s.yaw, s.pitch) for s in self.plan.steps]
        if view is not None:
            steps[-1:] = [view, steps[-1]]
            self._go(steps)
            self.lingers.append(0.)
        on, self.standing, self.on = self.on, None, None
        if on is not None:
            on(self)
        else:  # she is still on her way
            self.index, self.phase, self.since = len(steps) - (1 if view is None else 2), "move", now


def mounted(jpeg, moment):
    """The picture above a strip that says that it is one, as large as the camera's. Without it an old picture would pass for what is there now."""
    import cv2

    from loopy.perception.views import caption
    words = f"from your album, {moment.day:%A} {moment.day.day} {moment.day:%B %Y}"
    image = cv2.imdecode(np.frombuffer(caption(jpeg, words), np.uint8), cv2.IMREAD_COLOR)
    band = round(image.shape[0] * .085)
    image[-band:] = 0
    cv2.putText(image, "PHOTO " + words.upper(), (round(.02 * image.shape[1]), image.shape[0] - round(.28 * band)), cv2.FONT_HERSHEY_SIMPLEX, .024 * band, (255, 255, 255), max(1, round(.05 * band)), cv2.LINE_AA)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


def counts(text):
    """Whether this is only what anybody says while a picture is taken: "Hold still. Three, two, one." """
    return {*re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", text.casefold().replace("’", "'"))} <= COUNTING


def words_of(around):
    return [*dict.fromkeys(w for words in around.values() for w in words)]


def line_of(text, known):
    """What she said as the line under a picture: a sentence or two without a question, or "" if it is none or has a name that nobody here has told her."""
    parts = [p.strip() for p in re.findall(r"[^.!?…]+[.!?…]*[\"”’]?", " ".join(spoken(text).split()))]
    line = ""
    for part in parts:
        if part.endswith("?") or counts(part) or len(f"{line} {part}") > LONGEST:
            if line:
                break
            continue
        line = f"{line} {part}".strip()
    return "" if len(gist(line)) < 1 or odd(line, known) else line


class Photographer:
    """One for the whole of Play, on the host's loop."""

    def __init__(self, host, album, *, exposure=lambda received: (received, None), finder=Finder, known=lambda: (), wall=time.time, own=False):
        """``own``: she takes pictures of her own accord as well."""
        self.host, self.album, self.exposure, self.finder, self.known, self.clock, self.wall = host, album, exposure, finder, known, host.clock, wall
        self.work, self.began = None, -math.inf  # the picture that is being taken, and since when
        self.burst, self.since, self.until = None, math.inf, -math.inf  # the pictures between these two, while one is being taken
        self.over = False  # whether the camera has brought one from after that
        self.came, self.back = -math.inf, None  # when the camera last brought one, and where she looked before
        self.asker, self.clicked = None, None  # where whoever asked for this one is, and when she clicked
        self.stood = None  # what the body is at meanwhile. If anything ends that, a stop or another request, there is no picture
        self.alone = False  # whether they want one of themselves alone
        self.held = False  # whether she had been told to keep still before that, and so does
        self.pose = None  # how she stands for the picture if she has turned for it, a ``Pose``, which ``Lookout.sweep`` hands to the body
        self.most, self.fewer, self.why = 0, None, ""  # how many were seen in it, since when fewer are, and why there is no picture, if she has to say so
        self.mine, self.open = [], {}  # those of this visit, as (id, when), and those of which somebody may still say that they are for her alone
        self.there, self.done = (), -math.inf  # who was in view until the last burst was over, as (when last, who), and when that was
        self.around, self.unsaid = {}, 0  # {id: {number of a turn: the words that came from it}}, and how often something said was forgotten
        self.out_at = -math.inf  # when one was taken out last
        self.seen = "", -math.inf  # which picture she looked at last, and when
        self.revision = 0  # grows when one is taken out, so that it is not shown a moment later
        self.withdrawn = False  # a read-only trial has retired the whole visit's memory
        self.asked, self.worth = False, None  # whether she has had her one chance to ask, and (why, since when) this moment is worth it
        self.heard, self.quiet_at, self.gone = 0, -math.inf, len(album.shelf.gone)
        self.snaps, self.hers = None, False  # her own wishes for one, and whether this one is hers
        self.serial, self.lock, self.tasks, self.jobs = itertools.count(1), asyncio.Lock(), set(), 0
        if own:
            self.snaps = Snaps(self)
        self.counts = dict(taken=0, called_off=0, taken_out=0, shown=0, asked=0, turned=0, clicked=0, blinked=0)

    @property
    def memory(self):
        return self.host.memory

    @property
    def era(self):
        return self.memory.era

    # What somebody asks for.

    @property
    def busy(self):
        return self.work is not None and not self.work.done()

    def withdraw_trial(self):
        """Retire the disposable pictures alongside the disposable book, even across reconnects.

        Only pictures made during this trial are ours to discard. A reference to a
        picture already on the shelf must never become a deletion of that picture.
        """
        if self.withdrawn or self.memory.keeps or not self.memory.withheld_for_visit:
            return
        self.withdrawn = True
        if self.busy and not self.work.cancelling():
            self.work.cancel()
        self.seen = "", -math.inf
        self.open.clear()
        self.around.clear()
        if self.mine:
            self._take_out({i for i, _ in self.mine})
        else:
            self.revision += 1  # retire an old print that is still over the camera

    def wish(self, what, of="people", *, body=lambda how, request: None, called_off=lambda by=None: False, about=""):
        """Answers at once, as for any function. ``body`` passes a request on to the body, and ``called_off`` says whether they have changed their minds: "wait", or "stop" if they have
        told her to stop, which the body has obeyed already. With ``by`` only what they have said by then counts."""
        now = self.clock()
        if self.withdrawn:
            return dict(accepted=False, status="withdrawn", result="The album is closed for this visit.")
        if what == "not_that_one":
            return self._not_that_one(now)
        if self._taking():
            return dict(accepted=False, status="already_handled", result="She is about to take one already. Nothing is open.")
        hers = what == "hers" and self.snaps is not None
        if hers and (why := self.snaps.why_not(now, about)):
            LOG.info("She lets a picture of her own go: %s", self.snaps.wrong_moment(now) or why)
            if self.snaps.announced(now):  # or they wait for it
                self._tell(dict(kind="your_camera", now=f"You've taken no picture: {why}.", delivery=GIVES_UP), self.host.runtime.snapshot.scope.epoch, response=True)
            return dict(accepted=False, status="let_go", result=LET_GO.format(why=why))
        if self.work is not None:
            self.work.cancel()  # she may still have been looking at the last one
        keepsake, self.asker, self.alone = self.host.keepsake, None, False
        if any(p.unkept and now - p.seen < 3. for p in keepsake.people):
            return dict(accepted=False, status="not_taken", result="Not taken. Somebody in view has asked to be forgotten, and a picture would keep them. She can say so kindly.")
        if of == "people" and not any(p.met and now - p.seen < NEAR_S for p in keepsake.people) and self._framing(now) is None:  # a face that is lost for some seconds is no empty room
            return dict(accepted=False, status="nobody_in_view", result="Not taken. Nobody is in view. Ask them to come in front of her, and then they can ask again.")
        self.began, self.hers = now, hers
        if hers:
            self.snaps.begins(now, about)
        self.work = asyncio.get_running_loop().create_task(self._take(of == "people", body, called_off), name="picture")
        return dict(accepted=True, status="pending", result="She takes it herself in a moment. Nothing is open. Say nothing.")

    def _meant(self, now, within=LATELY_S):
        """Which picture they are talking about, if it is one: the last that was taken or that she has looked at. Or ""."""
        at, ident = max((when, i) for i, when in [("", -math.inf), self.seen, *self.mine[-1:]])
        return ident if now - at < within and ident in self.album.rows else ""

    def _taking(self):
        """Whether one is on its way that isn't in the album yet."""
        return self.work is not None and not self.work.done() and (not self.mine or self.mine[-1][1] < self.began)

    def _not_that_one(self, now):
        taking = self._taking()
        if self.work is not None:
            self.work.cancel()
        if taking:
            self.counts["called_off"] += 1
            return dict(accepted=True, status="called_off", result="No picture is taken. Nothing is open.")
        if now - self.out_at < TWICE_S and (not self.mine or self.mine[-1][1] < self.out_at):  # nobody means the good one before it
            return dict(accepted=False, status="already_handled", result="That one is gone already, and no other. Nothing is open. If another is to go as well, it has to be named.")
        if not self.mine:
            return dict(accepted=False, status="nothing_there", result="She has taken no picture in this visit.")
        ident, _ = self.mine[-1]
        if self._meant(now) != ident:  # it was long ago, or they have looked at another one since. What is taken out never comes back
            return dict(accepted=False, status="which_one", result=WHICH)
        self._take_out({ident})
        return dict(accepted=True, status="forgotten", result="That one is gone from her album for good. She can say so in two words. Nobody has asked for another one yet, so she doesn't count.")

    def _take_out(self, idents):
        self.revision, self.out_at = self.revision + 1, self.clock()
        self.counts["taken_out"] += len(idents)
        self.mine = [row for row in self.mine if row[0] not in idents]
        rows = self.album.rows
        self.album.rows = {i: row for i, row in rows.items() if i not in idents}  # she doesn't know of it any more, before the disk does
        self._later(lambda album: album.take_out(idents))
        return any(rows.get(i, {}).get("ids") for i in idents)

    async def _disk(self, work):
        """Whatever changes the album, one after the other and beside the loop, on lists of its own. What the loop reads is exchanged when all of it is done, so that nothing
        that is on its way out comes back for a moment."""
        def run():
            album = Album(Shelf(self.album.shelf.folder))
            return work(album), album
        self.jobs += 1
        try:
            async with self.lock:
                done, new = await asyncio.to_thread(run)
        finally:
            self.jobs -= 1
        if not self.jobs:
            self.album.rows, self.album.moments.all = new.rows, new.moments.all
            self.album.shelf.gone |= {i: row for i, row in new.shelf.gone.items() if i not in self.album.shelf.gone}
            self.gone = len(self.album.shelf.gone)
        return done

    def _later(self, work):
        self.jobs += 1  # from now on, and not only once it has begun

        async def run():
            self.jobs -= 1
            try:
                await self._disk(work)
            except Exception as wrong:
                LOG.error("The album could not be written (%s)", type(wrong).__name__)
        task = asyncio.get_running_loop().create_task(run(), name="album")
        self.tasks = {t for t in self.tasks if not t.done()} | {task}

    def forget(self, called):
        """``memory.Memory.forget`` for pictures: what came of it and how to say so, or None if no picture was meant."""
        now, what = self.clock(), called.strip().casefold()
        room = self.memory.room(now)
        if what in ("me", "myself"):
            return self._forget_who_asks(room)
        if not A_PICTURE.search(what) or not any(True for _ in self.album):
            return None
        words = {*gist(what)}
        if words - OF_PICTURES - NEWEST:
            fit, moment = self.album.fits(called, room)
            ident = moment.id if moment is not None and fit >= MEANT else ""
        else:  # "that picture" is the one they are talking about, and "my last picture" as well unless they are talking about none
            ident = "" if words & NEWEST else self._meant(now)
            ident = ident or (getattr(self.album.find("picture", room), "id", "") if words & NEWEST or re.search(r"\blast\b", what) else "")
        if not ident:  # a wrong one would be gone for good
            return "which_one", WHICH
        return "forgotten", ON_ITS_WAY if self._take_out({ident}) else GONE

    def left(self, called):
        """What the helper has to know after a "forget that", which may mean what was said or the picture that they have just seen. It has heard them, and this has not."""
        return STILL_THERE if called.strip().casefold() in ("that", "it", "this", "that one") and self._meant(self.clock(), SOON_S) else ""

    def _forget_who_asks(self, room):
        """What is from today goes, and of the others somebody at home decides. The rest of it is for her memory. Whose voice nobody knows is no reason to take somebody else's
        pictures: then those of today with a stranger go if one is there, and otherwise they are put away until somebody at home has looked."""
        latest = getattr(self.host.talk.latest, "who", "")
        name = next((n for n in room.names if n == latest), "") or (next(iter(room.names)) if len(room.names) == 1 and not room.strangers else "")
        today = {ident for ident, _ in self.mine}
        if name:
            theirs = {m.id for m in self.album if name in m.who}
            gone, away = theirs & today, theirs - today
        elif room.strangers:
            gone, away = {m.id for m in self.album if m.id in today and m.strangers}, set()
        else:
            gone, away = set(), {m.id for m in self.album if m.id in today and room.names & {*m.who}}
        if gone:
            self._take_out(gone)
        if away:
            self.revision += 1
            self.album.rows = {i: dict(row, hidden=True) if i in away else row for i, row in self.album.rows.items()}
            self._later(lambda album: album.put_away(away, asked=True))

    # Getting everybody in.

    def _framing(self, now):
        """Where everybody is in, or as many as fit beside whoever asked. None if she can't turn or nobody is known to be there, or if that cannot be told: then she takes it
        as she is. ``wish`` is called from the conversation, which must not end for that."""
        try:
            return self._everybody(now)
        except Exception as wrong:
            LOG.error("She cannot tell where everybody is (%s)", type(wrong).__name__)
            return None

    def _everybody(self, now):
        policy = self.host.body_policy
        lookout, stream = getattr(policy, "lookout", None), getattr(policy, "stream", None)
        if lookout is None or stream is None or stream.fault:
            return None
        gaze, mind = policy.read_pose().yaw, getattr(policy, "judging", None)
        if self.asker is None and mind is not None:
            self.asker, words = mind.asked_from(now, WISHED)
            self.alone = bool(OF_ME.search(words))
        asker = self.asker if now - self.began < ASKS_S else None  # later they may have sat down with the others
        known = (mind.aside(now), [(bearing, called) for _, called, bearing, _ in mind.here()], mind.telephoning()) if mind is not None else ()
        crowd = framing.about(self.host.keepsake, now, gaze, *known, asker=asker)
        if not any(not one.shy for one in crowd):
            return None
        if self.asker is None and not any(one.seen for one in crowd) and any(p.met and now - p.seen < VIEW_S and abs(p.yaw - gaze) < framing.SHOWS_DEG for p in self.host.keepsake.people):
            return None  # whoever was before her a moment ago has only looked away, and may well be who asked
        first = min((one for one in crowd if not one.shy), key=lambda one: (not one.seen, abs(one.yaw - gaze)) if self.asker is None else (abs(one.yaw - self.asker), 0.))
        if self.hers:  # she wants what she sees, and turns to nobody else for it
            crowd = [one for one in crowd if one.shy or one.seen]
            if not any(not one.shy for one in crowd):
                return None
        if self.alone and self.asker is not None:  # "take a picture of me" is for nobody else, though whoever sits beside them may well be on it
            crowd = [one for one in crowd if one.shy or one == first]
        view = framing.fit(crowd, first, lookout.within)
        return view if view is None or first in view.within else framing.fit(crowd, None, lookout.within) or view  # nobody is let go of for somebody behind her

    def _is_held(self):
        """Whether somebody has told her to keep still, or she does so in a game. Then she takes a picture as she is, and goes on with that after it. A stop was for what
        she was at just then, and whoever asks for something after it wants her to do that."""
        policy, now = self.host.body_policy, self.clock()
        words, at = policy.stream.told_to if policy.stream is not None else ("", -math.inf)
        only_stopped = now - at < STOPPED_S and found(words)[0][-1:] == ["stop"]
        return policy.hold_until > now and not only_stopped or policy.stream is not None and policy.stream.keeps_still(now)

    def _in(self, view, pose):
        return all(framing.holds(one, pose.yaw, pose.pitch, GIVE_DEG[0]) for one in view.within)

    def _turn(self, body, view, how):
        """Pass it on to the body, as any look that somebody asks for. Whether it does that."""
        policy, at = self.host.body_policy, (float(view.yaw), float(view.pitch))
        if self.pose is not None and self.pose.outcome is None:
            self.pose.free(self.clock(), at)
        else:
            self.pose = Pose(at, self.back, policy.lookout.there)
            told = body(how, ("direct_body", dict(purpose="request", instruction="Look to where everybody is in the picture.", look_around=dict(at=at))))
            if not told or told.get("status") != "accepted":
                self.pose = None
                return False
        self.most, self.fewer, self.stood = 0, None, policy.stream.run
        self.counts["turned"] += 1
        LOG.info("She turns from %.0f to %.0f degrees, so that %d are in%s", policy.read_pose().yaw, at[0], len(view.within), f" and {len(view.without)} not" if view.without else "")
        return True

    def _stand(self, body, people):
        """Hold still, where she is if everybody is in, or else turned to them. What to tell her, and how much longer she may talk."""
        policy, view = self.host.body_policy, self._framing(self.clock()) if people else None
        pose = policy.read_pose() if view is not None else None
        self.back = pose and (float(self.host.motion.pose.yaw), float(self.host.motion.pose.pitch))
        self.held = self._is_held()
        if self.held and view is not None:  # then whoever is not in has to come to her
            crowd = *view.within, *view.without
            view = framing.Framing(pose.yaw, pose.pitch, *(tuple(one for one in crowd if framing.holds(one, pose.yaw, pose.pitch, GIVE_DEG[1]) == in_) for in_ in (True, False)))
        makes_room = view is not None and view.without and abs(view.yaw - pose.yaw) > ROOM_DEG
        turns = view is not None and not self.held and (makes_room or not self._in(view, pose)) and self._turn(body, view, "turn")
        if not (turns or self.held) and (told := body("still", STILL)):
            if told.get("status") == "accepted":
                self.stood = policy.stream.run
            else:
                LOG.warning("She cannot hold still for a picture: %s", told.get("result"))
        if view is None or not view.without:
            return dict(kind="your_camera", now=TURNED if turns else NOW, delivery=COUNT), 0.
        names = [f"{one.name if one.name and not self._unnamed(one.name) else 'somebody'} {framing.side(one, view.yaw, view.pitch)}" for one in view.without]
        return dict(kind="your_camera", now=APART.format(who=and_([*dict.fromkeys(names)])), delivery=CLOSER), MOVES_CLOSER_S

    def _rests(self, now):
        """Whether her head has really come to rest, and not only what it was sent."""
        rows = [pose[:3] for at, pose in tuple(getattr(self.host.body_policy, "measured_poses", ())) if 0 <= now - at < RESTS_S]
        arrived = self.pose is None or self.pose.standing is not None or self.pose.outcome is not None
        return arrived and (not hasattr(self.host.body_policy, "measured_poses") or len(rows) > 2 and float(np.ptp(np.array(rows), 0).max()) < STILL_DPS * RESTS_S)

    def _spoilt(self, now):
        """Whether somebody who was in the picture has gone out of it, or somebody has come into view who doesn't want to be in one. A face is missed now and then, so the
        first takes a moment."""
        if self.hers and self.snaps.hides(now):
            self.why = "hides"
            return True
        keepsake, policy = self.host.keepsake, self.host.body_policy
        if any(p.unkept and now - p.seen < 3. for p in keepsake.people):
            self.why = "shy"
            return True
        if self.back is None or not self._rests(now):
            return False
        pose, mind = policy.read_pose(), getattr(policy, "judging", None)
        faces = [p for p in keepsake.people if keepsake.looked_at - p.seen < .1 and abs(p.yaw - pose.yaw) < framing.WIDE / 2]
        here, self.most = len(faces), max(self.most, sum(p.met for p in faces))  # a shadow looks like a face now and then, and nobody has gone with it
        if here < self.most and mind is not None:  # whoever laughs at somebody beside them has no face for a while, and is there
            here = max(here, mind.sees(pose.yaw, framing.WIDE / 2))
        self.fewer = None if here >= self.most else self.fewer or keepsake.looked_at
        self.why = "left" if self.fewer is not None and keepsake.looked_at - self.fewer >= LEFT_S else ""
        return bool(self.why)

    def _click(self, at):
        """Heard at ``at``, through the one mixer, and her ears are told that it is hers. Not over a word of hers, nor for whoever wants no noises."""
        player, stream = getattr(self.host, "sound_player", None), getattr(self.host.body_policy, "stream", None)
        if player is None or stream is None or player.gate.muted or self.clock() < stream.cheers.quiet_until:
            return False
        sound, ears = click(), stream.ears
        begins = at - getattr(ears, "speaker_s", 0.) - sound.moment
        if not self.host.outputs.noise(player, CLICK, begins, sound.samples, over_talk=OVER_TALK_S):
            return False
        if hasattr(ears, "snaps"):
            ears.snaps(begins, len(sound.samples) / 24000)
        return True

    def _no_click(self):
        mixer = getattr(getattr(self.host, "sound_player", None), "mixer", None)
        if mixer is not None and (now := mixer.snapshot())[1] == CLICK:
            mixer.fade()
            if now[0] == "wait" and hasattr(ears := self.host.body_policy.stream.ears, "snaps"):  # and a clap just then is somebody's
                ears.snaps(0., 0.)

    def _blink(self, since):
        """She has no eyelids. Whether she blinks with her head, which she does only if she stands still for nothing but this picture."""
        if self.held or self.stood is None:
            return False
        try:
            return self.host.body_policy.stream.blink(self.clock(), self.stood, since)
        except Exception as wrong:  # the picture is worth more
            LOG.error("She cannot blink (%s)", type(wrong).__name__)
            return False

    # Taking one.

    def offer_frame(self, frame, *, received_at, sequence):
        self.came = self.clock()
        if self.burst is None or self.over or len(self.burst) >= SHOTS:
            return
        at, _ = self.exposure(received_at)
        if at > self.until:
            self.over = True
            return
        last = self.burst[-1] if self.burst else None
        if at < self.since or last is not None and (at - last.at < APART_S or np.array_equal(last.frame[::16, ::16], frame[::16, ::16])):  # a link that stands still brings the same one again
            return
        if at > self.until - ON_S and self._moved(received_at, at):
            return
        around = [self.exposure(received_at + s)[1] for s in (-.08, .08)]
        pace = None if None in around else max(abs(a - b) for a, b in zip(*(p[:3] for p in around), strict=True)) / .16
        self.burst.append(Shot(frame, at, pace))

    def _moved(self, received_at, at):
        """Whether her head was no more where it had been as the shutter went. She blinks from then on."""
        then, soon = (self.exposure(received_at + s)[1] for s in (self.until - ON_S - at, UNSURE_S))
        return then is None or soon is None or max(abs(a - b) for a, b in zip(then[:3], soon[:3], strict=True)) > MOVED_DEG

    def _quiet(self):
        """Whether nobody is saying anything, as far as it is written down."""
        return self.host.provider is None or self.host.provider.silent

    def _speaks(self):
        """Whether she does herself. In a room full of people it is only by this that the picture comes when she has counted to the end."""
        return self.host.provider is not None and self.host.provider.speaking

    def _wanted(self, epoch, called_off):
        now = self.host.runtime.snapshot
        peeks = getattr(getattr(self.host, "chest", None), "secret", False)  # a word for the game on her chest has gone up meanwhile, and there may be a mirror
        return now.state == State.ENGAGED and now.scope.epoch == epoch and self.host.provider is not None and not peeks and not called_off()

    def _halted(self):
        """Whether something has ended what the body was at: a stop, or another request. "Everybody hold still!" ends that, too, but it is just what a picture needs."""
        if self.stood is None or self.stood.outcome in (None, "finished"):
            return False
        words, at = self.host.body_policy.stream.told_to
        return at < self.began or bool(found(gpt_tools.POSES.sub(" ", words))[0])

    def _go_on(self, body, called_off):
        """The body may move again. Whoever has told her to stop wants her to keep still, and whoever has asked for something else has the body."""
        pose, ended, self.pose = self.pose, self.stood is not None and self.stood.outcome is not None, None
        if self.held or called_off() == "stop" or ended:
            return
        if pose is None:
            body("goes_on", GOES_ON)
        else:
            pose.free(self.clock())

    async def _take(self, people, body, called_off):
        epoch, finder, held = self.host.runtime.snapshot.scope.epoch, self.finder(), True
        warm = asyncio.create_task(asyncio.to_thread(self._warm, finder))
        self.pose, self.stood, self.back, self.held, self.most, self.fewer, self.why, self.clicked = None, None, None, False, 0, None, "", None
        try:
            (ready, longer), speaks = self._stand(body, people), True
            if self.hers:
                (ready, speaks), longer = self.snaps.ready(ready), 0.
            self._tell(ready, epoch, response=speaks)
            shots = await self._shoot(epoch, called_off, body, people, longer)
            wanted = self._wanted(epoch, called_off)
            self._go_on(body, called_off)
            held = False
            await warm
            if wanted and self.why in ("hides", "unsaid", "unheard"):
                if self.why == "hides":
                    self.snaps.over(self.clock())
                LOG.info("No picture of her own: %s", "somebody hides their face" if self.why == "hides" else "she has told nobody" if self.why == "unsaid" else "nobody has heard her say so")
                self.counts["called_off"] += 1
                return self._tell(dict(hides=LEFT_ALONE, unsaid=TOLD_NOBODY, unheard=UNHEARD)[self.why], epoch, response=self.why == "hides")
            if wanted and self.why == "left":
                LOG.info("No picture: somebody has left it")
                self.counts["called_off"] += 1
                return self._tell(SOMEBODY_LEFT, epoch, response=True)
            if wanted and (self.why or shots is not None and any(p.unkept for _, p in self.there)):
                return self._tell(SHY, epoch, response=True)
            if shots is None or not wanted or not self._wanted(epoch, called_off):
                return self._called_off(epoch, called_off())
            if not shots:
                return self._tell(dict(kind="your_camera", now="No picture came of it. Your camera brought nothing just now.", delivery="Say so in a few words. They can ask again."), epoch, response=True)
            began = self.clock()
            shot, seen = await asyncio.to_thread(functools.partial(choose, shots, finder.look, clicked=self.clicked))
            LOG.info("A picture is taken: the best of %d, %d faces, %.1f s to choose%s", len(shots), len(seen.faces), self.clock() - began, f", {seen.trouble}" if seen.trouble else "")
            if people and not (seen.faces or self.there or seen.trouble):
                seen = seen._replace(trouble="nobody can be found on it")
            done, late = self.done, lambda: self.clock() < done + LATE_S and called_off(done)  # what was said before the picture is often written down only after it
            if any(p.unkept for _, p in self.there):  # somebody has asked to be forgotten since the shutter
                return self._tell(SHY, epoch, response=True)
            if late() or self.hers and not self._wanted(epoch, late):  # nobody has asked for this one, so it need not outlast the talk that it was wanted in
                return self._called_off(epoch, late())
            taken = await self._keep(shot, seen, people)
            await self._see(taken, seen, epoch, late)
        except Exception as wrong:
            LOG.error("Nothing came of a picture (%s)", type(wrong).__name__)
            self._tell(dict(kind="your_camera", now="Something went wrong with the picture on this computer.", delivery="Say so in a few words."), epoch, response=True)
        finally:
            if held:
                self._no_click()
                self._go_on(body, called_off)
            self.burst = None
            await asyncio.shield(asyncio.gather(warm, return_exceptions=True))
            await asyncio.shield(asyncio.to_thread(finder.close))

    def _called_off(self, epoch, no=True):
        """``no``: somebody has said it. If they only wanted something else of her she may well want another one soon."""
        self.counts["called_off"] += 1
        if self.hers and no:
            self.snaps.over(self.clock())
        self.asked = True  # and nobody who has said no is asked today
        self._tell(dict(kind="your_camera", now="You've got no picture, because somebody said wait or no, or wanted something else of you. They can ask again."), epoch, response=False)
        LOG.info("No picture: it was called off")

    @staticmethod
    def _warm(finder):
        try:
            finder.open()
        except Exception as wrong:  # then the sharpest picture has to do
            LOG.warning("Nobody will find faces in the pictures (%s)", type(wrong).__name__)

    async def _shoot(self, epoch, called_off, body, people, longer=0.):
        """She says what she wants to say, and as soon as she is quiet and stands still the pictures count. What she was saying already when she was told is not her counting. None if
        it was called off or spoilt."""
        def goes_on():
            return self._wanted(epoch, called_off) and not self._halted() and not ((people or self.hers) and self._spoilt(self.clock()))

        async def wait(seconds, while_):
            until = self.clock() + seconds
            while (on := goes_on()) and self.clock() < until and while_():
                await asyncio.sleep(.05)
            return on

        async def speaks(begins):
            """Whether it goes on after she has said something, or has had so long to begin."""
            return await wait(begins, lambda: not self._speaks()) and await wait(COUNTS_S + longer, self._speaks)

        def has(words):
            return any(t.who == LOOPY and t.at >= self.began and words.search(t.text) for t in self.host.talk.turns)
        def stops_at():
            return next((bool(STOPS_AT.search(t.text)) for t in reversed(self.host.talk.turns) if t.who == LOOPY and t.at >= self.began), False)
        early = self._speaks()
        if early and not await wait(COUNTS_S, self._speaks):
            return None
        if not (early and has(COUNTDOWN)) and not await speaks(self.snaps.time_to_object if self.hers and not self.snaps.must_speak else AFTER_S if early else BEGINS_S):  # she may have run on into her count without a breath
            return None
        if self.hers and self.snaps.must_speak:  # nobody is taken unawares
            if not any(self.snaps.tells(t.text, self.clock()) for t in self.host.talk.turns if t.who == LOOPY and t.at >= self.began):
                self.why = "unsaid"
                return None
            if not await speaks(self.snaps.time_to_object):
                return None
        elif self.hers and not self.snaps.was_heard(self.clock()):
            self.why = "unheard"
            return None
        elif not self.hers and not has(COUNTED) and not await speaks(GOES_ON_S):
            return None  # "Squeeze in together", she says, and only then she counts
        if stops_at() and not await speaks(COUNTS_ON_S):
            return None
        if longer and not await wait(COMES_S, lambda: (view := self._framing(self.clock())) is not None and view.without):
            return None
        for again in (True, False):
            if not await wait(SETTLES_S, lambda: not self._rests(self.clock()) or self.clock() - self.came > FRESH_S):
                return None
            if not (again and people and self._somebody_more(body)):
                break
        doubtful = lambda: getattr(self.host.body_policy, "in_doubt", False)  # somebody may just have said stop, and a click can't be taken back  # noqa: E731
        for _ in range(DOUBTS):
            if not await wait(DOUBT_S, doubtful):
                return None
            self.burst, self.over, self.since, blinks = [], False, self.clock(), None
            shutter = self.since + CLICK_S
            self.until = shutter + ON_S
            self.clicked = shutter if self.since - self.came <= FRESH_S and self._click(shutter) else None  # without a camera there is nothing to click for
            while (on := goes_on()) and (now := self.clock()) < self.since + LOST_S and not self.over and len(self.burst) < SHOTS:
                if doubtful() and now < shutter:
                    break
                if blinks is None and now >= shutter - LEAD_S:
                    blinks = bool(self.burst) and self._blink(shutter - LEAD_S)
                await asyncio.sleep(min(.03, shutter - LEAD_S - now) if blinks is None else .03)
            else:
                break
            self._no_click()
            self.burst = None
        else:
            return None
        shots, self.burst, self.done = self.burst, None, self.clock()
        if not on:
            self._no_click()
            return None
        held = max(self.began + 1., self.since - VIEW_S)
        yaw = self.host.body_policy.read_pose().yaw if self.back is not None else None  # whom she saw before she turned may not be in it, and soon she turns back
        self.there = sorted(((p.seen, p) for p in self.host.keepsake.people if p.seen >= held and (p.met or p.unkept) and (yaw is None or abs(p.yaw - yaw) < framing.HFOV / 2)), key=lambda row: -row[0])
        if self.clicked is not None:
            heard = self.host.sound_player.mixer.last_outcome
            self.clicked = self.clicked if heard in ("admitted", "played") else None
            self.counts["clicked"] += self.clicked is not None
            LOG.info("She clicks: %s%s", heard, ", and blinks" * bool(blinks))
        if blinks:
            self.counts["blinked"] += 1
            while self.clock() < shutter + BLINKED_S and self.host.body_policy.stream.stream.blinks is not None:  # she has come back from it before she goes on
                await asyncio.sleep(.02)
        return shots

    def _somebody_more(self, body):
        """Whether somebody has come, or has moved closer, so that more of them are in if she turns once more. Then she does."""
        if self.back is None or self.held or self.stood is not None and self.stood.outcome is not None:  # or somebody has told her to hold still
            return False
        view, pose = self._framing(self.clock()), self.host.body_policy.read_pose()
        if view is None or sum(framing.holds(o, pose.yaw, pose.pitch, GIVE_DEG[1]) for o in (*view.within, *view.without)) >= sum(framing.holds(o, view.yaw, view.pitch) for o in view.within):
            return False
        return self._turn(body, view, "turn_again")

    async def _keep(self, shot, seen, people):
        """The picture with who was in it and who may hear of it. What nobody knows stays empty. One of ``people`` is for those at home, also if the camera stood still and nobody was found on it."""
        import cv2

        now, memory, home = self.clock(), self.memory, self.album.shelf.book["home"]
        # whoever follows the faces loses one now and then, and the best picture says how many there are
        here = [p for at, p in self.there if at >= self.done - 3.] if not seen.faces else [p for _, p in self.there][:len(seen.faces)]
        names = sorted({p.name for p in here if p.by == "gallery" and p.name and not self._unnamed(p.name)})
        faces = max(len(seen.faces), len(here))
        if memory.secret[0] > now:  # somebody is telling her something, and this belongs to it
            hear = tuple(n for n in names if n == memory.secret[1])
        else:
            hear = tuple(sorted({*home, *names})) if (people or faces) and home else ANYONE
        jpeg = await asyncio.to_thread(lambda: cv2.imencode(".jpg", shot.frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
        around, began = self._around(), self.wall() - (now - shot.at)
        keeping = asyncio.ensure_future(self._disk(lambda album: album.keep(jpeg, began=began, who=names, strangers=faces > len(names), hear=hear, words=words_of(around))))
        try:
            taken = await asyncio.shield(keeping)
        except asyncio.CancelledError:  # "not that one" has come while it was being written, which a thread does to its end
            self._take_out({(await keeping).id})
            raise
        self.mine.append((taken.id, now))
        self.open[taken.id], self.around[taken.id] = (now, taken.who), around
        self.counts["taken"] += 1
        if self.hers:
            self.snaps.over(now, taken.id)
        self.asked = True  # and so there is no more need for her to ask today
        return taken

    def _unnamed(self, name):
        keepsake = self.host.keepsake
        return name.casefold() in keepsake.unsaid or name in keepsake.unspoken or name in keepsake.denied

    def _around(self):
        """The words that say something, of the last minute of the talk, as {(number of the turn, when): words}. By them she finds the picture again."""
        now, around = self.clock(), {}
        for turn in reversed(self.host.talk.turns):
            if now - turn.at > 60. or sum(map(len, around.values())) > 60:
                break
            around[turn.n, turn.at] = [w for w in gist(turn.text) if len(w) > 2 and w not in OF_PICTURES]
        return around

    async def _see(self, taken, seen, epoch, late=lambda: False):
        """She looks at it, and what she says then is its line. Often she has it before anybody asks her for one, and nobody does while people are talking."""
        jpeg, count = await asyncio.to_thread(self.album.file(taken).read_bytes), self.host.talk.count
        picture, who = await asyncio.to_thread(mounted, jpeg, taken), [*taken.who, *["somebody you don't know"] * taken.strangers]
        await self._show(picture)
        about = dict(kind="your_picture", now="This is the picture you've just taken." + f" But {seen.trouble}: they may want another one." * bool(seen.trouble), **({"in_it": who} if who else {}))
        asked, shown = False, self.clock()
        until = shown + LINE_S
        if seen.trouble and not self._quiet():
            self._tell(about, epoch, response=False)
        while self.clock() < until and self.host.runtime.snapshot.scope.epoch == epoch:
            if late():
                self._take_out({taken.id})
                return self._called_off(epoch)
            said = next((t for t in self.host.talk.turns if t.n > count and t.who == LOOPY), None)
            if said is not None:
                count = said.n
                if not counts(said.text):  # or she was late with that, and it is no line
                    known = [*self.known(), *taken.who, *(t.text for t in self.host.talk.turns if t.who != LOOPY)]
                    if line := line_of(said.text, known):
                        around = self.around[taken.id] = self._around() | self.around.get(taken.id, {})
                        await self._disk(functools.partial(Album.says, ident=taken.id, line=line, words=words_of(around)))
                    return LOG.info("The picture has %s", "its line" if line else "no line")
            elif not asked and self._quiet():
                if self.clock() > shown + SHOWS_S - SEES_S:  # it is not on her camera any more
                    await self._show(picture)
                asked = self._tell(about | dict(delivery=LOOK), epoch, response=True)
                until = self.clock() + LINE_S
            await asyncio.sleep(.1)
        LOG.info("The picture has no line")

    # Looking at one again.

    async def _show(self, jpeg, showing=None):
        if self.withdrawn or showing is not None and not showing():
            return False
        provider = self.host.provider
        reminder = getattr(provider, "reminder", None)
        if reminder is None:
            return False
        reminder.show(jpeg, self.revision, self.clock(), Card(self, jpeg, showing))
        reminder.until = self.clock() + SHOWS_S
        self.counts["shown"] += 1
        await asyncio.sleep(SEES_S)
        return True

    async def run(self, name, args, *, showing=None, attach=None):
        """What comes back when she thinks back. If there is a picture of that she looks at it first."""
        if self.withdrawn:
            return dict(status="withdrawn", text="The album is closed for this visit.")
        question, revision = args["question"], self.revision
        lately = self.seen[0] if self.clock() - self.seen[1] < AGAIN_S else ""
        room = self.memory.room(self.clock())
        fit, moment = await asyncio.to_thread(copy.copy(self.album).fits, question, room, lately)  # with hundreds of pictures that takes a while, and her body waits for nobody
        if self.withdrawn:
            return dict(status="withdrawn", text="The album is closed for this visit.")
        if moment is None:
            if A_PICTURE.search(question) and (room.strangers or not room.names) and any(True for _ in self.album):  # "I have none" would be a lie, and this says the same whatever is in it
                if not room.strangers:  # it may well be somebody at home, in the dark or behind her
                    return dict(status="not_for_them", text="You keep an album for the people who live here, and you can't tell just now who is asking.", tell=UNSURE)
                return dict(status="not_for_them", text="You keep an album, and it's for the people who live here. Somebody is here whom you don't know.", tell=GUESTS)
            return await self.memory.run(name, args)
        again, self.seen = moment.id == lately, (moment.id, self.clock())
        more = {} if again or fit >= PLAIN and not ASKS_MORE.search(question) or A_PICTURE.search(question) else await self.memory.run(name, args)
        if more.get("status") == "forgotten" or more.get("status") == "found" and fit < SURELY:
            return more
        try:
            jpeg = await asyncio.to_thread(self.album.file(moment).read_bytes)
        except OSError:
            return more or await self.memory.run(name, args)
        picture = await asyncio.to_thread(mounted, jpeg, moment)
        if self.withdrawn or revision != self.revision or showing is not None and not showing():
            return dict(status="withdrawn", text="That picture is no longer available.")
        # A blocking call can take the picture with its answer. A frame
        # arriving on a separate stream can belong to the *next* turn.
        if attach is not None and attach(picture, revision):
            back = ATTACHED
        else:
            await self._show(picture, showing)
            back = BACK
        if self.withdrawn:
            return dict(status="withdrawn", text="The album is closed for this visit.")
        known = f"{more['text']} " if more.get("status") == "found" else ""
        return dict(status="found", text=known + self.album.tells(moment), tell=back if again or fit >= SURELY or A_PICTURE.search(question) else MAYBE + back)

    # Whether she asks.

    async def attend(self):
        """Nothing here is needed for anything else. So whatever goes wrong is told once and stays here: a service that ends takes all of Play along."""
        self._later(Album.sweep)
        self.unsaid, wrong = self.host.talk.revision, set()
        try:
            while True:
                await asyncio.sleep(.25)
                if self.withdrawn:
                    continue
                for part in (self._forgets, self._between_us, self._asks, *([self.snaps.step] if self.snaps is not None else [])):
                    try:
                        part(self.clock())
                    except Exception as why:
                        if part.__name__ not in wrong:
                            LOG.error("Something is wrong with her album: %s (%s)", part.__name__, type(why).__name__)
                            wrong.add(part.__name__)
        finally:
            if self.work is not None:
                if not self.work.cancelling():  # let a cancelled shutter finish removing its file
                    self.work.cancel()
                await asyncio.gather(self.work, return_exceptions=True)
            await asyncio.gather(*self.tasks, return_exceptions=True)

    def _forgets(self, _now):
        """What was forgotten in another way, by her memory or in the talk, takes along what hangs on it: the picture, or the words that were said around one."""
        gone, talk = self.album.shelf.gone, self.host.talk
        if len(gone) != self.gone:
            self.gone = len(gone)
            self._take_out({i for i, row in self.album.rows.items() if gone.keys() & {*row.get("ids", ())}})  # her memory may not have written it down yet
            self._later(Album.sweep)
        if talk.revision != self.unsaid:
            self.unsaid, there = talk.revision, {t.n for t in talk.turns}
            first = min(there) if len(talk.turns) >= TURNS else 0  # what is older has only become too much
            for ident, around in self.around.items():
                lost = {key for key in around if key[0] not in there and key[0] >= first and self.clock() - key[1] < 3600.}
                if words := {*words_of({k: around[k] for k in lost})} - {*words_of({k: v for k, v in around.items() if k not in lost})}:
                    self._later(functools.partial(Album.unsay, ident=ident, words=words))
                self.around[ident] = {k: v for k, v in around.items() if k not in lost}

    def take_back(self, ident):
        """Somebody doesn't want the one that she has just taken of her own accord, whether she is still looking at it or not."""
        if self.busy and not self._taking():  # not another one, which they have asked for since
            self.work.cancel()
        self._take_out({ident})
        LOG.info("The picture of her own is taken out again")
        self._tell(TAKEN_BACK, self.host.runtime.snapshot.scope.epoch, response=True)

    def worth_it(self, why):
        """Another reason than those of ``_notice`` for which this moment may be worth one."""
        self.worth = why, self.clock()

    def _nudges(self, now):
        """She is told that this is such a moment, and takes one, or doesn't."""
        why = self.worth[0] if self.worth is not None else ""
        if why and self.host.hers.free(now) and self.snaps.may_nudge(now, why) and self._good_moment(now) and self._tell(dict(kind="a_picture", now=why, delivery=NUDGE), self.host.runtime.snapshot.scope.epoch, response=True, lasts=4.):
            self.snaps.nudge(now, why)
            self.host.hers.begins(now, "a picture")
            self.counts["asked"] += 1

    def _asks(self, now):
        self._notice(now)
        if self.snaps is not None:
            return self._nudges(now)
        if self.worth is not None and not self.asked and self._good_moment(now):
            self.asked = self._tell(dict(kind="a_picture", now=self.worth[0], delivery=ASK), self.host.runtime.snapshot.scope.epoch, response=True, lasts=4.)
            self.counts["asked"] += self.asked

    def _between_us(self, now):
        """Whoever says shortly after a picture that something is between the two of them means the picture as well."""
        self.open = {i: (at, who) for i, (at, who) in self.open.items() if now - at < SECRET_S}
        until, name = self.memory.secret
        for ident in [i for i, (_, who) in self.open.items() if until > now and name in who]:
            del self.open[ident]
            self._later(functools.partial(Album.only_for, ident=ident, name=name))

    def _notice(self, now):
        """A first hat, somebody new, a game that she has won. Nothing else is worth asking for."""
        why, talk, keepsake = None, self.host.talk, self.host.keepsake
        new = [t for t in talk.turns if t.n > self.heard]
        self.heard = talk.count
        if any((BEATEN if t.who == LOOPY else LOST).search(t.text) for t in new):
            why = "You've just won a game."
        hat = self.host.hats.hat if self.host.hats is not None else None
        if hat is not None and hat.on and (hat.since is None or now - hat.since > HAT_S) and not self._had_a_hat():
            why = "You're wearing a hat, and it would be the first hat in your album."
        known = {n.casefold() for n in self.known()}
        if stranger := next((p for p in keepsake.people if p.by == "said" and p.met and p.name and p.name.casefold() not in known), None):
            why = f"You've just met {stranger.name}."
        if self.snaps is not None and why in self.snaps.worth:
            why = None  # she knows that one, and it may not hide another
        if why is not None and (self.worth is None or self.worth[0] != why):
            self.worth = why, now
        if self.worth is not None and now - self.worth[1] > WORTH_S:
            self.worth = (self.worth[0], -math.inf)  # it stays known, so that it is not taken for new

    def _had_a_hat(self):
        return any("hat" in {*gist(m.what), *self.album.rows[m.id].get("words", ())} for m in self.album)

    def _good_moment(self, now):
        host, keepsake = self.host, self.host.keepsake
        provider, mind = host.provider, getattr(host.body_policy, "judging", None)
        if host.runtime.snapshot.state != State.ENGAGED or provider is None or not provider.silent or self.work is not None and not self.work.done():
            self.quiet_at = now
            return False
        here = keepsake.here(now)
        if now - self.quiet_at < QUIET_S or not 0 <= now - self.worth[1] <= WORTH_S or mind is None or mind.carried or now - mind.began < AWAKE_S or not here or any(p.unkept for p in here):
            return False
        return not self.rough(now) and (self.snaps is not None or not any(SAYS_NO.search(t.text) for t in host.talk.turns if t.who != LOOPY))

    def rough(self, now):
        """Whether somebody is sad or cross here, or has told her something in confidence, now or a while ago."""
        mind = getattr(self.host.body_policy, "judging", None)
        if mind is None:
            return True
        feel = mind.judge.read.watcher.feel
        return mind.downcast or any({*key[:2]} & ROUGH and feel.t - at < ROUGH_S for key, at in feel.began.items()) or self.memory.secret[0] + ROUGH_S >= now

    # Telling.

    def _tell(self, content, epoch, *, response, lasts=12.):
        if self.withdrawn:
            return False
        provider = self.host.provider
        if provider is None or not hasattr(provider, "enqueue_context"):
            return False
        runtime = self.host.runtime
        return provider.enqueue_context(encode(dict(kind="response_opportunity", content=content) if response else content), provenance=f"album:{next(self.serial)}", response=response,
                                        expires_at=self.clock() + lasts, applicable=lambda: not self.withdrawn and runtime.snapshot.scope.epoch == epoch and runtime.snapshot.state == State.ENGAGED)

    def status(self):
        return dict(self.counts, pictures=sum(1 for _ in self.album))
