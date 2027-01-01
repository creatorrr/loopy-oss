"""Taking pictures for her album while she is awake, and looking at one of them again.

    photographer = Photographer(host, album, exposure=policy.exposure)
    photographer.offer_frame(frame, received_at=.., sequence=..)     every camera picture. It keeps none but those of a burst
    photographer.wish("take", "people", body=.., called_off=..)      what somebody has asked for, or has said yes to
    await photographer.run("think_back", dict(question=".."))        as ``book.memory.Memory.run``, with the picture if there is one of that
    await photographer.attend()                                      for as long as Play runs: whether a moment is worth a picture

A picture is taken because somebody asks for it, or says yes when she asks. She may ask once in a visit, for a first hat, somebody new or a game that she has won, and never
while somebody is sad, cross or telling her something in confidence. One yes is enough for everybody: it is about the moment.

She counts down as she likes, or not at all. The body holds still the way it does for anybody who asks for that, a second of what the camera brings anyway is kept, and the best
of it becomes the picture (``perception/best_shot.py``). The others are gone at once. Then she sees it in the camera's place, and what she says about it is its line.
Names are those that this computer knows by the face.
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

from loopy.book.album import NEWEST, OF_PICTURES, SURELY, Album
from loopy.book.memory import GONE, ON_ITS_WAY, SECRET_S
from loopy.book.night import odd
from loopy.book.shelf import ANYONE, Shelf
from loopy.judgment.watch import BEATEN, LOST
from loopy.perception.best_shot import Finder, Shot, choose
from loopy.providers import gpt_tools
from loopy.providers.gpt_context import encode
from loopy.providers.talk_notes import LOOPY, TURNS, gist, spoken
from loopy.runtime.runtime import State

LOG = logging.getLogger("loopy.album")
HOLD_S = 15.  # the longest the body waits for the picture
BEGINS_S, COUNTS_S = 3.5, 7.  # so long she may take to begin to count, and to count
AFTER_S = 2.  # and to begin, if she was still saying something else when she was told
BURST_S, APART_S, SHOTS = 1.2, .045, 24  # seconds of pictures, how far apart, and at most so many
LOST_S = 4.  # and nobody waits longer for them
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
ROUGH, ROUGH_S = frozenset({"bad_news", "scold", "argue"}), 900.  # a sad evening isn't over because somebody has begun a game. Nor is one with a confidence
SAYS_NO = re.compile(r"\b(?:no|not|don['’]?t|never|stop|without)\b[^.!?]{0,30}\b(?:picture|photo|camera)s?\b", re.I)
A_PICTURE = re.compile(r"\b(?:picture|photo|photograph|snapshot|selfie)s?\b", re.I)
STILL = "direct_body", {k: v for k, v in gpt_tools.normalize("perform", dict(steps=[dict(skill="freeze", for_s=HOLD_S)]))[1].items() if k != "correction"}  # which is for the voice, and the body refuses it
GOES_ON = gpt_tools.normalize("body_action", dict(action="release"))
READY = dict(kind="your_camera", now="You're holding still and about to take the picture they want.",
             delivery="Count down in a few words of your own, or say nothing. It's taken when you stop talking. Then be quiet: you see it some seconds later, and until then nothing has gone wrong.")
LOOK = "Say its line for the album out loud: one dry sentence of your own, at most twelve words, about what is funny in it. Nothing before or after it, and no question."
BACK = "The picture is on your camera for a moment. It is from then, not now. Tell what they wanted, short, as somebody who looks at an old photo. Say nobody's name but those here."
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

    def __init__(self, photographer, jpeg):
        self.photographer, self.jpeg = photographer, jpeg

    @property
    def revision(self):
        return self.photographer.revision

    def card(self, _now):
        return None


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

    def __init__(self, host, album, *, exposure=lambda received: (received, None), finder=Finder, known=lambda: (), wall=time.time):
        self.host, self.album, self.exposure, self.finder, self.known, self.clock, self.wall = host, album, exposure, finder, known, host.clock, wall
        self.work, self.began = None, -math.inf  # the picture that is being taken, and since when
        self.burst, self.since = None, math.inf  # the pictures since then, while one is
        self.mine, self.open = [], {}  # those of this visit, as (id, when), and those of which somebody may still say that they are for her alone
        self.there, self.done = (), -math.inf  # who was in view until the last burst was over, as (when last, who), and when that was
        self.around, self.unsaid = {}, 0  # {id: {number of a turn: the words that came from it}}, and how often something said was forgotten
        self.out_at = -math.inf  # when one was taken out last
        self.seen = "", -math.inf  # which picture she looked at last, and when
        self.revision = 0  # grows when one is taken out, so that it is not shown a moment later
        self.asked, self.worth = False, None  # whether she has had her one chance to ask, and (why, since when) this moment is worth it
        self.heard, self.quiet_at, self.gone = 0, -math.inf, len(album.shelf.gone)
        self.serial, self.lock, self.tasks, self.jobs = itertools.count(1), asyncio.Lock(), set(), 0
        self.counts = dict(taken=0, called_off=0, taken_out=0, shown=0, asked=0)

    @property
    def memory(self):
        return self.host.memory

    @property
    def era(self):
        return self.memory.era

    # What somebody asks for.

    def wish(self, what, of="people", *, body=lambda how, request: None, called_off=lambda by=None: False):
        """Answers at once, as for any function. ``body`` passes a request on to the body, and ``called_off`` says whether they have changed their minds: "wait", or "stop" if they have
        told her to stop, which the body has obeyed already. With ``by`` only what they have said by then counts."""
        now = self.clock()
        if what == "not_that_one":
            return self._not_that_one(now)
        if self._taking():
            return dict(accepted=False, status="already_handled", result="She is about to take one already. Nothing is open.")
        if self.work is not None:
            self.work.cancel()  # she may still have been looking at the last one
        keepsake = self.host.keepsake
        if any(p.unkept and now - p.seen < 3. for p in keepsake.people):
            return dict(accepted=False, status="not_taken", result="Not taken. Somebody in view has asked to be forgotten, and a picture would keep them. She can say so kindly.")
        if of == "people" and not any(p.met and now - p.seen < NEAR_S for p in keepsake.people):  # a face that is lost for some seconds is no empty room
            return dict(accepted=False, status="nobody_in_view", result="Not taken. Nobody is in view. Ask them to come in front of her, and then they can ask again.")
        self.began = now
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

    # Taking one.

    def offer_frame(self, frame, *, received_at, sequence):
        if self.burst is None or len(self.burst) >= SHOTS:
            return
        at, _ = self.exposure(received_at)
        last = self.burst[-1] if self.burst else None
        if at < self.since or last is not None and (at - last.at < APART_S or np.array_equal(last.frame[::16, ::16], frame[::16, ::16])):  # a link that stands still brings the same one again
            return
        around = [self.exposure(received_at + s)[1] for s in (-.08, .08)]
        pace = None if None in around else max(abs(a - b) for a, b in zip(*(p[:3] for p in around), strict=True)) / .16
        self.burst.append(Shot(frame, at, pace))

    def _quiet(self):
        """Whether nobody is saying anything, as far as it is written down."""
        return self.host.provider is None or self.host.provider.silent

    def _speaks(self):
        """Whether she does herself. In a room full of people it is only by this that the picture comes when she has counted to the end."""
        return self.host.provider is not None and self.host.provider.speaking

    def _wanted(self, epoch, called_off):
        now = self.host.runtime.snapshot
        return now.state == State.ENGAGED and now.scope.epoch == epoch and self.host.provider is not None and not called_off()

    async def _take(self, people, body, called_off):
        epoch, finder, held = self.host.runtime.snapshot.scope.epoch, self.finder(), True
        warm = asyncio.create_task(asyncio.to_thread(self._warm, finder))
        try:
            body("still", STILL)
            self._tell(READY, epoch, response=True)
            shots = await self._shoot(epoch, called_off)
            if called_off() != "stop":  # whoever has told her to stop wants her to keep still
                body("goes_on", GOES_ON)
            held = False
            await warm
            if not self._wanted(epoch, called_off):
                return self._called_off(epoch)
            if any(p.unkept for _, p in self.there):
                return self._tell(dict(kind="your_camera", now="You've taken no picture. Somebody has come into view who has asked to be forgotten.", delivery="Say so kindly, in a few words."), epoch, response=True)
            if not shots:
                return self._tell(dict(kind="your_camera", now="No picture came of it. Your camera brought nothing just now.", delivery="Say so in a few words. They can ask again."), epoch, response=True)
            began = self.clock()
            shot, seen = await asyncio.to_thread(choose, shots, finder.look)
            LOG.info("A picture is taken: the best of %d, %d faces, %.1f s to choose%s", len(shots), len(seen.faces), self.clock() - began, f", {seen.trouble}" if seen.trouble else "")
            if people and not (seen.faces or self.there or seen.trouble):
                seen = seen._replace(trouble="nobody can be found on it")
            done, late = self.done, lambda: self.clock() < done + LATE_S and called_off(done)  # what was said before the picture is often written down only after it
            if late():
                return self._called_off(epoch)
            taken = await self._keep(shot, seen, people)
            await self._see(taken, seen, epoch, late)
        except Exception as wrong:
            LOG.error("Nothing came of a picture (%s)", type(wrong).__name__)
            self._tell(dict(kind="your_camera", now="Something went wrong with the picture on this computer.", delivery="Say so in a few words."), epoch, response=True)
        finally:
            if held and called_off() != "stop":
                body("goes_on", GOES_ON)
            self.burst = None
            await asyncio.shield(asyncio.gather(warm, return_exceptions=True))
            await asyncio.shield(asyncio.to_thread(finder.close))

    def _called_off(self, epoch):
        self.counts["called_off"] += 1
        self.asked = True  # and nobody who has said no is asked today
        self._tell(dict(kind="your_camera", now="You've got no picture, because somebody said wait or no. They can ask again."), epoch, response=False)
        LOG.info("No picture: it was called off")

    @staticmethod
    def _warm(finder):
        try:
            finder.open()
        except Exception as wrong:  # then the sharpest picture has to do
            LOG.warning("Nobody will find faces in the pictures (%s)", type(wrong).__name__)

    async def _shoot(self, epoch, called_off):
        """She says what she wants to say, and as soon as she is quiet the pictures count. What she was saying already when she was told is not her counting."""
        async def as_long_as(quiet, seconds):
            until = self.clock() + seconds
            while self.clock() < until and self._wanted(epoch, called_off) and self._speaks() is not quiet:
                await asyncio.sleep(.05)
        if early := self._speaks():
            await as_long_as(False, COUNTS_S)
        await as_long_as(True, AFTER_S if early else BEGINS_S)
        await as_long_as(False, COUNTS_S)
        self.burst, self.since = [], self.clock()
        while self._wanted(epoch, called_off) and self.clock() < self.since + LOST_S and not (self.burst and self.burst[-1].at >= self.since + BURST_S or len(self.burst) >= SHOTS):
            await asyncio.sleep(.03)
        shots, self.burst, self.done = self.burst, None, self.clock()
        held = max(self.began + 1., self.since - VIEW_S)  # her head has been still since then, and soon it turns to somebody who isn't in the picture
        self.there = sorted(((p.seen, p) for p in self.host.keepsake.people if p.seen >= held and (p.met or p.unkept)), key=lambda row: -row[0])
        return shots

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

    async def _show(self, jpeg):
        provider = self.host.provider
        reminder = getattr(provider, "reminder", None)
        if reminder is None:
            return False
        reminder.show(jpeg, self.revision, self.clock(), Card(self, jpeg))
        reminder.until = self.clock() + SHOWS_S
        self.counts["shown"] += 1
        await asyncio.sleep(SEES_S)
        return True

    async def run(self, name, args):
        """What comes back when she thinks back. If there is a picture of that she looks at it first."""
        question = args["question"]
        lately = self.seen[0] if self.clock() - self.seen[1] < AGAIN_S else ""
        room = self.memory.room(self.clock())
        fit, moment = await asyncio.to_thread(copy.copy(self.album).fits, question, room, lately)  # with hundreds of pictures that takes a while, and her body waits for nobody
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
        await self._show(await asyncio.to_thread(mounted, jpeg, moment))
        known = f"{more['text']} " if more.get("status") == "found" else ""
        return dict(status="found", text=known + self.album.tells(moment), tell=BACK if again or fit >= SURELY or A_PICTURE.search(question) else MAYBE + BACK)

    # Whether she asks.

    async def attend(self):
        """Nothing here is needed for anything else. So whatever goes wrong is told once and stays here: a service that ends takes all of Play along."""
        self._later(Album.sweep)
        self.unsaid, wrong = self.host.talk.revision, set()
        try:
            while True:
                await asyncio.sleep(.25)
                for part in (self._forgets, self._between_us, self._asks):
                    try:
                        part(self.clock())
                    except Exception as why:
                        if part.__name__ not in wrong:
                            LOG.error("Something is wrong with her album: %s (%s)", part.__name__, type(why).__name__)
                            wrong.add(part.__name__)
        finally:
            if self.work is not None:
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

    def _asks(self, now):
        self._notice(now)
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
        if self.host.hats is not None and self.host.hats.hat.on and not self._had_a_hat():
            why = "You're wearing a hat, and it would be the first hat in your album."
        known = {n.casefold() for n in self.known()}
        if stranger := next((p for p in keepsake.people if p.by == "said" and p.met and p.name and p.name.casefold() not in known), None):
            why = f"You've just met {stranger.name}."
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
        if now - self.quiet_at < QUIET_S or not 0 <= now - self.worth[1] <= WORTH_S or mind is None or now - mind.began < AWAKE_S or not here or any(p.unkept for p in here):
            return False
        feel = mind.judge.read.watcher.feel
        rough = mind.downcast or any({*key[:2]} & ROUGH and feel.t - at < ROUGH_S for key, at in feel.began.items())
        return not rough and self.memory.secret[0] + ROUGH_S < now and not any(SAYS_NO.search(t.text) for t in host.talk.turns if t.who != LOOPY)

    # Telling.

    def _tell(self, content, epoch, *, response, lasts=12.):
        provider = self.host.provider
        if provider is None or not hasattr(provider, "enqueue_context"):
            return False
        runtime = self.host.runtime
        return provider.enqueue_context(encode(dict(kind="response_opportunity", content=content) if response else content), provenance=f"album:{next(self.serial)}", response=response,
                                        expires_at=self.clock() + lasts, applicable=lambda: runtime.snapshot.scope.epoch == epoch and runtime.snapshot.state == State.ENGAGED)

    def status(self):
        return dict(self.counts, pictures=sum(1 for _ in self.album))
