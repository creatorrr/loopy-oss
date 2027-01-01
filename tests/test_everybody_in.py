"""Everybody is in the picture, and a small shutter and a blink of her head say when it is: where she looks, how she turns there and back, what ends it, and that her own ears know the shutter.
Everybody here is made up, and time is virtual."""
import asyncio
import json
import math
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.book.album import Album
from loopy.book.shelf import Room as Hears
from loopy.book.shelf import Shelf
from loopy.contracts.embodiment import valid_body_args
from loopy.judgment.meant import Line
from loopy.judgment.mind import LiveMind
from loopy.motion.expression import FIELDS
from loopy.motion.look_around import ARRIVE_S
from loopy.motion.motion_stream import ACCEL, SPEED
from loopy.motion.stream_body import StreamBody
from loopy.perception import framing
from loopy.perception.best_shot import Shot, choose
from loopy.perception.framing import WIDE, One, about, fit, holds
from loopy.perception.keepsake import Keepsake
from loopy.perception.views import HFOV
from loopy.providers import gpt_tools
from loopy.providers.gpt_context import APPEND_BYTES, encode
from loopy.providers.talk_notes import LOOPY, TalkNotes
from loopy.runtime import album as taking
from loopy.runtime.album import Photographer
from loopy.runtime.lookout import Lookout
from loopy.sound import SoundPlayer
from loopy.sound.click import LOUD, RATE, click
from loopy.sound.room import Halt, Named, RoomEars
from tests import test_look_around, test_stops
from tests.test_cheers import mistaken
from tests.test_look_around import Ears, Room, room_play
from tests.test_room_ears import needs_nets
from tests.test_stream_body import STARTER, bank, virtual  # noqa: F401
from tests.test_who_speaks import ADA, BEA, says, the_two

HOME = ("Ada", "Bruno")
YAW, PITCH, LEFT = (FIELDS.index(f) for f in ("yaw", "pitch", "left"))


# Where to look.


def one(yaw, **more):
    return One(yaw, -9., 8., **more)


def test_everybody_is_in_and_she_turns_no_farther_than_she_has_to():
    ada, bruno = one(12.), one(-28.)
    view = fit([ada, bruno], ada)
    assert view.yaw == -8. and set(view.within) == {ada, bruno} and not view.without and all(holds(o, view.yaw, view.pitch) for o in view.within)
    assert fit([ada], ada).yaw == 12. and fit([], None) is None


def test_if_they_do_not_all_fit_whoever_asked_is_in_with_as_many_as_there_is_room_for():
    ada, bruno, cleo = one(40.), one(-5.), one(-40.)
    for first, there in ((ada, {ada, bruno}), (cleo, {bruno, cleo})):
        view = fit([ada, bruno, cleo], first)
        assert set(view.within) == there and len(view.without) == 1
    assert fit([ada, bruno, cleo], ada).yaw == 15. and holds(one(-10.), 15., -9.)  # the room that is left over is on the side of whoever has to come closer
    left, right, heard = one(30.), one(-30.), one(5., seen=False)
    assert set(fit([left, heard, right], left).within) == {left, heard} and framing.side(right, 20.) == "to your right" and framing.side(left, 20.) == "to your left"
    near, far = one(0.), one(45.)._replace(seen=False)
    assert set(fit([near, far, one(-45.)], near).within) == {near, one(-45.)}  # whom she sees counts for more than whom she only remembers


def test_nobody_gets_into_a_picture_who_does_not_want_to_be_in_one():
    ada, shy = one(12.), one(-25., shy=True)
    assert fit([ada, shy], ada) is None and fit([ada, one(-70., shy=True)], ada).within == (ada,)


def test_she_never_turns_farther_than_any_other_look():
    ada, bruno = one(80.), one(50.)
    view = fit([ada, bruno], bruno, lambda yaw, pitch: (min(yaw, 40.), pitch))
    assert view.yaw == 40. and view.within == (bruno,) and view.without == (ada,)


def face(yaw, pitch=-9., wide=.12, gaze=0.):
    x = .5 + (gaze - yaw) / HFOV
    return SimpleNamespace(yaw=yaw, pitch=pitch, x=x - wide / 2, y=.4, width=wide, height=.2)


def looked(keepsake, since, seconds, *yaws, gaze=0.):
    """She has seen these faces twice a second for so long. Each has a top of its own colour."""
    for n in range(round(seconds * 2)):
        frame = np.full((72, 128, 3), 90, np.uint8)
        faces = [face(y, gaze=gaze) for y in yaws]
        for y, f in zip(yaws, faces, strict=True):
            frame[:, max(0, round(f.x * 128)):round((f.x + f.width) * 128)] = TOPS[round(y / 10) % len(TOPS)]
        keepsake.look(since + n / 2, frame, faces)
    return since + seconds


TOPS = [(200, 40, 40), (40, 200, 40), (40, 40, 200), (200, 200, 40), (200, 40, 200), (40, 200, 200), (240, 240, 240)]


def test_whoever_was_just_beside_the_picture_is_there_still_and_whoever_left_it_is_not():
    k = Keepsake()
    now = looked(k, 100., 3., 40., gaze=40.)
    now = looked(k, now, 5., 0.)
    assert [(round(o.yaw), o.seen) for o in about(k, now, 0.)] == [(0, True), (40, False)]
    assert [round(o.yaw) for o in about(k, now, 20.)] == [0]  # she looks there now, and nobody is
    assert [round(o.yaw) for o in about(k, now + 60., 0.)] == []
    heard = [(now - 3., -50., "Cleo"), (now - 3., -5., "Dora"), (now - 90., 70., "Emil"), (now - 1., 46., ""), (now - 1., 75., "Finn")]
    assert [(round(o.yaw), o.name) for o in about(k, now, 0., heard)] == [(0, ""), (40, ""), (-50, "Cleo")]  # one is out of view, one hides, one has long been quiet, and two are the one who was seen there


def test_a_shoulder_at_the_rim_is_somebody_and_a_face_that_the_eyes_see_too_is_nobody_else():
    k = Keepsake()
    now = looked(k, 100., 3., 0.)
    crowd = about(k, now, 0., glimpsed=[(2., "Ada"), (34., "")])
    assert [(o.yaw, o.seen) for o in crowd] == [(0., True), (34., True)] and fit(crowd, crowd[0]).yaw > 10.


def test_whoever_has_only_changed_seats_is_there_once():
    k = Keepsake()
    now = looked(k, 100., 3., 60., gaze=40.)
    now = looked(k, now, 5., -10.)  # -10 and 60 wear the same
    assert TOPS[6] == TOPS[-1] and [round(o.yaw) for o in about(k, now, 0.)] == [-10]


def test_whoever_asked_is_there_though_nothing_sees_their_face_and_is_not_left_for_somebody_beside():
    k = Keepsake()
    now = looked(k, 100., 3., -55., gaze=-40.)
    assert [round(o.yaw) for o in about(k, now + 4., 12.)] == [-55]  # who has only bent down
    crowd = about(k, now + 4., 12., asker=12.)
    view = fit(crowd, min(crowd, key=lambda o: abs(o.yaw - 12.)))
    assert [round(o.yaw) for o in crowd] == [-55, 12] and holds(crowd[1], view.yaw, view.pitch) and [round(o.yaw) for o in view.without] == [-55]
    assert [round(o.yaw) for o in about(k, now + 4., 12., asker=-70.)] == [-55]  # that is them: the microphones are farther off out of view


def test_beside_somebody_tall_a_child_is_said_to_be_too_far_down_and_whoever_asked_is_whole():
    reach = lambda yaw, pitch: (yaw, max(-14., min(11., pitch)))  # noqa: E731
    tall, child = One(12., -26., 8.), One(-8., 16., 8.)
    for first, other, where in ((tall, child, "too far down"), (child, tall, "too high up")):
        view = fit([tall, child], first, reach)
        assert view.within == (first,) and view.without == (other,) and holds(first, view.yaw, view.pitch) and framing.side(other, view.yaw, view.pitch) == where
    low = child._replace(pitch=9.)
    assert set(fit([tall, low], tall, reach).within) == {tall, low}
    assert fit([One(0., -34., 8.)], None, reach).within  # nothing helps against that, so nobody has to hear of it


# Who asked, who is about, and who is only on the telephone.

CALL = ["Hello? Yes hi it's me with the geese", "No I am still on the mast", "Yeah he said that at the regatta already", "I will call you back at high tide"]


def known(v, now, gaze):
    k = Keepsake()
    looked(k, now - 3., 3., 13., gaze=gaze)
    asker, words = v.mind.asked_from(now, taking.WISHED)
    return about(k, now, gaze, v.mind.aside(now), [(bearing, called) for _, called, bearing, _ in v.mind.here()], v.mind.telephoning(), asker), asker, words


@pytest.mark.parametrize("where", [-62., -100., 170.])
@pytest.mark.parametrize("lines", [2, 4])
def test_nobody_turns_to_whoever_is_only_on_the_telephone_nor_calls_them(bank, virtual, where, lines):  # noqa: F811
    async def run(p, v, told):
        for words in CALL[:lines]:
            await says(p, v, words, ADA, where, seconds=1.8)
            await asyncio.sleep(3.)
        await says(p, v, "Loopy take a picture of us please", BEA, 13., seconds=1.6)
        await asyncio.sleep(1.4)
        crowd, asker, _ = known(v, p.host.clock(), 13.)
        assert [round(o.yaw) for o in crowd] == [13] and abs(asker - 13.) < 2., crowd
    virtual(the_two(bank, run, ada=where))


@pytest.mark.parametrize(("who", "busy"), [("", True), ("p1", False)])
def test_a_line_of_which_nobody_knows_whose_it_is_answers_nobody(who, busy):
    """Every other line of a telephone call behind her may be one, and she must not turn to it or call whoever is on it."""
    mind = LiveMind()
    watcher = mind.judge.read.watcher
    watcher.listener.lines = {began: Line(began, began + 2., words, by) for began, words, by in ((10., CALL[0], ""), (13., CALL[1], who), (16., CALL[2], ""))}
    watcher.ballots = {began: dict(voice="Ada") for began in (10., 16.)}
    watcher.unseen["Ada"] = 18., -100.
    assert bool(mind.telephoning()) == busy != bool(mind.aside(mind.began + 20.))


def test_whoever_talks_with_the_others_from_beside_her_view_is_to_be_in_the_picture(bank, virtual):  # noqa: F811
    async def run(p, v, told):
        for _ in range(2):
            await says(p, v, "This harp has gone quite flat by now", ADA, -100., seconds=1.8)
            await says(p, v, "And does it float at all", BEA, 13., seconds=1.6)
        await asyncio.sleep(2.)
        await says(p, v, "Loopy take a picture of us please", BEA, 13., seconds=1.6)
        await asyncio.sleep(1.4)
        crowd, asker, _ = known(v, p.host.clock(), 13.)
        assert [o.name for o in crowd if not o.seen] == ["Ada"] and abs(asker - 13.) < 2., crowd
    virtual(the_two(bank, run, ada=-100.))


@pytest.mark.parametrize("words", ["Yes I will call you back ashore then", "And then he told her that it floats", "Hello Uncle it's me I am still on the mast"])
@pytest.mark.parametrize("where", [-62., 170.])
def test_whoever_asked_is_not_whoever_has_talked_since(bank, virtual, words, where):  # noqa: F811
    async def run(p, v, told):
        await says(p, v, "Loopy take a picture of us please", BEA, 13., seconds=1.6)
        await says(p, v, words, ADA, where, seconds=2.)
        await asyncio.sleep(1.6)
        asker, said = v.mind.asked_from(p.host.clock(), taking.WISHED)
        assert abs(asker - 13.) < 2. and "picture" in said
    virtual(the_two(bank, run, ada=where))


@pytest.mark.parametrize(("words", "alone"), [("Take a picture of me.", True), ("Loopy, take a picture of me, will you?", True), ("take a photo of just me please", True), ("a picture of me with my new trombone", True),
                                              ("Take a picture of me and Bruno.", False), ("one of me, Bruno and Cleo", False), ("a picture of me with Bruno", False), ("Take a picture of us!", False), ("", False)])
def test_a_picture_of_me_is_for_nobody_else(words, alone):
    assert bool(taking.OF_ME.search(words)) == alone


# On the body.


class Voice:
    """The voice says what it is told to say about a picture, a second later, for so many seconds."""

    def __init__(self, talk, seconds=1.6):
        self.talk, self.seconds, self.told, self.until, self.interaction_status = talk, seconds, [], (-math.inf, -math.inf), "IDLE"
        self.before = -math.inf  # until when she is still at something that she had begun before

    @property
    def silent(self):
        now = time.monotonic()
        if self.until[1] <= now and self.until[1] > 0:
            self.until = -math.inf, -math.inf
            self.talk.hear(now, f"a{now}", LOOPY, "Three, two, one.")
        return not self.until[0] <= now < self.until[1] and now >= self.before

    @property
    def speaking(self):
        return not self.silent

    def enqueue_context(self, text, *, response=False, applicable=lambda: True, **_):
        if applicable():
            told = json.loads(text)
            self.told.append(told.get("content", told))
            if response and told["content"]["kind"] == "your_camera":
                self.until = time.monotonic() + 1., time.monotonic() + 1. + self.seconds
        return True


class Group:
    """Who is there, each at ``where(t)`` degrees, or None for whoever isn't. The camera sees them if the head looks there, and the keepsake twice a second."""

    def __init__(self, *people):
        self.people = [p if callable(p) else (lambda t, p=p: p) for p in people]

    def seen(self, now, yaw):
        spots = [(n, where(now)) for n, where in enumerate(self.people)]
        return [(n, at) for n, at in spots if at is not None and abs(at - yaw) < HFOV / 2 - 4.]


@asynccontextmanager
async def posing(bank, tmp_path, monkeypatch, *people, said=1.6, asked=None):  # noqa: F811
    """She is awake before these people, with an album, a loudspeaker and a neck that has play and comes late."""
    async with room_play(bank, Room()) as s:
        host, policy, group = s.p.host, s.p.policy, Group(*people)
        shelf = Shelf(tmp_path / "book")
        shelf.write("book", dict(home=list(HOME), reads=[], ids={}, pages=[]))
        shelf.load()
        talk = host.talk = TalkNotes()
        host.keepsake, host.provider = Keepsake(), Voice(talk, said)
        host.provider.told = []
        host.memory = SimpleNamespace(secret=(-math.inf, ""), era=0, shelf=shelf, room=lambda now: Hears(frozenset(HOME)), names=lambda: HOME)
        host.hats = None
        player, audio, s.heard = SoundPlayer(), host.audio, []
        player.attach(audio)
        host.sound_player, audio.sound_ahead = player, lambda: 0.
        s.photographer = host.album = Photographer(host, Album(shelf), exposure=policy.exposure, finder=Finder, known=lambda: HOME)
        s.asked, s.group, s.player = [], group, player
        monkeypatch.setattr(taking, "SEES_S", .2)
        p = s.p

        async def film():
            number = 0
            while True:
                await asyncio.sleep(1 / 15)
                number += 1
                now, yaw = time.monotonic(), s.neck.at[YAW]
                frame = np.random.default_rng(number).integers(0, 255, (72, 128, 3), np.uint8)
                s.photographer.offer_frame(frame, received_at=now, sequence=number)
                if number % 7 == 0:
                    frame = np.full((72, 128, 3), 90, np.uint8)
                    seen = group.seen(now, yaw)
                    faces = [face(at, gaze=yaw) for _, at in seen]
                    for (n, _), f in zip(seen, faces, strict=True):
                        frame[:, max(0, round(f.x * 128)):max(0, round((f.x + f.width) * 128))] = TOPS[n]
                    host.keepsake.look(now, frame, faces)
                    near = min(faces, key=lambda f: abs(f.yaw - yaw), default=None)
                    p.face = near and (near.yaw, near.pitch)

        async def speaker():
            while True:
                await asyncio.sleep(.02)
                if player.mixer.wants_idle() and np.abs(player.mixer.mix(np.zeros(480, np.float32))).max() > 0:
                    player.mixer.mark_admitted(player.mixer.serial, time.monotonic())
                    s.heard.append(time.monotonic())

        def body(how, request):
            s.asked.append((how, request[1]))
            assert request[0] == "direct_body" and valid_body_args(*request)
            return p.ask(lease=90., **request[1])

        def take(called_off=lambda by=None: False):
            s.since = time.monotonic()
            return s.photographer.wish("take", "people", body=body, called_off=called_off)
        s.take = take
        jobs = [asyncio.create_task(job()) for job in (film, speaker)]
        try:
            await asyncio.sleep(4.)
            yield s
            for job in jobs:
                assert not job.done(), job
            assert p.body.total_failures == 0 and len(p.robot.writers) == 1
        finally:
            if s.photographer.work is not None:
                s.photographer.work.cancel()
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, *filter(None, [s.photographer.work]), return_exceptions=True)


class Fitted:
    """The neck as it was fitted to the robot: it sticks, comes late and stands off. With a seed one of many that may be like it."""

    def __init__(self, motion, seed=None):
        from body_gym.v70.plant import Plant
        self.motion = motion
        self.plant = Plant(seed, self.told())
        self.at = self.plant.measured.astype(float)

    def told(self):
        return np.array([getattr(self.motion.pose, f) for f in FIELDS])

    def step(self, _dt):
        self.at = self.plant.step(self.told()).astype(float)

    def pose(self):
        return type(self.motion.pose)(*self.at.tolist())


async def watched(s, seconds):
    """(when, where her head really is, where it was sent) every 20 ms, for so long from the first sound of the shutter on, and .5 s before it."""
    rows = []
    while not s.heard or time.monotonic() < s.heard[0] + seconds:
        rows.append((time.monotonic(), s.neck.at.copy(), np.array([getattr(s.p.motion.pose, f) for f in FIELDS])))
        await asyncio.sleep(.02)
        assert time.monotonic() < s.since + 20.
    at, *rest = (np.array(column) for column in zip(*rows, strict=True))
    kept = at > s.heard[0] - .5
    return at[kept] - s.heard[0], *(r[kept] for r in rest)


class Finder:
    def open(self):
        pass

    close = open

    def look(self, frame):
        return dict(faces=[])


async def taken(s, seconds=20.):
    """Until the pictures of the burst are there. When it began, and how she stood until the shutter went."""
    await s.p.until(lambda: s.photographer.burst is not None, seconds)
    began, rows = time.monotonic(), []
    while s.photographer.burst is not None and time.monotonic() < s.photographer.since + taking.CLICK_S:
        rows.append(s.neck.at[:3].copy())
        await asyncio.sleep(.02)
    await s.p.until(lambda: s.photographer.burst is None, 5.)
    return began, np.array(rows)


def inside(s, rows):
    """How many of the group are wholly in the picture from there."""
    return len(s.group.seen(time.monotonic(), float(np.median(rows[:, 2]))))


def test_two_of_whom_one_sits_beside_the_picture_are_both_in_it_and_she_looks_back(bank, virtual, tmp_path, monkeypatch):  # noqa: F811
    seen = {}

    async def session():
        for name, people in dict(alone=(12.,), two=(12., -30.)).items():
            async with posing(bank, tmp_path / name, monkeypatch, *people) as s:
                if name == "two":  # she has seen the other one a moment ago
                    looked(s.p.host.keepsake, time.monotonic() - 6., 2.5, -30., gaze=-30.)
                before = s.p.motion.pose.yaw
                assert abs(before - 12.) < 2.5 and s.take()["accepted"]
                began, rows = await taken(s)
                assert inside(s, rows) == len(people) and np.ptp(rows, 0).max() < .8, np.ptp(rows, 0)
                assert len(s.heard) and abs(s.heard[0] - began - taking.CLICK_S) < .06 and .25 < s.heard[-1] - s.heard[0] < .4
                await asyncio.sleep(2.5)
                assert abs(s.p.motion.pose.yaw - before) < 2.5 and s.p.body.run is None
                seen[name] = began - s.since, [how for how, _ in s.asked]
    virtual(session())
    assert seen["alone"][1] == ["still", "goes_on"] and seen["two"][1] == ["turn"]
    assert seen["two"][0] < seen["alone"][0] + 2.


@pytest.mark.parametrize("turns", [False, True])
@pytest.mark.parametrize("seed", [None, 1, 2, 3, 4, 5])
def test_with_the_shutter_she_blinks_once_and_no_picture_shows_it(bank, virtual, tmp_path, monkeypatch, turns, seed):  # noqa: F811
    """On the fitted neck and on others that may be like it: with the shutter comes one quick small dip in place."""
    pytest.importorskip("body_gym.v70.plant")
    monkeypatch.setattr(test_look_around, "Neck", lambda motion: Fitted(motion, seed))
    offered = []

    def chooses(shots, look, **more):
        offered.append((shots, more["clicked"], choose(shots, look, **more)[0]))
        return choose(shots, look, **more)
    monkeypatch.setattr(taking, "choose", chooses)

    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12., *[-30.] * turns) as s:
            if turns:
                looked(s.p.host.keepsake, time.monotonic() - 6., 2.5, -30., gaze=-30.)
            assert s.take()["accepted"]
            at, there, sent = await watched(s, .62)
            still, sent = there - there[at < 0].mean(0), sent - sent[at < 0].mean(0)
            dip, low = still[:, PITCH], int(still[:, PITCH].argmax())
            begins, back = at[np.argmax(dip > .3)], at[low + np.argmax(dip[low:] < .3 * dip[low])]
            assert abs(dip[at < .02]).max() < .1 and .06 <= begins <= .2 and at[low] < .4 and 3. < dip[low] < 7. and back - begins < .45
            assert sent[:, PITCH].min() > -3.1 and np.abs(np.diff(sent[:, PITCH])).sum() < 2 * np.ptp(sent[:, PITCH]) + .1 and abs(sent[-1]).max() < .1  # one dip, and back to where it was
            assert abs(still[:, YAW]).max() < 2.3 and 10. < np.ptp(still[:, LEFT]) < 20.  # in place, and her ears go with it
            times, rows = np.array(s.p.robot.times), np.array(s.p.robot.rows)
            pace = np.diff(rows[times > s.heard[0] - .1][:40], axis=0) / np.diff(times[times > s.heard[0] - .1][:40])[:, None]
            assert (abs(pace) < 1.01 * SPEED).all() and (abs(np.diff(pace, axis=0)) < 1.02 * ACCEL * .02 + 1e-6).all()
            await s.p.until(lambda: offered, 1.)
            shots, clicked, best = offered[0]
            smear = [abs(np.interp([shot.at - .01, shot.at + .01], at + s.heard[0], dip) @ [-1, 1]) / .02 for shot in shots]
            assert len(shots) > 10 and max(shot.at for shot in shots) <= clicked + taking.ON_S and max(smear) < 2. and any(best is shot for shot in shots)
            assert abs(clicked - s.heard[0]) < .03 and s.photographer.counts["blinked"] == s.photographer.counts["clicked"] == 1
            await s.p.until(lambda: s.p.body.run is None and abs(s.p.motion.pose.yaw - 12.) < 3., 3.)  # and she looks at whoever asked, as ever
    virtual(session())


@pytest.mark.parametrize("after", [.05, .2, .35])
@pytest.mark.parametrize("how", ["stop", "hold still", "freeze", "a stop that only the ear has"])
def test_in_the_middle_of_a_blink_she_can_be_stopped_as_in_any_movement(bank, virtual, tmp_path, monkeypatch, how, after):  # noqa: F811
    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12.) as s:
            ears = s.p.body.ears = Ears()
            heard = []
            ears.stops = lambda: [heard.pop()] if heard else []
            said = [""]
            assert s.take(lambda by=None: said[0])["accepted"]
            await s.p.until(lambda: s.p.body.stream.blinks is not None, 10.)
            await asyncio.sleep(after)
            now, was = time.monotonic(), s.p.motion.pose.pitch
            if how == "stop":
                said[0] = "stop"
                s.p.stop()
            elif how == "hold still":
                s.p.body.offer_words("u1", " Loopy, hold still!", now)
            elif how == "freeze":
                assert s.p.perform(dict(skill="freeze", for_s=5))["status"] == "accepted"
            else:
                heard.append(Halt(now - .05, "stop", True))
                s.p.policy.offer_audio(SimpleNamespace(pcm=b"", sequence=1, captured_at=now))
            await asyncio.sleep(.2)
            at = np.array([getattr(s.p.motion.pose, f) for f in FIELDS])
            assert s.p.body.stream.blinks is None and s.p.body.stream._held().all() and abs(at[PITCH] - was) < 5.  # as far as it takes to brake within the limits
            await asyncio.sleep(1.)
            assert np.array([getattr(s.p.motion.pose, f) for f in FIELDS]) == pytest.approx(at, abs=1e-6)
    virtual(session())


@pytest.mark.parametrize("after", [.03, .13, .23, .33, .43])
@pytest.mark.parametrize("what", ["the loop stands still", "a nod", "a look aside", "go on"])
def test_whatever_comes_in_the_middle_of_a_blink_goes_on_from_there_without_a_jolt(bank, virtual, tmp_path, monkeypatch, what, after):  # noqa: F811
    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12.) as s:
            assert s.take()["accepted"]
            await s.p.until(lambda: s.p.body.stream.blinks is not None, 10.)
            began, rest = time.monotonic(), np.array(s.p.robot.rows)[-12]
            await asyncio.sleep(after)
            if what == "the loop stands still":
                test_stops.stand_still(.15)
            elif what == "go on":
                s.p.ask("Resume.", purpose="release")
            else:
                assert s.p.perform(dict(skill="nod") if what == "a nod" else dict(skill="look", target="direction", name="left"))["status"] == "accepted"
            await s.p.until(lambda: s.p.body.stream.blinks is None, .8)
            await asyncio.sleep(.02)
            if what == "the loop stands still":
                assert (abs(np.array(s.p.robot.rows)[-1] - rest) < np.where(np.isin(np.arange(9), (4, 5)), 3., .05)).all()  # an ear stays where the writer has got it
            await asyncio.sleep(.5)
            times, rows = np.array(s.p.robot.times), np.array(s.p.robot.rows)
            times, rows = times[times > began], rows[times > began]
            gaps = np.diff(times)
            pace = np.diff(rows, axis=0) / np.where(gaps > .03, .02, gaps)[:, None]  # while the loop stands still the plan does, too
            assert (abs(pace) < 1.01 * SPEED).all() and (abs(np.diff(pace, axis=0)) < 1.03 * ACCEL * .02 + 1e-6)[:, [0, 1, 2, 3, 6, 7, 8]].all()
    virtual(session())


@pytest.mark.parametrize("hands", [False, True])
def test_with_a_hat_on_only_her_ears_blink_and_with_hands_at_it_nothing_does(bank, virtual, tmp_path, monkeypatch, hands):  # noqa: F811
    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12.) as s:
            assert s.take()["accepted"]
            await s.p.until(lambda: s.photographer.burst is not None, 10.)
            s.p.body.hat = SimpleNamespace(worn=lambda now: True, still=lambda now: hands)
            _, _, sent = await watched(s, .5)
            assert np.ptp(sent[:, :4], 0).max() < 1e-6 and (np.ptp(sent[:, LEFT]) > 10.) != hands
    virtual(session())


def test_a_picture_in_which_she_moves_is_not_even_looked_at(bank, virtual, tmp_path, monkeypatch):  # noqa: F811
    """A neck that answers at once would be in the last pictures."""
    offered = []
    monkeypatch.setattr(taking, "choose", lambda shots, look, **more: offered.extend(shots) or choose(shots, look, **more))

    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12.) as s:
            assert s.take()["accepted"]
            at, there, _ = await watched(s, .6)
            await s.p.until(lambda: offered, 3.)
            dip = there[:, PITCH] - there[at < 0, PITCH].mean()
            assert dip.max() > 3. and dip[(at > .06) & (at < .1)].max() > .3 and len(offered) > 10
            assert max(np.interp(shot.at, at + s.heard[0], dip) for shot in offered) < .1
    virtual(session())


def test_three_who_do_not_fit_are_asked_once_to_come_closer_and_then_all_are_in(bank, virtual, tmp_path, monkeypatch):  # noqa: F811
    moves = [math.inf]

    def comes(t):
        return -53. + 15. * min(1., max(0., t - moves[0]))

    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12., -18., comes, said=3.5) as s:
            looked(s.p.host.keepsake, time.monotonic() - 6., 2.5, -53., gaze=-40.)
            assert s.take()["accepted"]
            told = s.p.host.provider.told
            await s.p.until(lambda: told, 1.)
            assert "somebody to your right" in told[0]["now"] and "closer" in told[0]["delivery"]
            moves[0] = time.monotonic() + 3.
            _, rows = await taken(s)
            assert inside(s, rows) == 3 and np.ptp(rows, 0).max() < .8 and len(s.heard)
            assert [how for how, _ in s.asked] == ["turn"] and s.photographer.counts["turned"] == 1 and sum("closer" in str(c) for c in told) == 1
            await s.p.until(lambda: abs(s.p.motion.pose.yaw - 12.) < 3., 3.)
    virtual(session())


@pytest.mark.parametrize(("before", "words"), [(.4, ""), (.4, "You two, that's a good one."), (1.2, ""), (0., "")])
def test_she_counts_first_and_then_it_is_taken_also_when_she_was_still_at_something_else(bank, virtual, tmp_path, monkeypatch, before, words):  # noqa: F811
    """A breath of hers may still be heard as she is told of the picture. It must not be taken after that breath, before she has counted."""
    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12.) as s:
            s.p.host.provider.before = time.monotonic() + before
            asyncio.get_running_loop().call_later(before, lambda: s.p.host.talk.hear(time.monotonic(), "before", LOOPY, words))
            assert s.take()["accepted"]
            began, _ = await taken(s)
            assert 2.6 < began - s.since < 2.9  # she begins a second after she was told, and counts for 1.6
    virtual(session())


class Halting(Voice):
    """Somebody talks into her counting, and she goes on after a while."""

    @property
    def silent(self):
        now, since = time.monotonic(), self.until[0] - 1.
        for begins, ends, words in ((1., 1.5, "Three,"), (2.9, 3.9, "two, one.")):
            if since + ends <= now and not any(t.text == words for t in self.talk.turns):
                self.talk.hear(now, words, LOOPY, words)
            if since + begins <= now < since + ends:
                return False
        return True


@pytest.mark.parametrize(("words", "stops"), [("Three,", True), ("Hold still. Three, two", True), ("Three, two, one.", False), ("One, two, three!", False), ("Hold still, you two.", False), ("Cheese!", False)])
def test_where_a_count_has_not_come_to_its_end(words, stops):
    assert bool(taking.STOPS_AT.search(words)) == stops


def test_a_count_that_stops_at_three_is_not_over(bank, virtual, tmp_path, monkeypatch):  # noqa: F811
    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12.) as s:
            s.p.host.provider = Halting(s.p.host.talk)
            assert s.take()["accepted"]
            began, _ = await taken(s)
            assert 3.9 <= began - s.since < 4.6 and s.heard
    virtual(session())


def test_somebody_who_comes_in_late_is_in_it_as_well(bank, virtual, tmp_path, monkeypatch):  # noqa: F811
    since = [math.inf]

    def comes(t):
        return None if t < since[0] else 43. - 12. * min(1., t - since[0])

    async def session():
        async with posing(bank, tmp_path, monkeypatch, -5., comes, said=2.5) as s:
            since[0] = time.monotonic() + 1.
            eyes = lambda: [("p", "", at, 1.) for where in s.group.people if (at := where(time.monotonic())) is not None and abs(at - s.neck.at[YAW]) < HFOV / 2 + 3.]  # noqa: E731
            monkeypatch.setattr(StreamBody, "judging", SimpleNamespace(aside=lambda now: [], here=eyes, telephoning=list, sees=lambda yaw, half: 0, asked_from=lambda now, wish: (-5., "")))  # which know somebody by a shoulder
            assert s.take()["accepted"]
            _, rows = await taken(s)
            assert inside(s, rows) == 2 and [how for how, _ in s.asked] == ["still", "turn_again"]
            await s.p.until(lambda: abs(s.p.motion.pose.yaw + 5.) < 3., 3.)
    virtual(session())


def test_whoever_walks_out_ends_it_without_a_picture_and_without_a_click(bank, virtual, tmp_path, monkeypatch):  # noqa: F811
    leaves = [math.inf]

    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12., lambda t: -12. if t < leaves[0] else None, said=6.) as s:
            await asyncio.sleep(1.)
            leaves[0] = time.monotonic() + 2.
            assert s.take()["accepted"]
            await s.p.until(lambda: s.photographer.work.done(), 12.)
            assert not list(s.photographer.album) and not s.heard and s.photographer.counts["called_off"] == 1
            assert "walked out" in s.p.host.provider.told[-1]["now"]
            await asyncio.sleep(2.)
            assert s.p.body.run is None
    virtual(session())


def mind(asker, words="", aside=(), sees=0):
    return SimpleNamespace(aside=lambda now: list(aside), here=list, telephoning=list, sees=lambda yaw, half: sees, asked_from=lambda now, wish: (asker, words))


@pytest.mark.parametrize("looks", [1, 3])
def test_a_shadow_that_looked_like_a_face_for_a_moment_has_not_walked_out(bank, virtual, tmp_path, monkeypatch, looks):  # noqa: F811
    since = [math.inf]

    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12., lambda t: -10. if since[0] <= t < since[0] + looks * 7 / 15 else None, said=3.5) as s:
            since[0] = time.monotonic() + 1.
            assert s.take()["accepted"]
            await s.p.until(lambda: s.photographer.work.done() or s.photographer.mine, 20.)
            assert s.heard and len(s.photographer.mine) == 1
    virtual(session())


@pytest.mark.parametrize(("gone", "eyes", "taken_"), [(1.8, False, True), (3.5, True, True), (3.5, False, False)])
def test_a_face_that_is_turned_away_for_a_while_has_not_walked_out_if_her_eyes_still_see_somebody(bank, virtual, tmp_path, monkeypatch, gone, eyes, taken_):  # noqa: F811
    since = [math.inf]

    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12., lambda t: None if since[0] <= t < since[0] + gone else -10., said=3.5) as s:
            monkeypatch.setattr(StreamBody, "judging", mind(12., sees=2 * eyes))
            since[0] = time.monotonic() + 1.
            assert s.take()["accepted"]
            await s.p.until(lambda: s.photographer.work.done() or s.photographer.mine, 20.)
            assert bool(s.heard) == bool(s.photographer.mine) == taken_
    virtual(session())


@pytest.mark.parametrize("knows", [True, False])
def test_she_does_not_leave_whoever_asked_because_their_face_is_lost(bank, virtual, tmp_path, monkeypatch, knows):  # noqa: F811
    """Somebody was seen beside her view half a minute ago, and whoever asks looks down at their own feet."""
    since = [math.inf]

    async def session():
        async with posing(bank, tmp_path, monkeypatch, lambda t: None if since[0] <= t < since[0] + 4. else 12.) as s:
            looked(s.p.host.keepsake, time.monotonic() - 6., 2.5, -55., gaze=-40.)
            if knows:
                monkeypatch.setattr(StreamBody, "judging", mind(12.))
            since[0] = time.monotonic()
            await asyncio.sleep(3.5)
            assert s.take()["accepted"]
            _, rows = await taken(s)
            assert inside(s, rows) == 1
    virtual(session())


@pytest.mark.parametrize(("words", "asker", "turns"), [("Take a picture of me.", 12., False), ("Take a picture of us.", 12., True), ("Take a picture of us.", 170., False)])
def test_whom_she_turns_for(bank, virtual, tmp_path, monkeypatch, words, asker, turns):  # noqa: F811
    """Not for somebody else if one wants a picture of themselves, and those before her are not let go of for a voice behind her."""
    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12., -30.) as s:
            looked(s.p.host.keepsake, time.monotonic() - 6., 2.5, -30., gaze=-30.)
            monkeypatch.setattr(StreamBody, "judging", mind(asker, words, [(time.monotonic(), 170., "Cleo")] * (asker == 170.)))
            assert s.take()["accepted"]
            _, rows = await taken(s)
            assert 12. in [at for _, at in s.group.seen(time.monotonic(), float(np.median(rows[:, 2])))] and (inside(s, rows) == 2) >= turns
            if asker == 12.:
                assert ("turn" in [how for how, _ in s.asked]) == turns
    virtual(session())


@pytest.mark.parametrize("why", ["somebody said hold still", "stay like that", "a freeze", "a game while the music is off"])
def test_whoever_is_to_keep_still_takes_the_picture_as_she_is_and_goes_on_with_that(bank, virtual, tmp_path, monkeypatch, why):  # noqa: F811
    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12., -30.) as s:
            looked(s.p.host.keepsake, time.monotonic() - 6., 2.5, -30., gaze=-30.)
            if why == "somebody said hold still":
                s.p.policy.keep_still(time.monotonic())
            elif why == "stay like that":
                assert s.p.ask("Hold still.", hold_across_interruptions=True, lease=60.)["status"] == "accepted"
            elif why == "a freeze":
                assert s.p.perform(dict(skill="freeze", for_s=30))["status"] == "accepted"
            else:
                s.p.body.statue = True
            await asyncio.sleep(.5)
            at, still = s.p.motion.pose.yaw, (s.p.policy.hold_until, s.p.body.run is not None)
            assert s.take()["accepted"]
            _, there, sent = await watched(s, 1.)
            assert np.ptp(there[:, :3], 0).max() < .1 and np.ptp(sent, 0).max() < 1e-6 and not s.asked  # there is the shutter and nothing else
            assert "somebody to your right" in s.p.host.provider.told[0]["now"]  # they can come to her
            await asyncio.sleep(1.5)
            assert abs(s.p.motion.pose.yaw - at) < .5 and (s.p.policy.hold_until, s.p.body.run is not None) == still and s.photographer.counts["blinked"] == 0
    virtual(session())


@pytest.mark.parametrize("there", [True, False])
def test_if_it_goes_wrong_to_tell_who_is_where_the_talk_goes_on_and_she_takes_it_as_she_is(bank, virtual, tmp_path, monkeypatch, there):  # noqa: F811
    async def session():
        async with posing(bank, tmp_path, monkeypatch, *[12.] * there) as s:
            monkeypatch.setattr(StreamBody, "judging", SimpleNamespace(sees=lambda yaw, half: 0))
            assert s.take()["accepted"] == there
            if there:
                await s.p.until(lambda: s.photographer.mine, 15.)
                assert s.heard and [how for how, _ in s.asked][0] == "still"
    virtual(session())


def test_after_a_stop_a_picture_is_asked_for_like_anything_else(bank, virtual, tmp_path, monkeypatch):  # noqa: F811
    """After "Loopy, stop!" somebody may only ask for the picture, which the body takes for no permission to move. She turns for it all the same."""
    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12., -30.) as s:
            looked(s.p.host.keepsake, time.monotonic() - 6., 2.5, -30., gaze=-30.)
            s.p.body.offer_words("u1", " Loopy, stop!", time.monotonic())
            s.p.policy.keep_still(time.monotonic())
            await asyncio.sleep(5.)
            assert s.p.policy.hold_until > time.monotonic() and s.take()["accepted"]
            _, rows = await taken(s)
            assert inside(s, rows) == 2 and [how for how, _ in s.asked] == ["turn"]
    virtual(session())


def test_whoever_comes_into_view_and_wants_to_be_forgotten_spoils_it(bank, virtual, tmp_path, monkeypatch):  # noqa: F811
    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12., -12.) as s:
            assert s.take()["accepted"]
            await asyncio.sleep(1.)
            next(p for p in s.p.host.keepsake.people if p.yaw < 0).unkept = True
            await s.p.until(lambda: s.photographer.work.done(), 3.)
            assert not list(s.photographer.album) and not s.heard and "asked to be forgotten" in s.p.host.provider.told[-1]["now"]
    virtual(session())


@pytest.mark.parametrize("after", [.3, 1.2, 2.8, 3.1, 3.5])
@pytest.mark.parametrize("word", ["stop", "wait", "a stop that nobody has written down yet"])
@pytest.mark.parametrize("turns", [True, False])
def test_a_stop_or_a_wait_ends_it_whenever_it_comes(bank, virtual, tmp_path, monkeypatch, word, after, turns):  # noqa: F811
    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12., *[-30.] * turns) as s:
            if turns:
                looked(s.p.host.keepsake, time.monotonic() - 6., 2.5, -30., gaze=-30.)
            said = [False]
            assert s.take(lambda by=None: said[0] and word in ("stop", "wait") and word)["accepted"]
            await asyncio.sleep(after)
            assert not s.heard
            if word != "wait":
                s.p.policy.keep_still(time.monotonic())
            said[0] = True
            await asyncio.sleep(.6)
            at = s.p.motion.pose.yaw
            await asyncio.sleep(2.)
            assert not s.heard and not list(s.photographer.album) and s.photographer.counts["called_off"] == 1
            if word != "wait":
                assert abs(s.p.motion.pose.yaw - at) < .5  # and she stays where that has caught her
            else:
                assert abs(s.p.motion.pose.yaw - 12.) < 3.
            assert s.photographer.pose is None and s.p.body.run is None
    virtual(session())


@pytest.mark.parametrize("after", [1.5, 2.55, 2.85, 3.0, 3.4])
@pytest.mark.parametrize("a_stop", [True, False])
@pytest.mark.parametrize("turns", [True, False])
def test_what_only_the_quick_ear_took_for_a_stop_does_not_click_before_it_is_known(bank, virtual, tmp_path, monkeypatch, after, a_stop, turns):  # noqa: F811
    """The ear has a stop at once, and the words come almost two seconds later. If it falls just before the click she must not have clicked and kept the picture by then."""
    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12., *[-30.] * turns) as s:
            if turns:
                looked(s.p.host.keepsake, time.monotonic() - 6., 2.5, -30., gaze=-30.)
            ears = s.p.body.ears = Ears()
            heard = []
            ears.stops = lambda: [heard.pop()] if heard else []

            async def sound():  # stops are read with every sound that comes in
                for sequence in range(1000):
                    s.p.policy.offer_audio(SimpleNamespace(pcm=b"", sequence=sequence, captured_at=time.monotonic()))
                    await asyncio.sleep(.02)
            listens = asyncio.create_task(sound())
            assert s.take()["accepted"]
            await asyncio.sleep(after)
            heard.append(Halt(time.monotonic() - .05, "stop", False))
            await asyncio.sleep(.1)
            assert s.p.policy.in_doubt and not s.heard
            if a_stop:
                await asyncio.sleep(1.2)
                s.p.body.offer_words("u1", " Loopy, stop!", time.monotonic())
            await asyncio.sleep(9.)
            assert s.photographer.pose is None or s.photographer.work.done()
            if a_stop:
                assert not s.heard and not list(s.photographer.album) and s.photographer.counts["called_off"] == 1 and s.p.policy.hold_until > time.monotonic()
            else:  # then it is taken after all, with one click
                assert s.heard and s.heard[-1] - s.heard[0] < .4 and len(s.photographer.mine) == 1 and s.photographer.counts["clicked"] == 1
            listens.cancel()
    virtual(session())


@pytest.mark.parametrize("after", [.4, 1.5, 2.5])
@pytest.mark.parametrize(("words", "written"), [(" Everybody hold still!", True), (" Stop laughing, Bruno!", False)])
def test_what_people_say_as_they_pose_belongs_to_a_picture_and_is_obeyed(bank, virtual, tmp_path, monkeypatch, after, words, written):  # noqa: F811
    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12., -12.) as s:
            said = []
            assert s.take(lambda by=None: written and bool(said) and gpt_tools.no_picture("Take a picture of us.", said[0], said[0]))["accepted"]
            await asyncio.sleep(after)
            said.append(words)
            s.p.body.offer_words("u1", said[0], time.monotonic())
            await s.p.until(lambda: s.photographer.mine, 12.)
            at = s.p.motion.pose.yaw
            await asyncio.sleep(3.)
            assert s.heard and abs(s.p.motion.pose.yaw - at) < .5 and s.p.policy.hold_until > time.monotonic()  # and nobody has said that she may move
            assert s.photographer.counts["blinked"] == 0
    virtual(session())


def test_another_request_takes_the_body_and_then_there_is_no_picture(bank, virtual, tmp_path, monkeypatch):  # noqa: F811
    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12., -30.) as s:
            looked(s.p.host.keepsake, time.monotonic() - 6., 2.5, -30., gaze=-30.)
            assert s.take()["accepted"]
            await asyncio.sleep(1.5)
            assert s.p.perform(dict(skill="nod", count=3))["status"] == "accepted"
            await asyncio.sleep(1.)
            assert s.photographer.work.done() and not list(s.photographer.album) and not s.heard and s.p.body.run is not None
    virtual(session())


def test_whoever_wants_to_be_forgotten_is_not_turned_to(bank, virtual, tmp_path, monkeypatch):  # noqa: F811
    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12.) as s:
            looked(s.p.host.keepsake, time.monotonic() - 6., 2.5, -30., gaze=-30.)
            next(p for p in s.p.host.keepsake.people if p.yaw < 0).unkept = True
            assert s.take()["accepted"]
            _, rows = await taken(s)
            assert [how for how, _ in s.asked][0] == "still" and abs(np.median(rows[:, 2]) - 12.) < 3.
    virtual(session())


def test_one_more_clicks_again_and_who_is_in_it_is_who_was_before_her_then(bank, virtual, tmp_path, monkeypatch):  # noqa: F811
    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12., -30.) as s:
            looked(s.p.host.keepsake, time.monotonic() - 6., 2.5, -30., gaze=-30.)
            for n in (1, 2):
                assert s.take()["accepted"]
                await s.p.until(lambda n=n: len(s.photographer.mine) == n, 12.)
            clicks = np.array(s.heard)
            assert (np.diff(clicks) > 1.).sum() == 1 and s.photographer.counts["clicked"] == 2
            assert len(s.photographer.there) == 2 and all(m.strangers for m in s.photographer.album)
    virtual(session())


def test_a_camera_that_stands_still_takes_none_and_clicks_for_nothing(bank, virtual, tmp_path, monkeypatch):  # noqa: F811
    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12.) as s:
            assert s.take()["accepted"]
            await asyncio.sleep(1.)
            s.photographer.offer_frame = lambda *_, **__: None
            await s.p.until(lambda: s.photographer.work.done(), 15.)
            assert not s.heard and not list(s.photographer.album) and "brought nothing" in s.p.host.provider.told[-1]["now"]
    virtual(session())


@pytest.mark.parametrize(("change", "clicks"), [
    (lambda s: setattr(s.p.host.outputs, "somebody_speaks", lambda: True), True),  # they say "cheese"
    (lambda s: setattr(s.p.body.cheers, "quiet_until", math.inf), False), (lambda s: setattr(s.player.gate, "muted", True), False),
    (lambda s: setattr(s.p.host.audio, "has_pending_speech", True), False), (lambda s: setattr(s.p.host, "sound_player", None), False)])
def test_people_may_talk_over_the_click_and_it_never_comes_over_her_or_where_quiet_is_wanted(bank, virtual, tmp_path, monkeypatch, change, clicks):  # noqa: F811
    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12.) as s:
            change(s)
            assert s.take()["accepted"]
            await s.p.until(lambda: len(s.photographer.mine) == 1, 12.)
            assert bool(s.heard) == clicks
            await asyncio.sleep(3.)
            if clicks:  # and for nothing else that she lets out
                assert not s.p.host.audio.sound_idle()
    virtual(session())


def posed(clips, seed, rounds=8):
    """The situations of tests/test_stops.py, but that in half of them she turns for a picture. Then she is let go sooner or later, or not at all, or turns once more."""
    begin = test_stops.begin

    def begins(p, rng, race=False):
        if p.policy.lookout is None:
            p.policy.lookout, p.host.album = Lookout(p.host, p.policy), SimpleNamespace(pose=None)
        if rng.random() > .55:
            return begin(p, rng, race)
        now, view = p.motion.pose, lambda: (float(rng.uniform(-60, 60)), float(rng.uniform(-14, 9)))
        pose = p.host.album.pose = taking.Pose(view(), (now.yaw, now.pitch), p.policy.lookout.there)
        p.began = "look"
        if p.ask("Look to where everybody is.", look_around=dict(at=view()), lease=float(rng.uniform(1., 12.)))["status"] == "accepted":
            p.began, pose.deadline, pose._change = "sweep", math.inf, lambda action: None
            for after, there in ((rng.uniform(.1, 3.), rng.random() < .4 and view()), (rng.uniform(1., 5.), None)):
                asyncio.get_running_loop().call_later(after, lambda there=there: pose.free(time.monotonic(), there or None))
        return p.began
    test_stops.begin = begins
    try:  # whoever arrives ends a performance that was to end with that, and this is none
        return [found for found in test_stops.situations(clips, seed, rounds) if found[0] != "cancel"]
    finally:
        test_stops.begin = begin


@pytest.mark.parametrize("first", range(0, 20, 5))
def test_whatever_ends_a_pose_ends_it_at_once_and_without_a_jolt(bank, first):  # noqa: F811
    """160 situations. The same with more of them: python -m tests.test_everybody_in 0 100."""
    assert not [(seed, kind, doing, faults) for seed in range(first, first + 5) for kind, doing, faults in posed(bank, seed) if faults]


def blinking(clips, seed, rounds=8):
    """The situations of tests/test_stops.py, but that she mostly stands for a picture, turned for it or not, and the order comes in the middle of her blink."""
    begin, disturb, order, caught = test_stops.begin, test_stops.disturb, test_stops.order, []

    def begins(p, rng, race=False):
        p.stands = None
        if p.policy.lookout is None:
            p.policy.lookout, p.host.album = Lookout(p.host, p.policy), SimpleNamespace(pose=None)
        if rng.random() > .85:
            return begin(p, rng, race)
        p.began, now, lease = "look", p.motion.pose, float(rng.uniform(3., 12.))
        if turns := rng.random() < .5:
            view = float(rng.uniform(-60, 60)), float(rng.uniform(-14, 9))
            pose = p.host.album.pose = taking.Pose(view, (now.yaw, now.pitch), p.policy.lookout.there)
            told = p.ask("Look to where everybody is.", look_around=dict(at=view), lease=lease)
        else:
            told = p.ask(lease=lease, **taking.STILL[1])
        if told["status"] == "accepted":
            p.began, p.stands = "sweep" if turns else "stands", p.body.run
            p.stands.deadline = math.inf
            if turns:
                pose._change = lambda action: None
        return p.began

    async def disturbs(p, rng, seconds):
        await disturb(p, rng, seconds)
        for _ in range(80 if getattr(p, "stands", None) is not None else 0):
            now = time.monotonic()
            if p.stands.outcome is not None or p.body.run is not p.stands:
                break
            if p.body.blink(now, p.stands, now + float(rng.uniform(0., .02))):
                await disturb(p, rng, float(rng.uniform(.02, .5)))
                break
            await asyncio.sleep(.05)
        p.stands = None

    def orders(p, rng):
        caught.append(p.body.stream.blinks is not None)
        return order(p, rng)
    test_stops.begin, test_stops.disturb, test_stops.order = begins, disturbs, orders
    try:
        found = test_stops.situations(clips, seed, rounds)
        return [(kind, "blinks" if blinks else doing, faults) for (kind, doing, faults), blinks in zip(found, caught, strict=True) if kind != "cancel"]
    finally:
        test_stops.begin, test_stops.disturb, test_stops.order = begin, disturb, order


@pytest.mark.parametrize("first", range(0, 20, 5))
def test_whatever_ends_a_blink_ends_it_at_once_and_without_a_jolt(bank, first):  # noqa: F811
    """160 situations. The same with more of them: python -m tests.test_everybody_in 0 100 1."""
    assert not [(seed, kind, doing, faults) for seed in range(first, first + 5) for kind, doing, faults in blinking(bank, seed) if faults]


def test_the_view_for_a_picture_is_nothing_that_a_model_can_ask_for():
    good = dict(instruction="Look.", look_around=dict(at=(10., -9.)))
    assert valid_body_args("direct_body", good)
    for bad in (dict(at=[10., -9.]), dict(at=(10.,)), dict(at=(math.nan, 0.)), dict(at=(200., 0.)), dict(at=(10., -9.), part="left"), dict(at=("10", "-9"))):
        assert not valid_body_args("direct_body", dict(good, look_around=bad))


def test_a_pose_that_nobody_ends_ends_by_itself():
    pose = taking.Pose((10., -9.), (0., -9.), lambda yaw, pitch: True)
    pose.advance(100.)
    pose.advance(100.1)
    assert pose.standing is not None and pose.cue.phase == "hold"
    for t in np.arange(100.2, 100. + taking.STANDS_S + ARRIVE_S, .1):
        pose.advance(t)
    assert pose.outcome == "finished"


# The click.


def test_it_is_a_small_shutter_that_begins_with_the_picture_and_winds_on():
    samples, moment = click()
    assert RATE == 24000 and moment == 0. and len(samples) == .36 * RATE and np.abs(samples).max() == pytest.approx(LOUD) and samples[0] == 0. and abs(samples[-1]) < 1e-4
    loud = np.flatnonzero(np.abs(samples) > .5 * LOUD) / RATE
    assert loud[0] < .004 and .059 < loud[loud > .03][0] < .065 and loud[-1] < .07 and np.sqrt(np.mean(samples ** 2)) < .04  # its two halves. She speaks with .1 to .17
    wheel = np.abs(samples[round(.12 * RATE):]).max()
    assert .05 * LOUD < wheel < .5 * LOUD  # and the wheel is softer


@needs_nets
@pytest.mark.parametrize("left", [.2, .04, .015])
def test_her_ears_hear_nobody_in_the_click(left):
    """The robot's canceller leaves .005 to .02."""
    assert mistaken([click().samples] * 2, left) == []


def test_of_two_pictures_that_are_as_good_the_one_of_the_click_is_kept():
    frame = np.random.default_rng(1).integers(0, 255, (72, 128, 3), np.uint8)
    shots = [Shot(frame, 10. + n / 10, 0.) for n in range(12)]
    assert choose(shots, None)[0].at == 10. and choose(shots, None, clicked=10.6)[0].at == pytest.approx(10.6)
    blurred = [s._replace(pace=0. if n == 2 else 20.) for n, s in enumerate(shots)]
    for clicked in (10.6, 11.):
        assert choose(blurred, None, clicked=clicked)[0].at == pytest.approx(10.2)  # but a better one goes first, also from the beginning of the second


def test_whatever_she_is_told_before_a_picture_reaches_the_voice():
    for now, delivery in ((taking.TURNED, taking.COUNT), (taking.APART.format(who="somebody to your right and somebody to your left"), taking.CLOSER)):
        assert len(encode(dict(kind="response_opportunity", content=dict(kind="your_camera", now=now, delivery=delivery))).encode()) < APPEND_BYTES


def test_her_ears_take_nothing_sharp_for_somebodys_just_then():
    ears = RoomEars(late_s=.2, loop_s=.38, speaker_s=.18)
    ears.process = "the worker"
    begins, seconds = 100., len(click().samples) / RATE
    ears.snaps(begins, seconds)

    def told(at):
        ears._clear()
        ears.levels.append((at, -20.))
        ears._take(dict(at=at + .1, beat=None, voice=None, room=(-20., 0., 0., -60.), taps=[at], new=[at], seen=[["bang", at], ["clap", at]]))
        return bool(ears.seen) or bool(ears.fresh) or bool(ears.taps) or ears._somebodys(Named(at, "tapping", .9, "bang"))
    heard = begins + .18  # in the room
    assert not any(told(heard + s) for s in (-.05, 0., .06, .13, .28, seconds))  # the curtains, the wheel, and what the room makes of them
    assert told(heard - .5) and told(heard + 1.2)
    assert WIDE < HFOV


@pytest.mark.parametrize("at", np.arange(-.3, .8, .1).round(1))
def test_a_stop_that_is_said_as_she_clicks_is_heard(at):
    """Or her ears would hear none for .8 s, though no click has ever sounded like one (``mistaken``)."""
    ears = RoomEars(late_s=.2, loop_s=.38, speaker_s=.18)
    ears.process = "the worker"
    ears.snaps(100., .13)
    ears._take(dict(at=100.18 + at, beat=None, voice=None, room=(-20., 0., 0., -60.), taps=[], new=[], seen=[], stop=.97))
    assert len(ears.halts) == 1


def test_a_click_that_was_called_off_hides_no_clap(bank, virtual, tmp_path, monkeypatch):  # noqa: F811
    async def session():
        async with posing(bank, tmp_path, monkeypatch, 12.) as s:
            ears = s.p.body.ears = Ears()
            ears.snapped = None
            ears.snaps = lambda at, seconds: setattr(ears, "snapped", seconds)
            wait = [False]
            assert s.take(lambda by=None: wait[0] and "wait")["accepted"]
            await s.p.until(lambda: ears.snapped, 10.)
            assert ears.snapped == pytest.approx(len(click().samples) / RATE)  # she knows of all of it, the wheel too
            wait[0] = True
            await s.p.until(lambda: s.photographer.work.done(), 3.)
            assert not s.heard and ears.snapped == 0.
    virtual(session())


if __name__ == "__main__":
    import sys
    from collections import Counter

    from loopy.motion.bank import Bank

    clips, seen = Bank(STARTER), Counter()
    for seed in range(int(sys.argv[1]), int(sys.argv[2])):
        for kind, doing, faults in (blinking if sys.argv[3:] else posed)(clips, seed):
            seen[doing] += 1
            if faults:
                print("BROKEN", seed, kind, doing, *faults, flush=True)
    print("COUNT", sum(seen.values()), "situations,", seen["blinks" if sys.argv[3:] else "sweep"], "of them", "in the middle of a blink" if sys.argv[3:] else "turned for a picture")
