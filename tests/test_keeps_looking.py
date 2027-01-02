"""What somebody asks her to watch she goes on looking at (``motion.keeps_looking``), in the pretended room of test_look_around.py and on virtual time."""

import asyncio
import time
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.contracts.performance import Seen
from loopy.judgment.decide import SHOWN_S, Decision, Quick, Sign
from loopy.judgment.meant import by_name
from loopy.motion.dance import DANCES
from loopy.motion.keeps_looking import (
    Changes,
    Watch,
    about_it,
    asks_of_it,
    look_away,
    watch_this,
)
from loopy.motion.stream_body import StreamBody
from loopy.perception.held import Held
from loopy.perception.track import TrackPolicy, TrackSession
from loopy.runtime.arguments import parser, validate_args
from tests import test_stream_body
from tests.test_look_around import STAYED, Room, looking, room_play
from tests.test_stream_body import bank, virtual  # noqa: F401
from tests.test_who_speaks import ADA, BEA, says, the_two


@pytest.mark.parametrize("text, watch, away", [
    ("Could you look at the lighthouse again", True, False), ("Just keep looking at the kite", True, False), ("Up we go. What a view", True, False),
    ("Watch this", True, False), ("Look out the window", True, False), ("Don't look away", True, False),
    ("Look at me", False, True), ("Loopy, look back to me please", False, True), ("Ahoy, you may look away now", False, True), ("You don't have to look any more", False, True),
    ("Look over here", False, True), ("Don't look at me, keep looking at the walrus", True, False), ("Why do you look at me", False, False), ("When you look at me you smile", False, False),
    ("Turn all the way to your left", False, False), ("Look at him", False, False), ("Okay, which boat", False, False), ("Behold the view", True, False),
    ("Have a look at your left ear", False, False), ("Pirates never look at that", False, False), ("Gulls may not look at these", False, False), ("Look at what she is juggling", False, False), ("I look at the tide", False, False),
])
def test_words_ask_her_to_watch_or_release_her(text, watch, away):
    words = text.split()
    grown = [(" ".join(words[:n + 1]), words[n]) for n in range(len(words))]  # as they come, one by one
    assert (any(watch_this(*g) for g in grown), any(look_away(*g) for g in grown)) == (watch, away)
    assert not look_away(text + " and then", "then") and not watch_this(text + " and so", "so")  # and each of them once


def test_who_speaks_of_what_is_there():
    assert about_it("It's quite rusty") and about_it("number seven is") and about_it("That kettle hums", "the copper kettle") and about_it("the copper", "the copper kettle")
    assert not about_it("Mine's a whale, far out") and not about_it("come and dance")


async def watching(s, name="drum"):
    """She has found it and looks at it."""
    s.p.body.keeps_looking = True
    assert s.find(name)["accepted"]
    await s.p.until(lambda: s.p.body.watch is not None and s.p.motion.tracking_object, 20.)
    await asyncio.sleep(1.5)
    return s.p.body.watch


def lose(s, reason="lost"):
    s.tracker.on = False
    s.tracker.events.append(("ended", s.tracker.ident, dict(reason=reason)))


def alive(rows):
    return (np.ptp(rows, axis=0)[[1, 2, 4, 5]] > .5).all()  # pitch, yaw and both ears


def test_what_she_is_to_watch_she_watches_alive_and_goes_on_when_the_tracker_loses_it(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(drum=(50, 5)), er=True, awake=0.) as s:
            watch, since = await watching(s), time.monotonic()
            assert watch.kind == "thing" and watch.thing == "drum" and abs(watch.place[0] - 50) < 4
            await asyncio.sleep(8.)
            assert alive(s.p.robot.since(since)) and s.p.motion.tracking_object
            assert time.monotonic() - s.p.body.thought_at < .3  # and her judgment is awake
            assert s.p.policy.shared_context(time.monotonic())["looking_at"] == "drum"

            s.looker.asked.clear()
            s.room.things["drum"], there = (170, 5), s.room.things["drum"]  # nobody could find it now
            lose(s)
            since = time.monotonic()
            await asyncio.sleep(12.)
            assert s.p.body.watch is watch and s.p.host.embodied._search is None and not s.p.motion.tracking_object
            rows = s.p.robot.since(since)
            assert abs(rows[:, 2] - 50).max() < 9 and alive(rows)
            assert 3 <= len(s.looker.asked) <= 5  # ever more seldom
            s.room.things["drum"] = there
            await s.p.until(lambda: s.p.motion.tracking_object, 20.)
            assert s.p.body.watch is watch and s.p.body.total_failures == 0

            s.p.host.embodied._finish_track("lease_expired", hold=False)  # after thirty seconds
            await asyncio.sleep(4.)
            assert s.p.body.watch is watch and s.p.motion.tracking_object
    virtual(session())


def test_without_the_switch_she_is_as_she_was(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(drum=(50, 5)), er=True, awake=0.) as s:
            assert s.find("drum")["accepted"]
            await s.p.until(lambda: s.p.motion.tracking_object, 20.)
            await asyncio.sleep(1.5)
            since = time.monotonic()
            await asyncio.sleep(4.)
            assert s.p.body.run is None and np.ptp(s.p.robot.since(since)[:, 4:6], axis=0).max() == 0.
            s.room.things.clear()
            lose(s)
            await s.p.until(lambda: abs(s.p.motion.pose.yaw) < 8, 12.)
    virtual(session())


def test_a_camera_that_is_silent_has_lost_nothing(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(drum=(50, 5)), er=True, awake=0.) as s:
            await watching(s)
            track, asked = s.p.host.embodied._track, len(s.looker.asked)
            s.cut_off(2.1)
            await asyncio.sleep(5.)
            assert s.p.host.embodied._track is track and len(s.looker.asked) == asked
            s.p.body.keeps_looking, s.p.body.run = False, None
            s.cut_off(2.1)
            await asyncio.sleep(2.)
            assert s.p.host.embodied._track is not track  # so the tracker has lost it
    virtual(session())


@pytest.mark.parametrize("gap_s, status", [(np.inf, "lost"), (.4, "tracking")])
def test_the_time_without_pictures_does_not_count_for_the_tracker(gap_s, status):
    session = TrackSession(None, seed_at=0., y=500, x=500, policy=TrackPolicy(gap_s=gap_s))
    session.tracker = type("T", (), dict(update=lambda self, gray: (bool(gray.any()), .9), center=(1., 1.)))()  # sure of everything but a black picture
    session.status, sharp, blurred = "tracking", np.ones((9, 16)), np.zeros((9, 16))
    for at, picture in ((1., sharp), (1.07, sharp), (3., blurred)):
        session._step(at, 1, picture)
    assert session.status == status
    session._step(3.1, 2, blurred)
    for i in range(8):
        session._step(3.2 + .1 * i, 3 + i, blurred)
    assert session.status == "lost"  # with pictures it does


@pytest.mark.parametrize("words, stays", [("Look at me", False), ("You may look away now", False), ("Just keep looking at the kite", True), ("So this is goose number seven", True), ("And here waddles another", True)])
def test_words_release_her_or_do_not(bank, virtual, words, stays):  # noqa: F811
    async def session():
        async with room_play(bank, Room(drum=(50, 5)), er=True, awake=0.) as s:
            watch, said = await watching(s), words.split()
            s.p.body.mind.ours = lambda *_: True
            for n in range(len(said)):
                s.p.body.offer_words("line", " ".join(said[:n + 1]), s.p.host.clock())
                await asyncio.sleep(.2)
            await asyncio.sleep(3.)
            assert (s.p.body.watch is watch, abs(s.p.motion.pose.yaw) > 40) == (stays, stays), s.p.motion.pose
            assert s.p.motion.tracking_object == stays  # the tracker lets go of it, too
    virtual(session())


@pytest.mark.parametrize("how", ["another wish", "called", "release", "a stop", "somebody else", "sleep"])
def test_whatever_is_wanted_next_ends_it(bank, virtual, how):  # noqa: F811
    async def session():
        async with room_play(bank, Room(drum=(50, 5)), er=True, awake=0.) as s:
            p = s.p
            await watching(s)
            if how == "another wish":
                assert p.ask(movement="nod")["status"] == "accepted"
            elif how == "called":
                asked = []
                p.body.mind.calls_her = lambda now, since, about=None: asked.append(about("Loopy, what do you like for ballast")) or not about("Loopy, what do you like for ballast") and about("Loopy, which one is yours")
            elif how == "release":
                assert p.ask(purpose="release")["status"] == "released"
            elif how == "a stop":
                p.policy.keep_still(time.monotonic())
            elif how == "somebody else":
                assert p.policy.follow("speaker")["status"] in ("set", "rejected")
            else:
                p.host.embodied.stop("test")
                p.policy.reset()
            await asyncio.sleep(.2)
            assert p.body.watch is None and not p.motion.tracking_object
            asked = len(s.looker.asked)
            await asyncio.sleep(4.)
            assert p.body.watch is None and len(s.looker.asked) == asked and p.body.total_failures == 0  # and nobody asks after it any more
            assert how in ("a stop", "sleep") or abs(p.motion.pose.yaw) < 12
    virtual(session())


@pytest.mark.parametrize("kind, least, most", [("thing", 50., 75.), ("view", 100., 145.)])
def test_after_a_long_silence_she_comes_back_by_herself(bank, virtual, kind, least, most):  # noqa: F811
    async def session():
        async with room_play(bank, Room(), awake=4.) as s:
            p = s.p
            p.body.keeps_looking = True
            if kind == "view":
                p.body.offer_words("line", "Behold, a view", p.host.clock())
            p.ask(movement="look_left", degrees=45, endpoint="hold")
            await p.until(lambda: p.body.staying, 8.)
            assert (p.body.watch is not None) == (kind == "view") and p.policy.effect is None
            p.body.run.last(kind)
            since = time.monotonic()
            await p.until(lambda: not p.body.staying, 200.)
            assert least < time.monotonic() - since < most
            assert "nobody said" in s.told("turning_back")[0]["why"]
            await p.until(lambda: abs(p.motion.pose.yaw - 4.) < 4, 6.)
    virtual(session())


def test_a_silence_ends_it_though_the_tracker_still_has_the_thing(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(drum=(50, 5)), er=True, awake=0.) as s:
            watch, since, tracked = await watching(s), time.monotonic(), []
            await s.p.until(lambda: tracked.append(s.p.motion.tracking_object) or watch.outcome, 90.)
            assert 50. < time.monotonic() - since < 75. and tracked[-3]
            await asyncio.sleep(5.)
            assert s.p.body.watch is None and not s.p.motion.tracking_object and abs(s.p.motion.pose.yaw) < 8
    virtual(session())


def understood(body, *signs, mode="on", ago=1.):
    """The quick decision has found this in lines that ended so many seconds ago."""
    was, body.mind.quick = body.mind.quick, SimpleNamespace(mode=mode, t=100., signs=deque(Sign(of, what, 100. - ago, loopy) for of, what, loopy in signs), show=lambda *_: None, shown=None)
    try:
        body._signs(time.monotonic())
        assert not body.mind.quick.signs
    finally:
        body.mind.quick = was


def test_words_that_it_does_not_know_count_as_well_once_they_are_understood(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(drum=(50, 5)), er=True, awake=0.) as s:
            body, watch = s.p.body, await watching(s)
            body.hands = Held()
            understood(body, ("eyes", "release", .9), ago=60.)  # said before she had begun to look there
            assert body.watch is watch
            await asyncio.sleep(2.)
            understood(body, ("eyes", "release", .2), ("hands", "takes", .1))  # to somebody else, and so may be what lifts her
            understood(body, ("eyes", "release", .9), mode="shadow")
            assert body.watch is watch and body.hands.carry_at > 0 and not body.hands.on
            understood(body, ("eyes", "release", .9))
            assert body.watch is None
            await asyncio.sleep(3.)
            s.p.ask(movement="look_right", degrees=45, endpoint="hold")
            await s.p.until(lambda: body.staying, 8.)
            assert body.watch is None
            understood(body, ("eyes", "stay", .9))
            assert body.watch is not None and body.watch.kind == "view"
    virtual(session())


def test_from_a_plain_turn_she_comes_back_as_ever_but_not_in_her_own_sentence(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(), awake=4.) as s:
            p = s.p
            p.body.keeps_looking = True

            async def turned():
                p.ask(movement="look_right", degrees=45, endpoint="hold")
                asked = time.monotonic()
                await p.until(lambda: p.body.staying, 8.)
                assert p.body.watch is None and p.body.run.kind == "way"
                return asked

            asked = await turned()
            await p.until(lambda: not p.body.staying, 20.)
            assert 8. < time.monotonic() - asked < 16.  # nobody said a word

            asked = await turned()
            while time.monotonic() < asked + 24.:  # she is talking all the time
                p.body.voice_until = time.monotonic() + .5
                await asyncio.sleep(.02)
            assert p.body.staying
            await p.until(lambda: not p.body.staying, 3.)

            asked = await turned()
            while time.monotonic() < asked + 60. and p.body.staying:  # somebody speaks of other things all the time, and at first of what is there
                p.body.voiced_at = time.monotonic()
                if time.monotonic() < asked + 22.:
                    p.body._hears_of_it(time.monotonic(), "What do you make of it", "it")
                await asyncio.sleep(.02)
            assert 28. < time.monotonic() - asked < 33.

            await turned()
            p.body.offer_words("line", "Keep looking there", p.host.clock())
            assert p.body.watch is not None and p.body.watch.kind == "view"
    virtual(session())


def test_whoever_begins_to_speak_gets_a_short_glance_now_and_then(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(drum=(50, 5)), er=True, awake=0.) as s:
            p, watch = s.p, await watching(s)
            ears, glances, away = p.body.ears, 0, []
            p.policy.frames.append((0., np.zeros((180, 320, 3), np.uint8), (0.,) * 9))
            p.body.changes = lambda *_: True  # as in a room with people in it
            await asyncio.sleep(13.)
            for _ in range(8):  # eight sentences in forty seconds
                ears.talking = True
                await asyncio.sleep(2.)
                ears.talking = False
                await asyncio.sleep(3.)
                rows = p.robot.since(time.monotonic() - 5.)
                glances += rows[:, 2].min() < 15
                away.append((rows[:, 2] < 40).sum() * .02)
            assert 1 <= glances <= 3 and max(away) < 4.5, (glances, away)
            assert p.body.watch is watch
            await p.until(lambda: abs(p.motion.pose.yaw - 50) < 8, 5.)
    virtual(session())


def test_a_thing_that_moves_is_followed_and_one_that_was_carried_off_is_looked_for_as_ever(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(drum=(40, 5)), er=True, awake=0.) as s:
            watch = await watching(s)
            for i in range(60):
                s.room.things["drum"] = (40 - .5 * i, 5)
                await asyncio.sleep(.1)
            assert watch.moves(time.monotonic()) and abs(s.p.motion.pose.yaw - 11) < 12
            await asyncio.sleep(3.)
            assert s.p.body.watch is watch and not watch.moves(time.monotonic()) and abs(s.p.motion.pose.yaw - 10.5) < 8
            for i in range(20):
                s.room.things["drum"] = (10.5 + i, 5)
                await asyncio.sleep(.1)
            s.room.things.clear()
            lose(s)
            await asyncio.sleep(.3)
            assert s.p.body.watch is None and s.p.host.embodied._search is not None
            assert s.p.body.total_failures == 0
    virtual(session())


def test_turn_back_is_to_what_somebody_has_shown_her(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(drum=(50, 5)), er=True, awake=0.) as s:
            p, watch = s.p, await watching(s)
            quick = p.body.mind.quick = Quick(type("D", (), dict(answers=lambda self: [], ask=lambda *a: False, up=True, status=dict))(), "on")
            await asyncio.sleep(.5)
            assert abs(quick.shown - 50) < 4
            p.body.look_away(time.monotonic())
            await asyncio.sleep(5.)
            assert abs(p.motion.pose.yaw) < 8 and quick.shown is not None
            p.ask(movement="look_left", degrees=round(quick.shown - p.motion.pose.yaw), endpoint="hold")
            await p.until(lambda: p.body.watch is not None, 8.)
            assert p.body.watch is not watch and p.body.watch.thing == "drum"  # it is that again, and the tracker takes it up
            await p.until(lambda: p.motion.tracking_object, 8.)
    virtual(session())


def test_what_the_tracker_cannot_follow_is_watched_all_the_same(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(drum=(50, 5)), er=True, awake=0.) as s:
            def seed(**_):
                s.tracker.ident += 1
                s.tracker.events.append(("failed", s.tracker.ident, dict(reason="seed_outside")))
                return s.tracker.ident

            s.tracker.seed, s.p.body.keeps_looking = seed, True
            assert s.find("drum")["accepted"]
            await s.p.until(lambda: s.p.body.watch is not None, 20.)
            since = time.monotonic()
            await asyncio.sleep(12.)
            assert s.told("find_object")[-1]["status"] == "found" and s.p.body.watch is not None
            assert abs(s.p.robot.since(since)[:, 2] - 50).max() < 9 and alive(s.p.robot.since(since))
    virtual(session())


def test_what_she_was_shown_turns_with_the_room_and_is_forgotten_elsewhere(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(), awake=0.) as s:
            body = s.p.body
            quick = body.mind.quick = Quick(type("D", (), dict(answers=lambda self: [], ask=lambda *a: False, up=True, status=dict))(), "on")
            body.keeps_looking = True
            body.offer_words("line", "Behold, a view", s.p.host.clock())
            s.p.ask(movement="look_left", degrees=50, endpoint="hold")
            await s.p.until(lambda: body.watch is not None, 8.)
            await asyncio.sleep(1.)
            body.turned(20.)
            assert abs(quick.shown - 30) < 4
            await asyncio.sleep(6.)
            assert abs(s.p.motion.pose.yaw - 30) < 9 and body.watch is not None
            body.look_away(time.monotonic())
            body.turned(None)
            assert quick.shown is None and body.watched is None
    virtual(session())


@pytest.mark.parametrize("mended, facing, ago, to", [("no", 0., 20., 55.), ("no", 51., 1., 14.), ("too_far", 0., 20., 7.), ("no", 0., 400., 0.)])
def test_back_is_the_last_place_that_somebody_asked_for(mended, facing, ago, to):
    """She may have looked elsewhere by herself since, here at 14 degrees."""
    quick = Quick(type("D", (), {})(), "on")
    quick.t = 1000. - ago
    quick.show(55.)
    quick.facing, quick.rest, quick.turned, quick.turned_at, quick.for_them = facing, facing, 14., 995., True
    d = Decision("loopy", 1., "look", .9, "back", .9, mended=mended, plain=1.)
    if ago > SHOWN_S:
        quick.turned_at = -1e9
    assert quick._deed(("room", 998.), d, None, 1000., .5).to == pytest.approx(to)


def test_changes_are_seen_through_her_own_turning():
    rng = np.random.default_rng(1)
    import cv2
    wall = cv2.resize(rng.integers(20, 230, (20, 60, 3), np.uint8), (1600, 400), interpolation=cv2.INTER_CUBIC)

    def picture(yaw, pitch, bright=0, hat=False):  # 320 x 180 for 73 x 41 degrees
        x, y = round(600 - yaw * 320 / 73), round(100 + pitch * 180 / 41)
        out = np.clip(wall[y:y + 180, x:x + 320].astype(int) + rng.normal(0, 3, (180, 320, 1)).astype(int) + bright, 0, 255).astype(np.uint8)
        if hat:
            out[60:120, 120:200] = 255 - out[60:120, 120:200]
        return out

    changes, seen = Changes(), []
    for i in range(30):
        yaw, pitch = 4 * np.sin(i), 2 * np.cos(i)
        seen.append(changes(picture(yaw, pitch, bright=i), yaw + .2, pitch))
    assert not any(seen)
    assert changes(picture(0, 0, hat=True), 0, 0) and not changes(picture(0, 0, hat=True), .3, 0) and changes(picture(0, 0), 0, 0)
    assert not changes(picture(0, 0, hat=True), 30, 0)  # after a look elsewhere nobody can tell


def test_the_switch_needs_the_streaming_body():
    assert parser().parse_args([]).keeps_looking == "auto"
    with pytest.raises(ValueError, match="keeps-looking"):
        validate_args(parser().parse_args(["--keeps-looking", "on"]))
    assert Watch.LASTS_S["way"] == Watch.QUIET_S


@pytest.mark.parametrize("lasting", [False, True])
@pytest.mark.parametrize("first", range(0, 12, 3))
def test_whatever_ends_a_watch_ends_it_at_once_and_without_a_jolt(bank, first, lasting, monkeypatch):  # noqa: F811
    """The situations of test_look_around.py for a held look, with what she watches in its place."""
    def body(*args, **how):
        made = StreamBody(*args, **how, keeps_looking=True)
        made.told_to_watch = np.inf if lasting else -np.inf
        made._notice_anew = lambda now, before=made._notice_anew: (before(now), setattr(made, "told_to_watch", np.inf if lasting else -np.inf))
        return made

    monkeypatch.setattr(test_stream_body, "StreamBody", body)
    STAYED.clear()
    broken = [(seed, kind, doing, faults) for seed in range(first, first + 3) for kind, doing, faults in looking(bank, seed, monkeypatch) if faults]
    assert not broken and sum(STAYED) > 3


@pytest.mark.parametrize("words, stays", [
    ("Loopy, what do you make of it?", True), ("Which one would you sail, Loopy?", True),
    ("Loopy, do you know what it takes to be a walrus?", False), ("Loopy, I have one riddle", False), ("That one is goose number seven. Hey Loopy", False), ("Loopy, can you see my trumpet?", False),
])
def test_her_name_calls_her_away_unless_it_is_a_question_about_that(bank, virtual, words, stays):  # noqa: F811
    async def run(p, v, told):
        await watching_for_bea(p, v)
        await says(p, v, words, BEA, 13., seconds=.3 * len(words.split()))
        await asyncio.sleep(3.5)
        assert (p.body.watch is not None) == stays and abs(p.motion.pose.yaw - (-62. if stays else 13.)) < 12, p.motion.pose
    virtual(the_two(bank, run, ada=170.))


def test_somebody_new_who_calls_her_is_no_question_about_that(bank, virtual):  # noqa: F811
    async def run(p, v, told):
        await watching_for_bea(p, v)
        await says(p, v, "Loopy, what do you make of it? It's nice to be ashore", ADA, 62., seconds=3.)
        await p.until(lambda: "Ada" in str(told), 4.)
        assert p.body.watch is None and "turning towards the voice" in str(told)
    virtual(the_two(bank, run, ada=62.))


async def watching_for_bea(p, v):
    p.body.keeps_looking = True
    p.policy.lookout.turned = lambda *_, **__: None
    await says(p, v, "Now the trumpet is asleep", BEA, 13., seconds=2.)
    p.body.told_to_watch = time.monotonic()
    p.ask(movement="look_right", degrees=75, endpoint="hold")
    await p.until(lambda: p.body.watch is not None, 8.)
    await asyncio.sleep(3.)


def test_what_is_said_to_her_by_name():
    assert [by_name(words) for words in ("Hey Loopy", "That oar is mine. Hey Loopy", "Okay done Hey Loopy", "Nice. Loopy, come here!", "What do you think, Loopy?", "What a tide")] == ["", "", "", "come here", "what do you think", None]
    assert asks_of_it("do you like the urn", "copper urn") and not asks_of_it("how do i look") and not asks_of_it("")


@pytest.mark.parametrize("showing, least, most", [(False, 20., 45.), (True, 90., 105.)])
def test_when_they_go_on_to_speak_of_something_else_she_comes_back_to_them(bank, virtual, showing, least, most):  # noqa: F811
    """Otherwise she would look past them for as long as anybody spoke of anything at all."""
    async def session():
        async with room_play(bank, Room(drum=(50, 5)), er=True, awake=0.) as s:
            p, watch, since, k = s.p, await watching(s), time.monotonic(), 0
            while p.body.watch is watch and time.monotonic() - since < 95.:
                p.body.offer_words(f"line{k}", "And this is the next goose" if showing and k % 3 == 0 else "We have to tune six harps before the regatta, I think", p.host.clock())
                p.body.ears.talking, k = True, k + 1
                await asyncio.sleep(3.)
                p.body.ears.talking = False
                p.body.voice_until = time.monotonic() + 1.5  # and she answers
                await asyncio.sleep(2.)
            assert least < time.monotonic() - since < most
            await asyncio.sleep(3.)
            assert (abs(p.motion.pose.yaw) < 10) != showing and p.motion.tracking_object == showing
    virtual(session())


def test_after_five_minutes_she_comes_back_whatever_they_say(bank, virtual, monkeypatch):  # noqa: F811
    async def session():
        monkeypatch.setattr(Watch, "LONGEST_S", Watch.LONGEST_S / 10)
        async with room_play(bank, Room(drum=(50, 5)), er=True, awake=0.) as s:
            watch, since = await watching(s), time.monotonic()
            while not watch.outcome and time.monotonic() - since < 40.:
                s.p.body.voiced_at = time.monotonic()
                watch.is_shown(time.monotonic(), keep=time.monotonic() - since < 1.)
                await asyncio.sleep(.1)
            assert 28. < time.monotonic() - since < 34.
    virtual(session())


def test_a_dance_that_somebody_asks_for_is_danced(bank, virtual):  # noqa: F811
    """The tracker may still have the thing, and must not have her look there anew on the next tick."""
    async def session():
        async with room_play(bank, Room(drum=(50, 5)), er=True, awake=0.) as s:
            await watching(s)
            s.p.body.offer_words("line", "Dance for me", s.p.host.clock())
            await asyncio.sleep(3.)
            assert s.p.body.watch is None and not s.p.motion.tracking_object and s.p.body.stream.status(time.monotonic())["skill"] in DANCES
    virtual(session())


def test_a_song_calls_her_away_and_what_moves_there_does_not_keep_her_for_ever(bank, virtual):  # noqa: F811
    """Something changes in nearly every picture of a room in which somebody sits."""
    async def session():
        async with room_play(bank, Room(drum=(50, 5)), er=True, awake=0.) as s:
            p, watch, since = s.p, await watching(s), time.monotonic()
            p.policy.frames.append((0., np.zeros((180, 320, 3), np.uint8), (0.,) * 9))
            p.body.changes = lambda *_: True
            await p.until(lambda: watch.outcome, 200.)
            assert 100. < time.monotonic() - since < 135.
            await asyncio.sleep(5.)
            watch, since = await watching(s), time.monotonic()
            p.body.ears.found.append(SimpleNamespace(kind="music_start", at=time.monotonic()))
            await p.until(lambda: watch.outcome, 30.)
            assert 14. < time.monotonic() - since < 20. and watch.why == "there was music"
    virtual(session())


def test_who_comes_into_view_gets_a_glance_without_a_word(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(drum=(50, 5)), er=True, awake=0.) as s:
            p, watch = s.p, await watching(s)
            await asyncio.sleep(13.)
            p.body.people.tracks["new"], p.body.people.born["new"] = (time.monotonic(), 20., -8.), (time.monotonic(), False)
            p.body.seen.append(Seen("arrive", time.monotonic()))
            since = time.monotonic()
            await asyncio.sleep(3.)
            assert p.robot.since(since)[:, 2].min() < 30 and p.body.watch is watch
    virtual(session())
