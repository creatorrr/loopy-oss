"""The pictures of the room, from a papered wall all round: when they are taken, whom they leave out, where they are kept, and what the voice gets of them."""

import asyncio
import os
import stat
import time
from dataclasses import replace
from datetime import datetime, timedelta
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from loopy.contracts.embodiment import COMPOSES
from loopy.contracts.wall import wall
from loopy.perception import room as rooms
from loopy.perception.footing import Landmarks, points
from loopy.perception.fusion import Calibration
from loopy.perception.keepsake import Keepsake
from loopy.perception.room import DAY, KEPT, LOOKS, NONE, PATIENT, WAYS, Room, Still
from loopy.perception.views import HFOV
from loopy.prompts import SessionCaps
from loopy.providers.gpt_context import APPEND_BYTES
from loopy.providers.gpt_keepsake import CARD_S, CHECKED_S, OPENS_S, SETTLES_S, Reminder
from loopy.providers.gpt_media import CameraTrack
from loopy.providers.talk_notes import TalkNotes, to_forget
from loopy.runtime.lookout import Lookout
from tests.test_footing import CAMERA
from tests.test_footing import Room as Papered
from tests.test_gemini_runtime import until
from tests.test_gpt_live import rig
from tests.test_look_around import HEIGHT, WIDTH, K, room_play
from tests.test_look_around import Room as Drawn
from tests.test_senses import run  # noqa: F401
from tests.test_stream_body import bank, virtual  # noqa: F401

MORNING = datetime.fromisoformat("2026-12-26T08:02:00-08:00")
S = timedelta(seconds=1)


def colour(way, light=1.):
    """A view of nothing but one colour, another for each direction."""
    return np.full((720, 1280, 3), (np.array((40, 90, 200)) + 60 * (WAYS.index(way) % 2)) * light, np.uint8)


def still(way, at=MORNING, *, people=(), off=0., light=1.):
    return Still.of(colour(way, light), (0., -2., way + off, 0, 0, 0, 0, 0, 0), people, at)


def looked(room, ways=WAYS, at=MORNING, **how):
    """The room is recognised in each of these directions, a second apart."""
    for i, way in enumerate(ways):
        room.confirm(at + i * S)
        if (picture := still(way, at + i * S, **how)) is not None:
            room.take(picture)
    return room


# Whom and what a picture shows.

def test_a_picture_shows_what_is_beside_people_and_never_them():
    frame = np.zeros((720, 1280, 3), np.uint8)
    pose = (0., 0., 17., 0, 0, 0, 0, 0, 0)
    for bearing, metres in ((17., .9), (0., .9), (30., 1.5), (-15., .7)):
        half = np.degrees(np.arctan2(.25, metres))  # somebody in a red pullover
        x = [640 - 862 * np.tan(np.radians(np.clip(bearing + s * half - 17, -60, 60))) for s in (1, -1)]
        frame[:] = 90
        frame[:, max(0, int(x[0])):max(0, int(x[1]))] = (0, 0, 255)
        cut = Still.of(frame, pose, [(bearing, metres)], MORNING)
        assert cut is None or (abs(cut.picture.astype(int) - 90) < 3).all() and cut.wide < HFOV
    assert Still.of(frame, pose, [(17., .9)], MORNING) is None  # nothing much is left beside whoever sits in the middle
    assert Still.of(frame, pose, [(5., 3.)], MORNING).wide == pytest.approx(38, abs=1)  # and of the two sides of them it keeps the wider one
    whole, beside = Still.of(frame, pose, [], MORNING), Still.of(frame, pose, [(-10., .9)], MORNING)
    assert whole.wide == HFOV and whole.yaw == 17. and beside.yaw > 17. and beside.picture.shape[1] < whole.picture.shape[1]


@pytest.mark.parametrize("pose", [(0., 20., 17.), (0., -17., 17.), (12., 0., 17.), (0., 0., 75.)])
def test_the_ceiling_the_desk_and_a_tilted_view_are_no_pictures_of_the_room(pose):
    assert Still.of(colour(WAYS[0]), (*pose, 0, 0, 0, 0, 0, 0), [], MORNING) is None


def test_the_light_is_compared_only_where_two_pictures_show_the_same():
    level, near, lower, elsewhere = (Still.of(colour(0.), (0., pitch, yaw, 0, 0, 0, 0, 0, 0), [], MORNING) for pitch, yaw in ((0., 0.), (2., 9.), (8., 0.), (0., -60.)))
    assert level.differs(near) == 0. and level.differs(lower) is None
    assert Still.of(colour(0.), (0., 0., 23., 0, 0, 0, 0, 0, 0), [], MORNING).differs(elsewhere) is None


# When they are taken.

def test_a_set_is_shown_when_it_is_complete_enough_and_then_stays():
    room = looked(Room(), WAYS[:2])
    assert not room.stills and room.line() == NONE
    looked(room, WAYS[2:], MORNING + 9 * S)
    first, shown = room.revision, dict(room.stills)
    assert len(shown) == 3 and room.taken == MORNING + 9 * S
    looked(room, WAYS, MORNING + 60 * S)
    assert room.revision == first and all(room.stills[way] is picture for way, picture in shown.items())
    late = looked(Room(), WAYS[:2])
    late.confirm(MORNING + PATIENT + 2 * S)
    assert len(late.stills) == 2  # that is all there is to be had
    first = late.revision
    looked(late, WAYS, MORNING + 2 * PATIENT)
    assert len(late.stills) == 3 and late.revision == first + 1  # and here is the last one


def test_of_two_pictures_of_one_direction_the_one_that_shows_it_better_is_kept():
    room = Room()
    for off in (20., -18., 3., 12.):
        room.confirm(MORNING)
        room.take(still(0., off=off))
    assert room.coming[0.].yaw == 3.


def test_somebody_who_always_sits_there_leaves_a_gap_until_they_go():
    room = Room()
    for minute in range(12):
        looked(room, WAYS, MORNING + minute * 60 * S, people=[(0., .9)])
    assert WAYS[1] not in room.stills and len(room.stills) == 2
    narrow = room.stills[WAYS[0]]
    assert narrow.wide < HFOV - 5
    looked(room, WAYS, MORNING + 3600 * S)
    assert WAYS[1] in room.stills and room.stills[WAYS[0]].wide == HFOV


def test_another_set_is_taken_by_lamplight_and_after_a_day_and_not_when_somebody_only_walks_past_the_window():
    room = looked(Room())
    before = room.stills
    looked(room, WAYS, MORNING + 60 * S, light=.4)
    looked(room, WAYS * 3, MORNING + 90 * S)
    assert room.stills is before
    looked(room, WAYS * (LOOKS // 3 + 2), MORNING + 7200 * S, light=.4)
    evening = room.stills
    assert evening is not before and room.taken > MORNING + 7000 * S and room.by == 0.
    looked(room, WAYS, MORNING + DAY + 7300 * S, light=.4)
    assert room.stills is not evening


def test_turned_twice_the_old_pictures_say_where_things_are_now_until_there_are_others():
    room = looked(Room())
    room.confirm(MORNING + 100 * S)
    for by, says in ((100., "about 100 degrees to your left"), (100., "about 160 degrees to your right")):
        room.turned(by)
        room.confirm(MORNING + 200 * S)
        assert says in room.line()
    assert room.by == -160. and {round(s.yaw) for s in room.stills.values()} == {-154, 160, 114}
    looked(room, WAYS[:1], MORNING + 300 * S)
    assert room.by == -160.  # half a set is none
    looked(room, WAYS, MORNING + 320 * S)
    assert room.by == 0. and "Nobody has moved you since" in room.line() and {round(s.yaw) for s in room.stills.values()} == {46, 0, -46}


def test_put_somewhere_else_it_says_that_the_pictures_show_another_place():
    room = looked(Room())
    room.turned(None)
    room.confirm(MORNING + 60 * S)
    assert "somewhere else" in room.line()
    room.turned(20.)
    assert room.by is None  # nobody knows any more
    looked(room, WAYS, MORNING + 90 * S)
    assert "Nobody has moved you" in room.line()


@pytest.mark.parametrize("by, then", [(40., "40 degrees to your right"), (-160., "160 degrees to your left, behind you"), (4., "ahead of you")])
def test_the_line_puts_the_directions_right_for_whoever_has_seen_the_card_from_before(by, then):
    """A connection begins with the card, and only the first looks tell that she was turned. The next card has to wait for a quiet moment."""
    room = looked(Room())
    room.turned(by)
    room.confirm(MORNING + 60 * S)
    assert f"what was ahead of you then is {then} now" in room.line()


def test_new_pictures_do_not_make_her_forget_that_she_was_moved(tmp_path, monkeypatch):
    now = [MORNING]
    monkeypatch.setattr(rooms, "wall", lambda: now[0])
    room = looked(Room(tmp_path / "room.npz"))
    now[0] = MORNING + 3600 * S
    room.turned(60.)
    room.confirm(now[0])
    assert "Since then somebody has turned you about 60 degrees to your left, as you noticed at 9:02 AM, Saturday, so what was" in room.line()
    looked(room, WAYS, now[0] + 90 * S)
    says = "before that somebody had turned you about 60 degrees to your left, as you noticed at 9:02 AM, Saturday"
    assert "Nobody has moved you since" in room.line() and says in room.line() and len(room.line().encode()) < APPEND_BYTES
    room.write(room.record({}))
    again = Room(room.path)
    again.load()
    again.confirm(now[0] + 100 * S)
    assert says in again.line()
    looked(again, WAYS * (LOOKS // 3 + 2), now[0] + 7200 * S, light=.4)  # by lamplight there is another set
    assert again.taken > now[0] + 7000 * S and says in again.line()
    now[0] += DAY + S
    assert "before that" not in again.line()


def test_turned_there_and_back_she_does_not_say_that_nobody_has_moved_her():
    room = looked(Room())
    for by in (50., -49.):
        room.turned(by)
    room.confirm(MORNING + 70 * S)
    assert "somebody has turned you away and back again, as" in room.line() and "so what was ahead of you then is ahead of you now" in room.line()


# What the voice gets.

def test_the_card_has_her_and_what_there_is_of_the_room():
    alone, some, all_ = (cv2.imdecode(np.frombuffer(room.card(), np.uint8), cv2.IMREAD_COLOR) for room in (Room(), looked(Room(), WAYS[::2], people=()), looked(Room())))
    assert alone.shape == some.shape == all_.shape == (720, 1280, 3)

    def shows(card, x, y):
        return abs(card[y - 20:y + 20, x - 20:x + 20].astype(int).mean((0, 1)) - (225, 240, 245)).max() > 20
    assert [shows(all_, x, y) for x, y in ((330, 200), (950, 200), (330, 530))] == [True] * 3 and shows(alone, 640, 350) and not shows(alone, 150, 350)



def test_the_line_says_when_and_whether_that_is_certain():
    room = looked(Room())
    room.doubt()
    assert "hasn't been checked yet, last checked at 8:02 AM, Saturday" in room.line()
    room.confirm(MORNING + 1860 * S)
    cup, keys = SimpleNamespace(name="pen cup", yaw=40., placed=True), SimpleNamespace(name="keys", yaw=None, placed=False)
    line = room.line([cup, keys])
    assert "8:02 AM, Saturday, 26 December 2026 (2026-12-26T08:02:" in line and "Nobody has moved you since, last checked at 8:33 AM" in line
    assert line.endswith("In it: pen cup, far to your left.") and "keys" not in line and len(line.encode()) < APPEND_BYTES


def test_the_voice_hears_of_a_change_at_once_of_a_short_doubt_never_and_now_and_then_of_the_last_look():
    k = Keepsake()
    k.room = looked(Room())
    r = Reminder(k, lambda: 0.)
    r.usage(dict(context_window=dict(usage_ratio=.2)))
    lines, now = [], 0.

    def goes_on(seconds):
        nonlocal now
        for _ in range(round(2 * seconds)):
            now += .5
            if (line := r.news(now).get("room")) and line not in lines:
                lines.append(line)
    goes_on(5)
    k.room.doubt()
    goes_on(SETTLES_S - 2)
    k.room.confirm(MORNING + 40 * S)
    goes_on(5)
    assert len(lines) == 1
    k.room.turned(-30.)
    k.room.confirm(MORNING + 50 * S)
    goes_on(1)
    assert len(lines) == 2 and "30 degrees to your right" in lines[1]
    k.room.doubt()
    goes_on(SETTLES_S + 2)
    assert len(lines) == 3 and "hasn't been checked" in lines[2]
    k.room.confirm(MORNING + 600 * S)
    goes_on(CHECKED_S - 5)
    assert len(lines) == 4
    k.room.confirm(MORNING + 1500 * S)
    goes_on(10)
    assert len(lines) == 5 and "8:27 AM" in lines[4]


async def test_a_connection_begins_with_her_and_the_room_and_then_the_camera_is_back(monkeypatch):
    monkeypatch.setattr("loopy.providers.gpt_live.HELLO_S", 1.)
    k = Keepsake()
    k.room = looked(Room())
    async with rig(keepsake=k, capabilities=lambda: SessionCaps(body_reactions=(COMPOSES,))) as (provider, peer, _):
        card = cv2.imdecode(np.frombuffer(provider.reminder.opening[1], np.uint8), cv2.IMREAD_COLOR)
        asked, began = [], provider.clock()
        provider.lookout = SimpleNamespace(shown=asked.append, _view=lambda *_: None)
        live = cv2.imencode(".jpg", np.zeros((720, 1280, 3), np.uint8))[1].tobytes()
        track, seen = CameraTrack(provider._snapshot, provider._frame, glances=True), []
        while provider.clock() < began + OPENS_S + 1.:
            provider.observations.publish_video(live, source_size=(1280, 720))
            seen.append((provider.clock() - began, (await track.recv()).to_ndarray(format="bgr24")))
            await asyncio.sleep(.2)
        track.stop()
        cards = [(at, picture) for at, picture in seen if picture.mean() > 60]
        assert all(picture.shape == (720, 1280, 3) for _, picture in cards) and cards[-1][0] < OPENS_S + .3
        assert abs(cards[0][1].mean() - card.mean()) < 3 and seen[-1][1].mean() < 5
        assert len(asked) == len(seen) - len(cards) == provider.metrics["video_frames"]  # nobody takes a card for a view of the room
        await until(lambda: any("Nobody has moved you since" in str(e.get("content")) for e in peer.sent))
        told = [str(e.get("content")) for e in peer.sent]
        clock, line = (next(i for i, text in enumerate(told) if words in text) for words in ("The clock says", "Nobody has moved you since"))
        assert clock < line  # which comes after her hello, or it would be a good morning at night
        assert not any(e["type"] == "session.commentary.append" for e in peer.sent)


async def test_the_first_picture_of_the_camera_after_a_card_is_a_sharp_one():
    jpeg = cv2.imencode(".jpg", np.zeros((720, 1280, 3), np.uint8))[1].tobytes()
    shown = iter(replace(rooms_frame(i), jpeg=jpeg, context="card" * (i == 1)) for i in range(1, 9))
    now = [next(shown)]
    track = CameraTrack(lambda: now[0], lambda frame: None, glances=True)
    wide = []
    for _ in range(3):
        wide.append((await track.recv()).width)
        now[0] = next(shown)
    track.stop()
    assert wide == [1280, 1280, 640]


def test_after_a_compaction_all_of_it_comes_again_and_a_new_set_comes_alone(monkeypatch):
    k = Keepsake()
    k.room = looked(Room())
    r = Reminder(k, lambda: 0.)
    r.opens()
    now = 0.

    def cards(seconds, quiet=True):
        nonlocal now
        shown = []
        for i in range(round(seconds * 20)):
            now += .05
            r.news(now)
            if r.wants_card(now, quiet):
                store = r.wanted[0]
                r.show(store.card(now), store.revision, now, store)
            frame = r.frame(rooms_frame(2 + i // 10), now)
            who = r.made[0] if r.is_card(frame) else None
            shown += [who] if not shown or shown[-1] is not who else []
        return shown
    assert cards(5.) == [k.room, None]
    r.usage(dict(context_window=dict(usage_ratio=.9)))
    assert r.usage(dict(context_window=dict(usage_ratio=.1)))
    assert cards(1., quiet=False) == [None] and cards(9.) == [None, k.room, None]
    k.room.turned(40.)
    looked(k.room, WAYS, MORNING + 500 * S)
    assert cards(2 * CARD_S + 2) == [k.room, None]
    k.room.forget()
    assert cards(5.) == [None] and r.news(now)["room"] == NONE


def rooms_frame(number):
    from loopy.contracts.observations import VideoObservation
    return VideoObservation(number, b"live", 0., 0., "receipt_estimate")


def test_the_room_of_another_day_is_in_no_recording(tmp_path):
    from loopy.recording.session_recorder import SessionRecorder
    recorder, pixels = SessionRecorder(tmp_path), np.zeros((90, 160, 3), np.uint8)
    for context in ("card", ""):
        recorder._voice_frame((SimpleNamespace(sent_at=1.), replace(rooms_frame(1), context=context), pixels, {}), {}, None)
    recorder.close()
    assert len(list((tmp_path / "voice_frames").iterdir())) == 1


# On the disk.

def known(seed=0, standing=0., ways=(-52, -30, -10, 10, 30, 52)):
    paper, marks = Papered(seed), Landmarks()
    for i, yaw in enumerate(ways):
        marks.see(float(i), points(paper.picture(yaw, standing=standing), (0., 0., yaw, 0, 0, 0, 0, 0, 0), CAMERA), float(yaw))
    return paper, marks


def kept(path, at=None):
    paper, marks = known()
    room = looked(Room(path), at=at or wall() - timedelta(hours=1))
    room.write(room.record(marks.looks))
    return paper, room


@pytest.mark.parametrize("by", [0., 83., -40., None])
def test_waking_from_the_disk_it_finds_out_whether_it_still_stands_there(tmp_path, by):
    path = tmp_path / "private" / "room.npz"
    paper, _ = kept(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and stat.S_IMODE(path.parent.stat().st_mode) == 0o700 and os.listdir(path.parent) == ["room.npz"]
    room, marks = Room(path), Landmarks()
    marks.looks = room.load()
    marks.doubt()
    assert len(room.stills) == 3 and not room.sure and marks.looks and not room.collecting
    news = [n for i, yaw in enumerate((0, 12, -25, 25, 40, -40) * 4)
            if (n := marks.see(float(i), points((Papered(9) if by is None else paper).picture(yaw, standing=by or 0.), (0., 0., yaw, 0, 0, 0, 0, 0, 0), CAMERA), float(yaw)))]
    assert [n[0] for n in news] == [None if by is None else pytest.approx(by, abs=2)] and marks.sure


def test_waking_with_its_back_to_all_it_knows_is_no_move(tmp_path):
    """She knew only what lay to her right, and looks to the left for a while."""
    paper, marks = known(ways=(-60, -52, -44))
    marks.doubt()
    looks = [marks.see(float(i), points(paper.picture(yaw), (0., 0., yaw, 0, 0, 0, 0, 0, 0), CAMERA), float(yaw)) for i, yaw in enumerate((20, 35, 50, 60) * 5)]
    assert not any(looks) and marks.doubtful and marks.moves == 0
    assert marks.see(99., points(paper.picture(-40), (0., 0., -40., 0, 0, 0, 0, 0, 0), CAMERA), -40.)[0] == 0.


def test_a_look_says_whether_it_has_recognised_the_room():
    paper, marks = known()
    assert marks.sure

    def look(yaw, **how):
        marks.see(50., points(paper.picture(yaw, **how), (0., 0., yaw, 0, 0, 0, 0, 0, 0), CAMERA), float(yaw))
        return marks.sure
    assert look(5) and not look(5, light=.01) and not look(5, standing=60.) and look(5)


@pytest.mark.parametrize("age", [KEPT + DAY, -timedelta(days=2)])
def test_what_is_too_old_or_from_the_future_is_not_loaded_and_goes(tmp_path, age):
    kept(path := tmp_path / "room.npz", at=wall() - age)
    room = Room(path)
    assert room.load() == {} and not room.stills and not path.exists() and not room.unwanted


def test_a_broken_file_is_no_reason_not_to_wake_up(tmp_path):
    (path := tmp_path / "room.npz").write_bytes(b"half of it")
    assert Room(path).load() == {} and Room(tmp_path / "nothing.npz").load() == {}


@pytest.mark.parametrize("wish", ["the room", "this room", "everything", "the pictures of the room"])
def test_forget_the_room_leaves_nothing_of_it_there_either(tmp_path, wish):
    _, room = kept(path := tmp_path / "room.npz")
    k = Keepsake()
    k.room = room
    waiting = room.record({})  # is just about to be written
    path.with_suffix(".new").write_bytes(b"half of it, from an end of Play in the middle")
    assert k.forget(5., wish) == "forgotten"
    room.write(waiting)
    assert not os.listdir(tmp_path) and not room.stills and room.line() == NONE and room.record({}) is None
    looked(room)
    assert not room.stills and not room.coming  # it was not to be kept
    room.wake()
    looked(room)
    assert room.stills


async def test_a_room_that_was_to_be_forgotten_is_not_written_down_as_she_falls_asleep(tmp_path):
    _, room = kept(path := tmp_path / "room.npz")
    k = Keepsake()
    k.room = room
    lookout = bare(k)
    assert k.forget(5., "the room") == "forgotten"
    lookout.landmarks = known()[1]  # she goes on seeing where she stands
    room.confirm(wall())

    async def there():
        await asyncio.sleep(.3)
        return path.exists()
    lookout.anew()  # she falls asleep, and Play ends or not
    lookout.keep(now=True, wait=True)
    assert not await there() and room.unwanted
    lookout.anew(wakes=True)
    assert not await there() and not room.unwanted and not lookout.landmarks.looks
    lookout.landmarks = known()[1]
    looked(room, at=wall())
    lookout.keep()
    assert await there()


@pytest.mark.parametrize("keeps", [True, False])
def test_whoever_wants_the_room_forgotten_takes_back_nothing_that_was_said(keeps):
    k, talk = Keepsake(), TalkNotes()
    k.room = Room() if keeps else None
    reminder = Reminder(k, lambda: 0., talk=talk)
    if keeps:
        looked(k.room)
    talk.hear(1., "a", "voice 1", "My sister Maja comes at six.")
    talk.hear(3., "b", "voice 1", "Loopy, forget the room, please. I want no pictures of it.")
    reminder.news(4.)
    assert not keeps or k.room.unwanted and not k.room.stills  # without waiting for the voice to call the function
    talk.forget_called("the room")
    assert ("Maja" in "\n".join(talk.notes(5.))) is keeps  # as before, where nobody keeps any: it can only mean what was said
    talk.hear(7., "c", "voice 1", "And forget what I said about Maja.")
    assert "Maja" not in "\n".join(talk.notes(9.))


@pytest.mark.parametrize("words, meant", [("Loopy —forget the room , please .", "the room"), ("Loopy —forget everything .", "all"), ("I keep pictures —never forget the room .", None),
                                          ("Loopy, forget what I said about the room.", "room")])
def test_the_app_understands_the_wish_as_gpt_live_writes_it_down(words, meant):
    assert to_forget(words, room=True) == meant


def test_whoever_wants_no_pictures_can_still_have_those_from_before_deleted(tmp_path):
    """As with --keepsake text."""
    kept(path := tmp_path / "room.npz")
    k = Keepsake()
    k.room = Room(path, keeps=False)
    k.room.wake()
    looked(k.room)
    assert not k.room.stills and k.room.record({}) is None and path.exists()
    assert k.forget(5., "everything") == "forgotten" and not path.exists()


def bare(k, **policy):
    """A lookout with nothing round it."""
    return Lookout(SimpleNamespace(clock=time.monotonic, hub=SimpleNamespace()), SimpleNamespace(**dict(dict(exposure=None, stream=None), **policy)), k)


@pytest.mark.parametrize("by, what", [(None, "Somebody has moved you"), (-65., "Somebody has turned you about 65 degrees to your right")])
def test_whoever_was_moved_in_her_sleep_is_told_since_when(by, what, monkeypatch):
    """Those who are there now need not have done it, so such a move is told with its time. One that she felt herself is news."""
    k, told, now = Keepsake(), [], [MORNING]
    monkeypatch.setattr("loopy.runtime.lookout.wall", lambda: now[0])
    k.room = looked(Room())  # 8:02 on Saturday morning
    lookout = bare(k, read_pose=lambda: SimpleNamespace(yaw=0., z=0., body=0.))
    lookout.host.runtime = SimpleNamespace(snapshot=SimpleNamespace(scope=None))
    lookout.balance = SimpleNamespace(feel=lambda *_: True)
    lookout.tell = lambda content, *_, **__: told.append(content["what"].removeprefix(what))

    def finds(after, woke=None):
        now[0] = MORNING + after * S
        if woke is not None:
            lookout.host.runtime.woke_at = MORNING + woke * S
        lookout._stands(by, 0.)
        return told[-1]
    slept = " since 8:02 AM, Saturday, most likely while you were asleep."
    assert finds(10) == "." and finds(20, woke=-3600) == "."
    assert finds(3620, woke=3600) == slept
    assert finds(3700) == "."  # and again, before the room was the same once
    now[0] = MORNING + 7205 * S
    lookout.feel(0., "a jolt")  # she has felt it soon after waking, and the pictures of the room only tell later
    assert finds(7235, woke=7200) == "."
    assert finds(10820, woke=10800) == slept
    lookout.room.confirm(MORNING + 14410 * S)
    assert finds(14500, woke=14400) == "."


@pytest.mark.parametrize("who, looked_at, fault, wide", [
    (None, .1, None, HFOV),
    ("seen", .1, None, 42.),  # bent down four seconds ago, and the eyes see nobody since
    ("gone", .1, None, 42.),  # was there as the picture was taken, and the eyes have forgotten them since
    ("face", .1, None, 35.),  # only the face tracker knows of them
    (None, -.1, None, None), (None, .1, "the worker died", None)])  # nobody has looked, so nobody knows
def test_a_picture_waits_for_the_eyes_and_leaves_out_whoever_was_there_lately(virtual, who, looked_at, fault, wide):  # noqa: F811
    async def session():
        k, now = Keepsake(), time.monotonic()
        k.room = Room()
        one = SimpleNamespace(seen_at=now - 4., bearing=30., distance=1.2)
        k.people = [SimpleNamespace(seen=now - 1., yaw=30.)] if who == "face" else []
        lookout = bare(k, stream=SimpleNamespace(eyes=SimpleNamespace(fault=fault, picture=(7, now + looked_at, 0., (one,) if who == "seen" else ()))))
        k.room.confirm(MORNING)
        lookout.still = now, colour(0.), (0., 0., 0., 0, 0, 0, 0, 0, 0), [(one.seen_at, one.bearing, one.distance)] if who == "gone" else []
        lookout._develop(now + .1)
        for _ in range(40):
            await asyncio.sleep(.05)
        assert (lookout.still is None) == (wide is not None)
        assert k.room.coming[0.].wide == pytest.approx(wide, abs=1) if wide else not k.room.coming
    virtual(session())


def test_a_picture_from_before_she_was_moved_tells_nothing(virtual):  # noqa: F811
    """The robot's pictures arrive late."""
    async def session():
        taken, k = [time.monotonic()], Keepsake()
        lookout = bare(k, exposure=lambda received: (taken[0], (0.,) * 9), active=lambda: True, camera_geometry=CAMERA)
        lookout.stills.offer_frame, lookout._rests = (lambda *a, **b: None), (lambda received: True)
        await asyncio.sleep(1.)
        lookout.doubt()
        await asyncio.sleep(.1)
        lookout.offer_frame(colour(0.), received_at=time.monotonic(), sequence=1)
        assert lookout.study is None
        taken[0] = time.monotonic()
        lookout.offer_frame(colour(0.), received_at=time.monotonic(), sequence=2)
        assert lookout.study is not None
        await lookout.study
    virtual(session())


def test_whoever_wants_to_be_forgotten_is_in_no_picture_of_the_room():
    from tests.test_keepsake import GREEN, watch
    k = Keepsake()
    k.room = looked(Room())
    now = watch(k, 0., (.5, GREEN))
    assert k.forget(now, "me") == "forgotten" and not k.room.stills and k.room.checked is not None


def test_it_says_when_the_file_could_not_be_deleted(tmp_path, monkeypatch):
    k = Keepsake()
    _, k.room = kept(tmp_path / "room.npz")
    monkeypatch.setattr(rooms.Path, "unlink", lambda *a, **b: (_ for _ in ()).throw(PermissionError()))
    assert k.forget(5., "the room") == "still_on_disk"


async def test_the_voice_is_told_so_too_although_what_was_said_is_gone(tmp_path, monkeypatch):
    k, talk = Keepsake(), TalkNotes()
    _, k.room = kept(tmp_path / "room.npz")
    monkeypatch.setattr(rooms.Path, "unlink", lambda *a, **b: (_ for _ in ()).throw(PermissionError()))
    async with rig(keepsake=k, talk=talk) as (provider, _, _):
        talk.hear(provider.clock(), "a", "voice 1", "Loopy, forget everything.")
        result = provider._keep_in_mind("forget", "everything")
        assert talk.just_forgot and not result["accepted"] and "could not be deleted" in result["result"]


# In Play.

@pytest.mark.parametrize("extra, keeps", [((), True), (("--keepsake", "text"), False), (("--body-motion", "plans"), None), (("--keepsake", "off"), None)])
@pytest.mark.parametrize("robot", [True, False])
def test_play_loads_and_writes_the_room_only_for_the_robot_and_where_it_is_wanted(run, monkeypatch, tmp_path, extra, keeps, robot):  # noqa: F811
    monkeypatch.setattr("tests.test_senses.PLAY", "--mode simulator --body-controller gemma --body-motion stream --er off --no-motion-recovery "
                        f"--live-history-mode reconstruct --coordination chord --coordination-database {tmp_path}/c.db --coordination-socket {tmp_path}/c.sock")
    kept(place := tmp_path / "private" / "room.npz")
    monkeypatch.setattr(rooms, "private_place", lambda: place)
    monkeypatch.setattr("loopy.perception.face_pursuit.FacePursuit.from_checkpoint", lambda *_: None)
    before, seen = place.read_bytes(), []

    async def serve(host):
        room, lookout = getattr(host, "keepsake", None) and host.keepsake.room, host.body_policy.lookout
        seen.append(room and (room.keeps, room.path, len(room.stills), bool(lookout.landmarks.looks and lookout.landmarks.doubtful)))
        if room:
            room.confirm(wall())
    run(serve, "--live-model", "gpt-live-1.2", "--body-face-follow", "--body-checkpoint", str(tmp_path), *(("--mode", "network", "--host", "127.0.0.2") if robot else ()), *extra)
    loaded = robot and keeps is True
    assert seen == [None if keeps is None else (keeps, place if robot else None, 3 * loaded, loaded)]
    assert (place.read_bytes() != before) == loaded  # and at the end of Play the time of the last look is written down


def test_play_keeps_the_room_from_rests_and_pastimes_and_begins_anew_when_somebody_turns_her(bank, virtual, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr("loopy.runtime.lookout.wall", lambda: MORNING + time.monotonic() * S)

    async def session():
        async with room_play(bank, Drawn(cup=(10, 0)), awake=0.) as s:
            lookout = s.lookout
            lookout.keepsake.room = room = Room(tmp_path / "room.npz")
            lookout.calibration = Calibration(K, None, WIDTH, HEIGHT)
            await s.p.until(lambda: room.sure, 10.)
            await s.p.until(lambda: room.stills, 400.)
            assert set(room.stills) >= {46., -46.}  # somebody sits straight ahead, and turned a little away from them she may see enough beside them
            await asyncio.sleep(2.)
            assert room.path.exists()
            s.room.turned = 30.
            await s.p.until(lambda: s.told("moved"), 60.)
            assert room.by == pytest.approx(30, abs=3) and not room.coming and room.revision
            lookout.anew()  # she falls asleep
            assert not room.sure and room.stills
            again = Room(room.path)
            monkeypatch.setattr(rooms, "wall", lambda: MORNING + time.monotonic() * S)
            await s.p.until(lambda: again.load() and again.by, 5.)
            assert again.by == pytest.approx(30, abs=3) and again.checked == room.checked and again.collecting  # there will be others
    virtual(session())


def test_a_doubt_or_a_wish_during_a_look_makes_its_result_void(bank, virtual, monkeypatch):  # noqa: F811
    """The look takes a moment in another thread. Meanwhile somebody turns her, or the room is to be forgotten."""
    async def session():
        async with room_play(bank, Drawn(cup=(10, 0))) as s:
            s.lookout.keepsake.room = room = Room()
            s.lookout.calibration = Calibration(K, None, WIDTH, HEIGHT)
            await s.p.until(lambda: room.sure, 10.)

            async def slowly(call, *args, **more):  # else a look is over in no time here
                await asyncio.sleep(.1)
                return call(*args, **more)
            monkeypatch.setattr(asyncio, "to_thread", slowly)
            for wish in (s.lookout.doubt, lambda: s.lookout.forget() if room.forget() else None):
                ready = s.lookout.study
                await s.p.until(lambda ready=ready: s.lookout.study is not ready, 5.)
                before = s.lookout.landmarks
                assert not s.lookout.study.done()
                wish()
                await s.lookout.study
                assert s.lookout.landmarks is before and not room.sure and s.lookout.still is None
            await asyncio.sleep(3.)
            assert room.sure and not room.coming and len(s.lookout.landmarks.looks) < 3
    virtual(session())
