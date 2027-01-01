"""What Loopy knows of the places she stands at: which one it is, what she keeps of it and what never, and what goes out of the house when somebody asks her."""

import asyncio
import json
import math
import stat
import threading
import time
from datetime import datetime

import cv2
import httpx
import numpy as np
import pytest

from loopy.contracts.wall import wall
from loopy.perception import home as homes
from loopy.perception.footing import points
from loopy.perception.home import APART_S, GONE_S, GREY, KEPT, Home, Shut
from loopy.perception.keepsake import Keepsake
from loopy.providers import where as wheres
from loopy.providers.where import NOTHING, Where, sides
from tests.test_footing import CAMERA
from tests.test_footing import Room as Papered
from tests.test_look_around import Room as Drawn
from tests.test_look_around import room_play
from tests.test_senses import run  # noqa: F401
from tests.test_stream_body import bank, virtual  # noqa: F401

NOON = datetime.fromisoformat("2026-05-04T12:00:00-07:00").timestamp()
RED, CLOCK = (0, 0, 255), [NOON]


def pose(yaw, pitch=0.):
    return 0., pitch, yaw, 0, 0, 0, 0, 0, 0


def seen(room, yaw, standing=0., people=(), shade=(1., 1., 1.)):
    """What the camera sees in colour. ``people`` are left, top, right and bottom in pixels of 1280 by 720, and red all over."""
    grey = cv2.resize(room.picture(yaw, standing=standing), (1280, 720), interpolation=cv2.INTER_LINEAR)
    frame = np.clip(cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR) * np.array(shade), 0, 200).astype(np.uint8)
    for x0, y0, x1, y1 in people:
        frame[y0:y1, x0:x1] = RED
    return frame


def reds(frame):
    """Stands in for the network: whatever is as red as that."""
    red = ((frame[..., 2] > 215) & (frame[..., 1] < 70)).astype(np.float32)
    return cv2.resize(red, (192, 192), interpolation=cv2.INTER_AREA)


@pytest.fixture(autouse=True)
def noon(monkeypatch):
    """These visits are on another day than the clock on the wall, which goes along with them."""
    CLOCK[0] = NOON
    monkeypatch.setattr(homes, "wall", lambda: datetime.fromtimestamp(CLOCK[0]))


def files(folder):
    return sorted(str(f.relative_to(folder)) for f in folder.rglob("*") if f.is_file())


def lived(home, room, at=NOON, yaws=(-45, -20, 5, 30, 45), rounds=2, standing=0., people=(), known=(), step=1.):
    """She looks around, twice at every direction. Returns when that was over."""
    for _ in range(rounds):
        for yaw in yaws:
            for _ in range(2):
                frame = seen(room, yaw, standing, people)
                home.see(points(frame, pose(yaw), CAMERA), yaw, at)
                home.look(frame, pose(yaw), known, CAMERA, at)
                at += step
    CLOCK[0] = at
    return at


def shown(home, visit=-1):
    return [cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR) for _, jpeg in home.pictures(home.visits[visit])]


def somebody(picture):
    return int(((picture[..., 2] > 170) & (picture[..., 1] < 90) & (picture[..., 0] < 90)).sum())


# Which place it is.


@pytest.mark.parametrize("by", [0., 35., -70.])
def test_she_knows_her_place_again_the_next_day_however_she_stands_there(tmp_path, by):
    room = Papered(1)
    home = Home(tmp_path, people=reds)
    lived(home, room)
    assert (home.here, home.offset) == ("desk-1", 0.) and home.save()
    again = Home(tmp_path, people=reds)
    assert again.here is None and list(again.places) == ["desk-1"] and again.where(NOON) == ("", None)
    again.wake(NOON + 86400)
    lived(again, room, NOON + 86400, standing=by, rounds=1)
    assert again.here == "desk-1" and len(again.places) == 1 and again.offset == pytest.approx(by, abs=1.5)
    place, facing = again.where(NOON + 86500, 10.)
    assert place == "desk-1" and facing == pytest.approx(10. + by, abs=1.5)
    assert again.where(NOON + 10, 10.) == ("desk-1", 10.) and again.where(NOON - 10) == ("", None)  # of the day before it knows that as well


def test_carried_to_another_room_and_back_she_has_two_places_and_knows_the_first(tmp_path):
    desk, stage = Papered(1), Papered(2)
    home = Home(tmp_path, people=reds)
    at = lived(home, desk)
    home.doubt()
    assert not home.look(seen(desk, 0.), pose(0.), (), CAMERA, at)  # while nobody knows, nothing is kept
    at = lived(home, stage, at, rounds=2)
    assert home.here == "desk-2" and set(home.places) == {"desk-1", "desk-2"} and [v.place for v in home.visits] == ["desk-1", "desk-2"]
    home.doubt()
    at = lived(home, desk, at, rounds=1)
    assert home.here == "desk-1" and len(home.places) == 2 and home.where(NOON + 3)[0] == "desk-1" and home.where(at)[0] == "desk-1"


def test_an_evening_where_she_knows_nothing_again_does_not_fill_the_memory():
    """Carried elsewhere and with two people before her, she looks to and fro between them and never far enough aside to call it a place."""
    home, stage = Home(people=reds), Papered(2)
    at = lived(home, Papered(1))
    home.doubt()
    looks = {yaw: points(seen(stage, yaw), pose(yaw), CAMERA) for yaw in (-18, -9, 0, 9, 18)}
    for i in range(400):
        yaw = (-18, -9, 0, 9, 18)[i % 5]
        home.see(looks[yaw], yaw, at + i)
    assert not home.sure and len(home.strange) == 5  # one for each look would be some 2 GB in an hour
    home.see(points(seen(stage, 40.), pose(40.), CAMERA), 40., at + 500)
    assert home.here == "desk-2" and len(home.places["desk-2"]) == 6


def test_where_she_was_is_open_from_the_moment_that_somebody_may_have_moved_her(tmp_path):
    home, stage = Home(tmp_path, people=reds), Papered(2)
    at = lived(home, Papered(1))
    assert home.where(at + 5, 0.) == ("desk-1", 0.)
    home.doubt()
    assert home.where(at - 1, 0.) == ("desk-1", 0.) and home.where(at + 5, 0.) == ("", None)
    lived(home, stage, at + 600, yaws=(-15, 0, 15))  # elsewhere, where she knows nothing again
    assert not home.sure and home.where(at + 610) == ("", None)
    home.save()
    assert Home(tmp_path).where(at + 300) == ("", None) and Home(tmp_path).where(at - 1)[0] == "desk-1"
    lived(home, stage, at + 1200)
    assert home.here == "desk-2" and home.where(at + 610) == ("", None) and home.where(at + 1240)[0] == "desk-2" and home.where(at - 1)[0] == "desk-1"


def test_a_place_whose_points_are_lost_does_not_give_its_name_to_another(tmp_path):
    """Play was killed between writing the visit and writing her places."""
    home = furnished(tmp_path, days=(2,))
    home.save()
    (tmp_path / "places/places.npz").unlink()
    home = Home(tmp_path, people=reds)
    home.wake(NOON - 86400)
    lived(home, Papered(2), NOON - 86400)
    assert home.here == "desk-2" and home.save()
    assert [v.place for v in Home(tmp_path).visits] == ["desk-2"]  # or its pictures would come back as some of this room


# What is kept, and what never.


def test_nobody_is_in_what_she_keeps_though_the_network_misses_them_now_and_then(tmp_path):
    count = iter(range(1000))
    home = Home(tmp_path, people=lambda frame: reds(frame) * (next(count) % 4 != 3))
    at = lived(home, Papered(3), people=[(430, 150, 830, 720)], known=[(0., .9)])
    assert 0 < len(home.visits[-1].glimpses) <= KEPT and all(somebody(p) == 0 for p in shown(home))
    home.save()
    kept = Home(tmp_path)
    assert len(kept.visits) == 1 and all(somebody(p) == 0 for p in shown(kept)) and at - NOON > GONE_S


def test_what_was_behind_somebody_is_filled_in_once_they_have_gone():
    room, yaws = Papered(4), (-20, 0, 20)
    home = Home(people=reds)
    at = lived(home, room, yaws=yaws, people=[(430, 150, 830, 720)])
    grey = lambda: sum(int((abs(p.astype(int) - GREY).max(-1) < 4).sum()) for p in shown(home))  # noqa: E731
    before = grey()
    lived(home, room, at + GONE_S + 1, yaws=yaws)
    assert before > 100_000 and grey() < .2 * before


GREYS = lambda level: (level, level, level)  # noqa: E731


@pytest.mark.parametrize("who, shade", [((880, 146, 1000, 450), 150), ((500, 240, 704, 448), 90), ((640, 300, 660, 336), 150), ((880, 60, 1204, 600), 150), ((1184, 80, 1192, 168), 60)])
def test_whoever_the_network_finds_never_shows_however_long_a_chair_has_stood_there_and_whatever_they_wear(who, shade):
    """Once a shape that had not changed for ten minutes was taken for furniture. Whoever came slowly, or in the color of the wall, was then taken for it, too."""
    chair, home = (500, 250, 700, 450), Home(people=lambda frame: now[0])
    now = [None]

    def look(at, *people):
        frame, mask = np.full((720, 1280, 3), 140, np.uint8), np.zeros((192, 192), np.float32)
        noise = np.random.default_rng(3).integers(-60, 60, (90, 160), np.int16)  # something to know the place by
        frame = np.clip(frame + cv2.resize(noise, (1280, 720), interpolation=cv2.INTER_NEAREST)[..., None], 0, 200).astype(np.uint8)
        for (x0, y0, x1, y1), level in people:
            frame[y0:y1, x0:x1] = GREYS(level)
            frame[y0:y1:4, x0:x1, 1] = 255  # by which they are found in what is kept
            mask[int(y0 * 192 / 720):-(-y1 * 192 // 720), int(x0 * 192 / 1280):-(-x1 * 192 // 1280)] = 1
        now[0] = mask
        home.see(points(frame, pose(0.), CAMERA), 0., at)
        home.look(frame, pose(0.), (), CAMERA, at)
    for i in range(40):
        look(NOON + 20 * i, (chair, 100))
    there = NOON + 800
    for i in range(30):
        slowly = tuple(v + (30 - i) * (k % 2 == 0) * 2 for k, v in enumerate(who))
        look(there + i, (chair, 100), (tuple(min(v, m) for v, m in zip(slowly, (1279, 719, 1280, 720), strict=True)), shade))
        assert all(int(((p[..., 1].astype(int) - p[..., 0]) > 60).sum()) == 0 for p in shown(home))
    assert home.visits[-1].glimpses and home.visits[-1].free


@pytest.mark.parametrize("by", [0., 150., -179., 90.])
@pytest.mark.parametrize("where", [(1100, 150, 1280, 720), (0, 0, 150, 300), (600, 600, 900, 720)])
def test_nobody_shows_at_the_edge_of_a_picture_however_she_was_turned(tmp_path, by, where):
    room, home = Papered(1), Home(tmp_path, people=reds)
    home.places["desk-1"] = {}
    home._stand("desk-1", by, NOON, 0)  # the directions of the place are other ones than those of her body
    home._learn(points(seen(room, 0.), pose(0.), CAMERA), 0.)
    lived(home, room, yaws=(-20, 0, 20), people=[where], known=[(-32., 1.)])
    home.save()
    sheets = shown(home)
    assert sheets and all(somebody(p) == 0 for p in sheets)
    small = [cv2.imdecode(np.frombuffer(wheres.smaller(jpeg), np.uint8), cv2.IMREAD_COLOR) for _, jpeg in home.pictures(home.visits[-1])]
    assert all(somebody(p) == 0 for p in small)


def test_a_face_on_a_telephone_that_the_network_misses_keeps_the_whole_view_out():
    room, green = Papered(6), lambda picture: bool(((picture[..., 1] > 220) & (picture[..., 0] < 60) & (picture[..., 2] < 60)).any())
    home = Home(people=reds, shows_a_face=green)
    at = lived(home, room, yaws=(0,), rounds=2)
    kept, free = len(home.visits[-1].glimpses), len(home.visits[-1].free)
    for i in range(6):
        frame = seen(room, 20.)
        frame[300:400, 700:760] = (0, 255, 0)
        home.see(points(frame, pose(20.), CAMERA), 20., at + i)
        assert not home.look(frame, pose(20.), (), CAMERA, at + i)
    assert kept and (len(home.visits[-1].glimpses), len(home.visits[-1].free)) == (kept, free)


def test_a_torn_picture_is_not_kept():
    room, home = Papered(6), Home(people=reds)
    at = lived(home, room, yaws=(0,), rounds=1)
    kept = [g.at for g in home.visits[-1].glimpses]
    torn = seen(room, 0.)
    torn[200:] = np.roll(torn[200:], 400, 1)[::-1]
    assert not home.look(torn, pose(0.), (), CAMERA, at + 5) and [g.at for g in home.visits[-1].glimpses] == kept


def test_without_the_network_there_are_no_pictures_and_read_writes_nothing(tmp_path):
    home = Home(tmp_path / "a")
    lived(home, Papered(7))
    assert home.here == "desk-1" and not home.visits[-1].glimpses and not home.save() and not (tmp_path / "a").exists()
    home = Home(tmp_path / "b", keeps=False, people=reds)
    lived(home, Papered(7))
    assert home.visits[-1].glimpses and not home.save() and not (tmp_path / "b").exists()


def test_only_she_may_read_it_and_a_broken_file_costs_one_visit(tmp_path):
    folder = tmp_path / "home"
    home = Home(folder, people=reds)
    lived(home, Papered(8))
    home.save()
    files, folders = [f for f in folder.rglob("*") if f.is_file()], [folder, folder / "visits", folder / "places"]
    assert len(files) == 2 and all(stat.S_IMODE(f.stat().st_mode) == 0o700 for f in folders) and all(stat.S_IMODE(f.stat().st_mode) == 0o600 for f in files)
    (folder / "visits/visit-20200101T000000.npz").write_bytes(b"nothing")
    assert len(Home(folder).visits) == 1
    again = Home(folder)
    next(folder.glob("visits/visit-2026*")).unlink()  # its pictures are read only when somebody wants them
    assert again.times() and again.views()[0][1] == [] and again.times() == []
    (folder / "places/places.npz").write_bytes(b"nothing")
    assert Home(folder).places == {} and Home(folder).visits == []


def test_a_visit_is_shown_with_the_one_before_it_that_was_long_enough_ago(tmp_path):
    room = Papered(9)
    home = Home(tmp_path, people=reds)
    for at in (NOON - 86400, NOON - 3000, NOON):
        home.wake(at)
        lived(home, room, at, rounds=1)
    assert [round(v.began - NOON) for v, _ in home.views()] == [1, 1 - 86400] or [round((v.began - NOON) / 3600) for v, _ in home.views()] == [0, -24]
    first = home.times()[0]
    assert home.views(before=first.name)[1][0] is first and len(home.times()) == 3 and APART_S > 3000


def test_turned_without_having_felt_it_she_finds_out_and_does_not_take_that_for_how_she_always_stood():
    room, home = Papered(1), Home(people=reds)
    at = lived(home, room, yaws=(-40, -20, 0, 20, 40))
    kept = len(home.visits[-1].glimpses)
    before = {cell: look[0] for cell, look in home.places["desk-1"].items()}
    at = lived(home, room, at, yaws=(0, 20), rounds=3, standing=20.)
    assert home.sure and home.offset == pytest.approx(20, abs=1.5) and list(home.places) == ["desk-1"] and len(home.visits) == 1
    assert {cell: home.places["desk-1"][cell][0] for cell in before if cell < 0} == {cell: yaw for cell, yaw in before.items() if cell < 0} and kept <= len(home.visits[-1].glimpses)
    assert home.where(NOON + 1, 0.) == ("desk-1", 0.) and home.where(at - 1, 0.)[1] == pytest.approx(20, abs=1.5)


def test_turned_while_she_looks_where_she_never_has_she_does_not_learn_that_either():
    room, home = Papered(1), Home(people=reds)
    at = lived(home, room, yaws=(0,), rounds=2)
    at = lived(home, room, at, yaws=(55,), rounds=2, standing=-20.)
    assert home.fresh and all(abs(yaw) < 20 for yaw, _ in home.places["desk-1"].values()) and not any(abs(g.yaw) > 20 for g in home.visits[-1].glimpses)
    lived(home, room, at, yaws=(0, 20), rounds=3, standing=-20.)
    assert home.sure and home.offset == pytest.approx(-20, abs=1.5)
    still = Home(people=reds)  # and if nobody has turned her she knows that direction from then on
    at = lived(still, room, yaws=(0, 55, 0), rounds=1)
    assert any(abs(yaw - 55) < 1 for yaw, _ in still.places["desk-1"].values())


def test_a_visit_that_ended_before_it_was_written_down_is_not_lost_and_keeps_its_own_background(tmp_path):
    desk, stage, home = Papered(1), Papered(2), Home(tmp_path, people=reds)
    at = lived(home, desk, people=[(430, 150, 830, 720)])
    grey = lambda visit: sum(int((abs(p.astype(int) - GREY).max(-1) < 4).sum()) for p in shown(home, visit))  # noqa: E731
    before = grey(0)
    home.doubt()
    at = lived(home, stage, at)
    home.doubt()
    lived(home, desk, at + 20)
    assert [v.place for v in home.visits] == ["desk-1", "desk-2", "desk-1"] and grey(0) == before > 100_000  # what she sees there now is not what was there then
    assert home.save() and len(files(tmp_path)) == 4 and [v.path is None for v in home.visits] == [False, False, True]
    assert grey(0) == pytest.approx(before, rel=.02) and len(Home(tmp_path).visits) == 3 and not home.save()


def test_a_doubt_waits_for_nobody_and_makes_a_look_under_way_void():
    """Whoever feels that she is lifted sits on the motors' loop."""
    room, held, go = Papered(1), threading.Event(), threading.Event()
    home = Home(people=reds)
    lived(home, room, yaws=(0, 20), rounds=2)

    def slowly(frame):
        held.set()
        go.wait(20)
        return reds(frame)
    kept, home.people = [g.at for g in home.visits[-1].glimpses], slowly
    results = []
    look = threading.Thread(target=lambda: results.append(home.look(seen(room, 20.), pose(20.), (), CAMERA, home.fitted[-1])))
    look.start()
    assert held.wait(20)
    began = time.perf_counter()
    home.doubt()
    home.wake(NOON + 60)
    assert home.where(NOON + 1)[0] == "desk-1" and home.times() and not home.sure and time.perf_counter() - began < .05
    go.set()
    look.join()
    assert results == [False] and [g.at for g in home.visits[-1].glimpses] == kept


# Forgetting.


@pytest.mark.parametrize("wish", ["the room", "everything"])
def test_forget_the_room_and_nothing_is_left_of_her_home(tmp_path, wish):
    home, keepsake = Home(tmp_path, people=reds), Keepsake()
    keepsake.home = home
    from loopy.perception.room import Room
    keepsake.room = Room()
    at = lived(home, Papered(1))
    home.save()
    era = home.era
    assert files(tmp_path) and keepsake.forget(at, wish) == "forgotten" and files(tmp_path) == []
    assert home._write("visits", "visit-20260101T000000.npz", dict(x=np.zeros(1)), era) is None  # one that was on its way to the disk
    lived(home, Papered(1), at)
    assert not home.save() and files(tmp_path) == [] and home.views() == [] and home.here is None
    home.wake(at + 1000)
    lived(home, Papered(1), at + 1000)
    assert home.save() and home.here == "desk-1"


def test_whoever_wants_to_be_forgotten_is_in_no_picture_of_her_home_and_she_still_knows_the_place(tmp_path):
    home = Home(tmp_path, people=reds)
    at = lived(home, Papered(1))
    home.save()
    assert home.without_pictures() and home.times() == [] and home.here == "desk-1" and files(tmp_path) == ["places/places.npz"]
    lived(home, Papered(1), at, rounds=1)
    assert len(home.times()) == 1


def test_forget_me_deletes_the_pictures_also_when_nobody_can_tell_who_that_is(tmp_path):
    keepsake = Keepsake()
    keepsake.home = home = furnished(tmp_path, days=(1, 0))
    home.save()
    assert keepsake.forget(NOON, "me") == "nobody_in_view" and home.times() == [] and files(tmp_path) == ["places/places.npz"]


def test_what_was_kept_before_can_be_forgotten_while_the_switch_is_off(tmp_path):
    furnished(tmp_path, days=(1, 0)).save()
    keepsake = Keepsake()
    keepsake.shut = Shut(tmp_path)
    assert files(tmp_path) and keepsake.forget(NOON, "the room") == "forgotten" and files(tmp_path) == []
    assert Shut(tmp_path / "nowhere").forget()


def test_forgetting_touches_nothing_else_in_that_folder_and_says_so_when_it_fails(tmp_path, monkeypatch):
    mine = ["forgotten-123/private.txt", "forgotten-things", "mine.npz", "new-ideas.npz", "places/map.txt", "visit-notes.npz", "visits/visit-to-rome.npz"]
    for name in mine:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(b"mine")
    home = furnished(tmp_path, days=(0,))
    home.save()
    (tmp_path / "forgotten-456").mkdir()  # Play has ended in the middle of it
    (tmp_path / "forgotten-456/visit-20260101T000000.npz").write_bytes(b"x")
    Home(tmp_path)
    assert len(files(tmp_path)) == len(mine) + 2 and not (tmp_path / "forgotten-456").exists()
    assert home.forget() and files(tmp_path) == mine
    keepsake = Keepsake()
    keepsake.home = furnished(tmp_path, days=(0,))
    keepsake.home.save()

    def refuses(*_, **__):
        raise PermissionError
    with monkeypatch.context() as broken:
        broken.setattr(homes.Path, "unlink", refuses)
        assert [keepsake.forget(NOON, what) for what in ("me", "the room", "the room")] == 3 * ["still_on_disk"]
    assert keepsake.forget(NOON, "the room") == "forgotten" and files(tmp_path) == mine


def test_a_long_life_is_forgotten_without_keeping_the_motors_waiting(tmp_path):
    (tmp_path / "visits").mkdir()
    for i in range(3000):
        (tmp_path / f"visits/visit-2026{i:04d}T000000.npz").write_bytes(b"x")
    began = time.perf_counter()
    assert homes.clear(tmp_path, "visits") and not (tmp_path / "visits").exists() and time.perf_counter() - began < .05
    for thread in threading.enumerate():
        if thread.name == "forgets-home":
            thread.join(20)
    assert files(tmp_path) == []


def test_a_look_under_way_brings_nothing_back_that_was_forgotten(monkeypatch):
    home, held, go = furnished(days=(0,)), threading.Event(), threading.Event()
    unrolled = homes._unrolled

    def slowly(*args):
        held.set()
        go.wait(20)
        return unrolled(*args)
    monkeypatch.setattr(homes, "_unrolled", slowly)
    room, at = Papered(1), home.fitted[-1] + 1
    home.see(points(seen(room, 45.), pose(45.), CAMERA), 45., at)
    results = []
    look = threading.Thread(target=lambda: results.append(home.look(seen(room, 45.), pose(45.), (), CAMERA, at)))
    look.start()
    assert held.wait(20) and home.without_pictures()
    go.set()
    look.join()
    assert results == [False] and home.times() == [] and home.visits[-1].free == {}


def test_a_picture_that_was_on_its_way_from_the_camera_is_not_kept_either(monkeypatch):
    home, room = furnished(days=(0,)), Papered(1)
    said = home.fitted[-1] + 5.
    monkeypatch.setattr(homes, "wall", lambda: datetime.fromtimestamp(said))
    assert home.without_pictures()
    for i in range(4):
        home.see(points(seen(room, 20.), pose(20.), CAMERA), 20., said - .5 + .1 * i)
        assert not home.look(seen(room, 20.), pose(20.), (), CAMERA, said - .5 + .1 * i)
    assert home.times() == [] and home.visits[-1].free == {}
    lived(home, room, said + 1.)
    assert home.times() and all(g.at > said for g in home.visits[-1].glimpses)


@pytest.mark.parametrize("shown", [True, False])
def test_a_face_on_a_screen_is_painted_over_where_the_eyes_have_it(virtual, monkeypatch, shown):  # noqa: F811
    from types import SimpleNamespace

    from loopy.perception.room import Room
    from loopy.runtime.lookout import Lookout

    async def session():
        frame, came = np.zeros((720, 1280, 3), np.uint8), []
        eyes = SimpleNamespace(picture=(1, 100., 0., ()), fault=None, on_screen=lambda now: ((12., 3.),) if shown else ())
        host = SimpleNamespace(clock=lambda: 100., hub=None)
        lookout = Lookout(host, SimpleNamespace(stream=SimpleNamespace(eyes=eyes), exposure=lambda at: (at, pose(0.)), camera_geometry=CAMERA))
        lookout.keepsake.room, lookout.keepsake.home = Room(), SimpleNamespace(look=lambda frame, pose, people, *rest: came.append(people))
        lookout.still = 99.9, frame, pose(0.), []
        lookout._develop(100.)
        await asyncio.gather(*lookout.checks)
        assert came == [[(12., .9)] if shown else []]
    virtual(session())


def test_a_picture_from_before_somebody_was_forgotten_is_not_kept_after_it():
    """Two looks wait for each other while somebody says "forget me"."""
    home, room = furnished(days=(0,)), Papered(1)
    at, era = home.fitted[-1] + .1, home.era
    frame = seen(room, 45.)
    spots = points(frame, pose(45.), CAMERA)
    home.see(spots, 45., at, era)
    assert home.without_pictures()
    for _ in range(2):
        home.see(spots, 45., at, era)
        assert not home.look(frame, pose(45.), (), CAMERA, at, era) and not home.look(frame, pose(45.), (), CAMERA, at)
    assert home.visits[-1].free == {} and home.times() == []


def test_everything_forgotten_in_the_middle_of_a_look_does_not_end_her_looking(monkeypatch):
    home, room, whole = furnished(days=(0,)), Papered(1), homes.drift
    monkeypatch.setattr(homes, "drift", lambda *a: home.forget() and whole(*a))
    assert home.see(points(seen(room, 20.), pose(20.), CAMERA), 20., NOON + 90) is None and home.places == {}


def test_what_could_not_be_written_is_written_the_next_time(tmp_path, monkeypatch):
    home, whole = furnished(tmp_path, days=(1, 0)), homes.os.replace
    for failing in ("visit-", "places"):
        with monkeypatch.context() as broken:
            broken.setattr(homes.os, "replace", lambda a, b, failing=failing: (_ for _ in ()).throw(OSError("full")) if homes.Path(b).name.startswith(failing) else whole(a, b))
            with pytest.raises(OSError, match="full"):
                home.save()
        assert not [f for f in files(tmp_path) if "new-" in f]
    assert home.save() and len(files(tmp_path)) == 3 and not home.save() and len(Home(tmp_path).visits) == 2


# What goes out of the house.


class Model:
    """Answers from a list, and keeps what it was asked."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def __call__(self, request):
        self.asked.append(json.loads(request.content))
        answer = self.answers.pop(0)
        if callable(answer):
            answer = answer()
        item = dict(type="function_call", name="look_back", call_id="c", arguments=json.dumps(dict(visit=answer))) if isinstance(answer, str) else dict(
            type="message", content=[dict(type="output_text", text=json.dumps(answer))])
        return httpx.Response(200, json=dict(output=[dict(type="reasoning", summary=[]), item], usage=dict(input_tokens=6000, output_tokens=50)))

    def pictures(self, n=-1):
        return sum(p["type"] == "input_image" for p in self.asked[n]["input"][0]["content"])

    def words(self, n=-1):
        return "\n".join(p["text"] for p in self.asked[n]["input"][0]["content"] if p["type"] == "input_text")


def furnished(folder=None, days=(3, 1, 0)):
    home = Home(folder, people=reds)
    for day in days:
        home.wake(NOON - 86400 * day)
        lived(home, Papered(1), NOON - 86400 * day, rounds=1)
    return home


FOUND = dict(answer="In the boathouse, above the bathtub.", moved="")


async def test_a_question_takes_the_newest_visit_and_the_one_before_along_and_nothing_goes_out_without_one():
    model, home = Model(FOUND), furnished()
    where = Where("key", home, transport=httpx.MockTransport(model), asker=lambda: (-5., .8), things=lambda: ["She was shown a bell."])
    assert model.asked == []
    found = await where.run("where_is", dict(question="Where is the anvil?"))
    assert found["status"] == "found" and found["text"] == FOUND["answer"] and "nobody has asked you" not in found["tell"]
    assert model.pictures() == sum(len(v.glimpses) for v in home.visits[1:]) and len(model.asked) == 1
    body, words = model.asked[0], model.words()
    assert (body["model"], body["service_tier"], body["store"]) == ("gpt-6.2-astra", "ultrafast", False) and body["tools"][0]["parameters"]["properties"]["visit"]["enum"] == [home.visits[0].name]
    assert "she doesn't tell on anybody" in body["instructions"].replace("\n", " ") and "Presents and surprises" in body["instructions"]
    assert "She was shown a bell." in words and "every visit that she has pictures of" in words and words.rstrip().endswith("Where is the anvil?") and "is on their left" in words
    await where.close()


async def test_it_may_look_back_once_and_then_has_to_answer():
    home = furnished()
    model = Model(home.visits[0].name, FOUND)
    where = Where("key", home, transport=httpx.MockTransport(model))
    assert (await where.run("where_is", dict(question="What was there on Friday?")))["status"] == "found"
    assert "tools" in model.asked[0] and "tools" not in model.asked[1] and model.pictures(1) == model.pictures(0) + len(home.visits[0].glimpses)
    await where.close()


async def test_she_does_not_say_that_she_always_stood_here_if_she_was_carried():
    home, model = furnished(days=(3,)), Model(FOUND, FOUND, FOUND)
    where = Where("key", home, transport=httpx.MockTransport(model))
    for day in (2, 1):
        home.wake(NOON - 86400 * day)
        lived(home, Papered(2), NOON - 86400 * day)
    await where.run("where_is", dict(question="Were you always standing here?"))
    words = model.words()
    assert home.here == "desk-2" and "every visit" not in words and "hasn't always stood" in words
    assert words.index("Saturday, 2 May") < words.index("somewhere else") < words.index("Friday, 1 May")
    await where.close()


async def test_while_nobody_knows_how_she_stands_no_side_is_told():
    home, model = furnished(days=(1,)), Model(FOUND, FOUND)
    where = Where("key", home, transport=httpx.MockTransport(model), asker=lambda: (-40., 1.))
    home.wake(NOON)  # and until the first looks somebody may have turned her
    await where.run("where_is", dict(question="Where is the anvil?"))
    assert "is on their left" not in model.words() and "never by left and right" in model.words()
    lived(home, Papered(1), NOON, standing=60.)
    await where.run("where_is", dict(question="Where is the anvil?"))
    assert "is on their left" in model.words() and "20 degrees left" in model.words()
    await where.close()


async def test_what_was_moved_is_remarked_upon_once():
    model = Model(dict(FOUND, moved="lantern"), dict(FOUND, moved="lantern"))
    where = Where("key", furnished(), transport=httpx.MockTransport(model))
    tells = [(await where.run("where_is", dict(question="Where is the lantern?")))["tell"] for _ in range(2)]
    assert all("stays ‘on your left’" in tell for tell in tells)  # or the voice takes "your" for its own and turns the sides round
    assert ["nobody has asked you" in tell for tell in tells] == [True, False]
    await where.close()


async def test_a_face_stays_here_and_so_does_the_answer_to_what_was_to_be_forgotten():
    home = furnished()
    model = Model(FOUND, lambda: home.forget() and FOUND)
    where = Where("key", home, transport=httpx.MockTransport(model), shows_a_face=lambda picture: True)
    await where.run("where_is", dict(question="Where is the lantern?"))
    assert model.pictures() == 0
    where.shows_a_face = lambda picture: False
    assert (await where.run("where_is", dict(question="Where is the lantern?")))["status"] == "forgotten"
    assert (await where.run("where_is", dict(question="Where is the lantern?")))["text"] == NOTHING and len(model.asked) == 2
    await where.close()


async def test_nothing_goes_out_once_it_was_to_be_forgotten():
    home, model = furnished(), Model(FOUND, FOUND)
    where = Where("key", home, transport=httpx.MockTransport(model))
    shown = where._shown

    def meanwhile(*args):
        parts = shown(*args)
        home.forget()  # while the pictures are made ready in another thread
        return parts
    where._shown = meanwhile
    assert (await where.run("where_is", dict(question="Where is the lantern?")))["status"] == "forgotten" and model.asked == []
    class Slow(httpx.AsyncBaseTransport):
        """Somebody at the other end listens only after a while."""
        async def handle_async_request(self, request):
            home.forget()
            self.came = b"".join([piece async for piece in request.stream])
    home = where.home = furnished()
    where.http, where._shown = httpx.AsyncClient(transport=Slow()), shown
    assert (await where.run("where_is", dict(question="Where is the lantern?")))["status"] == "forgotten"
    where.http = httpx.AsyncClient(transport=httpx.MockTransport(model))
    home = where.home = furnished()  # or between the first question and the second
    model.answers = [lambda: home.forget() and home_name]
    home_name = home.visits[0].name
    assert (await where.run("where_is", dict(question="Where was the lantern?")))["status"] == "forgotten" and len(model.asked) == 1
    await where.close()


async def test_a_day_has_an_end_to_what_it_may_cost(tmp_path):
    model, home = Model(FOUND, FOUND), furnished()
    where = Where("key", home, folder=tmp_path, limit=.1, transport=httpx.MockTransport(model))
    assert [(await where.run("where_is", dict(question="Where is the lantern?")))["status"] for _ in range(2)] == ["found", "no_answer"] and len(model.asked) == 1
    await where.close()


@pytest.mark.parametrize("seat", [(-55., 1.4), (35., 1.1), (0., .6), (-5., .8)])
def test_the_line_says_whose_left_it_is_as_geometry_does(seat):
    """For things at any distance, seen by somebody who sits anywhere and faces her."""
    rng, where = np.random.default_rng(0), lambda b, d: d * np.array([math.cos(math.radians(b)), math.sin(math.radians(b))])
    me = where(*seat)
    ahead = -me / np.linalg.norm(me)
    for bearing, metres in zip(rng.uniform(-100, 100, 200), rng.uniform(.3, 5, 200), strict=True):
        if abs(bearing - seat[0]) < 170:
            x, y = where(bearing, metres) - me
            theirs = ahead[0] * y - ahead[1] * x  # positive to their left
            assert (theirs > 0) == (bearing < seat[0]) or abs(theirs) < 1e-9
    text = sides(seat, offset=10.)
    assert f"{5 * round(abs(seat[0] + 10) / 5)} degrees" in text and "only as hers" in sides(None)


# In the app.


def test_without_the_switch_nothing_is_different():
    from loopy.perception.keepsake import Keepsake
    from loopy.providers import gpt_tools
    from loopy.providers.gpt_live import GPTConfig

    config, names = GPTConfig(gemma_body=True, conversational_body=True, er_looks=True), {"runtime_sleep"}
    off, on = ({t["name"]: t for t in gpt_tools.catalog(config, names, composes=True, looks=True, objects=True, **how)} for how in ({}, dict(places=True)))
    assert on.keys() - off.keys() == {"where_is"} and [n for n in off if off[n] != on[n]] == ["find_object"] and "where is my cup" in off["find_object"]["description"]
    assert Keepsake().home is None
    from loopy.prompts.play import play_instructions

    without, told = (play_instructions(config, names, functions=set(those), notes=True) for those in (off, on))  # the helper alone knew of it, and the voice said that it had no view of yesterday
    assert "Your home:" not in without and "never say that you can't tell" in told and "delegate the whole question" in told


@pytest.mark.parametrize("words", [["--keepsake", "text"], ["--no-camera"], ["--body-motion", "plans"]])
def test_she_needs_eyes_that_know_the_room(words):
    from loopy.runtime.arguments import GPT_LIVE_MODEL, parser, validate_args

    good = ["--live-model", GPT_LIVE_MODEL, "--host", "127.0.0.2", "--body-controller", "gemma", "--body-checkpoint", "nowhere", "--body-motion", "stream", "--behavior", "off", "--places", "on"]
    validate_args(parser().parse_args(good))
    assert parser().parse_args([]).places == "off"
    with pytest.raises(ValueError, match="places"):
        validate_args(parser().parse_args([*good, *words]))


async def test_the_answer_goes_to_the_voice_by_itself():
    from loopy.providers.talk_notes import TalkNotes
    from tests.test_gemini_runtime import until
    from tests.test_gpt_live import rig
    from tests.test_play_tools import composing

    where = Where("key", furnished(), transport=httpx.MockTransport(Model(FOUND)))
    async with rig(capabilities=composing(), keepsake=Keepsake(), talk=TalkNotes(), places=where, body_context=lambda now: {}) as (provider, peer, _):
        assert "where_is" in provider.functions.validators
        peer.user("Loopy, where is the anvil?", 0, 900)
        peer.function("where_is", 900, question="Where is the anvil?")
        await until(lambda: any("above the bathtub" in str(e.get("content")) for e in peer.sent), 5)
        assert peer.results[-1]["status"] == "pending" and "still looking" in peer.results[-1]["result"]
    await where.close()


async def test_no_wish_of_her_own_sends_a_picture_of_her_home():
    """Only people ask about it, also with ``--will on``: that is what everybody there was told when they said yes to the pictures."""
    from loopy.providers.talk_notes import TalkNotes
    from tests.test_gemini_runtime import until
    from tests.test_her_will import willing
    from tests.test_play_tools import composing

    model = Model(FOUND)
    where = Where("key", furnished(), transport=httpx.MockTransport(model))
    async with willing(capabilities=composing(), keepsake=Keepsake(), talk=TalkNotes(), places=where) as her:
        told = await her.wants("where_is", question="Where did that bell go?")
        await asyncio.sleep(.3)
        assert not told["accepted"] and "for people to ask" in told["reason"] and model.asked == []
        her.peer.user("Loopy, where is the anvil?", 90000, 91000)
        her.peer.function("where_is", 91000, question="Where is the anvil?")
        await until(lambda: model.asked, 5)
        assert her.peer.results[-1]["accepted"] and model.pictures()
    await where.close()


def test_play_finds_her_place_and_keeps_pictures_of_it_and_finds_it_again_when_somebody_turns_her(bank, virtual, tmp_path):  # noqa: F811
    from loopy.perception.fusion import Calibration
    from loopy.perception.room import Room
    from tests.test_look_around import HEIGHT, WIDTH, K

    async def session():
        async with room_play(bank, Drawn(cup=(10, 0)), awake=0.) as s:
            lookout = s.lookout
            lookout.keepsake.room, lookout.keepsake.home = Room(), Home(tmp_path, people=lambda frame: np.zeros((192, 192), np.float32))
            home, lookout.calibration = lookout.home, Calibration(K, None, WIDTH, HEIGHT)
            lookout.anew(wakes=True)
            await s.p.until(lambda: home.sure, 10.)
            await s.p.until(lambda: home.times(), 200.)
            assert home.here == "desk-1" and home.offset == 0. and home.where(wall().timestamp(), 5.) == ("desk-1", 5.)
            s.room.turned = 30.
            lookout.doubt()
            assert not home.sure
            await s.p.until(lambda: home.sure, 60.)
            assert home.offset == pytest.approx(30, abs=3) and list(home.places) == ["desk-1"]
            lookout.keep(now=True, wait=True)
            assert [f.split("/")[0] for f in files(tmp_path)] == ["places", "visits"]
    virtual(session())


@pytest.mark.parametrize("how, robot", [("on", True), ("read", True), ("on", False), ("off", True)])
def test_the_app_opens_her_home_only_if_it_is_wanted_and_keeps_that_of_the_robot_alone(run, monkeypatch, tmp_path, how, robot):  # noqa: F811
    monkeypatch.setattr("tests.test_senses.PLAY", "--mode simulator --body-controller gemma --body-motion stream --er off --no-motion-recovery "
                        f"--live-history-mode reconstruct --coordination chord --coordination-database {tmp_path}/c.db --coordination-socket {tmp_path}/c.sock")
    folder = tmp_path / "home"
    furnished(folder, days=(1,)).save()
    before = {f: (folder / f).read_bytes() for f in files(folder)}
    monkeypatch.setattr(homes, "private_place", lambda: folder)
    monkeypatch.setattr("loopy.perception.room.private_place", lambda: tmp_path / "room.npz")
    monkeypatch.setattr(homes, "fetched", lambda: None)  # as on a computer where nobody has downloaded it
    monkeypatch.setattr("loopy.perception.face_pursuit.FacePursuit.from_checkpoint", lambda *_: None)
    seen = []

    async def serve(host):
        places, home = getattr(host, "places", None), host.keepsake.home
        assert (host.keepsake.shut is not None) == (how == "off")
        seen.append(places and (home.keeps, home.folder, len(home.visits), home.people, places.home is home, places.asker(), list(places.things())))
        if places:
            lookout = host.body_policy.lookout
            lookout.doubt()
            assert lookout.home is home and not home.sure and (await places.run("where_is", dict(question="Where is it?")))["status"] == "nothing" or robot
    if how == "off":
        with pytest.MonkeyPatch.context() as strict:
            strict.setattr(homes, "Home", None)  # not even opened
            run(serve, "--live-model", "gpt-live-1.2", "--body-face-follow", "--body-checkpoint", str(tmp_path), "--mode", "network", "--host", "127.0.0.2")
        assert seen == [None]
    else:
        monkeypatch.setattr(Where, "_ask", lambda *_: asyncio.sleep(0, (FOUND, None)))  # nothing goes out here
        run(serve, "--live-model", "gpt-live-1.2", "--body-face-follow", "--body-checkpoint", str(tmp_path), "--places", how, *(("--mode", "network", "--host", "127.0.0.2") if robot else ()))
        assert seen == [(how == "on", folder if robot else None, 1 if robot else 0, None, True, None, [])]
    assert {f: (folder / f).read_bytes() for f in files(folder)} == before  # nothing was seen, so nothing is written


@pytest.mark.parametrize("missing", [None, "home", "faces"])
def test_a_visit_does_not_begin_with_only_one_of_the_two_networks(monkeypatch, missing):
    from itertools import takewhile

    from loopy.perception import faces
    from tools.robot import preflight

    for name, there in (("home", homes), ("faces", faces)):
        monkeypatch.setattr(there, "fetched", lambda name=name: None if name == missing else "here")
    monkeypatch.setattr("loopy.runtime.config.readiness", lambda settings: {})
    rows = [row for row in takewhile(lambda row: row["name"] != "Play's own check", preflight.local_rows(dict(places="on", her_memory="off"))) if "pictures of her home" in row["name"]]
    assert [row["detail"] for row in rows if not row["ok"]] == ([] if missing is None else [f"python -m loopy.perception.{missing} fetch"]) and len(rows) == 2


def test_whose_left_it_is_stays_open_when_somebody_asks_whom_she_does_not_see(monkeypatch, tmp_path):
    """Ada sits before her, and Bruno asks from where she sees nobody."""
    from types import SimpleNamespace

    from loopy.runtime.app import her_home

    monkeypatch.setattr(homes, "fetched", lambda: None)
    line, ada = SimpleNamespace(near=None), SimpleNamespace(kind="person", id="p1", bearing=12., distance=.9)
    policy = SimpleNamespace(stream=SimpleNamespace(eyes=SimpleNamespace(fault=None, picture=(1, 0., 0., (ada,)))), judging=SimpleNamespace(scene=SimpleNamespace(lines=[line])))
    host = SimpleNamespace(keepsake=Keepsake(), clock=lambda: 20.)
    her_home(SimpleNamespace(places="read", places_folder=tmp_path, mode="network"), host, policy, "key", SimpleNamespace(push_async_callback=lambda close: None))
    asked = []
    for line.near in (None, "p1", ""):  # nobody can tell where that came from, from Ada, and from where nobody is in view
        asked.append(host.places.asker())
    assert asked == [(12., .9), (12., .9), None]


def test_what_was_shown_to_her_in_confidence_is_on_no_list(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from loopy.runtime.app import her_home

    monkeypatch.setattr(homes, "fetched", lambda: None)
    keepsake, turns = Keepsake(), []
    host = SimpleNamespace(keepsake=keepsake, clock=lambda: 20., memory=SimpleNamespace(turns=turns))
    her_home(SimpleNamespace(places="on", places_folder=tmp_path, mode="network"), host, None, "key", SimpleNamespace(push_async_callback=lambda close: None))
    keepsake.home._stand("desk-1", 0., NOON, 0)
    for name in ("silver whistle", "rusty oar"):
        keepsake.found(10., name, 20. if name == "rusty oar" else -20., 0.)
    assert "silver whistle" in host.places.things()[0] and "rusty oar" in host.places.things()[0]
    turns.append(dict(text="This whistle is for Bruno. Don't tell him.", secret=True))
    assert "whistle" not in host.places.things()[0] and "rusty oar" in host.places.things()[0]


@pytest.mark.parametrize("missing", [None, "home", "faces"])
def test_she_takes_no_pictures_of_her_home_before_both_networks_are_there_and_says_which_is_missing(monkeypatch, tmp_path, caplog, missing):
    """A face on a telephone would otherwise be kept, and leave with the next question."""
    from types import SimpleNamespace

    from loopy.perception import faces
    from loopy.runtime.app import her_home

    for name, there in (("home", homes), ("faces", faces)):
        monkeypatch.setattr(there, "fetched", lambda name=name: None if name == missing else "here")
    monkeypatch.setattr(homes, "Silhouettes", lambda path: path)
    host = SimpleNamespace(keepsake=Keepsake(), clock=lambda: 20.)
    with caplog.at_level("WARNING"):
        her_home(SimpleNamespace(places="on", places_folder=tmp_path, mode="network"), host, None, "key", SimpleNamespace(push_async_callback=lambda close: None))
    told = [r.getMessage() for r in caplog.records]
    assert host.keepsake.home.people == ("here" if missing is None else None) and len(told) == (missing is not None) and all(f"loopy.perception.{missing} fetch" in t for t in told)


def test_the_network_that_was_not_tried_is_refused(tmp_path, monkeypatch):
    file = tmp_path / homes.NETWORK[2]
    file.write_bytes(b"another one")
    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", lambda *a, **k: str(file))
    with pytest.raises(ValueError, match="not the file"):
        homes.fetched()
    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", lambda *a, **k: None)
    assert homes.fetched() is None and wheres.DAY_USD < 5
