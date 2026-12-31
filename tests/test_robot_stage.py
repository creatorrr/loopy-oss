"""The person on the display, without a display, a camera or a robot."""

import asyncio
import functools
import json
import os
import signal
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tools.robot import person_screen as people
from tools.robot import stage

ROOT = Path(__file__).parents[1]

NOW = time.strftime("%H:%M")  # when somebody last looked at the robot


# The marks and the place of the display ------------------------------------------------------------


def seen_by_a_camera(picture, corners):
    """The display as a quadrilateral in a grey 1280x720 picture, as large as at half a metre."""
    where = cv2.getPerspectiveTransform(np.float32([(0, 0), (1, 0), (1, 1), (0, 1)]) * np.float32([picture.shape[1], picture.shape[0]]), np.float32(corners))
    small = cv2.GaussianBlur(picture, (0, 0), .7)
    out = cv2.warpPerspective(small, where, (1280, 720), flags=cv2.INTER_AREA, borderValue=(90, 95, 100))
    return cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])[1], 1)


QUAD = [(380, 180), (905, 195), (900, 540), (385, 525)]


@pytest.mark.parametrize("k", [0, 7, 999, 1000, 3407])
def test_a_picture_of_the_display_tells_which_one_it_was_and_where(k):
    screen = people.number(np.full((people.SIZE[1], people.SIZE[0], 3), 120, np.uint8), k)
    number, matrix = people.read(seen_by_a_camera(screen, QUAD))
    assert number == k % 1000
    found = cv2.perspectiveTransform(np.float64([[(0, 0), (1, 0), (1, 1), (0, 1)]]), matrix)[0]
    assert np.abs(found - QUAD).max() < 6


def test_one_mark_counts_only_if_its_number_can_be_right():
    screen = people.number(np.full((people.SIZE[1], people.SIZE[0], 3), 120, np.uint8), 250)
    view = seen_by_a_camera(screen, QUAD)
    view[400:, 700:] = 90  # somebody's arm is before the other one
    assert people.read(view) is None and people.read(view, near=700) is None
    assert people.read(view, near=240) == (250, None)


def test_the_card_tells_where_the_display_stands():
    from loopy.motion.body import SLEEP
    from loopy.perception.fusion import MEASURED_FOCAL_720P, Calibration
    from loopy.perception.watching import turned

    focal, distance = MEASURED_FOCAL_720P, .5
    w, h = np.array(people.DISPLAY_MM) / 2000
    quad = [(640 + focal[0] * x / distance, 360 + focal[1] * y / distance) for x, y in ((-w, -h), (w, -h), (w, h), (-w, h))]
    where = people.geometry(seen_by_a_camera(people.card(), quad), focal, (640, 360))
    assert abs(where["distance"] - .5) < .01 and where["turned"] < 3 and where["marks"] == 24 and where["in_view"] == [0, 1]
    # A head that lies low looks at it over its nose.
    low = turned(SLEEP.roll, SLEEP.pitch, SLEEP.yaw) @ Calibration.pinhole().T_head_cam[:3, :3]
    where = people.geometry(seen_by_a_camera(people.card(), np.array(quad) - (0, 260)), focal, (640, 360), low)
    assert where["in_view"][0] > .2 and -SLEEP.pitch < where["up"] < 0
    assert people.geometry(np.full((720, 1280, 3), 90, np.uint8), focal, (640, 360)) is None


def test_the_owner_is_told_in_words_what_to_move():
    fine = dict(distance=.5, left=3., up=2., turned=5., in_view=[0., 1.])
    assert stage.advice(fine) == [] and stage.centre_in([0., 1.]) == (.5, .5)
    far = stage.advice(fine | dict(distance=.9, left=-30., turned=40., in_view=[.6, 1.]))
    assert len(far) == 4 and "left" in far[2] and "60% to 100%" in far[3]
    assert stage.centre_in([.35, 1.])[1] == pytest.approx(.65)  # the head comes down to where it can be seen


# When a picture is there ---------------------------------------------------------------------------


def test_the_film_keeps_time_and_ends():
    assert [people.due(t, 90) for t in (0., .0332, .0334, 1., 2.99, 3.01)] == [0, 0, 1, 30, 89, None]


def test_a_late_window_skips_pictures_and_never_shows_an_old_one():
    reel = people.Reel.__new__(people.Reel)
    reel.film, reel.ready, reel.next, reel.began = SimpleNamespace(frames=30), people.deque((k, f"p{k}") for k in range(12)), 12, None
    assert reel.take(5.) == (0, "p0") and reel.take(5.008) is None
    assert reel.take(5.21) == (6, "p6") and reel.ready[0][0] == 7
    assert reel.take(7.) is False


# The script ----------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def script():
    if not (Path.home() / "loopy-gym/scene/catalog-2.json").exists():
        pytest.skip("the gym's people are not on this machine")
    return people.script("company", 102)


def test_a_script_has_every_movement_and_only_people_of_the_dev_split(script):
    from body_gym.v70.contract import split_of

    names = [name for actor in script.actors for *_, name in actor.actions]
    assert {"nod", "tilt_left", "tilt_right", people.IN_TIME, "wave", "lean_in", "away"} <= set(names)
    assert {e.kind for e in script.events} >= {"wave", "leave", "arrive", "look_away", "tilt_head"} and len(script.actors) == 2
    assert all(split_of(a.asset) == "dev" for a in script.actors) and script.json() == people.script("company", 102).json()
    first = script.actors[0]
    assert all(b <= a for (_, b, _), (a, _, _) in zip(first.actions, first.actions[1:], strict=False))  # one thing at a time


def test_the_sway_keeps_time_and_ends_where_it_began():
    from body_gym.v70 import stage as gym

    people._teach_the_stage()
    people._teach_the_stage()  # and only once
    side = np.array([gym.Stage._move(None, people.IN_TIME, u, 9., None, 0., None)[3] for u in np.arange(0, 10.5, .01)])
    turns = np.flatnonzero(np.diff(np.sign(np.diff(side[100:900])))) / 100
    assert np.diff(turns) == pytest.approx([people.BEAT_S / 2] * (len(turns) - 1), abs=.03) and abs(side[-1]) < 1e-9 and np.ptp(side) > .08


# What is measured ----------------------------------------------------------------------------------


SECONDS, LATE_S, ANSWER_S = 24., .5, 1.04


def head(s):
    """A person who tilts and nods by turns."""
    tilt = 16 * np.sin(2 * np.pi * s / 4) * (s % 8 < 4)
    nod = 7 * (1 - np.cos(2 * np.pi * s * 1.1)) * ((s % 8 > 5) & (s % 8 < 7.7))
    return tilt, nod, 0. * s


@pytest.fixture(scope="module")
def showing(tmp_path_factory):
    """A film of nobody in particular, shown at 700 s, and a Loopy that sees everything half a second later and does two thirds of it."""
    from body_gym.v70.contract import Actor, Situation

    frames, box = int(SECONDS * 30), [.38, .2, .62, .62]
    actions = [(a, a + 2., "tilt_right") for a in (0., 8., 16.)] + [(a + 5., a + 7.6, "nod") for a in (0., 8., 16.)]
    script = Situation("screen-test-1", "dev", "visit/on the screen", SECONDS, "apartment-dining", "room", "at_home", 1,
                       actors=[Actor("p1", "person", "person:p012", [(-2., 0., 1.5, 1.2), (40., 0., 1.5, 1.2)], sorted(actions))])
    film = SimpleNamespace(fps=30, frames=frames, distance=.5, situation=script.json(),
                           people=[{"p1": dict(angles=[float(v) for v in head(k / 30)], rest=[0., 0.], head=box)} for k in range(frames)])
    shown = [people.shown(film, k, 700 + k / 30, late=0) for k in range(frames)]
    rows, pictures, folder = [], [], tmp_path_factory.mktemp("camera")
    for n in range(int(SECONDS * 15)):
        at = 700.01 + n / 15
        k, received = int((at - 700) * 30), at + LATE_S - .06
        name = folder / f"{n:04d}.jpg"
        screen = people.number(np.full((people.SIZE[1], people.SIZE[0], 3), 120, np.uint8), k)
        cv2.imwrite(str(name), seen_by_a_camera(screen, QUAD))
        pictures.append((n, received, name))
        rows += [dict(kind="picture", t=received, number=n, taken=at, pose=[0.] * 9),
                 dict(kind="eyes", t=received + .03, taken=at, people=[dict(id="p7", bearing=-.3, elevation=1., distance=1.2, sure=.9, facing=True,
                                                                           angles=[float(.95 * v + 2) for v in head(k / 30)], roll=float(.95 * head(k / 30)[0]))]),
                 dict(kind="used", t=received + .06, taken=at, who="p7")]
    for i in range(int((SECONDS + 3) * 50)):
        t = 699 + i / 50
        s = np.clip(t - 700 - ANSWER_S, 0, SECONDS)
        pose = [*(float(2 / 3 * v) for v in head(s)), 0., -10., 10., 0., 0., 0.]
        rows += [dict(kind="head", t=t, pose=pose), dict(kind="sent", t=t - .2, pose=pose)]
        if i % 4 == 0:
            rows.append(dict(kind="mind", t=t, who="p7", strength=1., doing=dict(t=0., skill="still", about="", since=1., left=0., asked=False, copied=None, halted=False), reflex=None))
    rows.append(dict(kind="gesture", t=706.9, what="nod", who="p7", at=705.3, until=706.8, count=2, sure=.9))
    rows.append(dict(kind="gesture", t=703.9, what="nod", who="p7", at=702.6, until=703.1, count=1, sure=.9))  # there was none
    return film, stage.Show(film, shown, sorted(rows, key=lambda r: r["t"]), pictures)


def test_the_age_of_a_picture_is_read_off_the_picture(showing):
    age = stage.ages(showing[1])
    assert age["arrived"]["median"] == pytest.approx(LATE_S - .06, abs=.02) and age["used"]["median"] == pytest.approx(LATE_S, abs=.02)
    assert age["display_readable"] == 1. and abs(age["exposure_as_assumed_minus_shown"]["median"]) < .02


def test_the_eyes_are_judged_against_what_was_on_the_display(showing):
    eyes = stage.eyes_found(showing[1])
    assert eyes["people_seen"] == 1. and eyes["readable"] == 1. and showing[1].strangers == 0
    assert eyes["angles"]["roll"]["r"] > .99 and eyes["angles"]["roll"]["size"] == pytest.approx(.95, abs=.02)
    assert eyes["found"] == dict(nod=[1, 3], tilt=[3, 3]) and eyes["wrong_a_minute"]["nod"] == pytest.approx(60 / SECONDS, abs=.01)


def test_a_stranger_beside_the_display_is_not_taken_for_the_person_on_it(showing):
    film, show = showing
    row = dict(show.rows["eyes"][40])
    row["people"] = [dict(row["people"][0], id="p9", bearing=-35.)]
    other = stage.Show.__new__(stage.Show)
    other.__dict__.update(show.__dict__, rows=dict(show.rows, eyes=[row]))
    other._who_is_who()
    assert other.strangers == 1 and not other.readings[0].found and other.readings[0].here == 1


def test_the_nod_of_a_stranger_is_not_the_persons(showing):
    show = showing[1]
    other = stage.Show.__new__(stage.Show)
    other.__dict__.update(show.__dict__)
    other.rows = dict(show.rows, gesture=[dict(r, who="p9") for r in show.rows["gesture"]])
    assert stage.eyes_found(other)["found"]["nod"] == [1, 3]  # nobody knows who p9 was
    other.rows["eyes"] = [dict(row, people=[*row["people"], dict(row["people"][0], id="p9", bearing=-35.)]) for row in show.rows["eyes"]]
    other._who_is_who()
    eyes = stage.eyes_found(other)
    assert other.actor("p9", 710.) == stage.STRANGER and other.actor("p7", 710.) == "p1" and other.actor("p8", 710.) == ""
    assert eyes["found"]["nod"] == [0, 3] and eyes["wrong_a_minute"]["nod"] == 0.


def test_only_what_was_shown_is_counted_when_a_run_was_stopped(showing):
    film, show = showing
    rows = [r for kind in show.rows.values() for r in kind]
    short = stage.Show(film, show.shown[:int(12.8 * 30)], rows, show.pictures)
    assert [a[2] for a in short.situation.actors[0].actions] == ["tilt_right", "nod", "tilt_right"] and short.situation.seconds == pytest.approx(12.77, abs=.02)
    eyes, them = stage.eyes_found(short), short.truth()["p1"]
    assert eyes["found"] == dict(nod=[1, 1], tilt=[2, 2]) and len(them) == int(12.77 / .08)
    assert [x["followed"] for x in stage.each_answer(short, them)] == [True] * 3
    during = stage.Show(film, show.shown[:int(7. * 30)], rows, show.pictures)  # in the middle of the nod that was found
    assert "nod" not in stage.eyes_found(during)["found"] and stage.eyes_found(during)["wrong_a_minute"]["nod"] == pytest.approx(60 / 6.97, abs=.05)  # and the one that never was
    assert stage.cut(show.script, SECONDS - 1 / 30) is show.script


def test_a_head_that_nobody_knows_of_is_told(showing):
    film, show = showing
    rows = [r for kind in show.rows.values() for r in kind]

    def unknown(change):
        return stage.Show(film, show.shown, [r for r in map(change, rows) if r], show.pictures).head_unknown()
    middle = next(r["pose"] for r in show.rows["head"] if r["t"] >= 710.)
    assert show.head_unknown() < .3  # as a movement begins, the command is ahead
    assert unknown(lambda r: None if r["kind"] == "head" and 709 < r["t"] < 714 else r) == pytest.approx(4.5, abs=.3)
    # The link stalls for the last 14 seconds: the same pose again and again, while Loopy is told to nod and to tilt.
    assert 5 < unknown(lambda r: dict(r, pose=middle) if r["kind"] == "head" and r["t"] >= 710 else r) < 14
    assert unknown(lambda r: dict(r, pose=middle) if r["kind"] in ("head", "sent") else r) < .3  # a Loopy that holds still is no fault


def test_too_little_of_a_film_is_no_result(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(people, "Film", lambda folder: SimpleNamespace(situation=dict(id="x")))
    (tmp_path / "on").mkdir()
    stage.write_rows(tmp_path / "on/shown.jsonl", [dict(t=700 + k / 30, s=k / 30, frame=k) for k in range(90)])
    assert stage.load(tmp_path)[1] == {} and "too little to say anything" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="No film was shown for long enough"):
        stage.look(tmp_path)


def test_settling_at_that_moment_is_not_following():
    """Seen in a rehearsal without company: Loopy came out of a tilt of its own as the person tilted, and that passed for an answer."""
    s = np.arange(300) * .08
    tilt = np.interp(s, [8., 8.4, 9.8, 10.2], [0., 14., 14., 0.]) + np.interp(s, [16., 16.4, 17.8, 18.2], [0., 14., 14., 0.])
    show = SimpleNamespace(situation=SimpleNamespace(seconds=24., actors=[SimpleNamespace(actions=[(8., 10.2, "tilt_right"), (16., 18.2, "tilt_right")])]))
    them = np.column_stack([tilt, 0 * s, 0 * s])

    def followed(roll):
        return [x["followed"] for x in stage.each_answer(show, them, np.column_stack([roll, 0 * s, 0 * s]))]
    assert followed(np.interp(s - .9, s, tilt)) == [True, True] and followed(-np.interp(s - .9, s, tilt)) == [False, False]
    slow = np.interp(s, [8.9, 9.3, 10.7, 11.9], [0., 11., 11., 0.])  # it lets go more slowly than they do
    assert followed(slow) == [True, False]
    settles = np.interp(s, [9.6, 10.], [-11., 0.])
    assert followed(settles) == [False, False] and followed(-settles) == [False, False]
    assert followed(np.interp(s - .24, s, tilt)) == [False, False]  # before it can have seen anything


def test_the_report_says_what_chance_would_give(showing):
    show, rng = showing[1], np.random.default_rng(1)
    them = np.tile(show.truth()["p1"], (4, 1))  # a longer script, and a head that wanders about by itself
    actor = SimpleNamespace(actions=[(a + 24. * k, b + 24. * k, name) for k in range(4) for a, b, name in show.situation.actors[0].actions])
    steps = np.cumsum(rng.normal(0, 1.2, (len(them) * 4, 9)), 0)
    wanders = steps - np.apply_along_axis(lambda x: np.convolve(x, np.ones(200) / 200, "same"), 0, steps)
    other = SimpleNamespace(situation=SimpleNamespace(seconds=96., actors=[actor]), poses=lambda which="head": wanders)
    chance = stage.by_chance(other, them)
    assert set(chance) == {"nod", "tilt"} and .05 < max(chance.values()) < .9
    other.poses = lambda which="head": 0 * wanders
    assert stage.by_chance(other, them) == dict(nod=0., tilt=0.)


def test_delay_and_size_of_the_answer_are_those_of_the_body(showing):
    film, show = showing
    them = show.truth()["p1"]
    roll, pitch = (stage.answer(show, them, "head")[k] for k in ("roll", "pitch"))
    for found in (roll, pitch):
        assert found["r"] > .95 and found["size"] == pytest.approx(2 / 3, abs=.06) and found["delay_s"] == pytest.approx(ANSWER_S, abs=.05)
    assert stage.answer(show, them, "sent")["roll"]["delay_s"] == pytest.approx(ANSWER_S - .2, abs=.05)
    each = stage.each_answer(show, them)
    assert len(each) == 6 and all(x["followed"] for x in each if x["at"] < 16) and each[0]["loopy_deg"] < each[0]["theirs_deg"]


def test_the_gyms_own_measure_reads_the_same_run(showing):
    from body_gym.v70 import compare

    film, show = showing
    trace, truth = stage.trace_of(show), show.truth()
    assert len(trace.measured) == len(trace.command) == round(SECONDS * 50) and trace.partners[-1][1] == "p7"
    row = dict(followed=compare.followed(show.situation, truth, trace.poses, lambda s: show.actor("p7", show.when(s))))
    found = compare.company([row])
    assert found["tilt"][0] > .9 and found["tilt"][1] == pytest.approx(2 / 3, abs=.08)


def test_the_report_says_when_the_display_stood_too_low():
    age = dict(arrived=None, read=None, used=None, pictures_a_second=15., display_readable=1.)
    arm = dict(age_s=age, eyes=dict(found={}, wrong_a_minute={}, people_seen=1., readable=1., angles={}), answer={}, command={}, each=[], by_chance={}, display=dict(up=-6.), shown_s=113., missing=[])
    assert "TOO LOW, 6 degrees" in stage.told(dict(arms=dict(on=arm)))
    fine = arm | dict(display=dict(up=3.))
    assert not any(w in stage.told(dict(arms=dict(on=fine))) for w in ("TOO LOW", "COULD NOT BE READ", "MISSED", "STOPPED", "NOTHING", "NOT KNOWN"))
    torn = stage.told(dict(seconds=114., arms=dict(on=fine | dict(shown_s=30., missing=["eyes"], head_unknown_s=12.))))
    assert "STOPPED AFTER 30 of 114 s" in torn and "NOTHING WAS WRITTEN DOWN OF: eyes" in torn and "NOT KNOWN FOR 12 s" in torn
    blind = fine | dict(age_s=age | dict(display_readable=.2), witness_missed=["Mirror.see: KeyError: 1"])
    assert "COULD NOT BE READ" in stage.told(dict(arms=dict(on=blind))) and "Mirror.see: KeyError" in stage.told(dict(arms=dict(on=blind)))
    still = fine | dict(answer=dict(roll=dict(r=-.01, size=0., delay_s=2.48)), each=[dict(what="nod", followed=False, delay_s=None, loopy_deg=0., theirs_deg=19.)] * 4, by_chance=dict(nod=.25))
    assert "roll does not go along" in stage.told(dict(arms=dict(on=still))) and "By chance it would be 1.0" in stage.told(dict(arms=dict(on=still)))


def test_viewers_get_the_liveliest_stretches_and_none_twice(showing):
    spans = stage.liveliest(showing[0], 3, 4.)
    assert len(spans) == 3 and all(b <= c for (_, b), (c, _) in zip(spans, spans[1:], strict=False))


# The control ---------------------------------------------------------------------------------------


def broken_once(tell, calls, *args, **row):
    calls.append(args)
    if len(calls) == 1:
        raise ValueError("no pen")
    tell(*args, **row)


def test_the_witness_writes_down_the_run_and_can_leave_loopy_alone(tmp_path, monkeypatch):
    from loopy.judgment.mind import LiveMind, Said
    from loopy.motion.mirror import Look, Mirror

    said = Said(None, None, "p1", .8, True, None, {}, None)
    monkeypatch.setattr(LiveMind, "step", lambda *_, **__: said)
    before = Mirror.see
    witness = stage.Witness(tmp_path).install()
    try:
        mind, mirror = LiveMind(), Mirror()
        assert mind.step(5., None) is said
        (tmp_path / "alone").touch()
        assert mind.step(5.1, None).strength == 0. and mind.step(5.1, None).partner == "p1"
        (tmp_path / "alone").unlink()
        assert mind.step(5.2, None) is said
        mirror.see("p1", Look(4.5, 1., 2., 3., 0., 1.), 5.)
        monkeypatch.setattr(witness, "tell", functools.partial(broken_once, witness.tell, []))
        mirror.see("p1", Look(4.6, 1., 2., 3., 0., 1.), 5.1)  # its own mistakes stay its own, and are told
    finally:
        witness.close()
    rows = stage.rows_of(tmp_path / "witness.jsonl")
    assert [r["strength"] for r in rows if r["kind"] == "mind"][0] == .8 and Mirror.see is before
    assert next(r for r in rows if r["kind"] == "used") == dict(kind="used", t=5., taken=4.5, who="p1")
    assert "Mirror.see" in next(r for r in rows if r["kind"] == "failed")["what"]


def test_the_app_runs_unchanged_with_a_witness_beside_it(tmp_path):
    """The command that the session manager builds, up to the point where the app would connect. Without --run it only previews."""
    env = dict(os.environ, LOOPY_STAGE=str(tmp_path), PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT), *sys.path]))
    words = ["-u", "research/feasibility/run.py", "e00", "app-trace", "--runs-root", str(tmp_path / "traces"), "--", "--behavior", "off"]
    import subprocess

    done = subprocess.run([sys.executable, "-m", "tools.robot.stage", "_inside", *words], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and '"mode": "preview"' in done.stdout and "trace written to" in done.stdout, done.stderr[-2000:]
    assert (tmp_path / "witness.jsonl").exists()


def test_the_macs_camera_keeps_all_of_the_height(monkeypatch, tmp_path):
    pipes = []
    gst = SimpleNamespace(parse_launch=pipes.append, init=lambda _: None)
    monkeypatch.setitem(sys.modules, "gi", SimpleNamespace(require_version=lambda *_: None))
    monkeypatch.setitem(sys.modules, "gi.repository", SimpleNamespace(Gst=gst))
    source = (ROOT / "src/loopy/operator/mac_camera.py").read_text()
    monkeypatch.setattr(stage.runpy, "run_module", lambda name, **_: gst.parse_launch(source))
    monkeypatch.setattr(sys, "argv", [])
    stage.inside(["-m", "loopy.operator.mac_camera", str(tmp_path), "1"])
    assert stage.NARROW in source and stage.TALL in pipes[0] and stage.NARROW not in pipes[0] and sys.argv[1:] == [str(tmp_path), "1"]
    mine = sys.executable
    with stage.standing_in(tmp_path):
        assert sys.executable == str(tmp_path / "python") and mine in (tmp_path / "python").read_text()
    assert sys.executable == mine


# Nothing starts by itself, and it always ends -------------------------------------------------------


@pytest.fixture(autouse=True)
def configured_robot(monkeypatch):
    monkeypatch.setattr(stage, "ROBOT", "192.0.2.42")
    monkeypatch.setattr(stage, "ROBOT_ID", "fixture-id")


def test_nothing_starts_without_both_flags(capsys, monkeypatch):
    monkeypatch.setattr(stage, "ask_the_mac", lambda *_: pytest.fail("it went to the Mac"))
    monkeypatch.setattr(stage, "copy_tree", lambda *_: pytest.fail("it got as far as a copy"))
    real = ["--robot", stage.ROBOT, "--yes-the-robot-is-clear", NOW]
    for words in ([], real[:2], real[2:], ["--eyes-only", *real[:2]], ["--robot", "192.0.2.43", *real[2:]], [*real, "--company", "on", "on"], [*real, "--distance", "50"],
                  ["--put-away", "x", *real[:2]]):
        assert stage.main(words) == 2
    assert stage.there(["_apart", str(os.getpid()), "perform", "/nowhere", "--robot", "192.0.2.42"]) == 2
    assert "Nothing was started" in capsys.readouterr().out


def test_it_runs_from_a_copy_that_leads_to_the_projects_lock(tmp_path, monkeypatch):
    """A worktree seen from the Mac has a lock of its own, and Play would start beside this."""
    from loopy.devices.devices import owner_lock_path

    copy = stage.copy_tree(ROOT, tmp_path / "copies")
    assert owner_lock_path(copy, stage.ROBOT_ID) == stage.the_lock() and (copy / "tools/robot/stage.py").exists()
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.setattr(stage, "ROOT", tmp_path / "elsewhere")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    with pytest.raises(RuntimeError, match="does not lead to the project's lock"):
        stage.the_lock()


class Health:
    def __init__(self, **changed):
        self.changed = changed

    def get(self, path):
        still = dict(roll=0., pitch=.4, yaw=0.)
        found = {"/api/daemon/status": dict(hardware_id=stage.ROBOT_ID, state="running", backend_status=dict(ready=True)), "/api/apps/current-app-status": None,
                 "/api/state/full": dict(control_mode="disabled", head_pose=still), "/api/daemon/robot-app-lock-status": dict(state="free"), "/api/move/running": []}
        return (found | self.changed)[path]

    def __enter__(self):
        return self

    __exit__ = lambda *_: None  # noqa: E731


@pytest.mark.parametrize("changed,why", [
    ({}, None), ({"/api/daemon/status": dict(hardware_id="another", state="running", backend_status=dict(ready=True))}, "identity"),
    ({"/api/state/full": dict(control_mode="enabled", head_pose=dict(roll=0., pitch=0., yaw=0.))}, "motors are on"),
    ({"/api/daemon/robot-app-lock-status": dict(state="remote_session", holder_name="remote")}, "Somebody else"),
    ({"/api/apps/current-app-status": dict(name="x")}, "Another managed app"), ({"/api/move/running": [1]}, "Somebody else"),
    ({}, "python3.12 99999"), ({}, "Nobody can say")])
def test_the_robot_must_be_the_right_one_and_nobodys(tmp_path, monkeypatch, changed, why):
    import subprocess

    listed = "COMMAND PID USER\n" + ("python3.12 99999 owner 7u\n" if why == "python3.12 99999" else f"python {os.getpid()} me 5u\n")
    monkeypatch.setattr("loopy.devices.health.RobotHealth", lambda _: Health(**changed))
    monkeypatch.setattr("loopy.devices.devices.owner_lock_path", lambda *_: tmp_path / ".reachy-app.lock")
    monkeypatch.setattr("loopy.runtime.session.load_config", lambda _: {})

    async def nobody(_):
        return None
    monkeypatch.setattr("loopy.runtime.session.runtime_status", nobody)
    monkeypatch.setattr(subprocess, "run", lambda *_, **__: SimpleNamespace(stdout=listed, stderr="lsof: no" if why == "Nobody can say" else ""))
    job = stage.nobody_else(SimpleNamespace(robot=stage.ROBOT))
    if why is None:
        assert asyncio.run(job)["control_mode"] == "disabled"
    else:
        with pytest.raises(RuntimeError, match=why):
            asyncio.run(job)


def test_an_app_of_another_repository_keeps_both_halves_from_the_robot(tmp_path, monkeypatch, capsys):
    from loopy.devices.devices import lock_state, robot_owner, shared_lock_path

    async def nobody(_):
        return None
    monkeypatch.setattr("loopy.runtime.session.load_config", lambda _: {})
    monkeypatch.setattr("loopy.runtime.session.runtime_status", nobody)
    monkeypatch.setattr("loopy.devices.health.RobotHealth", lambda _: pytest.fail("it asked the robot"))
    monkeypatch.setattr(stage, "the_lock", lambda: tmp_path / ".reachy-app.lock")
    monkeypatch.setattr(stage, "MAC_HOME", tmp_path)
    monkeypatch.setattr(stage, "copy_tree", lambda *_: pytest.fail("it got as far as a copy"))
    with robot_owner(shared_lock_path(stage.ROBOT_ID)):
        with pytest.raises(RuntimeError, match="owns the robot"):
            asyncio.run(stage.nobody_else(SimpleNamespace(robot=stage.ROBOT)))
        assert stage.main(["--robot", stage.ROBOT, "--yes-the-robot-is-clear", time.strftime("%H:%M")]) == 2
    assert "Something in the Linux machine holds the robot's lock" in capsys.readouterr().out
    assert lock_state(tmp_path / ".reachy-app.lock") == "free"


class Lying:
    """The SDK of a Loopy that lies there and sees the display with its real camera's lens. Anything that could move it is refused."""

    def __init__(self, *, host, connection_mode, spawn_daemon, media_backend, log_level):
        assert host == stage.ROBOT and connection_mode == "network" and not spawn_daemon and media_backend == "webrtc"
        self.media, self.n = self, 0
        self.set_automatic_body_yaw(True)

    def set_automatic_body_yaw(self, enabled):
        pytest.fail("a policy of the robot was changed")

    def __getattr__(self, name):
        pytest.fail(f"it used {name}")

    def get_frame(self):
        self.n += 1
        time.sleep(.01)
        return Lying.on_display.copy()

    def get_current_head_pose(self):
        from loopy.motion.body import SLEEP
        from loopy.perception.watching import turned

        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = turned(SLEEP.roll, SLEEP.pitch, SLEEP.yaw), (SLEEP.x, SLEEP.y, SLEEP.z)
        return pose

    def get_current_joint_positions(self):
        return [0.] * 7, [0., 0.]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        Lying.closed = True


@pytest.mark.parametrize("sees", [True, False])
def test_eyes_only_goes_from_the_card_to_the_film_and_moves_nothing(tmp_path, monkeypatch, sees):
    import loopy.motion.motion  # noqa: F401 it needs the true SDK, which is a fake from here on
    from loopy.motion.body import SLEEP
    from loopy.perception.fusion import MEASURED_FOCAL_720P as focal

    w, h = np.array(people.DISPLAY_MM) / 2000
    quad = [(640 + focal[0] * x / .5, 330 + focal[1] * y / .5) for x, y in ((-w, -h), (w, -h), (w, h), (-w, h))]
    wall = np.full((720, 1280, 3), 90, np.uint8)
    looked = []

    class Screen:
        async def show(self, path):
            Lying.on_display = seen_by_a_camera(cv2.imread(str(path)), quad) if sees and Path(path).is_file() else wall
            return dict(showing=str(path))

        async def play(self, log, seconds):
            await asyncio.sleep(.5)
            return dict(began=time.monotonic())

    @asynccontextmanager
    async def screen():
        yield Screen()

    async def nobody(args):
        looked.append(args.robot)
        return dict(control_mode="disabled")
    monkeypatch.setitem(sys.modules, "reachy_mini", SimpleNamespace(ReachyMini=Lying))
    monkeypatch.setattr(stage, "nobody_else", nobody)
    monkeypatch.setattr(stage, "the_lock", lambda: tmp_path / ".reachy-app.lock")
    monkeypatch.setattr(people, "screen", screen)
    monkeypatch.setattr("loopy.perception.watching.best_engine", lambda: ["false"])  # what it reads in the pictures is not the question here
    Lying.on_display, Lying.closed = wall, False
    if not sees:
        now, first = time.monotonic, time.monotonic()
        monkeypatch.setattr(time, "monotonic", lambda: first + 8 * (now() - first))
        with pytest.raises(RuntimeError, match="does not see the display"):
            asyncio.run(stage.watch(on_stage(), tmp_path))
        assert Lying.closed and (tmp_path / "aim/last.jpg").exists()
        return
    done = asyncio.run(stage.watch(on_stage(), tmp_path))
    where = json.loads((tmp_path / "aim.json").read_text())
    assert abs(where["distance"] - .5) < .02 and where["marks"] == 24 and -SLEEP.pitch - 6 < where["up"] < 0 and done["motors"] == ["disabled"] * 2
    (tmp_path / "film").mkdir()
    (tmp_path / "film/screen.json").write_text(json.dumps(dict(frames=6, fps=30)))
    Lying.closed = False
    done = asyncio.run(stage.watch(on_stage(), tmp_path))
    assert "began" in done["found"]["eyes"] and Lying.closed and looked == [stage.ROBOT] * 4
    rows = stage.rows_of(tmp_path / "witness.jsonl")
    assert sum(r["kind"] == "picture" for r in rows) > 20 and not [r for r in rows if r["kind"] == "failed"] and stage.rows_of(tmp_path / "camera.jsonl")


class Manager:
    """A session manager that writes down what it was asked, in order."""

    config = dict(control_socket="/nowhere")

    def __init__(self, log, *, play=None, ends=(dict(stopped=True, torque="disabled"),)):
        self.log, self.failing, self.ends = log, play, list(ends)

    async def play(self):
        await asyncio.sleep(.05)
        self.log.append("awake")
        if self.failing:
            raise self.failing

    async def end(self):
        self.log.append("end")
        found = self.ends.pop(0) if len(self.ends) > 1 else self.ends[0]
        if isinstance(found, Exception):
            raise found
        return dict(found)

    def get_state(self, key):
        return key


OFF, ON = dict(mode="disabled", tucked=True, torque_on=[]), dict(mode="enabled", tucked=False, torque_on=["body", "head_1"])
WELL = dict(state="engaged", body=dict(state="awake"))


@pytest.fixture
def robot(monkeypatch):
    """What the robot says of itself, and what the app answers, or None when it does not."""
    says = SimpleNamespace(lies=OFF, app=None, killed=[])

    async def lies(address):
        assert address == stage.ROBOT
        if isinstance(says.lies, Exception):
            raise says.lies
        return says.lies

    async def status(_):
        return says.app.pop(0) if isinstance(says.app, list) else says.app
    monkeypatch.setattr(stage, "lies", lies)
    monkeypatch.setattr("loopy.runtime.session.runtime_status", status)
    monkeypatch.setattr(stage, "kill_group", says.killed.append)
    return says


def theatre(tmp_path, monkeypatch, log, *, fault_after=None):
    (tmp_path / "film").mkdir()
    (tmp_path / "film/screen.json").write_text(json.dumps(dict(frames=6, fps=30)))
    (tmp_path / "config").mkdir()

    @asynccontextmanager
    async def camera(folder):
        log.append("camera")
        try:
            yield
        finally:
            log.append("camera off")

    class Screen:
        async def show(self, path):
            log.append(f"show {Path(path).name}")
            return {}

        async def play(self, path, seconds):
            log.append(f"film {path.parent.name}{' alone' if (tmp_path / 'alone').exists() else ''}")
            try:
                await asyncio.wait_for(asyncio.Event().wait(), 20 if fault_after else .1)
            except TimeoutError:
                log.append("over")
            return dict(began=1.)

    @asynccontextmanager
    async def screen():
        yield Screen()

    checks = []

    async def check(manager):
        checks.append(1)
        assert json.loads((tmp_path / "end.json").read_text())["put_away"] is False  # until the opposite is known
        if fault_after is not None and len(checks) > fault_after:
            raise RuntimeError("Loopy is not well")
    sleep = asyncio.sleep
    monkeypatch.setattr(stage.asyncio, "sleep", lambda s: sleep(min(s, .02)))
    return dict(camera=camera, screen=screen, check=check)


def on_stage(company=("on",)):
    return SimpleNamespace(company=list(company), robot=stage.ROBOT)


def test_a_performance_is_filmed_and_ends_with_the_production_end(tmp_path, monkeypatch, robot):
    log = []
    stages = theatre(tmp_path, monkeypatch, log)
    done = asyncio.run(stage.perform(on_stage(["on", "off"]), tmp_path, manager=Manager(log), **stages))
    assert log == ["camera", "show film", "awake", "show card.png", "show film", "film on", "over", "show film", "film off alone", "over", "end", "camera off"]
    assert done["end"]["put_away"] and done["end"]["torque"] == "disabled" and json.loads((tmp_path / "end.json").read_text()) == done["end"]


def test_a_fault_in_the_middle_ends_it_the_same_way(tmp_path, monkeypatch, robot):
    log = []
    stages, began = theatre(tmp_path, monkeypatch, log, fault_after=2), time.monotonic()
    with pytest.raises(RuntimeError, match="not well"):
        asyncio.run(stage.perform(on_stage(), tmp_path, manager=Manager(log), **stages))
    assert log[-2:] == ["end", "camera off"] and "over" not in log and time.monotonic() - began < 5


def test_loopy_has_to_stay_awake_and_well(robot):
    def ask(*states):
        robot.app = list(states)
        return asyncio.run(stage.healthy(Manager([])))
    ask(WELL)
    ask(None, WELL)  # one answer was late
    for states, why in (((None, None), "app is gone"), ((WELL | dict(motion_fault="sdk_connection_lost"),), "sdk_connection_lost"),
                        ((WELL | dict(body_controller=dict(stream=dict(fault="ValueError"))),), "motion stream"),
                        ((dict(state="asleep", body=dict(state="asleep")),), "stay awake")):
        with pytest.raises(RuntimeError, match=why):
            ask(*states)


def test_a_play_that_never_woke_is_not_taken_for_a_loopy_that_stands(tmp_path, monkeypatch, robot, capsys):
    """It has put itself away, and its manager cannot tell. The robot can."""
    log = []
    stages = theatre(tmp_path, monkeypatch, log)
    failed = Manager(log, play=RuntimeError("Antenna folded on wrong side"), ends=[dict(stopped=True, torque="unknown")])
    with pytest.raises(RuntimeError, match="wrong side"):
        asyncio.run(stage.perform(on_stage(), tmp_path, manager=failed, **stages))
    assert log == ["camera", "show film", "awake", "end", "camera off"] and json.loads((tmp_path / "end.json").read_text())["put_away"]
    assert "MOTORS ON" not in capsys.readouterr().out


def test_a_play_that_failed_and_could_not_end_is_ended_and_said_aloud(tmp_path, monkeypatch, robot, capsys):
    log, robot.lies = [], ON
    stages = theatre(tmp_path, monkeypatch, log)
    failed = Manager(log, play=RuntimeError("Wake failed. Shutdown unconfirmed"), ends=[dict(stopped=True, torque="unknown")])
    with pytest.raises(RuntimeError, match="unconfirmed"):
        asyncio.run(stage.perform(on_stage(), tmp_path, manager=failed, **stages))
    assert json.loads((tmp_path / "end.json").read_text())["put_away"] is False
    out = capsys.readouterr().out
    assert "MOTORS ON" in out and "launch.sh --put-away" in out  # its app is gone, so another one may do it


def end_of(manager, folder=Path("/x/20261225T1-stage"), patience=0.):
    return asyncio.run(stage.put_away(manager, stage.ROBOT, folder, patience=patience, pause=.01))


def test_an_end_that_fails_is_asked_again_while_the_link_comes_back(robot, capsys):
    log, no = [], RuntimeError("Cannot tuck with motion unavailable")
    end = end_of(Manager(log, ends=[no, no, no, no, no, no, no, dict(torque="disabled")]), patience=5.)
    assert end["put_away"] and log == ["end"] * 8 and "MOTORS ON" not in capsys.readouterr().out


def test_an_app_that_cannot_tuck_goes_on_holding_and_only_it_may_be_asked_again(robot, capsys):
    """Another app beside it would be a second writer."""
    robot.app, robot.lies = WELL, ON
    end = end_of(Manager([], ends=[RuntimeError("Cannot tuck")]))
    out = capsys.readouterr().out
    assert end["put_away"] is False and end["app_left"] and not robot.killed
    assert "stage --put-away 20261225T1-stage" in out and "launch.sh" not in out


def test_an_app_that_hangs_makes_room_for_another(robot, capsys):
    robot.lies = ON
    end = end_of(Manager([], ends=[RuntimeError("Backend is alive but unreachable")]))
    assert robot.killed == ["backend"] and end["put_away"] is False and "launch.sh --put-away" in capsys.readouterr().out


@pytest.mark.parametrize("said,lies,off", [
    ("disabled", OFF, True), ("disabled", TimeoutError("link"), True), ("unknown", TimeoutError("link"), False), ("unknown", OFF, True),
    ("disabled", dict(OFF, torque_on=["head_3"]), False), ("unknown", dict(OFF, mode="enabled"), False)])
def test_the_registers_have_the_last_word(robot, capsys, said, lies, off):
    robot.lies = lies
    assert end_of(Manager([], ends=[dict(torque=said)]))["put_away"] is off
    assert ("MOTORS ON" in capsys.readouterr().out) is not off


def test_the_robot_is_asked_through_its_registers(monkeypatch):
    from loopy.runtime.hardware import HardwareController

    async def state(_):
        return dict(control_mode="disabled", body_yaw=0., head_pose=dict(roll=0., pitch=.4, yaw=0., z=-.045))

    async def motors(reads):
        assert (reads.robot_host, reads.identity) == (stage.ROBOT, stage.ROBOT_ID)
        return [dict(name="body", torque=False), dict(name="head_2", torque=True)]
    monkeypatch.setattr(HardwareController, "verified_state", state)
    monkeypatch.setattr(HardwareController, "read_motors", motors)
    assert asyncio.run(stage.lies(stage.ROBOT)) == dict(mode="disabled", tucked=True, torque_on=["head_2"])


@pytest.mark.parametrize("state,recovers", [(WELL | dict(motion_fault="head_tracking_fault"), True), (WELL | dict(motion_fault="sdk_connection_lost"), False), (WELL, False), (None, False)])
def test_a_run_that_was_left_is_taken_up_again_from_its_folder(tmp_path, monkeypatch, robot, state, recovers):
    import loopy.runtime.session as session

    log, robot.app = [], state
    (tmp_path / "config").mkdir()
    monkeypatch.setenv("LOOPY_CONFIG_HOME", "")  # so that they are put back
    monkeypatch.setenv("LOOPY_SESSION_ROOT", "")
    monkeypatch.setenv("LOOPY_RUNTIME_DIR", "/somewhere/else")
    with pytest.raises(RuntimeError, match="No app was ever started"):
        asyncio.run(stage.rescue(on_stage(), tmp_path))
    (tmp_path / "config/config.json").write_text("{}")

    class Left(Manager):
        async def hardware(self, payload):
            log.append(payload["action"])
    monkeypatch.setattr(session, "Paths", lambda: SimpleNamespace(home=os.environ["LOOPY_CONFIG_HOME"], runtime=tmp_path / "run", own="LOOPY_RUNTIME_DIR" not in os.environ))
    monkeypatch.setattr(session, "SessionManager", lambda paths: setattr(manager, "paths", paths) or manager)
    manager = Left(log)
    end = asyncio.run(stage.rescue(on_stage(), tmp_path))["end"]
    assert end["put_away"] and log == ["recover_motors"] * recovers + ["end"]
    assert manager.paths.home == str(tmp_path / "config") and manager.paths.own and json.loads((tmp_path / "end.json").read_text())["put_away"]


# The line to the Mac --------------------------------------------------------------------------------


MAC = """#!/bin/bash
# Stands in for ``mac``: how a run went that this line belonged to.
cd "$THERE"
case "$HOW" in
    well) echo '{"end": {}}' > mac.json; echo '{"put_away": true}' > end.json ;;
    refused) exit 2 ;;
    absent) exit 75 ;;
    silent) exit 0 ;;
    failed) echo '{"error": "Loopy is not well"}' > mac.json; echo '{"put_away": true}' > end.json; exit 1 ;;
    unconfirmed) echo '{"error": "x"}' > mac.json; echo '{"put_away": false}' > end.json; exit 1 ;;
    cut) echo '{"running": 1}' > mac.json; echo '{"put_away": false}' > end.json
         (sleep 3; echo '{"put_away": true}' > end.json; echo '{"error": "Stopped"}' > mac.json) > /dev/null 2>&1 & kill -9 $$ ;;
    lost) echo '{"running": 1}' > mac.json; echo '{"put_away": false}' > end.json; kill -9 $$ ;;
esac
"""


@pytest.mark.parametrize("how,code", [("well", 0), ("refused", 2), ("absent", 1), ("silent", 1), ("failed", 1), ("unconfirmed", 3), ("cut", 1), ("lost", 3)])
def test_how_it_went_is_known_even_when_the_line_is_cut(tmp_path, monkeypatch, capsys, how, code):
    (tmp_path / "mac").write_text(MAC)
    (tmp_path / "mac").chmod(0o700)
    folder = tmp_path / "run"
    folder.mkdir()
    for name, value in dict(PATH=f"{tmp_path}:{os.environ['PATH']}", HOW=how, THERE=str(folder)).items():
        monkeypatch.setenv(name, value)
    assert stage.ask_the_mac("perform", folder, ["--robot", stage.ROBOT], tmp_path, patience=4.) == code
    assert ("line to the Mac is cut" in capsys.readouterr().out) is (how in ("cut", "lost"))


def test_a_report_that_fails_does_not_hide_what_became_of_loopy(tmp_path, monkeypatch, capsys):
    def went(what, folder, *_):
        (folder / "on").mkdir()
        (folder / "on/shown.jsonl").write_text("")
        return 3
    monkeypatch.setattr(stage, "MAC_HOME", tmp_path)
    monkeypatch.setattr(stage, "copy_tree", lambda *_: tmp_path)
    monkeypatch.setattr(stage, "the_lock", lambda: tmp_path / ".reachy-app.lock")
    monkeypatch.setattr(stage, "ask_the_mac", went)
    monkeypatch.setattr(people, "script", lambda *_, **__: None)
    monkeypatch.setattr(people, "draw", lambda _, folder, **__: folder.mkdir())
    assert stage.main(["--robot", stage.ROBOT, "--yes-the-robot-is-clear", NOW]) == 3
    assert "report could not be worked out" in capsys.readouterr().out


def test_a_signal_is_heard_at_once_whichever_thread_gets_it():
    """numpy has threads of its own. Before, a Ctrl-C in the middle of the film was now and then heard only at its end."""
    child, began = stage.subprocess.Popen([sys.executable, "-c", "import time; time.sleep(6)"]), time.monotonic()

    def other():
        time.sleep(.3)
        signal.pthread_kill(threading.get_ident(), signal.SIGINT)
        time.sleep(1.)
    kept, thread = signal.signal(signal.SIGINT, lambda *_: child.kill()), threading.Thread(target=other)
    try:
        thread.start()
        assert stage.wait_for(child) == -signal.SIGKILL and time.monotonic() - began < 2
    finally:
        thread.join()
        signal.signal(signal.SIGINT, kept)


def test_the_half_that_is_apart_knows_whose_death_to_look_out_for(monkeypatch):
    """It takes a second to start, and by then a terminal that was closed at once has left it to somebody else."""
    started = []
    monkeypatch.setattr(stage.subprocess, "Popen", lambda words, **how: started.append((words, how)) or SimpleNamespace(poll=lambda: 0, returncode=0))
    monkeypatch.setattr(stage.signal, "signal", lambda *_: None)
    assert stage.there(["perform", "~/x", "--robot", stage.ROBOT]) == 0
    words, how = started[0]
    assert words[words.index("_apart") + 1:] == [str(os.getpid()), "perform", "~/x", "--robot", stage.ROBOT] and how["start_new_session"]


@pytest.mark.parametrize("how", ["signal", "parent"])
def test_a_signal_or_a_dead_terminal_lets_the_end_finish(how):
    log = []

    async def job():
        try:
            await asyncio.sleep(30)
        finally:
            for _ in range(4):  # the End takes its time, and nobody may cut it short
                await asyncio.sleep(.1)
                if how == "signal":
                    os.kill(os.getpid(), signal.SIGINT)
            log.append("put away")

    async def session():
        if how == "signal":
            asyncio.get_running_loop().call_later(.2, os.kill, os.getpid(), signal.SIGINT)
        await stage.guarded(job(), parent=None if how == "signal" else -1)
    kept, began = [signal.getsignal(n) for n in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)], time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="SIGINT" if how == "signal" else "terminal is gone"):
            asyncio.run(session())
    finally:
        for number, handler in zip((signal.SIGINT, signal.SIGTERM, signal.SIGHUP), kept, strict=True):
            signal.signal(number, handler)
    assert log == ["put away"] and time.monotonic() - began < 5
