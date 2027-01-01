"""The motion ladder against robots that are not there: the gym's motors on virtual time, and once behind a real SDK and real sockets."""

import asyncio
import contextlib
import json
import math
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.devices.devices import (
    lock_state,
    owned_on_the_mac,
    robot_owner,
    shared_lock_path,
)
from loopy.motion import reach
from loopy.motion.expression import FIELDS, SLEW
from loopy.motion.reach import CLEARANCE_MM
from tools.diagnostics.reachy_motor_readings import crc
from tools.robot import downs, ladder

SPEED = np.array([SLEW[f] for f in FIELDS])

NOW = time.strftime("%H:%M")  # when somebody last looked at the robot


@pytest.fixture(autouse=True)
def short(monkeypatch):
    before = reach.active_model()
    reach.use_model("refined")
    monkeypatch.setattr(ladder, "QUIET_S", 3.)
    monkeypatch.setattr(ladder, "LISTEN_S", 2.)
    yield
    reach.use_model(before)


def climb(tmp_path, trouble="", rungs=range(9), **options):
    report, puppet = ladder.dry(trouble, rungs, out=tmp_path / "session", **options)
    assert json.loads((tmp_path / "session/report.json").read_text())["end"] == json.loads(json.dumps(report["end"]))
    assert puppet.writers <= {"writer"}  # one writer, and it is the one of Play
    return report, puppet


def test_the_whole_ladder_is_climbed_and_the_motors_are_off_at_the_end(tmp_path):
    report, puppet = climb(tmp_path)
    assert [(r["rung"], r["passed"], r["why"]) for r in report["rungs"]] == [(i, True, None) for i in range(9)]
    assert report["trouble"] is None and report["end"]["tucked"] and not report["end"]["motors_on"] and not puppet.on
    assert [mode for _, mode in puppet.modes] == ["enabled", "disabled"]
    assert ladder.verdict(report)[0] == 0 and ladder.ended_safely(report, puppet) is None
    assert report["clearance"]["least_mm"] > ladder.CLEAR_MM and report["telemetry"]["hz"] == pytest.approx(50, abs=.5)

    t, rows = np.array([t for t, _ in puppet.sent]), np.array([row for _, row in puppet.sent])
    together = np.diff(t) < .05
    assert (abs(np.diff(rows, axis=0))[together] <= SPEED * np.diff(t)[together, None] + 1e-4).all()

    rungs = {r["rung"]: r for r in report["rungs"]}
    assert len(rungs[3]["pieces"]) == 17 and {p["what"] for p in rungs[4]["pieces"]} == set(ladder.GESTURES)
    stops = rungs[5]["stops"]
    assert len(stops) == 12 and {s["order"] for s in stops} == set(ladder.ORDERS) and all(s["over"] for s in stops)
    assert rungs[6]["dips"]["arrived"]["every_beats"] == 1  # the new dance dips on every beat
    nod = rungs[2]["pieces"][0]["axes"]["pitch"]
    assert nod["asked"] == pytest.approx(16, abs=.5) and .15 < nod["lag_s"] < .35 and nod["arrived"] < nod["asked"]
    assert {"nod", "shake", "tilt"} <= {a["what"] for a in report["arrives"]}

    # What the gym needs to fit its motors anew is there, and in the form in which it reads it.
    from body_gym.v70.plant import windows

    (path,) = (tmp_path / "session").glob("2*.npz")
    assert windows(path) and (tmp_path / "session").stat().st_mode & 0o77 == 0


@pytest.mark.parametrize("trouble,kind,put_away", [
    ("lost", "fault", True), ("gone", "fault", False), ("stale", "stale", True), ("frozen", "stale", False),
    ("stuck", "stuck", True), ("jammed", "stuck", False), ("hot", "motor fault", True), ("late", "late loop", True)])
def test_every_trouble_ends_the_ladder_safely(tmp_path, trouble, kind, put_away):
    rung = ladder.TROUBLES[trouble][0]
    report, puppet = climb(tmp_path, trouble, [rung, rung + 1])
    assert report["trouble"]["kind"] == kind and report["trouble"]["rung"] == rung
    assert [r["rung"] for r in report["rungs"]] == [rung, 8] and not report["rungs"][0]["passed"]
    assert ladder.ended_safely(report, puppet) is None and report["end"]["done"] == put_away
    assert puppet.on != put_away and ladder.verdict(report)[0] == (1 if put_away else 3)
    if not put_away:
        assert "disabled" not in [mode for _, mode in puppet.modes] and "STILL ON" in ladder.verdict(report)[1]
        # The motors do not push against what is in the way: the last target is where the body is.
        if trouble == "jammed":
            assert abs(np.array(puppet.sent[-1][1])[:3] - puppet.last[:3]).max() < 3


@pytest.mark.parametrize("trouble", ["off", "cycled"])
def test_motors_that_somebody_has_switched_off_are_never_switched_on_again(tmp_path, trouble):
    """They may have a hand on the head by then."""
    report, puppet = climb(tmp_path, trouble, [4])
    assert [mode for _, mode in puppet.modes] == ["enabled"] and not puppet.on
    assert report["end"]["off"] and not report["end"]["done"] and ladder.ended_safely(report, puppet) is None
    code, text = ladder.verdict(report)
    assert code == 4 and "not tucked" in text and "by hand" in text


def test_two_ways_to_bed_are_tried_in_turn_and_measured_alike(tmp_path):
    report, puppet = climb(tmp_path, rungs=[ladder.BEDS])
    (rung, end), beds = report["rungs"], report["rungs"][0]["beds"]
    assert rung["passed"] and end["passed"] and ladder.ended_safely(report, puppet) is None and [mode for _, mode in puppet.modes] == ["enabled", "disabled"]
    assert [b["way"] for b in beds] == ["by way of upright", "in one glide"] * 3 and all(b["tucked"] for b in beds)
    assert rung["upright"]["seconds"] == pytest.approx(4.5, abs=.2) and rung["glide"]["seconds"] == pytest.approx(2.3, abs=.1)
    assert puppet.sent[-1][0] - puppet.sent[0][0] < 110  # with the start and the End less than two minutes


def test_six_slow_ways_are_gone_twice_each_and_only_the_report_tells_how(tmp_path, capsys):
    report, puppet = climb(tmp_path, rungs=[ladder.SLOW])
    (rung, end), ways = report["rungs"], report["rungs"][0]["ways"]
    assert rung["passed"] and end["passed"] and ladder.ended_safely(report, puppet) is None
    assert [w["pair"] for w in ways] == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6] and {w["way"] for w in ways} == set(ladder.WAYS)
    pairs = [ways[i:i + 2] for i in range(0, 12, 2)]
    assert all(a["way"] == b["way"] and {a["glides"], b["glides"]} == {"off", "all"} for a, b in pairs)
    assert sum(a["glides"] == "all" for a, _ in pairs) == 3  # no habit of saying "the first" can win
    assert not any(word in capsys.readouterr().out for word in (*ladder.WAYS, "glide", "planned"))
    assert puppet.sent[-1][0] - puppet.sent[0][0] < 120
    t, rows = np.array([t for t, _ in puppet.sent]), np.array([row for _, row in puppet.sent])
    for a, b in pairs:  # from the same pose to about the same pose, and what is slow as planned is over in a second with it
        start, stop = ([rows[np.searchsorted(t, p[at])] for p in rung["pieces"] if p["wall"] in (a["wall"], b["wall"])] for at in ("start", "end"))
        assert abs(start[0] - start[1])[:3].max() < .7 and abs(start[0] - start[1])[8] < .001
        assert abs(stop[0] - stop[1])[:3].max() < 1.6 and abs(stop[0] - stop[1])[8] < .002


def test_long_stretches_are_told_apart_by_the_ears_and_nothing_twitches_in_them(tmp_path, capsys):
    report, puppet = climb(tmp_path, rungs=[ladder.LONG])
    (rung, end), ways = report["rungs"], report["rungs"][0]["ways"]
    assert rung["passed"] and end["passed"] and ladder.ended_safely(report, puppet) is None
    assert [w["pair"] for w in ways] == [1, 1, 2, 2, 3, 3] and all({a["glides"], b["glides"]} == {"off", "all"} for a, b in zip(ways[::2], ways[1::2], strict=True))
    assert not any(word in capsys.readouterr().out for word in ("glide", "planned", "off"))
    assert puppet.sent[-1][0] - puppet.sent[0][0] < 195
    t, rows = np.array([t for t, _ in puppet.sent]), np.array([row for _, row in puppet.sent])
    pieces, grid = rung["pieces"], np.arange(0., 18.3, .02)
    for i, p in enumerate(pieces):
        ear = -rows[(t > (pieces[i - 1]["end"] if i else p["start"] - 6.)) & (t < p["start"]), 4]
        assert ((ear[1:] > 80) & (ear[:-1] <= 80)).sum() == 1 + i % 2  # one spread before the first of a round, two before the second
    ears = [np.stack([np.interp(grid, t - p["start"], rows[:, k]) for k in (4, 5)]) for p in pieces]
    assert max(abs(e - ears[0]).max() for e in ears) < 4  # the same in all of them, a tick early or late


def test_the_face_goes_down_in_balanced_pairs_and_waits_to_be_told(tmp_path, capsys, monkeypatch):
    for i in range(6):
        (tmp_path / f"answer-{i + 1}").write_text("AB="[i % 3])
    monkeypatch.setattr(ladder, "ASKS", tmp_path)
    report, puppet = climb(tmp_path, rungs=[ladder.DOWNS])
    (rung, end), ways = report["rungs"], report["rungs"][0]["ways"]
    assert rung["passed"] and end["passed"] and ladder.ended_safely(report, puppet) is None
    firsts = [(a["way"], a["glides"]) for a in ways[::2]]
    assert len(set(firsts)) == 6 and all({a["glides"], b["glides"]} == {"off", "all"} and a["way"] == b["way"] for a, b in zip(ways[::2], ways[1::2], strict=True))
    assert [w["said"] for w in ways] == ["A", "A", "B", "B", "=", "="] * 2 and json.loads((tmp_path / "state.json").read_text())["show"] == "end"
    assert not any(word in capsys.readouterr().out for word in ("glide", "planned", "tender", "proud"))
    t, rows = np.array([t for t, _ in puppet.sent]), np.array([row for _, row in puppet.sent])
    for p in rung["pieces"]:
        during = rows[(t >= p["start"]) & (t <= p["end"])]
        assert np.ptp(during[:, 4:6], axis=0).max() < .5 and during[-1, 1] - during[0, 1] > 2.5  # the ears keep still and the face sinks


def test_the_screen_finds_its_folder_and_no_answer_of_another_run(tmp_path, monkeypatch):
    monkeypatch.setattr(ladder, "ASKS", None)
    monkeypatch.setattr(ladder, "WAITS_S", ladder.WAITS_S)
    monkeypatch.setattr(ladder, "rehearse", lambda args, rungs: (rungs, ladder.ASKS, sorted(p.name for p in ladder.ASKS.iterdir())))
    screen = tmp_path / "new/screen"
    words = "--dry-run", "--downs", "--ask", str(screen)
    assert ladder.main(words) == ([ladder.DOWNS], screen, [])
    for name in ("answer-1", "answer-6", "state.json"):
        (screen / name).write_text("A")
    assert ladder.main(words)[2] == []  # the page waits for her, and no longer asks what the last run asked


@pytest.mark.skipif(shutil.which("node") is None, reason="there is no node to run the page with")
@pytest.mark.parametrize("last", [(2, "?"), (7, "end")], ids=["broken off", "finished"])
def test_the_screen_asks_again_however_the_run_before_it_ended(last):
    browser = """const parts = {}, sent = []; let state, look;
globalThis.document = {getElementById: i => parts[i] ??= {}, body: {}}; globalThis.addEventListener = () => {}; globalThis.setInterval = f => look = f;
globalThis.fetch = async (url, post) => post ? sent.push(url) : {json: async () => state};"""
    page = downs.PAGE.split("<script>")[1].split("</script>")[0]
    shown = [(pair, show) for pair in (1, 2) for show in ("", "A", "", "B", "?")]
    people = """for (const [pair, show] of %s) {state = {pair, of: 6, show}; await look(); if (document.body.className === "ask") parts.a.onclick()}
console.log(JSON.stringify(sent))""" % json.dumps([*shown, last, *shown])
    ran = subprocess.run(["node", "--input-type=module", "-e", "\n".join((browser, page, people))], capture_output=True, text=True, timeout=30)
    assert ran.returncode == 0 and json.loads(ran.stdout) == ["/answer/1/A", "/answer/2/A"] * 2, ran.stderr


def test_two_cures_are_compared_mostly_on_the_longest_way_and_nobody_is_told(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(ladder, "AGAINST", ("ways", "fall"))
    report, puppet = climb(tmp_path, rungs=[ladder.DOWNS])
    (rung, end), ways = report["rungs"], report["rungs"][0]["ways"]
    assert rung["passed"] and end["passed"] and ladder.ended_safely(report, puppet) is None
    assert [w["pair"] for w in ways] == [n for n in range(1, 7) for _ in "AB"] and all({a["glides"], b["glides"]} == {"ways", "fall"} and a["way"] == b["way"] for a, b in zip(ways[::2], ways[1::2], strict=True))
    firsts = [(a["way"], a["glides"]) for a in ways[::2]]
    assert [firsts.count(("proud to tender", how)) for how in ("ways", "fall")] == [2, 2] and {way for way, _ in firsts} == {f"{a} to {b}" for a, b in ladder.DOWN}
    assert sum(how == "fall" for _, how in firsts) == 3 and rung["against"] == ["ways", "fall"]  # no habit of saying "A" can win
    assert not any(word in capsys.readouterr().out for word in ("glide", "ways", "fall", "tender", "proud"))
    assert puppet.sent[-1][0] - puppet.sent[0][0] < 130


@pytest.mark.parametrize("argv", [["--downs", "--against", "ways"], ["--downs", "--against", "one:one"], ["--downs", "--against", "ways:slow"], ["--slow", "--against", "ways:one"]])
def test_what_to_compare_is_two_different_choices_of_plays_and_only_for_the_ways_down(argv, capsys):
    with pytest.raises(SystemExit) as wrong:
        ladder.main(["--dry-run", *argv])
    assert wrong.value.code == 2 and "--against" in capsys.readouterr().err


def test_what_trembles_is_told_from_what_was_asked_for():
    t = np.arange(0., 6., .02)
    sent = np.zeros((len(t), 10))
    sent[:, 0], sent[:, 6] = t, 40 * np.clip(t - 2, 0, 2)
    read, turns = sent.copy(), np.zeros((len(t), 4))
    read[:, 6] += .5 * np.sin(2 * np.pi * 6 * t)
    turns[:, 0], turns[:, 2] = t, np.radians(8 * np.sin(2 * np.pi * 7 * t) * (t < 3) + 20 * np.clip(2 - 2 * abs(t - 3), 0, 1))  # it shakes for a second, and turns on purpose
    found = ladder.trembling(sent, read, turns, 2., 4.)
    assert found["left_ear"] == pytest.approx(.5 / 2 ** .5, abs=.03) and found["right_ear"] < .01
    assert found["head"] == pytest.approx(8 / 2 ** .5 * (1 / 2.3) ** .5, abs=.6) and found["seconds"] == 2 and found["head_energy"] == pytest.approx(32, abs=10)
    assert found["head_lasts"] == pytest.approx(1.1, abs=.2)
    assert "head" not in ladder.trembling(sent, read, [], 2., 4.)


def test_the_end_alone_does_not_switch_on_a_body_that_lies_there_without_motors(tmp_path, monkeypatch):
    class Lying(up()):
        def __init__(self, seed):
            super().__init__(seed)
            self.on = False

    monkeypatch.setattr(ladder, "Puppet", Lying)
    report, puppet = climb(tmp_path, rungs=[8])
    assert not puppet.modes and not puppet.sent and ladder.verdict(report)[0] == 4


def broken_after(wait, spoil, rung=4):
    async def meddle(climbing, puppet):
        await climbing.under_way(rung)
        await asyncio.sleep(wait)
        spoil(climbing, puppet)

    return meddle


def test_a_full_disk_stops_the_body_and_does_not_keep_it_from_being_put_away(tmp_path):
    class Full:
        def write(self, _):
            raise OSError(28, "No space left on device")

        flush = close = lambda self: self.write("")

    report, puppet = climb(tmp_path, rungs=[4], meddle=broken_after(2., lambda climbing, _: setattr(climbing.record, "lines", Full())))
    assert report["trouble"]["kind"] == "no record" and report["end"]["done"] and not puppet.on


def test_a_disk_that_takes_its_time_does_not_hold_up_the_body(tmp_path):
    """On 25 December one line took 0.9 s to write, and the head stood still in the middle of a tilt."""
    record, free = ladder.Record(tmp_path / "x"), threading.Event()
    file, told = record.lines, []

    class Busy:
        def write(self, line):
            assert free.wait(20)
            file.write(line)

        def __getattr__(self, name):
            return getattr(file, name)

    record.lines = Busy()
    for i in range(50):
        record.command(i * .02, (float(i),) + (0.,) * 8, 5.)
        record.measure(i * .02, (float(i),) + (0.,) * 8, None)
        told.append(record.broken)
    free.set()
    record.close({})
    rows = [json.loads(line) for line in (tmp_path / "x/samples.jsonl").read_text().splitlines()]
    assert [(kind, row[0]) for kind, _, row, _ in rows] == [(kind, i) for i in range(50) for kind in ("sent", "read")] and not any(told)


@pytest.mark.parametrize("times", [1, 3])
def test_the_end_has_a_writer_whatever_the_writer_trips_over(tmp_path, times):
    def spoil(climbing, _):
        check, left = climbing.motion.reach.clear, [None] * times

        def clear(pose):
            if left:
                left.pop()
                raise ZeroDivisionError
            return check(pose)

        climbing.motion.reach.clear = clear

    report, puppet = climb(tmp_path, rungs=[4], meddle=broken_after(2., spoil))
    assert "the writer tripped, ZeroDivisionError" in report["trouble"]["text"]
    assert report["end"]["done"] and report["end"]["took_s"] < 10 and not puppet.on and ladder.verdict(report)[0] == 1


@pytest.mark.parametrize("gap", [lambda _: math.nan, lambda _: [][0]])
def test_a_clearance_that_nobody_knows_is_too_small(tmp_path, gap):
    sent = []

    def spoil(climbing, puppet):
        climbing.clearance = gap
        sent.append(len(puppet.sent))

    report, puppet = climb(tmp_path, rungs=[4], meddle=broken_after(2.7, spoil))
    assert report["trouble"]["kind"] == "clearance" and "cannot be predicted" in report["trouble"]["text"]
    assert report["end"]["done"] and not puppet.on  # which the End does without it, as in Play
    before, after = (np.array([row for _, row in puppet.sent[i:i + 2]]) for i in (sent[0] - 1, sent[0]))
    assert abs(after[0] - before[0]).max() < .1


def test_a_measurement_that_is_no_number_is_none(tmp_path):
    def spoil(_, puppet):
        step = puppet.plant.step
        puppet.plant.step = lambda goal: step(goal) * np.nan

    report, puppet = climb(tmp_path, rungs=[3], meddle=broken_after(3., spoil, 3))
    assert report["trouble"]["kind"] == "stale" and ladder.verdict(report)[0] == 3 and puppet.on


def test_a_body_that_rests_reads_the_same_until_it_answers(tmp_path):
    """In Play it read bit for bit the same for up to 3.5 s. A brisk start is no reason to call that frozen."""
    climbing = ladder.Ladder(SimpleNamespace(), ladder.Record(tmp_path / "x"))
    climbing.motion = SimpleNamespace(enabled=True)
    climbing.host = climbing.recovery = SimpleNamespace(withdraw_motion=lambda _: None, note_fault=lambda: None)

    def follow(answers, pace=120., every=.02):
        climbing.trouble, climbing.changed_at, climbing.then = None, None, None
        climbing.recent.clear()
        for t in np.arange(100., 104.5, every):
            asked = np.r_[0., min(20., max(0., t - 103.) * pace), np.zeros(7)]
            climbing.recent.append((t, *asked))
            got = np.r_[0., min(20., max(0., t - 103.15) * pace), np.zeros(7)]
            climbing._follow(t, got if answers else np.zeros(9))
        return climbing.trouble

    assert follow(True) is None
    assert follow(False)["kind"] in ("stale", "stuck")
    assert follow(True, 12., .01) is None  # slowly, with the pose halfway sent too: what went out a second ago still counts
    assert follow(False, 12., .01)["kind"] == "stale"


@pytest.mark.parametrize("arrived", [False, True])
def test_a_link_lost_while_the_motors_are_switched_on_is_waited_for(tmp_path, arrived):
    async def meddle(climbing, puppet):
        switch, lost = puppet.set_mode, []

        def set_mode(mode):
            if lost:
                return switch(mode)
            lost.append(mode)
            if arrived:
                switch(mode)
            puppet.broken = "lost"
            raise TimeoutError("timed out")

        puppet.set_mode = set_mode
        while not lost:
            await asyncio.sleep(.02)
        await asyncio.sleep(60.)
        puppet.broken = ""

    report, puppet = climb(tmp_path, rungs=[1], meddle=meddle)
    assert report["trouble"]["kind"] == "motors" and 55 < report["end"]["took_s"] < 80
    assert report["end"]["done"] and not puppet.on and ladder.verdict(report)[0] == 1


def test_a_link_lost_during_the_wake_ends_the_ladder(tmp_path):
    async def meddle(climbing, puppet):
        while not puppet.sent or puppet.last[8] < -.03:
            await asyncio.sleep(.01)
        puppet.broken = "lost"
        await asyncio.sleep(8.)
        puppet.broken = ""

    report, puppet = climb(tmp_path, rungs=[1, 2], meddle=meddle)
    assert [r["rung"] for r in report["rungs"]] == [1, 8] and report["trouble"]["kind"] == "fault"
    assert report["link"]["lost"] and report["end"]["done"] and not puppet.on


def test_it_looks_at_the_robot_again_before_the_motors_come_on(tmp_path, monkeypatch):
    class Lifted(up()):
        def __init__(self, seed):
            super().__init__(seed)
            self.on = False

    monkeypatch.setattr(ladder, "Puppet", Lifted)
    report, puppet = climb(tmp_path, rungs=[4])
    assert report["trouble"]["kind"] == "not ready" and "not where it rests" in report["trouble"]["text"]
    assert not puppet.modes and not puppet.sent and report["end"] is None


def test_a_head_that_leaves_its_rest_without_motors_is_not_called_tucked(tmp_path):
    async def meddle(climbing, puppet):
        while "disabled" not in [mode for _, mode in puppet.modes]:
            await asyncio.sleep(.001)  # or it has looked already
        puppet.last = np.array([0., 5., 0., 0., -170., 170., 0., 0., -.02])

    report, puppet = climb(tmp_path, rungs=[2], meddle=meddle)
    assert ladder.verdict(report)[0] == 4 and "did not stay tucked" in report["end"]["why"] and not puppet.on


def test_a_target_too_close_to_the_shell_is_never_sent(tmp_path):
    seen = {}

    async def meddle(climbing, puppet):
        await climbing.under_way(4)
        await asyncio.sleep(2.7)  # in the middle of a shake
        measure, seen["before"] = climbing.clearance, len(puppet.sent)
        climbing.clearance = lambda now: measure(now) if climbing.trouble else 2.9
        while climbing.trouble is None:
            await asyncio.sleep(.001)
        await asyncio.sleep(.1)
        seen["after"] = [row for _, row in puppet.sent[seen["before"] - 1:]][:4]

    report, puppet = climb(tmp_path, rungs=[4], meddle=meddle)
    assert report["trouble"]["kind"] == "clearance" and report["end"]["done"] and not puppet.on
    assert np.ptp(np.array(seen["after"]), axis=0).max() < .4  # it goes home from where it was sent last, an ear of it first


def test_the_clearance_is_the_writers_own_with_a_torso_that_is_late(tmp_path):
    read = []

    async def meddle(climbing, puppet):
        await climbing.under_way(3)
        while len(read) < 200:
            await asyncio.sleep(.01)
            check, motion = climbing.motion.reach, climbing.motion
            if motion.sent is motion.pose:  # and not the one halfway to it
                read.append((climbing.record.gaps[-1], check.table.box_gap(check.last_box)))

    climb(tmp_path, rungs=[3], meddle=meddle)
    ours, writers = np.array(read).T
    assert (ours <= writers + .05).all() and ours.min() >= CLEARANCE_MM - .05 and np.median(writers - ours) < 1


def test_a_hand_on_the_keyboard_stops_it_at_once_and_puts_it_away(tmp_path):
    at = {}

    async def meddle(climbing, puppet):
        await climbing.under_way(6)
        await asyncio.sleep(5.)
        climbing.alarm("by hand", "somebody stopped it")
        at["stop"] = time.monotonic()
        climbing.alarm("by hand", "somebody stopped it")  # twice does no harm

    report, puppet = climb(tmp_path, rungs=[6], meddle=meddle)
    assert report["trouble"]["kind"] == "by hand" and ladder.verdict(report)[0] == 1 and not puppet.on
    assert puppet.sent[-1][0] - at["stop"] < 12


def test_a_failing_planner_ends_the_ladder(tmp_path):
    async def meddle(climbing, puppet):
        await climbing.under_way(6)
        await asyncio.sleep(3.)

        def crash(*_):
            raise ZeroDivisionError

        climbing.body.stream.refresh = crash

    report, puppet = climb(tmp_path, rungs=[6], meddle=meddle)
    assert report["trouble"]["kind"] == "planner" and report["end"]["done"] and not puppet.on


def test_reading_everything_moves_nothing_even_with_the_motors_on(tmp_path, monkeypatch):
    monkeypatch.setattr(ladder, "Puppet", up())
    report, puppet = climb(tmp_path, rungs=[0])
    assert not puppet.sent and not puppet.modes and report["end"] is None
    assert not report["rungs"][0]["passed"] and "motors are on already" in report["rungs"][0]["why"]
    monkeypatch.undo()
    report, puppet = ladder.dry(rungs=[0], out=tmp_path / "off")
    assert not puppet.sent and not puppet.modes and report["rungs"][0]["passed"]


def up():
    class Up(ladder.Puppet):
        def __init__(self, seed):
            super().__init__(seed)
            self.goal = (0., -8., 12., 6., -10., 10., 0., 0., 0.)
            self.plant.reset(self.goal)
            self.on, self.last = True, self.plant.measured

    return Up


def test_the_end_alone_puts_away_a_body_that_was_left_up(tmp_path, monkeypatch):
    monkeypatch.setattr(ladder, "Puppet", up())
    report, puppet = climb(tmp_path, rungs=[8])
    assert report["end"]["done"] and report["end"]["tucked"] and not puppet.on and ladder.verdict(report)[0] == 0


# ----- the arithmetic -----------------------------------------------------------------------------


def rows(t, **axes):
    out = np.zeros((len(t), 10))
    out[:, 0] = t
    for name, x in axes.items():
        out[:, 1 + FIELDS.index(name)] = x
    return out


def test_size_lag_and_overshoot_are_read_from_what_was_sent_and_measured():
    t = np.arange(0., 4., .02)
    wave = np.where((t > 1) & (t < 3), np.sin(2 * np.pi * (t - 1)), 0.)
    late = np.interp(t - .22, t, wave)
    found = ladder.compare(rows(t, pitch=10 * wave), rows(t + .003, pitch=7 * late), rows(t, pitch=8 * late), .5, 3.8)
    assert set(found) == {"pitch"}
    pitch = found["pitch"]
    assert pitch["asked"] == pytest.approx(20, abs=.2) and pitch["arrived"] == pytest.approx(14, abs=.2) and pitch["gym"] == pytest.approx(16, abs=.2)
    assert pitch["lag_s"] == pytest.approx(.22, abs=.02) and pitch["share"] == .7 and pitch["overshoot"] is None

    step = np.clip((t - 1) / .4, 0, 1)
    over = step + .15 * np.exp(-((t - 1.6) / .1) ** 2)
    found = ladder.compare(rows(t, yaw=30 * step), rows(t, yaw=30 * over), rows(t, yaw=30 * step), .5, 3.8)
    assert found["yaw"]["overshoot"] == pytest.approx(.15, abs=.02) and found["neck"]["asked"] == found["yaw"]["asked"]
    assert found["yaw"]["gym_overshoot"] == 0


def test_a_time_that_is_not_known_is_not_told():
    t = np.arange(0., 6., .01)
    assert ladder.lag(np.sin(t), np.sin(t - .9)) == (None, pytest.approx(.95, abs=.04))  # later than it looked
    for late in (.2, 1.3, 1.7):
        assert ladder.behind(np.cos(2 * np.pi * t / 1.5), 3 + np.cos(2 * np.pi * (t - late) / 1.5), 1.5) == pytest.approx(late % 1.5, abs=.011)


@pytest.mark.parametrize("late", [-.15, .05])
def test_a_dip_before_the_beat_is_told_from_one_after_it(late):
    t = np.arange(0., 12., .02)
    found = ladder.Ladder._dips(rows(t, pitch=8 * np.cos(2 * np.pi * (t - 1. - late) / 1.2)), 2.4, 10.8, 1.)
    assert found == dict(degrees=pytest.approx(16, abs=.3), every_beats=2, after_the_beat_s=pytest.approx(late, abs=.011))


def test_what_counts_as_arrived():
    def passes(asked, arrived, gym):
        return ladder.as_the_gym_says(dict(asked=asked, arrived=arrived, gym=gym))

    assert passes(24.8, 11.3, 12.4) and passes(16., 11.1, 14.) and passes(8., 4.5, 5.2)
    assert not passes(8., 0., 5.2) and not passes(16., 4.5, 14.)  # hardly anything
    assert passes(25., 22.6, 12.7) and not passes(25., 40., 12.7)  # better motors than the gym's are welcome


def test_the_way_after_a_stop_is_measured_from_the_order():
    t = np.arange(0., 4., .02)
    x = np.where(t < 1.5, 20 * t, 30.)
    assert ladder.stopping(rows(t, yaw=x), 1.) == (pytest.approx(10, abs=.3), pytest.approx(.5, abs=.07))
    assert ladder.stopping(rows(t, yaw=20 * t), 1.)[1] is None
    assert ladder.stopping(rows(t), 1.) == (0., 0.)


def test_a_session_shows_what_the_motors_are_really_like():
    from body_gym.v70.plant import SERVO, Plant

    rng, plant = np.random.default_rng(1), Plant(seed=4, pose=np.zeros(9))
    t = np.arange(0., 50., .02)
    knots = rng.uniform(-1, 1, (26, 9)) * [10, 10, 25, 15, 30, 30, .004, .004, .004]
    knots[0] = 0.
    asked = np.stack([np.interp(t, np.arange(0, 52, 2.), k) for k in knots.T], axis=1)
    got = np.array([plant.step(row) for row in asked])
    found = ladder.fit_motors(np.c_[t, asked], np.c_[t, got])
    for i, axis in enumerate(("roll", "pitch", "yaw")):
        assert found[axis]["gain"] == pytest.approx(plant.servo.gain[i], abs=.05)
        assert found[axis]["error"] < .6 * found[axis]["error_with_the_gyms"]
        late = found[axis]["delay_s"] + found[axis]["lag_s"], plant.servo.delay + plant.servo.lag[i], SERVO.delay + SERVO.lag[i]
        assert abs(late[0] - late[1]) < .05


def test_the_gyroscope_sees_how_far_the_head_really_turned(tmp_path):
    record = ladder.Record(tmp_path / "x")
    for t in np.arange(0., 3., .02):
        rate = math.radians(20 * math.pi * math.cos(2 * math.pi * (t - 1))) if 1 < t < 2 else 0.  # ten degrees each way
        record.measure(t, (0.,) * 9, (0., 0., 9.8, .01, rate + .02, -.01))
    assert record.turned(.8, 2.8) == pytest.approx(20, abs=.7)


# ----- the real mode ------------------------------------------------------------------------------


def refused(*args):
    with pytest.raises(SystemExit) as stopped:
        ladder.main([*map(str, args)])
    return stopped.value.code


def test_it_does_not_start_without_being_told_that_the_robot_is_clear(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ladder, "ROBOT_ID", "fixture-id")
    monkeypatch.setattr(ladder, "Robot", None)  # nobody gets that far
    assert refused("--rung", 1) == refused("--robot", "127.0.0.9") == refused("--yes-the-robot-is-clear", NOW) == 2
    assert refused("--dry-run", "--robot", "127.0.0.9") == refused("--rung", "9") == refused("--rung", "4-2") == 2
    assert "Climb it first" in refused("--robot", "127.0.0.9", "--yes-the-robot-is-clear", NOW, "--rung", 3, "--sessions", tmp_path)


@pytest.fixture
def alone(monkeypatch, tmp_path):
    """A real mode that takes a lock of its own and sees no connections."""
    monkeypatch.setattr(ladder, "ROBOT_ID", "fixture-id")
    monkeypatch.setattr(ladder, "owned", lambda: robot_owner(tmp_path / "lock"))
    monkeypatch.setattr(ladder, "lines_open", lambda _: [])
    return ["--robot", "127.0.0.2", "--yes-the-robot-is-clear", NOW, "--sessions", tmp_path / "sessions"]


def test_a_rung_needs_the_one_before_it(alone, tmp_path, monkeypatch):
    done = tmp_path / "sessions/20261225T000000Z-ladder"
    done.mkdir(parents=True)
    (done / "report.json").write_text(json.dumps(dict(rungs=[dict(rung=0, passed=True), dict(rung=1, passed=False)])))
    monkeypatch.setattr(ladder.Robot, "meet", lambda self: (dict(control_mode="disabled"), ["somebody"]))
    assert "Somebody else" in refused(*alone, "--rung", 1)
    assert "Rung 1 has not passed" in refused(*alone, "--rung", 2) and "Rung 1 has not passed" in refused(*alone, "--beds")
    assert "Somebody else" in refused(*alone, "--rung", 2, "--out-of-order")
    assert "Somebody else" in refused(*alone, "--rung", 8)


def test_a_rung_that_failed_since_has_not_passed(tmp_path):
    for hour, passed in enumerate((True, False)):
        done = tmp_path / f"20261225T0{hour}0000Z-ladder"
        done.mkdir()
        (done / "report.json").write_text(json.dumps(dict(rungs=[dict(rung=3, passed=True), dict(rung=4, passed=passed)][hour:])))
    assert ladder.passed_lately(tmp_path) == {3}


def test_it_leaves_alone_a_robot_that_is_in_use(alone, tmp_path, monkeypatch):
    with robot_owner(tmp_path / "lock"):
        assert "Another application owns the robot" in refused(*alone, "--rung", 0)

    facts = {"/api/daemon/status": dict(hardware_id=ladder.ROBOT_ID, state="running", backend_status=dict(ready=True)),
             "/api/apps/current-app-status": None, "/api/state/full": dict(control_mode="disabled"),
             "/api/daemon/robot-app-lock-status": dict(state="free", holder_name=None), "/api/move/running": []}
    monkeypatch.setattr(ladder, "RobotHealth", lambda _: SimpleNamespace(get=facts.__getitem__))
    monkeypatch.setattr(ladder.Robot, "__enter__", lambda self: pytest.fail("it connected"))

    def told(**changed):
        for path, value in changed.items():
            monkeypatch.setitem(facts, {"id": "/api/daemon/status", "app": "/api/apps/current-app-status", "lock": "/api/daemon/robot-app-lock-status",
                                        "moves": "/api/move/running", "state": "/api/state/full"}[path], value)
        return refused(*alone, "--rung", 0)

    assert "remote_session" in told(lock=dict(state="remote_session", holder_name="remote"))
    assert "movement" in told(lock=dict(state="free"), moves=[dict(uuid="x")])
    assert "managed app" in told(moves=[], app=dict(name="dance"))
    assert "identity mismatch" in told(app=None, id=dict(hardware_id="another", state="running", backend_status=dict(ready=True)))
    assert not (tmp_path / "sessions").exists()
    monkeypatch.undo()


def test_motors_that_are_on_belong_to_somebody(alone, monkeypatch):
    monkeypatch.setattr(ladder.Robot, "meet", lambda self: (dict(control_mode="enabled"), []))
    assert "motors are on already" in refused(*alone, "--rung", "0-1")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="asks ss")
def test_open_lines_to_the_robot_are_found(monkeypatch):
    import socket

    monkeypatch.setattr(ladder, "GUEST", False)  # do not ask the Mac
    with socket.create_server(("127.0.0.3", 0)) as server:
        assert ladder.lines_open("127.0.0.3") == []
        with socket.create_connection(server.getsockname()):
            assert len(ladder.lines_open("127.0.0.3")) == 1


def test_the_lock_is_the_one_that_play_takes_whatever_the_tree(monkeypatch, tmp_path):
    main, tree = tmp_path / "loopy", tmp_path / "loopy-test"
    (main / ".git/worktrees/loopy-test").mkdir(parents=True)
    tree.mkdir()
    (tree / ".git").write_text("gitdir: /somewhere/else/loopy/.git/worktrees/loopy-test\n")  # as the Mac sees a worktree made here
    monkeypatch.setattr(ladder, "ROOT", tree)
    monkeypatch.setattr(ladder, "GUEST", False)
    for named in (tmp_path / "fallback.lock", main / ".reachy-app.lock"):
        monkeypatch.setattr(ladder, "owner_lock_path", lambda *_, named=named: named)
        with ladder.owned(), pytest.raises(RuntimeError, match="Another application"):
            with robot_owner(main / ".reachy-app.lock"):
                pass
        with robot_owner(main / ".reachy-app.lock"), pytest.raises(RuntimeError, match="Another application"):
            with ladder.owned():
                pass


def test_an_app_of_another_repository_has_the_robot_by_its_own_lock(monkeypatch, tmp_path):
    monkeypatch.setattr(ladder, "GUEST", False)
    monkeypatch.setattr(ladder, "owner_lock_path", lambda *_: tmp_path / ".reachy-app.lock")
    monkeypatch.setattr(ladder, "ROOT", tmp_path)
    shared = shared_lock_path(ladder.ROBOT_ID)
    with robot_owner(shared), pytest.raises(RuntimeError, match="Another application"), ladder.owned():
        pass
    assert lock_state(tmp_path / ".reachy-app.lock") == "free"  # what it had already is given back
    with ladder.owned():
        assert lock_state(tmp_path / ".reachy-app.lock") == lock_state(shared) == "held"
    assert lock_state(shared) == "free"


@pytest.mark.skipif(not Path("/usr/bin/perl").exists(), reason="the Mac's own perl takes the lock there")
def test_from_the_linux_machine_it_takes_the_locks_of_both_homes(monkeypatch, tmp_path, the_mac):
    main, tree = tmp_path / "loopy", tmp_path / "loopy-test"
    (main / ".git/worktrees/loopy-test").mkdir(parents=True)
    tree.mkdir()
    (tree / ".git").write_text("gitdir: /somewhere/else/loopy/.git/worktrees/loopy-test\n")
    here = [tmp_path / "fallback/.reachy-app.lock", main / ".reachy-app.lock", shared_lock_path(ladder.ROBOT_ID)]  # with the one that is looked for beside it
    monkeypatch.setattr(ladder, "ROOT", tree)
    monkeypatch.setattr(ladder, "owner_lock_path", lambda *_: here[0])
    locks = here + [the_mac.path(lock) for lock in here]
    with ladder.owned():  # nobody has made the robot's own yet
        assert [lock_state(path) for path in locks] == ["held"] * 6
    for one in locks[3:]:
        with robot_owner(one), pytest.raises(RuntimeError, match="on the Mac"), ladder.owned():
            pass
    assert [lock_state(path) for path in locks] == ["free"] * 6
    with pytest.raises(RuntimeError, match="cannot be reached"), owned_on_the_mac(tree / ".reachy-app.lock"):  # it makes only the robot's own
        pass
    assert not the_mac.path(tree / ".reachy-app.lock").exists()


@pytest.mark.skipif(not (ladder.GUEST and ladder.SESSIONS.parent.is_dir()), reason="needs the Mac around this machine, and a folder that it sees")
def test_the_lock_is_held_on_the_mac_too():
    if subprocess.run(["mac", "true"], capture_output=True).returncode:
        pytest.skip("the Mac is not to be used now")
    with tempfile.NamedTemporaryFile(dir=ladder.SESSIONS.parent) as lock:
        with owned_on_the_mac(lock.name):
            with pytest.raises(RuntimeError, match="on the Mac"), owned_on_the_mac(lock.name):
                pass
            assert subprocess.run(["mac", "sh", "-c", "ps ax -o command | grep '^/usr/bin/caffeinate -dims -w'"], capture_output=True).stdout  # nor may it sleep
        with owned_on_the_mac(lock.name):
            pass


class Daemon:
    """The doors of the robot's daemon on this machine, with the gym's motors behind them, in real time."""

    HOST = "127.0.0.2"

    def __init__(self):
        import uvicorn
        from fastapi import FastAPI, WebSocket, WebSocketDisconnect
        from reachy_mini.io.protocol import DaemonStatus, HeadPoseMsg, JointPositionsMsg

        self.puppet, self.asked, self.commands, self.silent = ladder.Puppet(5), [], set(), False
        app, puppet = FastAPI(lifespan=self._life), self.puppet

        @app.get("/api/{path:path}")
        async def get(path: str):
            self.asked.append(path)
            await self.speaks()
            more = {"daemon/robot-app-lock-status": dict(state="free", holder_name=None), "move/running": []}
            return more[path] if path in more else puppet.get("/api/" + path)

        @app.post("/api/motors/set_mode/{mode}")
        async def set_mode(mode: str):
            puppet.set_mode(mode)
            return {}

        @app.websocket("/ws/sdk")
        async def sdk(ws: WebSocket):
            await ws.accept()

            async def tell():
                tick = 0
                while True:
                    await self.speaks()
                    at = [math.radians(float(v)) for v in puppet.last[:6]]
                    await ws.send_text(JointPositionsMsg(head_joint_positions=[at[3]] + [0.] * 6, antennas_joint_positions=at[4:6]).model_dump_json())
                    await ws.send_text(HeadPoseMsg(head_pose=puppet.get_current_head_pose().tolist()).model_dump_json())
                    if tick % 50 == 0:
                        await ws.send_text(DaemonStatus(robot_name="reachy_mini", state="running", wireless_version=True, desktop_app_daemon=False, simulation_enabled=False,
                                                        mockup_sim_enabled=False, backend_status=None, hardware_id=ladder.ROBOT_ID).model_dump_json())
                    tick += 1
                    await asyncio.sleep(.02)

            job = asyncio.create_task(tell())
            try:
                while True:
                    await self.speaks()
                    command = json.loads(await ws.receive_text())
                    self.commands.add(command["type"])
                    puppet.set_target(np.array(command["head"]).reshape(4, 4), command["body_yaw"], command["antennas"])
            except WebSocketDisconnect:
                pass
            finally:
                job.cancel()

        @app.websocket("/api/move/ws/raw/write")
        async def raw(ws: WebSocket):
            await ws.accept()
            with contextlib.suppress(WebSocketDisconnect):
                while True:
                    ask = await ws.receive_bytes()
                    motor, (address, length) = ask[4], struct.unpack("<HH", ask[8:12])
                    assert ask[7] == 2  # only ever READ
                    row = bytearray(length)
                    if address == 0:
                        row[:2] = (1190 if motor > 16 else 1200).to_bytes(2, "little")
                    elif address == 64:
                        row[0] = puppet.on
                    elif address == 80:
                        row[4:6] = (300).to_bytes(2, "little")
                    elif address == 116:
                        row[28:31] = 74, 0, 33
                    answer = b"\xff\xff\xfd\x00" + bytes([motor]) + struct.pack("<H", length + 4) + b"\x55\x00" + bytes(row)
                    await ws.send_bytes(answer + struct.pack("<H", crc(answer)))

        self.server = uvicorn.Server(uvicorn.Config(app, host=self.HOST, port=8000, log_level="warning"))

    async def speaks(self):
        while self.silent:  # every line stays open and nothing comes through
            await asyncio.sleep(.05)

    @contextlib.asynccontextmanager
    async def _life(self, _):
        with self.puppet:
            yield

    def __enter__(self):
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        end = time.monotonic() + 10
        while not self.server.started:
            if time.monotonic() > end or not self.thread.is_alive():
                pytest.skip("no room for a daemon on 127.0.0.2:8000")
            time.sleep(.05)
        return self

    def __exit__(self, *_):
        self.server.should_exit = True
        self.thread.join(10)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs a second loopback address")
def test_the_real_mode_over_real_sockets_and_the_real_sdk(alone, tmp_path):
    """Half a minute in real time. Everything but the robot itself is what the robot will meet."""
    with Daemon() as daemon:
        assert ladder.main([*map(str, alone), "--rung", "0-2"]) == 0
        assert not daemon.puppet.on and daemon.commands == {"set_full_target"}
        assert not [path for path in daemon.asked if "media" in path or "volume" in path]  # camera and microphone stay the daemon's
        assert [mode for _, mode in daemon.puppet.modes] == ["enabled", "disabled"]
    (path,) = (tmp_path / "sessions").glob("*-ladder/report.json")
    report = json.loads(path.read_text())
    assert [(r["rung"], r["passed"]) for r in report["rungs"]] == [(0, True), (1, True), (2, True), (8, True)]
    assert report["telemetry"]["hz"] > 35 and report["end"]["tucked"] and report["mode"] == "robot"
    assert ladder.passed_lately(tmp_path / "sessions") == {0, 1, 2, 8}
    with robot_owner(tmp_path / "lock"):
        pass  # and the lock is free again


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs a second loopback address")
def test_a_silence_on_the_real_line_is_waited_out_and_then_loopy_is_put_away(alone, tmp_path):
    with Daemon() as daemon:
        def interfere():
            while not daemon.puppet.sent or daemon.puppet.sent[-1][1][8] < -.001:  # until the head is up
                time.sleep(.05)
            time.sleep(4)
            daemon.silent = True
            time.sleep(3)
            daemon.silent = False

        threading.Thread(target=interfere, daemon=True).start()
        assert ladder.main([*map(str, alone), "--rung", "3", "--out-of-order"]) == 1
        assert not daemon.puppet.on
    (path,) = (tmp_path / "sessions").glob("*-ladder/report.json")
    report = json.loads(path.read_text())
    assert report["trouble"]["kind"] in ("stale", "fault") and report["end"]["done"] and report["end"]["tucked"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs a second loopback address")
def test_the_keyboard_and_a_closed_terminal_put_loopy_away_too(alone, tmp_path, monkeypatch):
    """Ctrl-Z would otherwise leave it standing there with nobody watching."""
    reading, writing = os.pipe()
    monkeypatch.setattr(sys, "stdout", os.fdopen(writing, "w"))
    with Daemon() as daemon:
        def interfere():
            while not daemon.puppet.sent or abs(daemon.puppet.goal[2]) < 10:  # until it looks to one side
                time.sleep(.02)
            os.close(reading)
            os.kill(os.getpid(), signal.SIGTSTP)
            time.sleep(1.5)
            os.kill(os.getpid(), signal.SIGINT)

        threading.Thread(target=interfere, daemon=True).start()
        assert ladder.main([*map(str, alone), "--rung", "3", "--out-of-order"]) == 1
        assert not daemon.puppet.on
    (path,) = (tmp_path / "sessions").glob("*-ladder/report.json")
    report = json.loads(path.read_text())
    assert report["trouble"]["kind"] == "by hand" and report["end"]["tucked"]
