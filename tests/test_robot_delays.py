"""The measurement of the true delays: against stand-ins whose delays are known, and the parts for the robot without one."""

import asyncio
import json
import math
import os
import struct
import sys
import threading
import time
from datetime import UTC, datetime
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tools.robot import delays

RATE = delays.RATE

NOW = time.strftime("%H:%M")  # when somebody last looked at the robot
PRETENDED = f"127.0.{os.getpid() % 250 + 1}.77"  # a robot of its own for every run of these tests, so that two can go on at once


# ----- when it may start --------------------------------------------------------------------------


@pytest.mark.parametrize("words", ([], ["--robot", "192.0.2.42"], ["--dry-run", "--robot", "192.0.2.42", "--yes-the-robot-is-clear", NOW]))
def test_it_refuses_to_start_without_a_clear_word(words, capsys):
    with pytest.raises(SystemExit) as stopped:
        delays.main(words)
    assert stopped.value.code == 2 and "give either" in (said := capsys.readouterr().err) or "--yes-the-robot-is-clear" in said


@pytest.mark.skipif(sys.platform == "darwin", reason="here it could start")
def test_the_real_thing_runs_on_the_mac_alone():
    with pytest.raises(SystemExit):
        delays.main(["--robot", "192.0.2.42", "--yes-the-robot-is-clear", NOW])


def test_a_worktree_takes_the_lock_of_the_main_checkout_also_where_git_cannot_follow(tmp_path, monkeypatch):
    main, tree = tmp_path / "there/loopy", tmp_path / "there/loopy-tree"
    (main / ".git").mkdir(parents=True)
    tree.mkdir()
    (tree / ".git").write_text("gitdir: /elsewhere/loopy/.git/worktrees/loopy-tree\n")  # as the Mac sees the Linux machine's
    monkeypatch.setattr(delays, "ROOT", tree)
    assert main.resolve() / ".reachy-app.lock" in delays.project_locks()
    (tree / ".git").unlink()
    with pytest.raises(delays.Trouble, match="lock"):
        delays.project_locks()


class Health:
    """The daemon, read only."""

    def __init__(self, **state):
        self.answers = {"/api/daemon/status": dict(hardware_id=delays.HARDWARE, state="running", backend_status=dict(ready=True)),
                        "/api/apps/current-app-status": None, "/api/daemon/robot-app-lock-status": dict(state="free"), "/api/move/running": [],
                        "/api/state/full": dict(control_mode="disabled", timestamp="2026-12-25T18:00:00.250000Z") | state}

    def get(self, path):
        if self.answers is None:
            raise OSError("gone")
        return self.answers[path]


async def test_only_a_free_robot_without_power_in_its_motors_will_do(monkeypatch):
    from loopy.runtime.hardware import HardwareController

    torque = dict(body=False, head_1=False)

    async def read_motors(self):
        return [dict(name=name, torque=on) for name, on in torque.items()]

    monkeypatch.setattr(HardwareController, "read_motors", read_motors)
    robot = delays.Real("192.0.2.1")
    robot.health = Health()
    assert await robot.at_rest() is None
    torque["head_1"] = True
    assert "head_1" in await robot.at_rest()
    torque["head_1"] = False
    robot.health = Health(control_mode="enabled")
    assert "motors are on" in await robot.at_rest()
    robot.health = Health()
    robot.health.answers["/api/daemon/robot-app-lock-status"] = dict(state="local_app", holder_name="somebody")
    assert "somebody" in await robot.at_rest()
    robot.health.answers["/api/daemon/status"]["hardware_id"] = "another"
    with pytest.raises(RuntimeError, match="identity"):
        await robot.at_rest()


async def test_it_ends_when_somebody_switches_the_motors_on_or_the_robot_is_gone():
    robot = delays.Real("192.0.2.1")
    robot.health = Health()
    before, after, there = await robot.state()
    assert before <= after and there == 1798221600.25
    robot.health = Health(control_mode="enabled")
    with pytest.raises(delays.Trouble, match="motors"):
        await robot.state()
    robot.health = Health()
    del robot.health.answers["/api/state/full"]["control_mode"]
    assert await robot.state() is None  # an answer without the mode says nothing about the motors
    robot.failed, robot.health.answers = 0, None
    assert await robot.state() is None and await robot.state() is None  # Wi-Fi may hiccup
    with pytest.raises(delays.Trouble, match="no longer answers"):
        await robot.state()


# ----- finding sounds, reading the dial -----------------------------------------------------------


def test_sounds_are_found_to_the_sample_in_a_room_with_echoes_and_not_where_there_are_none():
    sounds, long = delays.round_of(0, lambda word: np.random.default_rng(len(word)).normal(0, 1, 9000) * np.hanning(9000))
    clean, rng = delays.resample_poly(delays.laid(sounds, long), 2, 3), np.random.default_rng(1)
    pcm = rng.normal(0, .004, len(clean) + 3 * RATE)
    for late, loud in ((0, .3), (170, .12), (390, .08)):
        pcm[RATE + late:RATE + late + len(clean)] += loud * clean
    pieces = (np.clip(pcm, -1, 1) * 32767).astype(np.int16)[:len(pcm) // 320 * 320].reshape(-1, 320)
    tape = delays.Tape()
    for k, piece in enumerate(pieces):
        tape.add(piece, 50 + k * .02, given=50.03 + k * .02)
    track = delays.Track(**tape.arrays())
    found = delays.find(track, sounds, 50.4)
    off = found - RATE - np.array([s.at for s in sounds]) * RATE
    assert np.isfinite(found).mean() > .9 and np.nanmax(np.abs(off)) < 16  # a millisecond
    assert np.isnan(delays.find(track, sounds, 50.4 + 12)).all()
    # Four frames vanish on the way, as when a network that stood still lets go. The sounds before and after are found all the same.
    broken = delays.Tape()
    for k, piece in enumerate(pieces):
        if not 600 <= k < 604:
            broken.add(piece, 50 + k * .02, given=50.03 + k * .02)
    way = delays.Way(delays.Track(**broken.arrays()), sounds, 51 + np.array([s.at for s in sounds]), 50.4)
    assert way.missing == pytest.approx(.08, abs=.001) and way.repeated == 0 and len(way.i) > .9 * len(sounds)
    late, stamp = way.late()
    assert np.abs(late - .02).max() < .001 and np.abs(stamp).max() < .001
    whole = delays.Way(track, sounds, 51 + np.array([s.at for s in sounds]), 50.4)
    assert delays.damage(whole, way)[0] == 0 < delays.damage(whole, way)[1]
    assert track.at(np.array([0., 330.])) == pytest.approx([50, 50 + 330 / RATE])


@pytest.mark.parametrize("stall", (8, 30))
def test_a_stall_of_the_network_near_the_first_click_does_not_lose_the_round(stall):
    """The quick way lets go of what is old and stamps the rest when it comes. The sounds were looked for by one such stamp, and none was found."""
    sounds, long = short_round(0, lambda word: np.random.default_rng(len(word)).normal(0, 1, 9000) * np.hanning(9000))
    pcm = .3 * delays.resample_poly(np.pad(delays.laid(sounds, long), (delays.SPOKEN, 2 * delays.SPOKEN)), 2, 3)
    pieces = ((pcm + np.random.default_rng(1).normal(0, .001, len(pcm))) * 32767).astype(np.int16)
    pieces = pieces[:len(pieces) // 320 * 320].reshape(-1, 320)
    for off in range(55, 215, 13):  # the first click is in the 125th frame, the last in the 252nd
        tape = delays.Tape()
        for k, piece in enumerate(pieces):
            late = max(0, off + stall - 1 - k) * .02 if k >= off else 0.
            if not off <= k < off + stall - 2:
                tape.add(piece, 50 + k * .02 + late, given=50 + k * .02 + late)
        track = delays.Track(**tape.arrays())
        there = delays.find(track, sounds, 50.7)
        assert np.isfinite(there).sum() >= 6, off
        right = (np.array([s.at for s in sounds]) + 1) * RATE
        whole = (right + 6400 < off * 320) | (right > (off + stall - 2) * 320)  # not those that fell into the hole
        right -= np.where(right > off * 320, (stall - 2) * 320, 0)
        assert np.nanmax(np.abs(there - right)[whole]) < 32, off  # and where they are


def photograph(at, wide, middle, turn=0.):
    """The dial as a camera sees it: some way off, askew, noisy and squeezed by a codec."""
    canvas = delays.dial()
    x, y = delays.dot(at)
    cv2.circle(canvas, (round(x * 8), round(y * 8)), delays.DOT * 8, (255, 255, 255), -1, cv2.LINE_AA, 3)
    (w, h), (cx, cy) = (wide / 2, wide * .625 / 2), middle
    corners = np.array([(cx + a * w, cy + b * h * (1 + a * turn)) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], np.float32)
    plane = cv2.getPerspectiveTransform(np.array([(0, 0), (1280, 0), (1280, 800), (0, 800)], np.float32), corners)
    frame = cv2.warpPerspective(canvas, plane, (1280, 720), borderValue=(70, 65, 60)) + np.random.default_rng(3).normal(0, 6, (720, 1280, 3))
    return cv2.imdecode(cv2.imencode(".jpg", np.clip(frame, 0, 255), [cv2.IMWRITE_JPEG_QUALITY, 40])[1], cv2.IMREAD_GRAYSCALE)


@pytest.mark.parametrize("wide, turn", ((520, 0.), (260, .2)))
def test_a_picture_of_the_dial_tells_when_it_was_taken(wide, turn):
    dial = delays.Dial()
    for at in np.arange(7, 9, .27):
        assert abs((dial.read(photograph(at, wide, (600, 400), turn)) - at + 1) % 2 - 1) < .004


def test_a_dial_at_the_edge_gives_no_wrong_time_and_says_where_it_went():
    dial, off = delays.Dial(), []
    for at in np.arange(7, 9, .1):
        off.append(abs((dial.read(photograph(at, 460, (640, 690))) - at + 1) % 2 - 1))
    assert np.isnan(off).any() and np.nanmax(off) < .006 and "bottom" in dial.advice()
    assert math.isnan(dial.read(np.zeros((720, 1280), np.uint8)))
    empty = delays.Dial()
    empty.look(np.zeros((720, 1280), np.uint8))
    assert "does not see" in empty.advice()


async def test_the_mac_finds_out_how_late_its_own_microphone_is(monkeypatch):
    """Apple says 20 and 5 ms. Together they are 33 in truth, so eight are split and half of them is the doubt."""
    mac = delays.CoreSound.__new__(delays.CoreSound)
    mac.tick, mac.mic, mac.speaker, over = 1e-9, 1, 2, threading.Event()
    monkeypatch.setattr(delays.CoreSound, "value", lambda self, thing, key, scope="glob", kind=None: dict(nsrt=48000.)[key])
    monkeypatch.setattr(delays.CoreSound, "late", lambda self, device, scope: {1: .020, 2: .005}[device])
    monkeypatch.setattr(delays.CoreSound, "stop", lambda self, device: None)
    played, begin = np.zeros(48000 * 14, np.float32), time.monotonic()

    def run(self, device, each):
        def turns():
            k = 0
            while not over.is_set() and k < len(played) // 480 - 10:
                time.sleep(max(0., begin + k * .01 - time.monotonic()))
                stamp = delays.Stamp(host=int((begin + k * .01) * 1e9))
                if device == 2:
                    data = np.zeros(960, "<f4")  # two channels
                    buffers = delays.Buffers(1, delays.Buffer(2, data.nbytes, data.ctypes.data))
                    each(None, None, SimpleNamespace(contents=buffers), SimpleNamespace(contents=stamp))
                    played[k * 480:(k + 1) * 480] = data[::2]
                else:
                    at = (k - 1) * 480 - round(.033 * 48000)
                    data = (played[at:at + 480] * .5 if at > 0 else np.zeros(480, np.float32)).copy()
                    stamp.host = int((begin + (k - 1) * .01) * 1e9)
                    buffers = delays.Buffers(1, delays.Buffer(1, data.nbytes, data.ctypes.data))
                    each(SimpleNamespace(contents=buffers), SimpleNamespace(contents=stamp), None, None)
                k += 1

        threading.Thread(target=turns, daemon=True).start()

    monkeypatch.setattr(delays.CoreSound, "run", run)
    try:
        late, sure, off = await mac.check(mac.listen())
    finally:
        over.set()
    assert late == pytest.approx(.024, abs=.0005) and sure == pytest.approx(.006, abs=.0005) and off == pytest.approx(.008, abs=.0005)


# ----- what a number is worth ---------------------------------------------------------------------


def test_a_number_says_when_it_is_not_good_enough():
    rng = np.random.default_rng(2)
    good = delays.number(rng.normal(.2, .01, 200), sure=.005)
    assert good["usable"] and good["median_ms"] == pytest.approx(200, abs=3) and good["p95_ms"] == pytest.approx(216, abs=5) and 5 <= good["sure_ms"] < 8
    assert "only 6" in delays.number([.2] * 6 + [math.nan] * 3, need=8)["why"]
    assert "10 of 30 were found" in delays.number([.2] * 10 + [math.nan] * 20, need=8, of=30)["why"]
    assert "off by" in delays.number(rng.normal(.2, .01, 200), sure=.03)["why"]
    assert "off by" in delays.number(rng.normal(.2, .2, 60))["why"]
    assert not delays.number([])["usable"]


def test_a_number_that_is_not_good_enough_leaves_the_old_constant_alone():
    fine, poor = dict(median_ms=214.4, usable=True, least_ms=431.), dict(median_ms=300., usable=False, why="only 2 were measured")
    sound = {what: fine for what in ("stamp", "to a bang being told", "to its name", "to a word, from its end", "Loopy's own voice, back again")}
    report = dict(sound=dict(quick=sound | {"to a word, from its end": poor}, ordinary=sound | {"Loopy's own voice, back again": poor}),
                  pictures={how: {"to its frame": fine, "to the eyes' answer": poor} for how in ("ordinary", "quick")})
    told = delays.follows(report)
    assert told["quick"]["contract.DELAYS"] == dict(sight=None, sound=.22, words=None, name=.21) and told["quick"]["room_worker.LOOP_S"] == .38
    assert told["ordinary"]["room_worker.LOOP_S"] == round(delays.LOOP_S + .21 - delays.MIC_LATE_S, 2) and "old one" in told["ordinary"]["LOOP_S is"]


# ----- the whole way ------------------------------------------------------------------------------


def short_round(number, say):
    sounds = [delays.Sound("click", 1.5 + t, delays.click(k)) for k, t in enumerate((0, .45, 1.05, 1.5, 2.1, 2.55))]
    sounds += [delays.Sound("bang", 5.2, delays.bang(number)), delays.Sound("word", 6.6, .5 * say("river"), "river")]
    sounds.append(delays.Sound("music", 8., delays.music(1.5)))
    return sounds, 9.5


async def test_a_dry_run_finds_the_delays_again_and_keeps_no_sound(tmp_path, monkeypatch):
    monkeypatch.setattr(delays, "round_of", short_round)
    monkeypatch.setattr(delays, "fetched", lambda: None)
    delays.prepare()
    said, place = [], delays.StandIn()
    report, data = await delays.run(place, delays.arguments(["--dry-run", "--rounds", "2"]), tmp_path, said.append)
    rows = {what: (known, found) for what, known, found in delays.compared(report, place, data)}
    for what in ("ordinary sound to its frame", "quick sound to its frame", "quick sound to its frame, p95", "ordinary picture to its frame",
                 "quick picture to its frame", "robot's clock ahead", "Loopy's mouth", "ordinary to a word, from its end"):
        assert rows[what][1] == pytest.approx(rows[what][0], abs=15), what
    assert report["clocks"]["microphone_fast_ppm"] == pytest.approx(-60, abs=15)  # its seconds are longer
    quick = report["sound"]["quick"]
    assert 0 < rows[delays.VANISHED][1] <= rows[delays.VANISHED][0] + 5  # the round is short, and near its ends nobody can tell
    assert quick["frames"]["packets"]["late"] > 0 and report["sound"]["ordinary"]["frames"]["packets"]["late"] == 0
    assert quick["Loopy's own voice, back again"]["median_ms"] < report["sound"]["ordinary"]["Loopy's own voice, back again"]["median_ms"] - 120
    assert json.loads((tmp_path / "report.json").read_text())["follows"]["quick"]["room_worker.MIC_LATE_S"] == pytest.approx(.16, abs=.015)
    assert [p.name for p in tmp_path.iterdir()] == ["report.json"]  # no sound, no picture
    delays.save(tmp_path, data)
    again = delays.finish(tmp_path, delays.load(tmp_path), True, said.append)
    assert again["sound"] == report["sound"] and again["pictures"] == report["pictures"] and (tmp_path / "raw.npz").exists()


async def test_trouble_in_the_middle_lets_go_of_everything(tmp_path, monkeypatch):
    monkeypatch.setattr(delays, "round_of", short_round)
    monkeypatch.setattr(delays, "fetched", lambda: None)
    place, closed = delays.StandIn(), []

    async def state():
        if place.started:
            raise delays.Trouble("Somebody has switched the motors on")
        return delays.clock(), delays.clock(), time.time()

    async def close(tell):
        closed.append(True)
        await delays.StandIn.close(place, tell)

    monkeypatch.setattr(place, "state", state)
    monkeypatch.setattr(place, "close", close)
    with pytest.raises(ExceptionGroup) as ended:
        await delays.run(place, delays.arguments(["--dry-run", "--rounds", "2"]), tmp_path, lambda _: None)
    assert ended.group_contains(delays.Trouble, match="motors") and closed and not list(tmp_path.iterdir())
    assert not [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]


# ----- the way to the robot and back, against a daemon and a Mac that only seem to be there --------


class Daemon:
    """The robot's daemon as far as it is asked anything here: its state over HTTP, and the motors' registers."""

    HOST = PRETENDED  # RobotHealth knows only port 8000

    def __init__(self):
        self.hardware, self.mode, self.lock, self.moving, self.deaf = delays.HARDWARE, "disabled", "free", [], False
        self.torque, self.asked, self.packets = dict.fromkeys(range(10, 19), 0), [], []

    async def _http(self, connection, request):
        self.asked.append(request.path)
        while self.deaf:
            await asyncio.sleep(.05)
        if request.path.startswith("/api/move/ws/"):
            return None
        answers = {"/api/daemon/status": dict(hardware_id=self.hardware, state="running", backend_status=dict(ready=True)),
                   "/api/apps/current-app-status": None, "/api/daemon/robot-app-lock-status": dict(state=self.lock, holder_name="somebody"),
                   "/api/move/running": self.moving,
                   "/api/state/full": dict(control_mode=self.mode, timestamp=datetime.now(UTC).isoformat())}
        return connection.respond(200, json.dumps(answers[request.path]))

    async def _motors(self, socket):
        from tools.diagnostics.reachy_motor_readings import crc

        async for packet in socket:
            self.packets.append(packet)
            motor, (address, length) = packet[4], struct.unpack("<HH", packet[8:12])
            data = (1200).to_bytes(2, "little").ljust(length, b"\0") if address == 0 else bytes([self.torque[motor]]).ljust(length, b"\0")
            answer = b"\xff\xff\xfd\0" + bytes([motor]) + (length + 4).to_bytes(2, "little") + b"\x55\0" + data
            await socket.send(answer + crc(answer).to_bytes(2, "little"))

    async def __aenter__(self):
        from websockets.asyncio.server import serve

        self.server = await serve(self._motors, self.HOST, 8000, process_request=self._http)
        return self

    async def __aexit__(self, *_):
        self.deaf = False
        self.server.close(close_connections=True)
        await self.server.wait_closed()


@pytest.fixture
async def day(tmp_path, monkeypatch):
    """Everything that ``Real`` opens, as stand-ins that say when they are opened and closed. Yields what a test needs of it."""
    if sys.platform == "darwin":
        pytest.skip("this computer has one address of its own")
    import subprocess

    import loopy.devices.devices as devices

    place, seen, processes = delays.StandIn(), [], []
    monkeypatch.setenv("LOOPY_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(delays, "round_of", short_round)
    monkeypatch.setattr(delays, "fetched", lambda: None)
    monkeypatch.setattr(delays, "others", lambda host: [])
    monkeypatch.setattr(delays, "project_locks", lambda: [tmp_path / "lock"])
    (tmp_path / "window.py").write_text(
        "import json, sys\nprint(json.dumps(dict(refresh_s=1 / 120)), flush=True)\nsys.stdin.read()\nprint(json.dumps(dict(drawn=9, too_late=0, skipped=0)))\n")
    monkeypatch.setattr(delays, "__file__", str(tmp_path / "window.py"))

    def caffeinate(command):
        processes.append(subprocess.Popen(["sleep", "300"]))
        return processes[-1]

    monkeypatch.setattr(delays, "subprocess", SimpleNamespace(Popen=caffeinate))

    class Sound:
        def __init__(self):
            seen.append("microphone on")

        def listen(self):
            return place.mic

        async def check(self, tape):
            await place.open(lambda _: None)
            return place.mac_in, place.mac_sure, .003

        def close(self):
            seen.append("microphone off")

    class Mini:
        def __init__(self, **how):
            assert how["host"] == Daemon.HOST and not how["spawn_daemon"]
            seen.append("connected")
            self.media = place

        def __enter__(self):
            return self

        def __exit__(self, *_):
            place.stop.set()
            seen.append("disconnected")

    class Stream:
        def __init__(self, media):
            self.tap, self.pictures, self.counters = media.tap, media.pictures, media.counters

        arrived = property(lambda self: place.arrived)

        def close(self):
            seen.append("stream closed")

    async def nothing(*_, **__):
        await asyncio.sleep(.01)

    monkeypatch.setattr(delays, "CoreSound", Sound)
    monkeypatch.setattr(delays, "Stream", Stream)
    monkeypatch.setitem(sys.modules, "reachy_mini", SimpleNamespace(ReachyMini=Mini))
    monkeypatch.setattr(devices, "prepare_media", nothing)
    monkeypatch.setattr(delays.Real, "speak", lambda self, pcm: place.speak(pcm))
    monkeypatch.setattr(delays.Real, "say", lambda self, words: place.say(words))
    delays.prepare()
    folder = tmp_path / "session"
    folder.mkdir()
    async with Daemon() as daemon:
        robot = delays.Real(Daemon.HOST)
        args = SimpleNamespace(rounds=2, look=False, sound_only=False, dry_run=False, robot=Daemon.HOST, words=None, keep=False)
        yield SimpleNamespace(daemon=daemon, robot=robot, place=place, seen=seen, processes=processes, folder=folder, args=args, said=(said := []),
                              run=lambda: delays.run(robot, args, folder, said.append), Stream=Stream)
        place.stop.set()


def all_closed(day, *, connected=True):
    """Nothing is left open, and the last thing the robot was asked is whether its motors are off."""
    from loopy.devices.devices import robot_owner

    assert day.seen.count("microphone on") == day.seen.count("microphone off") <= 1
    assert day.seen.count("connected") == day.seen.count("disconnected") == int(connected)
    assert all(p.poll() is not None or p.wait(2) is not None for p in day.processes)
    assert not hasattr(day.robot, "window") or day.robot.window.returncode is not None
    with robot_owner(day.folder.parent / "lock"):
        pass
    assert not [t for t in asyncio.all_tasks() if t.get_name() == "a run" and not t.done()]
    assert all(p[7] == 2 for p in day.daemon.packets)  # every packet to the motors only reads


async def test_the_whole_way_to_the_robot_and_back(day):
    report, data = await day.run()
    assert report["motors"] == "off, by the mode and by all nine registers" and report["dial"]["drawn"] == 9 and report["mode"] == "robot"
    assert report["sound"]["ordinary"]["to its frame"]["usable"] and report["pictures"]["quick"]["to its frame"]["usable"]
    assert len(day.daemon.packets) == 36 and abs(report["clocks"]["robot_ahead_ms"]) <= report["clocks"]["sure_ms"] + 5
    assert {a for a in day.daemon.asked if not a.startswith("/api/move/ws/raw")} == {
        "/api/daemon/status", "/api/apps/current-app-status", "/api/daemon/robot-app-lock-status", "/api/move/running", "/api/state/full"}
    assert [p.name for p in day.folder.iterdir()] == ["report.json"]
    all_closed(day)


@pytest.mark.parametrize("trouble, told", (
    (dict(hardware="another"), "identity"), (dict(mode="enabled"), "motors are on"), (dict(lock="local_app"), "somebody"),
    (dict(moving=[dict(uuid="1")]), "movement"), (dict(torque=dict.fromkeys(range(10, 19), 0) | {14: 1}), "head_4"), (dict(deaf=True), "timed out")))
async def test_a_robot_that_is_not_ours_or_not_at_rest_is_left_alone(day, trouble, told):
    vars(day.daemon).update(trouble)
    with pytest.raises(Exception, match=told):
        await day.run()
    assert day.seen == []  # no microphone, no window, no connection
    all_closed(day, connected=False)


def test_a_look_ends_well_and_leaves_no_folder(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(delays, "fetched", lambda: None)
    assert delays.main(["--dry-run", "--look", "--sessions", str(tmp_path)]) == 0
    assert "reads the dial" in capsys.readouterr().out and not list(tmp_path.iterdir())


async def test_a_look_opens_and_closes_the_same_and_plays_no_round(day):
    day.args.look = True
    assert await day.run() == (None, None)
    assert not day.place.started and "reads the dial" in day.said[-2] and "motors: off" in day.said[-1]
    all_closed(day)


async def test_a_second_copy_does_not_start(day):
    from loopy.devices.devices import robot_owner

    with robot_owner(day.folder.parent / "lock"), pytest.raises(RuntimeError, match="owns the robot"):
        await day.run()
    assert day.daemon.asked == [] and day.seen == []


async def test_nor_does_it_start_beside_an_app_of_another_repository(day):
    from loopy.devices.devices import robot_owner, shared_lock_path

    with robot_owner(shared_lock_path(delays.HARDWARE)), pytest.raises(RuntimeError, match="owns the robot"):
        await day.run()
    assert day.daemon.asked == [] and day.seen == []
    all_closed(day, connected=False)  # and it has let go of the project's lock again


@pytest.mark.parametrize("when", ("the robot is ours", "the Mac's microphone", "the dial is on", "sound and pictures", "the camera reads", "round 1"))
async def test_ctrl_c_at_any_time_and_again_while_it_closes_leaves_nothing_open(day, when):
    task = asyncio.create_task(day.run(), name="a run")
    while not any(when in line for line in day.said):
        assert not task.done(), day.said
        await asyncio.sleep(.01)
    task.cancel()
    asked = len(day.daemon.asked)
    while len(day.daemon.asked) == asked:  # it reads the motors now
        await asyncio.sleep(.001)
    task.cancel()
    await asyncio.sleep(.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert day.robot.motors == "off, by the mode and by all nine registers"
    all_closed(day, connected="connected" in day.seen)


async def test_a_lost_link_ends_it_and_it_says_that_it_does_not_know_about_the_motors(day):
    task = asyncio.create_task(day.run(), name="a run")
    while not day.place.started:
        assert not task.done(), day.said
        await asyncio.sleep(.01)
    day.daemon.deaf, began = True, time.monotonic()
    with pytest.raises(ExceptionGroup) as ended:
        await task
    assert ended.group_contains(delays.Trouble, match="no longer answers") and time.monotonic() - began < 20
    assert "could not be read" in day.robot.motors and day.robot.motors in day.said[-1]
    all_closed(day)


async def test_one_deaf_way_or_one_spoilt_round_does_not_end_it(day, monkeypatch):
    """A round costs 36 seconds and the whole session six minutes of the owner's."""
    plain, deaf = delays.find, []
    monkeypatch.setattr(delays, "find", lambda track, *a, **k: np.full(9, np.nan) if deaf and deaf.pop(0) else plain(track, *a, **k))
    monkeypatch.setattr(delays, "work_out", lambda data, air=None: dict(sound={}, rounds=len(data["rounds"])))
    monkeypatch.setattr(delays, "follows", lambda report: {})
    monkeypatch.setattr(delays, "shown_as_text", lambda report: "")
    deaf[:] = [0, 0, 1, 1]  # the quick way in the first round, the Mac in the second
    report, data = await day.run()
    assert len(data["rounds"]) == 2
    all_closed(day)


async def test_silence_in_the_first_round_ends_it(day, monkeypatch):
    monkeypatch.setattr(delays, "find", lambda track, sounds, *_, **__: np.full(len(sounds), np.nan))
    with pytest.raises(ExceptionGroup) as ended:
        await day.run()
    assert ended.group_contains(delays.Trouble, match="Too few sounds") and sum("round" in line for line in day.said) == 1
    all_closed(day)


async def test_what_fails_while_closing_does_not_keep_the_rest_open(day, monkeypatch):
    def close(self):
        raise RuntimeError("the pipeline is gone")

    monkeypatch.setattr(day.Stream, "close", close)
    task = asyncio.create_task(day.run(), name="a run")
    while not day.place.started:
        assert not task.done(), day.said
        await asyncio.sleep(.01)
    day.daemon.mode = "enabled"
    with pytest.raises((ExceptionGroup, RuntimeError)):
        await task
    assert "motors are on" in day.robot.motors
    all_closed(day)


# ----- the ways of the robot's media, in a receiver that says as little as a WebRTC one -----------


def receiver():
    gi = pytest.importorskip("gi")
    gi.require_version("Gst", "1.0")
    gi.require_version("GstApp", "1.0")
    from gi.repository import Gst, GstApp  # noqa: F401

    Gst.init(None)
    needed = "rtpjitterbuffer rtpptdemux rtpopuspay rtpopusdepay opusenc opusdec rtpvp8pay rtpvp8depay vp8enc vp8dec videorate".split()
    if not all(Gst.ElementFactory.find(name) for name in needed):
        pytest.skip("GStreamer plugins missing")
    sender = Gst.parse_launch(
        "appsrc name=mic is-live=true format=time do-timestamp=true caps=audio/x-raw,format=S16LE,rate=48000,channels=1,layout=interleaved "
        "! audioconvert ! opusenc frame-size=20 ! rtpopuspay pt=97 ! appsink name=sound emit-signals=true sync=false "
        "appsrc name=cam is-live=true format=time do-timestamp=true caps=video/x-raw,format=I420,width=160,height=96,framerate=30/1 "
        "! vp8enc deadline=1 ! rtpvp8pay pt=96 ! appsink name=pictures emit-signals=true sync=false")
    pipe = Gst.parse_launch(
        "appsrc name=a is-live=true format=time do-timestamp=true caps=application/x-rtp ! rtpjitterbuffer name=ja latency=200 ! rtpptdemux name=da "
        "appsrc name=v is-live=true format=time do-timestamp=true caps=application/x-rtp ! rtpjitterbuffer name=jv latency=200 ! rtpptdemux name=dv "
        "rtpopusdepay name=pa ! opusdec plc=true ! audioconvert ! audioresample "
        "! appsink name=out caps=audio/x-raw,format=F32LE,rate=16000,channels=2,layout=interleaved "
        "rtpvp8depay name=pv ! vp8dec ! videoconvert ! videorate "
        "! appsink name=view drop=true max-buffers=1 caps=video/x-raw,format=BGR,framerate=30/1 emit-signals=true")
    caps = dict(a=Gst.Caps.from_string("application/x-rtp,media=audio,clock-rate=48000,encoding-name=OPUS,payload=97"),
                v=Gst.Caps.from_string("application/x-rtp,media=video,clock-rate=90000,encoding-name=VP8,payload=96"))
    for k, one in caps.items():
        for name in ("j", "d"):
            pipe.get_by_name(name + k).connect("request-pt-map", lambda *_, one=one: one)
        pipe.get_by_name("d" + k).connect("pad-added", lambda _, pad, k=k: pad.link(pipe.get_by_name("p" + k).get_static_pad("sink")))

    def carry(sink, into):
        packet = sink.emit("pull-sample").get_buffer().copy_deep()
        packet.pts = packet.dts = Gst.CLOCK_TIME_NONE
        pipe.get_by_name(into).emit("push-buffer", packet)
        return Gst.FlowReturn.OK

    sender.get_by_name("sound").connect("new-sample", carry, "a")
    sender.get_by_name("pictures").connect("new-sample", carry, "v")
    return Gst, sender, pipe


def test_both_ways_work_where_the_jitter_buffers_do_not_say_what_they_carry():
    Gst, sender, pipe = receiver()
    view, heard, seen, white = pipe.get_by_name("view"), [], [], {}

    def arrived(sink):
        buffer = sink.emit("pull-sample").get_buffer()
        seen.append((time.monotonic(), buffer.extract_dup(0, 1)[0]))
        return Gst.FlowReturn.OK

    view.connect("new-sample", arrived)
    pipe.set_state(Gst.State.PLAYING)
    sender.set_state(Gst.State.PLAYING)
    begin, stream, click, over = time.monotonic(), None, [], threading.Event()

    def speak():
        """Sound comes by itself. A burst would be another matter: the quick way lets go of what is older than 40 ms."""
        for k in range(1000):
            if over.wait(max(0., begin + k * .02 - time.monotonic())):
                return
            block = np.zeros(960, np.int16)
            if k == 150:
                block[:480] = 12000 * np.sin(np.arange(480) / 4)
                click.append(time.monotonic())
            sender.get_by_name("mic").emit("push-buffer", Gst.Buffer.new_wrapped(block.tobytes()))

    threading.Thread(target=speak, daemon=True).start()
    turns = {40: "ordinary", 80: "quick", 120: "quicker", 160: "ordinary"}
    try:
        for k in range(210):
            if k == 30:
                stream = delays.Stream(SimpleNamespace(audio=SimpleNamespace(_pipeline_record=pipe), camera=SimpleNamespace(_appsink_video=view)))
                stream.tap(lambda pcm, at, _: heard.append((at, np.frombuffer(pcm, np.int16))))
                assert stream.waits == [200]
            if k in turns:
                stream.pictures(turns[k])
            bright = k - 25 in turns or k - 26 in turns or k - 27 in turns
            if k - 25 in turns:
                white[turns[k - 25], k] = time.monotonic()
            picture = bytes([235 if bright else 16]) * (160 * 96) + bytes([128]) * (160 * 96 // 2)
            sender.get_by_name("cam").emit("push-buffer", Gst.Buffer.new_wrapped(picture))
            time.sleep(max(0., begin + (k + 1) / 30 - time.monotonic()))
        time.sleep(.3)
        waits = [next(t for t, y in seen if t > at and y > 150) - at for at in white.values()]
        first, quick, quicker, last = waits
        assert first > .19 and last > .19 and quick < first - .1 and quicker < quick - .015, waits
        assert view.get_property("sync") and not stream.rate.get_property("drop-only")
        assert next(at for at, x in heard if np.abs(x.astype(float)).max() > 3000) - click[0] < .16 and stream.sound.fault is None
        told = stream.counters()
        assert told["ordinary"]["pushed"] > 200 and told["quick"]["pushed"] > 150 and told["pictures"]["pushed"] > 150 and len(stream.arrived) > 150
        stream.close()
    finally:
        over.set()
        sender.set_state(Gst.State.NULL)
        pipe.set_state(Gst.State.NULL)


def evening(ordinary, quick, sounds=None, **more):
    """What ``work_out`` takes, with sound as late as asked in each round: (until it was there, what its stamp says). Rounds begin at 50, 64 and so on."""
    sounds, long = sounds or short_round(0, lambda word: np.random.default_rng(5).normal(0, 1, 9000) * np.hanning(9000))
    pcm = np.zeros(14 * RATE)
    clean = delays.resample_poly(delays.laid(sounds, long), 2, 3)
    pcm[RATE:RATE + len(clean)] = .3 * clean
    pieces = ((pcm + np.random.default_rng(1).normal(0, .001, len(pcm))) * 32767).astype(np.int16).reshape(-1, 320)

    def tape(rounds):
        one = delays.Tape()
        for n, (late, stamped) in enumerate(rounds):
            for k, piece in enumerate(pieces):
                one.add(piece, 50 + 14 * n + k * .02 + stamped, given=50.02 + 14 * n + k * .02 + late)
        return one.arrays()

    none = dict(pushed=0)
    counters, n = dict(ordinary=none, quick=none, pictures=none), range(len(ordinary))
    return dict(rounds=[dict(how="ordinary", way="ordinary", number=0, began=50. + 14 * i, spoke=50.8 + 14 * i, over=62. + 14 * i, before=counters, after=counters) for i in n],
                program=[(sounds, long)], tapes=dict(mic=tape([(.01, .03)] * len(n)), ordinary=tape(ordinary), quick=tape(quick), own=delays.Tape().arrays()),
                clock=[], wall=0., pictures=[], eyes=[], engine=None, arrived=[], told=[], beats=[], named=[], words=[], faults={},
                mac=dict(late=.03, sure=.004), refresh=1 / 120, guess=dict(delays.GUESS), drawn=dict(drawn=1000, too_late=1, skipped=0)) | more


def claps_and_bangs(number, say):
    sounds = [delays.Sound("click", 1.5 + t, delays.click(k)) for k, t in enumerate((0, .45, 1.05, 1.5, 2.1, 2.55))]
    sounds += [delays.Sound("bang", 5.2, delays.bang(number))]
    sounds += [delays.Sound("clap", 7. + k * delays.CLAP_S, delays.clap(k), str(k + 1)) for k in range(3)]
    return [*sounds, delays.Sound("music", 8.6, delays.music(1.5))], 10.2


@pytest.mark.parametrize("late", (.02, .15, .33, .56, .7))
def test_the_second_clap_is_not_taken_for_the_third_when_sound_is_later_than_the_ears_were_told(late):
    """The ears date a sound by the delay they were given. When that was 0.19 s off, a clap told after 600 ms was said to take 250."""
    sounds, long = claps_and_bangs(0, None)
    told = [(way, kind, 51 + at + late - delays.GUESS[way], 51 + at + late + .04) for way in delays.WAYS for kind, at in (("bang", 5.2), ("clap", 7.35))]
    beats = [(way, 51 + 8.6 + 4.5 + late - delays.GUESS[way], 51 + 8.6 + 4.1) for way in delays.WAYS]
    named = [(way, "clap", 51 + 7. + late - delays.GUESS[way], 51 + 7. + late + .5) for way in delays.WAYS]
    report = delays.work_out(evening([(late, late)], [(late, late)], (sounds, long), told=told, beats=beats, named=named))
    for way in delays.WAYS:
        one = report["sound"][way]
        assert one["to a clap"]["median_ms"] == one["to a bang being told"]["median_ms"] == pytest.approx(1000 * late + 40, abs=2)
        assert one["to its name"]["median_ms"] == pytest.approx(1000 * late + 500, abs=2)
        assert one["beats are told too late by"]["median_ms"] == pytest.approx(0, abs=2)


def test_a_network_that_is_slower_in_one_round_than_in_the_next_makes_a_number_less_sure():
    """Hundreds of frames of one round share its weather. 80 ms apart, two rounds do not make a median that is sure to 6."""
    steady = delays.work_out(evening([(.35, .35)] * 2, [(.15, .15)] * 2))["sound"]
    assert steady["ordinary"]["to its frame"]["sure_ms"] < 8 and steady["quick"]["stamp"]["usable"]
    moody = delays.work_out(evening([(.31, .31), (.39, .39)], [(.15, .15)] * 2))["sound"]
    assert moody["ordinary"]["to its frame"]["sure_ms"] > 70 and not moody["ordinary"]["stamp"]["usable"] and moody["quick"]["stamp"]["usable"]


def with_own_voice(data, begin=100., back=.6):
    """The same evening, and at its end Loopy's clicks. Every microphone has them ``back`` seconds after Loopy's speaker was to play them."""
    clicks, long = delays.own_voice()
    clean = .3 * delays.resample_poly(np.pad(delays.laid(clicks, long), (0, 2 * delays.SPOKEN)), 2, 3)
    pcm = ((clean + np.random.default_rng(4).normal(0, .001, len(clean))) * 32767).astype(np.int16)
    for name in ("own", "mic", *delays.WAYS):
        tape, at = delays.Tape(), begin + (0 if name == "own" else back)
        for k, piece in enumerate(pcm[:len(pcm) // 320 * 320].reshape(-1, 320)):
            tape.add(piece, at + k * .02, given=at + k * .02 + .02)
        data["tapes"][name] = {k: v if k == "rate" else np.concatenate([data["tapes"][name][k], v]) for k, v in tape.arrays().items()}
    return data


def test_loopys_own_voice_is_no_surer_than_the_network_was_all_evening():
    """It is played once, at the end. A few seconds cannot know that the way was 80 ms shorter before."""
    calm = delays.work_out(with_own_voice(evening([(.35, .35)] * 2, [(.15, .15)] * 2)))
    one = calm["sound"]["ordinary"]["Loopy's own voice, back again"]
    assert one["usable"] and one["least_ms"] == pytest.approx(600, abs=1) and delays.follows(calm | dict(pictures=dict(ordinary={
        "to the eyes' answer": {}, "to its frame": {}})))["ordinary"]["room_worker.LOOP_S"] == .55
    moody = delays.work_out(with_own_voice(evening([(.31, .31), (.39, .39)], [(.15, .15)] * 2)))["sound"]
    assert not moody["ordinary"]["Loopy's own voice, back again"]["usable"] and moody["quick"]["Loopy's own voice, back again"]["usable"]


def test_pictures_count_only_with_somebody_in_them_and_a_dial_that_was_drawn_in_time():
    at = 53 + np.arange(120) / 15
    shown = (at - .35) % 2
    pictures, arrived = [(t, "ordinary", s) for t, s in zip(at.tolist(), shown.tolist(), strict=True)], at.tolist()
    seen = dict(pictures=pictures, arrived=arrived)
    one = delays.work_out(evening([(.3, .3)], [(.1, .1)], eyes=[(t, t + .03, 1) for t in at.tolist()], **seen))["pictures"]["ordinary"]
    assert one["to its frame"]["usable"] and one["to the eyes' answer"]["usable"]
    assert one["to the eyes' answer"]["median_ms"] == pytest.approx(one["to its frame"]["median_ms"] + 30, abs=.2) == pytest.approx(380 - 14.2, abs=.2)
    empty = delays.work_out(evening([(.3, .3)], [(.1, .1)], eyes=[(t, t + .03, 0) for t in at.tolist()], **seen))["pictures"]["ordinary"]
    assert empty["to its frame"]["usable"] and not empty["to the eyes' answer"]["usable"]
    late = evening([(.3, .3)], [(.1, .1)], eyes=[], **seen) | dict(drawn=dict(drawn=1000, too_late=300, skipped=20))
    assert "32% of the dial" in delays.work_out(late)["pictures"]["ordinary"]["to its frame"]["why"]


def test_a_clock_that_stands_still_is_not_believed():
    rows = [(100. + k, 100.01 + k + .003 * (k % 3), 1000100.355 + k) for k in range(60)]  # 0.35 s ahead
    good = delays._clocks(dict(clock=rows, wall=1000000.), [])
    assert good["robot_ahead_ms"] == pytest.approx(350, abs=.1) and good["sure_ms"] == 5
    frozen = delays._clocks(dict(clock=[(a, b, 1000100.355) for a, b, _ in rows], wall=1000000.), [])
    assert frozen["robot_ahead_ms"] is None and "contradict" in frozen["why"]


def test_what_stopped_it_is_in_the_report_too(tmp_path, monkeypatch, capsys):
    async def open_(self, tell):
        raise delays.Trouble("Somebody is connected to the robot already")

    monkeypatch.setattr(delays.StandIn, "open", open_)
    monkeypatch.setattr(delays, "round_of", short_round)
    assert delays.main(["--dry-run", "--rounds", "2", "--sessions", str(tmp_path)]) == 1
    folder, = tmp_path.iterdir()
    assert "already" in json.loads((folder / "report.json").read_text())["ended_early"] and "already" in capsys.readouterr().out
    assert delays.main(["--again", str(folder)]) == 1 and "no sound" in capsys.readouterr().out
    assert delays.main(["--dry-run", "--rounds", "2", "--sessions", str(tmp_path)]) == 1 and len(list(tmp_path.iterdir())) == 2  # in the same second
    for wrong in ("0", "9"):
        with pytest.raises(SystemExit):
            delays.main(["--dry-run", "--rounds", wrong])


def test_stamps_that_the_first_frames_have_misled_are_not_used():
    """MicrophoneIngress takes the earliest frame for the measure of all others. One that was not held back yet makes them seem 0.2 s older."""
    report = delays.work_out(evening([(.35, .17)], [(.15, .17)]))
    assert report["sound"]["ordinary"]["to its frame"]["median_ms"] == pytest.approx(360, abs=2)
    assert "older than the frames" in report["sound"]["ordinary"]["stamp"]["why"]
    quick = report["sound"]["quick"]["stamp"]
    assert quick["median_ms"] == pytest.approx(170, abs=2) and "older" not in quick["why"]  # too short to be sure, but not wrong
