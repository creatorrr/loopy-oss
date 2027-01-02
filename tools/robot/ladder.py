#!/usr/bin/env python3
"""The motion ladder: the first movements of the new body (``--body-motion stream``) on the real robot, one rung at a time.

    python tools/robot/ladder.py --dry-run                    the whole way with the gym's motors, then again with every trouble
    python tools/robot/ladder.py --robot "$LOOPY_HOST" --yes-the-robot-is-clear 13:52 --rung 0
    python tools/robot/ladder.py --robot "$LOOPY_HOST" --yes-the-robot-is-clear 13:52 --rung 1-4
    python tools/robot/ladder.py --robot "$LOOPY_HOST" --yes-the-robot-is-clear 13:52 --beds      two ways to bed, three times each in turn, two minutes
    python tools/robot/ladder.py --robot "$LOOPY_HOST" --yes-the-robot-is-clear 13:52 --slow      six slow ways, each twice in a row: as planned and without creeping, two minutes
    python tools/robot/ladder.py --robot "$LOOPY_HOST" --yes-the-robot-is-clear 13:52 --long      three rounds of two long slow stretches, one of them without creeping, with a sign before each, two and a half minutes
    python tools/robot/ladder.py --robot "$LOOPY_HOST" --yes-the-robot-is-clear 13:52 --downs --ask DIR   the face sinks slowly, six times twice, and a screen asks which was calmer (python tools/robot/downs.py DIR)
        ... --downs --ask DIR --against ways:one      any two of Play's --glide against each other, four times from proud to tender and once each other way

Each rung is climbed only after the one before has passed, in this run or in an earlier one of the last day. Rung 8 is the
End and always comes last. No camera, no sound, no model and no cloud: the host, the body policy, StreamBody, the motion
writer, the health watch, the link recovery and the End are the ones of Play, and only what they talk to is replaced here.

Whatever goes wrong, the body stops and the production End follows: tuck, measure the tuck, motors off, read all nine. When
that is impossible the motors stay on, the head is held where it is, and the last line and exit code 3 say so. Motors that
somebody else has switched off stay off: exit code 4, and the head has to be laid down by hand. Gains, currents and firmware
are never written, and neither ``goto_target`` nor ``play_move`` is ever called.

Exit codes: 0 climbed and put away, 1 stopped early and put away or never started, 2 wrong arguments, 3 the motors may be on,
4 the motors are off and the head is not tucked.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import gc
import json
import logging
import math
import os
import queue
import random
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import warnings
from collections import deque
from dataclasses import astuple, replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from websockets.exceptions import WebSocketException

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "research/body-gym")]

from body_gym.v70.plant import SERVO, Plant, Servo, joints, shake, world  # noqa: E402
from scipy.signal import butter, sosfiltfilt  # noqa: E402

from loopy.contracts.performance import read_performance  # noqa: E402
from loopy.devices.devices import (  # noqa: E402
    GUEST,
    owner_lock_path,
    robot_owner,
    shared_lock_path,
)
from loopy.devices.health import RobotHealth  # noqa: E402
from loopy.motion import reach  # noqa: E402
from loopy.motion.bank import Bank  # noqa: E402
from loopy.motion.body import SLEEP, BodyState, Pose  # noqa: E402
from loopy.motion.body_policy import BodyPolicy  # noqa: E402
from loopy.motion.expression import FIELDS  # noqa: E402
from loopy.motion.glide import HOW  # noqa: E402
from loopy.motion.mirror import Look  # noqa: E402
from loopy.motion.motion import (  # noqa: E402
    Motion,
    initial_pose,
    pose_from_measurement,
)
from loopy.motion.motion_stream import (  # noqa: E402
    _IDLE_TURN,
    CARRY_S,
    EARS,
    OUT,
    PAST,
    Beat,
    Shell,
    _carried,
)
from loopy.motion.stream_body import Reaction, StreamBody  # noqa: E402
from loopy.perception.watching import NOTHING, Known, Person  # noqa: E402
from loopy.recording.session_recorder import ROOT as SESSIONS  # noqa: E402
from loopy.runtime.app import health_snapshot, health_watch, motor_writer  # noqa: E402
from loopy.runtime.hardware import (  # noqa: E402
    HardwareController,
    is_tucked,
    verify_fold,
)
from loopy.runtime.host import LoopyHost  # noqa: E402
from loopy.runtime.link import (  # noqa: E402
    RECOVERABLE_MOTION_FAULTS,
    MotionRecovery,
    OutagePolicy,
    SdkLink,
)
from loopy.runtime.runtime import Channel, Effect, Source  # noqa: E402
from tools.robot.looked import just_now  # noqa: E402

LOG = logging.getLogger("loopy.ladder")
ROBOT_ID = os.environ.get("LOOPY_HARDWARE_ID", "configure-your-reachy")
BANK = ROOT / "research/body-gym/body_gym/v70/starter_bank.npz"
ROLL, PITCH, YAW, BODY, RIGHT, LEFT, X, Y, Z = range(9)

# When to stop. All of these are set before anything moves. In the six Play sessions of December that the gym's motors were
# fitted to, 47 minutes, the limits on where the body is would have called out once, and then the torso did not turn.
CLEAR_MM = reach.CLEARANCE_MM - .05  # predicted. The table itself wobbles by this much between its nodes
STALE_S = .5  # without a measurement. The daemon sends 50 a second
FROZEN_S, FROZEN_DEG = .8, 8.  # measurements that do not change although the command has gone this far since. Friction may hold a neck for 6
OFF_DEG = np.array([10., 10., 10., 10., 40., 40.])  # farther than this from all that was sent lately and from what the gym makes of it
OFF_M, OFF_S = .025, .6  # and for this long. The first three count together
LATE_S, OFTEN_LATE_S, OFTEN = .3, .06, 8  # one tick this late, or so many of these within a second
HOT_C = 55
SLOWEST_HZ = 25.
LISTEN_S, QUIET_S = 10., 60.  # of rung 0 and of rung 1
TRIPS = 5  # of the writer within ten seconds. Then it cannot be helped
END_S = 240.  # how long to go on trying to put it away
FRESH_PASS_S = 24 * 3600.

NAMES = ("read everything", "wake and hold", "the known nod", "looks", "gestures", "stops", "dance", "company", "the End", "two ways to bed", "slow ways", "long stretches", "the face goes down")
BEDS, SLOW, LONG, DOWNS = 9, 10, 11, 12  # beside the ladder, for ``--beds``, ``--slow``, ``--long`` and ``--downs``
WAITS_S = 45.  # so long somebody has to say which was calmer
ASKS = None  # the folder in which a screen finds what to show, and puts what somebody has said (downs.py)
AGAINST = None  # two of ``glide.HOW`` that ``--downs`` compares. Without it that is as planned and without creeping
# What she does slowly: how long it takes, and in which mood she holds herself before and after.
WAYS = {"up into another posture": (CARRY_S, "calm", "proud"), "down into another posture": (CARRY_S, "proud", "calm"), "bowing into another posture": (CARRY_S, "calm", "tender"),
        "down after company": (6., "calm", "calm"), "breath alone": (5.5, "calm", "calm"), "breath in lively company": (5.5, "calm", "calm")}
SETTLES_S = 2.  # between two of them
STRETCH = (("", 4.5), ("proud", 4.6), ("tender", 4.6), ("calm", 4.6))  # a breath at rest, and then from one posture into the next, with nothing quick in between
DOWN = (("proud", "tender"), ("calm", "tender"), ("proud", "calm"))  # slow ways on which the face sinks, the longest first
LOOKS_S, CALLED_S = 5.2, 1.6  # one of them with a moment after it, and so long before she moves its letter is on the screen
WIDE, SPREADS_S, STANDS_S = 95., 1.5, 1.8  # how far out both ears go for a sign, how long that takes one way, and until the springs hang still again
AHEAD = 0., -10.  # yaw and pitch
SHAKES_DPS = 1.5  # more than this can be seen of a head that hardly moves
POINTS = [(0, -9), (28, -9), (28, -18), (0, -18), (-28, -18), (-28, -9), (-28, 0), (0, 0), (28, 0)]  # yaw, pitch
GESTURES = dict(nod="pitch", shake="yaw", tilt="roll", laugh="pitch", startle="right", droop="pitch", listen="roll", greet="")
MOMENTS = dict(shake=(.4, .62, .85, 1.1), look=(.25, .35, .5, .7), groove=(1.6, 2.15, 2.6, 3.3))  # seconds after it was asked for
ORDERS = ("stop", "hold", "release", "interrupt")
PERIOD_S = .6  # 100 beats a minute


class Trouble(Exception):
    """The ladder ends here. ``Ladder.trouble`` says why."""


def say(text):
    """Print, also into a terminal that has been closed."""
    try:
        print(text, flush=True)
    except (OSError, ValueError):
        with contextlib.suppress(OSError, ValueError):  # what is left to print goes nowhere, or the exit code would be another
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())


# ----- the robot, and the one that stands in for it -----------------------------------------------


def lines_open(address):
    """Whoever on this machine, or on the Mac around it, has a connection to the robot. The daemon does not tell who listens."""
    found = []
    if GUEST or sys.platform == "darwin":
        ask = ["sh", "-c", 'exec /usr/sbin/lsof -nP -i "@$0"', address]
        out = subprocess.run([*["mac"] * GUEST, *ask], cwd=ROOT, capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
        if out.returncode not in (0, 1) or out.stderr.strip():
            raise RuntimeError(f"Cannot tell who on the Mac is connected to the robot: {out.stderr.strip()[:200]}")
        found += [" ".join(line.split()[:2]) + " on the Mac" for line in out.stdout.splitlines()[1:] if "ESTABLISHED" in line or " UDP " in line]
    if sys.platform != "darwin":
        out = subprocess.run(["ss", "-Hntup", "state", "established", "dst", address], capture_output=True, text=True, timeout=10, check=True)
        found += [line.split("users:")[-1].strip() + " here" for line in out.stdout.splitlines()]
    return sorted(set(found))


@contextlib.contextmanager
def owned():
    """The project's lock, and after it the robot's own, which other repositories look at too. A linked worktree seen from the Mac cannot
    name the checkout that Play locks, so that one is looked for beside it."""
    locks, link = {owner_lock_path(ROOT, ROBOT_ID).resolve()}, ROOT / ".git"
    if link.is_file():
        main = ROOT.parent / Path(link.read_text().split("gitdir:")[-1].strip()).parents[2].name
        if (main / ".git").is_dir():
            locks.add((main / ".reachy-app.lock").resolve())
    with robot_owner(*sorted(locks), shared_lock_path(ROBOT_ID)):
        yield


class Robot:
    """The daemon on the network. The SDK carries targets and the measured pose, plain reads the rest."""

    def __init__(self, address):
        self.address, self.health = address, RobotHealth(address)
        self.samples, self.mini, self.closed = deque(), None, threading.Event()

    def meet(self):
        """Its verified state, and everybody else who controls it or listens to it as far as that can be known. Before anything is opened."""
        found = lines_open(self.address)
        state = health_snapshot(self.health, ROBOT_ID)
        lock = self.health.get("/api/daemon/robot-app-lock-status")
        if lock.get("state") != "free":
            found.append(f"{lock.get('state')} {lock.get('holder_name') or ''}".strip())
        if self.health.get("/api/move/running"):
            found.append("a movement that the daemon is playing")
        return state, found

    def __enter__(self):
        from reachy_mini import ReachyMini
        from reachy_mini.media.media_manager import MediaBackend, MediaManager

        class Quiet(ReachyMini):
            """Opening the SDK sets a policy, and without media it takes camera and microphone from the daemon. Neither is ours to change."""

            def _configure_mediamanager(self, media_backend, log_level):
                return MediaManager(backend=MediaBackend.NO_MEDIA, log_level=log_level)

            def set_automatic_body_yaw(self, enabled):
                return None

        self.mini = Quiet(host=self.address, connection_mode="network", spawn_daemon=False, media_backend="no_media", log_level="WARNING")
        threading.Thread(target=self._listen, name="telemetry", daemon=True).start()
        return self

    def __exit__(self, *_):
        self.closed.set()
        self.mini.client.disconnect()
        self.health.__exit__()

    def _listen(self):
        """The daemon sends joints, head pose and IMU on every one of its 50 ticks a second. A sample counts from when it got here."""
        while not self.closed.is_set():
            client = self.mini.client  # the link recovery may replace it
            if not client.head_pose_received.wait(.2):
                continue
            client.head_pose_received.clear()
            now = time.monotonic()
            try:
                joint, ears = client.get_current_joints()
                pose = pose_from_measurement(client.get_current_head_pose(), dict(body_yaw=joint[0], antennas_position=ears))
                imu = client.get_current_imu_data()
            except Exception as exc:  # what is missing shows as a measurement that never came
                LOG.warning("A measurement could not be read (%s)", type(exc).__name__)
                time.sleep(.05)
                continue
            self.samples.append((now, astuple(pose), None if imu is None else (*imu.accelerometer, *imu.gyroscope)))

    def controller(self, host, door):
        return HardwareController(host, door, self.address, ROBOT_ID)

    def link(self):
        return SdkLink(self.mini, host=self.address, expected_id=ROBOT_ID)

    async def motors(self):
        """Volts, degrees Celsius, milliamperes and gains of all nine, by the project's reader of allowed registers."""
        from websockets.asyncio.client import connect

        from tools.diagnostics.reachy_motor_readings import read_registers

        found = {}
        async with connect(f"ws://{self.address}:8000/api/move/ws/raw/write", proxy=None, open_timeout=3, close_timeout=1) as ws:
            for motor in range(10, 19):
                now, gains = await read_registers(ws, motor, 116, 31), await read_registers(ws, motor, 80, 6)
                found[motor] = dict(volts=int.from_bytes(now[28:30], "little") / 10, celsius=now[30],
                                    milliamperes=int.from_bytes(now[10:12], "little", signed=True),
                                    gains_dip=[int.from_bytes(gains[i:i + 2], "little") for i in (0, 2, 4)])
        return found


AWAY = ("lost", "gone", "cycled")  # nothing gets through


class Puppet:
    """The robot of a dry run: the gym's fitted motors behind the doors of the daemon, on the clock of the dry run.

    ``broken`` is the trouble at work now. ``lost`` and ``gone``: nothing gets through, for a while or for good. ``stale``: only
    the measurements stop. ``frozen``: they go on and never change. ``stuck``: the neck does not turn until it has been pulled
    at in vain and then asked for a moment to be where it is. ``jammed``: something under the chin keeps the head up. ``hot``: a motor
    reports a fault. ``late``: every call takes long. ``off``: somebody switches the motors off. ``cycled``: somebody switches the
    robot off, and on again after a while.
    """

    address = "dry run"

    def __init__(self, seed=7):
        self.plant = Plant(seed, astuple(SLEEP))
        self.samples, self.goal, self.on, self.broken, self.wire = deque(), self.plant.measured, False, "", True
        self.held, self.pulled, self.eased = None, 0., 0
        self.last, self.heard_at = self.plant.measured, -math.inf
        self.sent, self.modes, self.writers = [], [], set()  # what was done to it
        self.mini = self.health = self.client = self

    def __enter__(self):
        self.job = asyncio.get_running_loop().create_task(self._turn(), name="puppet")
        return self

    def __exit__(self, *_):
        self.job.cancel()

    async def _turn(self):
        while True:
            if self.broken in ("off", "cycled"):
                self.on = False
            if self.on:
                row = self.plant.step(self.goal)
                if self.plant.state[Z] < -25:  # the shell carries the head
                    self.plant.state[PITCH] = min(self.plant.state[PITCH], 32.)
                if self.broken == "stuck" and self.held is not None:
                    away = abs(joints(self.goal)[YAW] - self.held[0])
                    self.pulled, self.eased = max(self.pulled, away), self.eased + 1 if away < 2 else 0
                    if self.pulled > 10 and self.eased > 15:
                        self.broken, self.held = "", None
                if self.broken in ("stuck", "jammed"):
                    axes = [YAW] if self.broken == "stuck" else [PITCH, Z]
                    self.held = self.plant.state[axes].copy() if self.held is None else self.held
                    self.plant.state[axes] = self.held
                    row = self.plant.measured = world(self.plant.state).astype(np.float32)
                self.last = row if self.broken != "frozen" else self.last
            if self.wire and self.broken not in (*AWAY, "stale"):
                self.heard_at = time.monotonic()
                self.samples.append((self.heard_at, tuple(map(float, self.last)), None))
            await asyncio.sleep(.02)

    # What the SDK offers.

    def set_target(self, head, body_yaw, antennas):
        if self.broken in AWAY or not self.wire:
            self.wire = False  # and it does not come back by itself
            raise ConnectionError("Lost connection with the server.")
        if self.broken == "late":
            asyncio.get_running_loop().now += .07
        self.goal = astuple(pose_from_measurement(head, dict(body_yaw=body_yaw, antennas_position=list(antennas))))
        self.sent.append((time.monotonic(), self.goal))
        self.writers.add(asyncio.current_task().get_name())

    def get_current_head_pose(self):
        from reachy_mini.utils import create_head_pose

        roll, pitch, yaw, *_, x, y, z = map(float, self.last)
        return create_head_pose(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw, degrees=True)

    # What the daemon offers.

    def get(self, path):
        if self.broken in AWAY:
            raise urllib.error.URLError("no answer")
        at = [float(v) for v in self.last]
        return {
            "/api/daemon/status": dict(hardware_id=ROBOT_ID, state="running", version="dry run",
                                       backend_status=dict(ready=True, error=None, control_loop_stats={})),
            "/api/apps/current-app-status": None,
            "/api/state/full": dict(control_mode="enabled" if self.on else "disabled", body_yaw=math.radians(at[BODY]),
                                    antennas_position=[math.radians(at[RIGHT]), math.radians(at[LEFT])],
                                    head_pose=dict(roll=math.radians(at[0]), pitch=math.radians(at[1]), yaw=math.radians(at[2]),
                                                   x=at[X], y=at[Y], z=at[Z])),
        }[path]

    def set_mode(self, mode):
        self.get("/api/state/full")
        self.modes.append((time.monotonic(), mode))
        if self.on != (mode == "enabled"):  # as the daemon, it takes the measured pose for its goal only when the motors come on
            self.on, self.goal = mode == "enabled", tuple(map(float, self.last))

    async def motors(self):
        return {m: dict(volts=7.4, celsius=70 if self.broken == "hot" and m == 14 else 31, milliamperes=40, gains_dip=[0, 0, 300])
                for m in range(10, 19)}

    def controller(self, host, door):
        puppet = self

        class Dry(HardwareController):
            async def set_mode(self, mode):
                puppet.set_mode(mode)

            async def read_motors(self):
                puppet.get("/api/state/full")
                found = [dict(id=m, torque=puppet.on, error=0x20 if puppet.broken == "hot" and m == 14 else 0) for m in range(10, 19)]
                self.current = self.current | dict(motors=found, measured_at=time.time())
                return found

        return Dry(host, door, self.address, ROBOT_ID, health_factory=lambda _: contextlib.nullcontext(self))

    def link(self):
        puppet = self

        class Dry(SdkLink):
            def transport(self):
                up = puppet.wire and puppet.broken not in AWAY
                return dict(sdk_alive=up, socket_state="OPEN" if puppet.wire else "CLOSED", close_code=None, receiver_alive=puppet.wire)

            def stream_fresh(self, window_s, max_gap_s, *, still, **_):
                return time.monotonic() - puppet.heard_at < max_gap_s and still()

            def antennas(self):
                return [math.radians(puppet.last[RIGHT]), math.radians(puppet.last[LEFT])]

            def connect(self):
                puppet.get("/api/state/full")
                puppet.wire, puppet.broken = True, "" if puppet.broken == "stale" else puppet.broken
                return puppet

            def install(self, client):
                return client

        return Dry(self, host=self.address)


# ----- what stands in for the senses --------------------------------------------------------------


class Silence:
    """The audio bridge of a session without any sound."""

    effect_permitted = capture_listener = playback_listener = None
    has_pending_speech = False
    last_capture = property(lambda self: time.monotonic() - .1)  # there is no microphone that could fall silent, or be ahead of whoever asks

    def request_interrupt(self):
        pass

    revoke_invalid_effects = request_interrupt

    async def finish_flush(self):
        pass

    def stats(self):
        return {}


class Metronome:
    """Ears that hear nothing but a beat, from a given moment on."""

    reports, fault, taps = (), None, ()

    def __init__(self):
        self.first = None

    def beat(self, now):
        if self.first is None:
            return None
        return Beat(self.first + max(0, math.ceil((now - self.first) / PERIOD_S)) * PERIOD_S, PERIOD_S)

    def heard(self, now):
        return []

    def forget(self, now):
        pass


class Somebody:
    """Eyes that see one made-up person sit opposite, a picture every fifteenth of a second and as late as the real ones."""

    LATE_S, FPS, fault = .43, 15, None
    PARTS = (("tilts", 5., 14.), ("nods", 16., 24.), ("sways", 26., 36.))
    EVERY_S = 4.5, 1.6, 3.3  # one of each takes this long, so how late an answer is can only be told up to so many of them

    def __init__(self):
        self.since, self.picture = None, NOTHING

    def forget(self, now):
        self.picture = NOTHING

    def events(self, since):
        return ()

    def head(self, t):
        """Roll, pitch and side, to Loopy's right, down and to its left, ``t`` seconds after they sat down."""
        at = {name: t - a if a <= t < b else 0. for name, a, b in self.PARTS}
        tilts, nods, sways = (2 * math.pi * at[name] / every for (name, *_), every in zip(self.PARTS, self.EVERY_S, strict=True))
        return 16. * math.sin(tilts) ** 3, 7. * (1 - math.cos(nods)), .12 * math.sin(sways)

    def look(self, now):
        """The next picture if there is one by now, as the person in it."""
        number = int((now - self.LATE_S - self.since) * self.FPS) if self.since is not None else 0
        if number <= max(0, self.picture[0]):
            return None
        at = self.since + number / self.FPS
        roll, pitch, side = self.head(at - self.since)
        there = Person("p1", at, self.since, .9, math.degrees(math.atan2(side, 1.1)), 9., 1.1, side, (.42, .3, .58, .62), True, True,
                       roll=roll, pitch=pitch, yaw=0., usual=(0., 0., 0.), known=dict(angles=Known(.9, at)))
        self.picture = number, at, 0., (there,)
        return there


# ----- what was sent, what arrived and what the gym says ------------------------------------------


class Record:
    """Numbers of one session in a private folder: every target sent, every pose measured, and what the gym's motors made of the targets."""

    def __init__(self, folder):
        folder.mkdir(mode=0o700, parents=True)
        self.folder, self.sent, self.read, self.gym, self.gaps, self.turns, self.events = folder, [], [], [], [], [], []
        self.twin, self.twin_at = Plant(pose=astuple(SLEEP)), None
        self.lines, self.broken = (folder / "samples.jsonl").open("x"), None  # ``broken``: why nothing more can be written
        self.waiting = queue.SimpleQueue()
        self.keeper = threading.Thread(target=self._keep, name="record", daemon=True)
        self.keeper.start()

    def command(self, now, pose, gap):
        self.sent.append((now, *pose))
        self.gaps.append(gap)
        self._write("sent", now, pose, gap)
        if self.twin_at is None:
            self.twin.reset(pose)
        behind = 1 if self.twin_at is None else min(50, round((now - self.twin_at) * 50))
        for _ in range(behind):
            self.twin.step(pose)
        self.twin_at = now if self.twin_at is None or behind == 50 else self.twin_at + .02 * behind
        self.gym.append((now, *map(float, self.twin.measured)))

    def measure(self, now, pose, imu):
        self.read.append((now, *pose))
        if imu is not None:
            self.turns.append((now, *imu[3:]))
        self._write("read", now, pose, imu)

    def note(self, now, what, **facts):
        self.events.append(dict(at=round(now, 3), what=what, **facts))
        self._line(self.events[-1])

    def _write(self, kind, now, pose, more):
        row = [round(float(v), 4 if i < 6 else 6) for i, v in enumerate(pose)]
        self._line([kind, round(now, 4), row, more if more is None or isinstance(more, tuple) else round(more, 3)])

    def _line(self, what):
        self.waiting.put(json.dumps(what, default=str) + "\n")

    def _keep(self):
        """Write down what is waiting, in a thread of its own. A disk may take a second over one line, and the body went without
        a target for that long (25 December). A full one ends the ladder, but it must never come between anybody and stopping the body."""
        for line in iter(self.waiting.get, None):
            try:
                self.lines.write(line)
                if self.waiting.empty():
                    self.lines.flush()
            except (OSError, ValueError) as exc:
                self.broken = self.broken or f"{type(exc).__name__}: {exc}"

    def between(self, start, end):
        """(sent, read, gym) as arrays of time and pose, with a little before and after."""
        def cut(rows):
            first = next((i for i in range(len(rows) - 1, -1, -1) if rows[i][0] < start - 1.), 0)
            part = np.array([r for r in rows[first:] if r[0] <= end + .5])
            return part if len(part) else np.zeros((0, 10))
        return cut(self.sent), cut(self.read), cut(self.gym)

    def turned(self, start, end):
        """Degrees from one end to the other about the axis the gyroscope turned most, or None without one. Encoders cannot see the play behind them."""
        rows = np.array([r for r in self.turns[-3000:] if start - .5 <= r[0] <= end])
        if len(rows) < 30 or rows[0, 0] > start:
            return None
        rate = np.degrees(rows[:, 1:] - np.median(rows[rows[:, 0] < start, 1:], axis=0))
        return round(float(np.ptp(np.cumsum(rate * np.gradient(rows[:, 0])[:, None], axis=0), axis=0).max()), 1)

    def close(self, report):
        """``report.json``, and the session as ``python -m body_gym.v70.plant`` reads it to fit the gym's motors anew."""
        self.waiting.put(None)
        self.keeper.join(10.)
        with contextlib.suppress(OSError):
            self.lines.close()
        self.write(report)
        if self.sent and self.read:
            sent, read = np.array(self.sent), np.array(self.read)
            np.savez_compressed(self.folder / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}.npz", sent=sent[:, 0], command=sent[:, 1:], read=read[:, 0],
                                measured=read[:, 1:], gap=np.array(self.gaps), gym=np.array(self.gym)[:, 1:])

    def write(self, report):
        (self.folder / "report.json").write_text(json.dumps(report, indent=1, default=float) + "\n")


AXES = (*FIELDS, "neck")
WORTH = dict(zip(AXES, (2., 2., 2., 2., 6., 6., .0015, .0015, .0015, 2.), strict=True))  # less than this is no movement to compare


def on_grid(rows, t):
    """Every axis, and the yaw of the neck over the torso, at the times ``t``."""
    x = np.stack([np.interp(t, rows[:, 0], rows[:, i]) for i in range(1, 10)], axis=1)
    return np.c_[x, x[:, YAW] - x[:, BODY]]


def lag(asked, got, most=.6, step=.01):
    """Seconds by which ``got`` follows ``asked``, and how alike they are then. (None, 0) when either stands still, and no time
    when they are still growing more alike at ``most``."""
    best, last = (None, 0.), min(round(most / step), len(asked) // 2)
    for k in range(last + 1):
        a, b = asked[:len(asked) - k] - asked[:len(asked) - k].mean(), got[k:] - got[k:].mean()
        size = math.sqrt((a @ a) * (b @ b))
        if size > 1e-9 and (r := float(a @ b) / size) > best[1] + 1e-4:
            best = k, round(r, 3)
    k, alike = best
    return (None if k is None or k == last else round(k * step, 3)), alike


def behind(asked, got, every, step=.01):
    """Seconds by which ``got`` follows an ``asked`` that comes round once in ``every``: from 0 up to that, since a whole round late looks like none."""
    turn = np.exp(-2j * np.pi * step / every * np.arange(len(asked)))
    late = -np.angle(((got - got.mean()) @ turn) * np.conj((asked - asked.mean()) @ turn)) / (2 * np.pi) * every
    return round(float(late % every), 2)


def past_the_end(x, before=30):
    """How far a move went beyond where it came to rest, as a share of its length. None when it was no move from here to there."""
    start, end = np.median(x[:before]), np.median(x[-before:])
    way = end - start
    if abs(way) < .6 * np.ptp(x) or abs(way) < 1e-9:
        return None
    return round(max(0., float(((x - end) * np.sign(way)).max())) / abs(way), 3)


def compare(sent, read, gym, start, end):
    """{axis: what was asked for, what arrived and what the gym says would} between two moments, for each axis that was to move."""
    t, out = np.arange(start, end, .01), {}
    if len(t) < 40 or min(map(len, (sent, read, gym))) < 2:
        return out
    asked, got, says = on_grid(sent, t), on_grid(read, t), on_grid(gym, t)
    for i, axis in enumerate(AXES):
        size = float(np.ptp(asked[:, i]))
        if size < WORTH[axis]:
            continue
        unit, places = (1000., 1) if axis in "xyz" else (1., 1)
        rows = asked[:, i], got[:, i], says[:, i]
        (late, alike), (late_gym, _) = lag(rows[0], rows[1]), lag(rows[0], rows[2])
        travel = [round(unit * float(np.ptp(r)), places) for r in rows]
        out[axis] = dict(asked=travel[0], arrived=travel[1], gym=travel[2], share=round(travel[1] / max(travel[0], .1), 2),
                         lag_s=late, gym_lag_s=late_gym, alike=alike, asked_overshoot=past_the_end(rows[0]), overshoot=past_the_end(rows[1]),
                         gym_overshoot=past_the_end(rows[2]),
                         off_at_rest=round(unit * float(np.median(rows[1][-20:]) - np.median(rows[0][-20:])), 1),
                         gym_off_at_rest=round(unit * float(np.median(rows[2][-20:]) - np.median(rows[0][-20:])), 1))
    return out


def trembling(sent, read, turns, start, end):
    """What the body adds to smooth orders between two moments, 4 to 14 times a second: the head by its gyroscope, in degrees a second, and each
    ear by its encoder, in degrees. The energy is what somebody sees of it in all, since a way that is over sooner has less time to tremble."""
    t = np.arange(start - 1., end + .5, .02)
    band = butter(4, (4., 14.), "band", fs=50, output="sos")
    during = (t >= start) & (t <= end + .3)

    def fast(rows, columns):
        rows = np.array(rows)
        return sosfiltfilt(band, np.stack([np.interp(t, rows[:, 0], rows[:, i]) for i in columns], axis=1), axis=0)

    ears = np.sqrt(((fast(read, (5, 6)) - fast(sent, (5, 6)))[during] ** 2).mean(axis=0))
    out = dict(seconds=round(end - start, 2), right_ear=round(float(ears[0]), 3), left_ear=round(float(ears[1]), 3))
    near = [r for r in turns if start - 1.5 < r[0] < end + 1.]
    if len(near) > 50:  # a dry run has no gyroscope
        head = np.sqrt((np.degrees(fast(near, (1, 2, 3)))[during] ** 2).sum(axis=1))
        out |= dict(head=round(float(np.sqrt((head ** 2).mean())), 2), head_most=round(float(head.max()), 1), head_energy=round(float((head ** 2).sum() * .02), 1),
                    head_lasts=round(float((np.sqrt(np.convolve(head ** 2, np.ones(15) / 15, "same")) > SHAKES_DPS).sum() * .02), 2))
    return out


def as_the_gym_says(axis, slack=1.):
    """Whether about as much arrived as the gym's motors would have made of it. Friction differs by a third from day to day, and
    eight robots that differ that much came to between .7 and 1.2 of it. With more slack a small gesture passes that never arrived.
    Motors that are better than the gym's are no reason to stop."""
    return .5 * axis["gym"] - slack <= axis["arrived"] <= max(1.6 * axis["gym"], 1.3 * axis["asked"]) + slack


def stopping(rows, at, seconds=1.2, pace=4.):
    """(degrees that the head or torso still went, seconds until it stood) after an order at ``at``. None when it never stood."""
    t = np.arange(at - .06, at + seconds, .01)
    x = on_grid(rows, t)[:, :4]
    speed = np.r_[abs(x[6:] - x[:-6]).max(axis=1) / .06, np.zeros(6)][:len(t) - 12]
    still = [i for i in range(len(speed) - 12) if (speed[i:i + 12] < pace).all()]
    rest = still[0] if still else len(t) - 13
    return round(float(abs(x[6:rest + 12] - x[6]).max()), 1), round(rest * .01, 2) if still else None


def fit_motors(sent, read, rounds=9, many=90, most=60.):
    """The gym's five numbers for each axis, and how late it starts, as this session shows them, beside the ones the gym has now.

    At 50 measurements a second the lag can be fitted too. Only the seconds in which much was asked for are used.
    """
    t = np.arange(sent[0, 0], sent[-1, 0], .02)
    u, truth = (joints(np.stack([np.interp(t, rows[:, 0], rows[:, i]) for i in range(1, 10)], axis=1)) for rows in (sent, read))
    usable = (u[:, Z] > -12.5) & (truth[:, Z] > -20)
    gap = np.diff(sent[:, 0], prepend=sent[0, 0])
    for i in np.flatnonzero(gap > .1):  # nothing was sent, so nothing can be learned
        usable &= (t < sent[i - 1, 0]) | (t > sent[i, 0] + 1.)
    moving = np.convolve(np.r_[[0.], shake(u[:-1], u[1:]) + abs(np.diff(u[:, YAW])) * 50 + abs(np.diff(u[:, BODY])) * 50], np.ones(150) / 150, "same")
    keep = usable & (moving >= np.quantile(moving[usable], max(0., 1 - most * 50 / max(1, usable.sum())))) if usable.sum() > 250 else usable
    if keep.sum() < 250:
        return {}
    first, last = np.flatnonzero(keep)[[0, -1]]
    first = max(0, first - 100)
    u, truth, keep = u[first:last + 1], truth[first:last + 1], keep[first:last + 1]
    speed, out = np.r_[[0.], shake(u[:-1], u[1:])], {}

    def follow(axis, p):
        """(ticks, candidates): the axis as motors with these numbers would have moved it."""
        delay, slow, band, gain, offset, loosen = p.T
        servo, back = Servo(np.maximum(slow, .005), band, gain, offset, loosen), delay * 50
        whole, part = back.astype(int), back % 1
        state, rows = servo.target(u[0, axis]) + 0. * band, np.empty((len(u), len(p)))
        for k in range(len(u)):
            a, b = np.maximum(k - whole, 0), np.maximum(k - whole - 1, 0)
            state = servo.follow(state, servo.target((1 - part) * u[a, axis] + part * u[b, axis]), (1 - part) * speed[a] + part * speed[b])
            rows[k] = state
        return rows

    for axis, name in enumerate(FIELDS):
        if np.ptp(u[keep, axis]) < 3:
            continue
        today = np.array([SERVO.delay, SERVO.lag[axis], SERVO.band[axis], SERVO.gain[axis], SERVO.offset[axis], SERVO.loosen[axis]])
        free = .4 if axis in (ROLL, PITCH, YAW, X, Y, Z) else 0.
        low, high = np.array([.02, .01, 0., .7, -6., 0.]), np.array([.2, .35, 9., 1.4, 6., free])
        rng = np.random.default_rng(0)
        guess, best = np.clip(np.r_[[today], rng.uniform(low, high, (many - 1, 6))], low, high), (np.inf, today)
        for _ in range(rounds):
            loss = (np.hypot(1, follow(axis, guess)[keep] - truth[keep, axis, None]) - 1).mean(axis=0)
            order = np.argsort(loss)
            best = min(best, (loss[order[0]], tuple(guess[order[0]])), key=lambda b: b[0])
            elite = guess[order[:12]]
            width = np.maximum(elite.std(axis=0), (high - low) * .004) * .8
            guess = np.clip(elite[rng.integers(0, 12, many)] + rng.normal(size=(many, 6)) * width, low, high)
            guess[0] = best[1]
        error = np.sqrt(((follow(axis, np.array([today, best[1]]))[keep] - truth[keep, axis, None]) ** 2).mean(axis=0))
        names = ("delay_s", "lag_s", "band", "gain", "offset", "loosen")
        out[name] = dict(zip(names, (round(float(v), 3) for v in best[1]), strict=True), gym=dict(zip(names, (round(float(v), 3) for v in today), strict=True)),
                         error=round(float(error[1]), 2), error_with_the_gyms=round(float(error[0]), 2))
    return out


# ----- the ladder ---------------------------------------------------------------------------------


class Door:
    """The last thing before the robot: ``Ladder.send`` looks at every target before it goes out. Everything else passes."""

    def __init__(self, ladder):
        self.ladder = ladder

    def set_target(self, **target):
        self.ladder.send(target)

    def __getattr__(self, name):
        return getattr(self.ladder.robot.mini, name)


class Ladder:
    def __init__(self, robot, record, *, clock=time.perf_counter):
        self.robot, self.record, self.clock = robot, record, clock
        self.trouble, self.rung, self.ended = None, None, None
        self.touched = self.moving = self.closing = False  # the motors were ours to switch, a rung is being climbed, it is over
        self.pieces, self.results, self.jobs, self.count = [], [], [], 0
        self.sent_at, self.late, self.took = None, deque(maxlen=OFTEN), []
        self.measured, self.off_since, self.worst = None, None, (math.inf, None)
        self.recent = deque(maxlen=128)  # (when, *pose) of what was sent, for more than a second
        self.changed_at, self.then = None, None
        self.blind = None  # why the clearance could not be predicted

    # Every target.

    def clearance(self, now):
        """The predicted gap to the shell in mm with the target that is going out, the torso as late as it really is."""
        sent = self.motion.written
        late = np.interp(now - .26, [t for t, _ in sent], [row[BODY] for _, row in sent])
        return float(self.shell.rehearse(np.array([astuple(self.motion.sent)]), np.array([late]), now)[0])

    def send(self, target):
        motion, now = self.motion, time.monotonic()
        try:
            gap = self.clearance(motion.now)
        except Exception as exc:
            gap, self.blind = math.nan, self.blind or f"{type(exc).__name__}: {exc}"
        if self.moving and motion.body.state == BodyState.AWAKE:
            if gap < self.worst[0]:
                self.worst = gap, self.pieces[-1]["what"] if self.pieces else ""
            if not gap >= CLEAR_MM:  # nor when it is not a number
                self.alarm("clearance", (f"the gap to the shell cannot be predicted, {self.blind or gap}" if math.isnan(gap) else
                                         f"{gap:.2f} mm predicted to the shell") + ". That target was not sent")
                self._stand(motion)
                return
        if self.moving and self.sent_at is not None:
            took = now - self.sent_at
            self.took.append(took)
            if took > OFTEN_LATE_S:
                self.late.append(now)
            if took > LATE_S or len(self.late) == OFTEN and now - self.late[0] < 1.:
                self.alarm("late loop", f"{1000 * took:.0f} ms between two targets")
        self.robot.mini.set_target(**target)
        self.sent_at = now
        pose = astuple(motion.sent)
        self.recent.append((now, *pose))
        self.record.command(now, pose, gap)

    def _stand(self, motion):
        """Go on from the last pose that was sent, at rest, as after a recovered link."""
        motion.enabled = False
        motion.reseed(Pose(*self.recent[-1][1:]) if self.recent else motion.pose)
        motion.enabled = True

    # Every measurement.

    async def watch(self):
        """Take in what was measured and compare it with what was sent, fifty times a second."""
        since = time.monotonic()
        while True:
            while self.robot.samples:
                at, pose, imu = self.robot.samples.popleft()
                if not np.isfinite(pose).all():
                    continue  # no measurement
                self.record.measure(at, pose, imu)
                self.measured = at, np.array(pose)
                self._follow(at, np.array(pose))
            now = time.monotonic()
            last = self.measured[0] if self.measured else since
            if self.touched and now - last > STALE_S and self.motion.enabled:
                self.alarm("stale", f"nothing measured for {now - last:.2f} s")
                self.host.withdraw_motion(dict(reason="stale telemetry"))
                self.recovery.note_fault()
            if self.moving:
                fault = self.host.local_fault or self.host.motion_fault or self.host.health_fault or self.policy.error
                if fault or not self.motion.enabled:
                    self.alarm("fault", fault or "motion was switched off")
                elif self.body.total_failures:
                    self.alarm("planner", self.body.broken or "the motion planner failed")
                elif self.record.broken:
                    self.alarm("no record", f"nothing more can be written down, {self.record.broken}")
            await asyncio.sleep(.02)

    def _follow(self, at, pose):
        """Whether the body is where it was sent lately. Friction and weight keep it some degrees away, and it is late."""
        lately = np.array([row for t, *row in (*self.recent, *self.record.gym[-50:]) if at - .45 <= t <= at + .05])
        if not len(lately) or not self.motion.enabled:
            self.off_since = self.then = None
            return
        if self.then is None or (abs(pose - self.then) > 1e-9).any():
            self.changed_at, self.then = at, pose
        elif at - self.changed_at > FROZEN_S and self._went(self.changed_at, at - .3) > FROZEN_DEG:
            self.alarm("stale", f"the measured pose has not changed for {at - self.changed_at:.2f} s")
            self.host.withdraw_motion(dict(reason="frozen telemetry"))
            self.recovery.note_fault()
            return
        off = abs(lately - pose)
        head = np.sqrt((off[:, :3] ** 2).sum(axis=1)).min()
        far = [f"head {head:.0f} degrees"] if head > OFF_DEG[0] else []
        far += [f"{FIELDS[i]} {off[:, i].min():.0f} degrees" for i in (BODY, RIGHT, LEFT) if off[:, i].min() > OFF_DEG[i]]
        far += [f"head {1000 * away:.0f} mm away"] if (away := off[:, X:].max(axis=1).min()) > OFF_M else []
        self.off_since = (self.off_since or at) if far else None
        if far and at - self.off_since > OFF_S:
            self.alarm("stuck", f"for {at - self.off_since:.1f} s away from every recent target: {', '.join(far)}")
            # As the health watch does: no more targets, and nothing lifts this but motors that are set anew.
            self.motion.enabled = False
            self.motion.hold_body()
            self.host.motion_fault = "head_tracking_fault"
            self.off_since = None

    def _went(self, start, end):
        """Degrees that the head or torso was sent about between two moments. A body at rest may well read the same, and it is late."""
        rows = np.array([row[1:5] for row in self.recent if start <= row[0] <= end])
        return float(np.ptp(rows, axis=0).max()) if len(rows) else 0.

    def alarm(self, kind, text):
        """The first trouble ends the ladder. The body stops at once if it still listens."""
        now, first = time.monotonic(), self.trouble is None
        if first:
            self.trouble, self.moving = dict(kind=kind, text=text, rung=self.rung, during=self.pieces[-1]["what"] if self.pieces else ""), False
            if self.touched and self.motion.enabled:
                self.body.end(now, kind)
            say(f"  TROUBLE, {kind}: {text}")
        self.record.note(now, "alarm", kind=kind, text=text, rung=self.rung)

    # Waiting, asking and noting.

    async def until(self, ready, limit, what):
        end = time.monotonic() + limit
        while not ready():
            if self.trouble:
                raise Trouble
            if time.monotonic() > end:
                self.alarm("no answer", f"{what} took more than {limit:g} s")
                raise Trouble
            await asyncio.sleep(.02)

    async def under_way(self, rung):
        """For whoever stands by: when the first movement of a rung begins."""
        while not any(p["rung"] == rung for p in self.pieces):
            await asyncio.sleep(.02)

    async def rest(self, seconds):
        end = time.monotonic() + seconds
        await self.until(lambda: time.monotonic() >= end, seconds + 5, "waiting")

    def ask(self, instruction="Go.", **args):
        """What System 2 asks for goes through this door in Play as well."""
        self.count += 1
        if args.get("perform"):
            read_performance(args["perform"])
        effect = Effect(f"ladder{self.count}", self.host.runtime.snapshot.scope, Source.PRIMARY, Channel.MOTION, "direct_body", time.monotonic() + 60.)
        reply = self.host.outputs.body_tool(effect, dict(instruction=instruction, **args))
        if reply["status"] == "rejected":
            self.alarm("refused", reply["result"])
            raise Trouble

    async def perform(self, *steps, limit=20.):
        self.ask(perform=dict(steps=list(steps)))
        run = self.body.run
        await self.until(lambda: run.outcome, limit, steps[0]["skill"])
        return run.outcome

    @contextlib.contextmanager
    def piece(self, what, axis="", **facts):
        """One movement with its name. The report compares what was sent and measured in between."""
        self.pieces.append(p := dict(rung=self.rung, what=what, axis=axis, start=time.monotonic(), end=None, **facts))
        self.record.note(p["start"], "begin", rung=self.rung, piece=what)
        try:
            yield p
        finally:
            p["end"] = time.monotonic()

    async def maintain(self, action, limit=70.):
        """One order to the hardware controller of Play. None when it has been carried out, or the reason why not."""
        if self.hardware.busy or not self.hardware.queue.empty():
            return "the hardware controller is busy"
        self.count += 1
        ident, self.sent_at = f"ladder-{action}-{self.count}", None
        self.record.note(time.monotonic(), action)
        self.hardware.submit(ident, action)
        end = time.monotonic() + limit
        while time.monotonic() < end:
            now = self.hardware.current
            if now.get("operation") == ident and now["status"] in ("completed", "failed"):
                return None if now["status"] == "completed" else now["reason"] or "it failed"
            await asyncio.sleep(.05)
        return "no answer from the hardware controller"

    # Up and down.

    async def climb(self, rungs):
        """Climb these rungs in order. At the end the motors are off, or the report says that they are not."""
        with self.robot:
            state = await asyncio.to_thread(health_snapshot, self.robot.health, ROBOT_ID)
            self._build(state, enabled=rungs == [8] and state["control_mode"] == "enabled", glide="all" if rungs in ([SLOW], [LONG], [DOWNS]) else "off")
            gc.collect()  # what is here stays, and to look through it again would take 50 ms in the middle of some movement
            gc.freeze()
            await self.host.start()
            self.jobs = [asyncio.create_task(job, name=name) for name, job in dict(
                hardware=self.hardware.run(), outputs=self.host.outputs.watch(), policy=self.policy.run(), recovery=self.recovery.run(),
                writer=self._write(), telemetry=self.watch(),
                health=health_watch(self.host, self.robot.health, ROBOT_ID, clock=time.monotonic, outage=OutagePolicy())).items()]
            for job in (*self.jobs, self.host.maintenance_task):
                job.add_done_callback(self._job_ended)
            try:
                for rung in rungs:
                    if rung == 8 or not await self._climb_one(rung):
                        break
            except Trouble:
                pass
            except Exception as exc:
                LOG.exception("The ladder failed")
                self.alarm("error", f"{type(exc).__name__}: {exc}")
            finally:
                await self._put_away(rungs == [8])
                gc.unfreeze()
        return self.report()

    def _build(self, state, enabled, glide="off"):
        """Play's parts as ``loopy.runtime.app`` puts them together. Nothing is sent until motion is enabled."""
        robot, motion = self.robot, Motion(initial_pose(self.robot.mini, state), enabled=enabled, reach_model="refined", halfway=True)
        motion.now = time.monotonic()
        host = LoopyHost(Silence(), motion, None, clock=time.monotonic)
        self.motion, self.host, self.shell = motion, host, Shell(motion.reach)
        host.motion_configured, host.connection_mode = True, "network"
        self.hardware = host.hardware = robot.controller(host, Door(self))

        def read_pose():
            return Pose(*map(float, self.measured[1])) if self.measured else motion.pose

        motion.movements.read_pose = read_pose
        self.policy = host.body_policy = motion.body_policy = BodyPolicy(host, SimpleNamespace(uses_conversation=True), read_pose, fixes=True)
        self.ears, self.eyes = Metronome(), Somebody()
        self.body = self.policy.stream = StreamBody(self.policy, motion, Bank(BANK), ears=self.ears, eyes=self.eyes, seed=3, clock=self.clock, glide=glide)
        self.recovery = host.motion_recovery = MotionRecovery(host, robot.link(), lambda: health_snapshot(robot.health, ROBOT_ID), clock=time.monotonic)

    async def _write(self):
        """Play's writer. What it trips over ends the ladder, but the End needs a writer, so it goes on from where the body was sent last."""
        trips = deque(maxlen=TRIPS)
        while True:
            try:
                await motor_writer(self.host, self.robot.mini, recovery=self.recovery)
            except Exception as exc:
                LOG.exception("The writer tripped")
                trips.append(time.monotonic())
                self.alarm("fault", f"the writer tripped, {type(exc).__name__}: {exc}")
                if len(trips) == TRIPS and trips[-1] - trips[0] < 10:
                    raise
                with contextlib.suppress(Exception):  # or else the End sets the motors anew
                    if self.motion.enabled:
                        self._stand(self.motion)
                await asyncio.sleep(.02)

    def _job_ended(self, job):
        if not self.closing and not job.cancelled():
            self.alarm("fault", f"{job.get_name()} stopped" + (f", {type(exc).__name__}: {exc}" if (exc := job.exception()) else ""))

    async def wake(self):
        """The production start: motors on from the measured pose, then the ordinary wake. Rung 0 may have passed yesterday, so it looks again."""
        if not any(r["rung"] == 0 for r in self.results) and (why := self._judge0(None, await self._rung0(3.))):
            self.alarm("not ready", why)
            raise Trouble
        if self.trouble:  # somebody may have said stop while it looked
            raise Trouble
        self.touched = True
        if reason := await self.maintain("enable_motors"):
            self.alarm("motors", reason)
            raise Trouble
        self.moving = True
        reply = self.host.command(dict(id="ladder-wake", command="wake", expected_epoch=self.host.runtime.snapshot.scope.epoch))
        if not reply["accepted"]:
            self.alarm("wake", reply["reason"])
            raise Trouble
        await self.until(lambda: self.motion.body.state == BodyState.AWAKE and self.policy.active(), 25, "the wake")
        await self.rest(2.)

    async def _climb_one(self, rung):
        self.rung = rung
        say(f"rung {rung}, {NAMES[rung]}")
        first, facts = len(self.pieces), dict()
        try:
            if rung and not self.touched:
                await self.wake()
            facts = await getattr(self, f"_rung{rung}")() or {}
            if rung:
                await self.rest(.5)
                facts["motors"] = await self._motors()
        except Trouble:
            facts["why"] = f"{self.trouble['kind']}: {self.trouble['text']}"
        done = [p for p in self.pieces[first:] if p["end"] is not None]
        for p in done:
            p["axes"] = await asyncio.to_thread(compare, *self.record.between(p["start"], p["end"]), p["start"], p["end"])
            p["gyroscope"] = self.record.turned(p["start"], p["end"]) if p["end"] - p["start"] < 10 else None
        why = facts.pop("why", None) or await asyncio.to_thread(getattr(self, f"_judge{rung}", lambda *_: None), done, facts)
        self.results.append(dict(rung=rung, name=NAMES[rung], passed=why is None, why=why, **facts, pieces=done))
        for p in done:
            self._tell(p)
        say(f"  {'passed' if why is None else 'NOT PASSED: ' + why}")
        return why is None

    @staticmethod
    def _tell(p):
        axis = p["axes"].get(p["axis"]) or max(p["axes"].values(), key=lambda a: a["asked"], default=None)
        name = next((n for n, a in p["axes"].items() if a is axis), "")
        if axis is not None and "order" not in p:
            say(f"  {p['what']:32s} {name:6s} asked {axis['asked']:5.1f}  arrived {axis['arrived']:5.1f}  gym {axis['gym']:5.1f}  "
                f"after {axis['lag_s'] if axis['lag_s'] is not None else math.nan:.2f} s")

    async def _read_motors(self):
        """The bus is shared with the daemon's own loop, so now and then an answer is garbled."""
        for left in (2, 1, 0):
            try:
                return await self.robot.motors(), await self.hardware.read_motors()
            except (OSError, RuntimeError, ValueError, WebSocketException):
                if not left:
                    raise
                await asyncio.sleep(.3)

    async def _motors(self):
        """Between two rungs nothing moves, so there is time to ask every motor how it is."""
        found, flags = await self._read_motors()
        bad = [m["id"] for m in flags if m["error"] & 0x3c or not m["torque"]]
        hot = [m for m, facts in found.items() if facts["celsius"] >= HOT_C]
        if bad or hot:
            self.alarm("motor fault", f"motors {bad} report a fault or are off, motors {hot} are at {HOT_C} degrees or more")
            raise Trouble
        self.late.clear()
        self.sent_at = None
        return dict(hottest=max(f["celsius"] for f in found.values()), least_volts=min(f["volts"] for f in found.values()))

    async def _put_away(self, asked):
        """The production End, and the same again while a lost link comes back. Only then is the session closed."""
        self.moving = False
        try:
            if self.touched or asked:
                self.rung, self.touched = 8, True
                say("rung 8, the End")
                closing = asyncio.create_task(self._end())
                while not closing.done():
                    with contextlib.suppress(asyncio.CancelledError):  # asked to hurry, it still finishes
                        await asyncio.shield(closing)
                self.ended = closing.result()
                self.results.append(dict(rung=8, name=NAMES[8], passed=self.ended["done"], why=self.ended.get("why"), pieces=[]))
        finally:
            self.closing = True
            self.motion.enabled = False
            try:
                await self.host.close()
            except Exception as exc:
                LOG.warning("The host did not close cleanly (%s)", type(exc).__name__)
            for job in self.jobs:
                job.cancel()
            await asyncio.gather(*self.jobs, return_exceptions=True)

    async def _end(self):
        """What became of it. Only a body that cannot be moved or tucked runs out of tries. For a robot that does not answer it waits."""
        began, tries, told, reason = time.monotonic(), 0, None, None
        while time.monotonic() - began < END_S:
            if self.host.local_fault:
                reason = f"{self.host.local_fault}. Somebody else may have the robot"
                break
            waits = not self.motion.enabled and self.host.motion_fault in RECOVERABLE_MOTION_FAULTS
            if waits and self.recovery.state not in ("exhausted", "blocked"):
                reason = f"the link is not back, {self.recovery.reason or 'nothing is known yet'}"
            else:
                try:
                    state = await self.hardware.verified_state()
                    if state["control_mode"] != "enabled" and not is_tucked(state):
                        # Whoever switched them off meant it, and may have a hand on the head. So nothing here ever switches them on again.
                        on = [m["id"] for m in await self.hardware.read_motors() if m["torque"]]
                        return dict(done=False, off=not on, took_s=round(time.monotonic() - began, 1), tucked=False, measured=state["head_pose"],
                                    motors_on=on, control_mode=state["control_mode"], why=f"the motors are {state['control_mode']}, and not by this run")
                    reason = await self.maintain("release_all")
                    if reason is None:  # it was tucked, and all nine have been read since. Without the motors, is it still?
                        stays, on = dict(tucked=True), [m["id"] for m in self.hardware.current["motors"] if m["torque"]]
                        with contextlib.suppress(Exception):
                            state = await self.hardware.verified_state()
                            stays = dict(tucked=is_tucked(state), measured=state["head_pose"], control_mode=state["control_mode"])
                        return dict(done=stays["tucked"] and not on, off=not on, took_s=round(time.monotonic() - began, 1), motors_on=on, **stays,
                                    why=None if stays["tucked"] else "it did not stay tucked without them")
                    if self.host.motion_fault not in RECOVERABLE_MOTION_FAULTS or self.recovery.state in ("exhausted", "blocked"):
                        state = await self.hardware.verified_state()  # a try counts only while it answers
                        tries += 1
                        if state["control_mode"] == "enabled" and (tries > 1 or not self.motion.enabled):
                            # As an operator would: look at the motors, set them to where the body really is, and try again. The last
                            # time is only so that they do not go on pushing against whatever is in the way.
                            self.off_since = None
                            self.record.note(time.monotonic(), "setting the motors anew", result=await self.maintain("recover_motors"))
                        if tries == 3:
                            await asyncio.sleep(.5)
                            break
                except Exception as exc:
                    reason = f"{type(exc).__name__}: {exc}"
            if reason != told:
                say(f"  not yet: {reason}")
                told = reason
            await asyncio.sleep(1.)
        self.motion.enabled = False
        await asyncio.sleep(2.)
        return dict(done=False, off=False, took_s=round(time.monotonic() - began, 1), why=reason, head_mm=None if self.measured is None else
                    [round(1000 * float(v), 1) for v in self.measured[1][X:]])

    # The rungs.

    async def _rung0(self, seconds=None):
        """Read everything and move nothing."""
        began = time.monotonic()
        status = await asyncio.to_thread(self.robot.health.get, "/api/daemon/status")
        state = await self.hardware.verified_state()
        motors, flags = await self._read_motors()
        while time.monotonic() - began < (seconds or LISTEN_S):
            if self.trouble:
                raise Trouble
            await asyncio.sleep(.1)
        stats = {k: v for k, v in (status["backend_status"].get("control_loop_stats") or {}).items() if k != "motor_controller"}
        return dict(daemon=status.get("version"), control_loop=stats, control_mode=state["control_mode"], tucked=is_tucked(state),
                    motors=motors, flags=flags, state=state, telemetry=self.telemetry())

    def _judge0(self, _, facts):
        if facts["control_mode"] != "disabled":
            return "the motors are on already. Put Loopy away first, with --rung 8"
        if not facts["tucked"]:
            return "the head is not where it rests"
        try:
            verify_fold(facts["state"])
        except RuntimeError as exc:
            return str(exc)
        if bad := [m["id"] for m in facts["flags"] if m["error"] & 0x3c]:
            return f"motors {bad} report a fault"
        if hot := [m for m, f in facts["motors"].items() if f["celsius"] >= HOT_C]:
            return f"motors {hot} are too warm"
        if odd := [m for m, f in facts["motors"].items() if 11 <= m <= 16 and f["gains_dip"] != [0, 0, 300]]:
            return f"head motors {odd} do not have the gains that everything was measured with"
        heard = facts["telemetry"]
        if not heard or heard["hz"] < SLOWEST_HZ or heard["longest_gap_ms"] > 1000 * STALE_S:
            return f"measurements come too slowly for the ladder: {heard}"
        return None

    async def _rung1(self):
        """Awake, nobody there, nothing asked."""
        with self.piece("a quiet minute") as p:
            await self.rest(QUIET_S)
        _, read, _ = self.record.between(p["start"], p["end"])
        x = read[(read[:, 0] > p["start"]) & (read[:, 0] < p["end"]), 1:]
        away = abs(np.median(x, axis=0) - np.median(np.array(self.record.sent[-500:])[:, 1:], axis=0))
        return dict(wandered={f: round(float(v), 4) for f, v in zip(FIELDS, np.ptp(x, axis=0), strict=True)},
                    away_from_command={f: round(float(v), 4) for f, v in zip(FIELDS, away, strict=True)})

    def _judge1(self, _, facts):
        far = {f: v for f, v in facts["away_from_command"].items() if v > (12 if f in FIELDS[:4] else 20 if f in FIELDS[4:6] else .02)}
        return f"at rest it stands this far from where it was sent: {far}" if far else None

    async def _rung2(self):
        """One ordinary nod as Play makes it today: a named movement, fitted by the writer's rehearsal and played without the stream."""
        with self.piece("nod, by name", "pitch"):
            self.ask("Nod once.", movement="nod")
            await self.until(lambda: self.policy.last_movement["status"] != "planning", 4, "planning the nod")
            if self.policy.last_movement["status"] == "rejected":
                self.alarm("refused", self.policy.last_movement["reason"])
                raise Trouble
            await self.until(lambda: self.policy.effect is None, 6, "the nod")
            await self.rest(1.)

    def _arrived(self, pieces, _=None):
        """A rung of movements passes when about as much of each arrived as the gym says."""
        return "; ".join(f"{p['what']}: {a['arrived']:g} of {a['asked']:g} {p['axis']} arrived, the gym says {a['gym']:g}"
                         for p in pieces if p["axis"] and (a := p["axes"].get(p["axis"])) and not as_the_gym_says(a)) or None

    _judge2 = _judge4 = _arrived

    async def _rung3(self):
        """Nine points: first carried there at 15 degrees a second, then each at once as a look is."""
        here = POINTS[0]
        await self._look("start", here, here, 0., 1.5)
        for point in POINTS[1:]:
            with self.piece(f"slowly to {point[0]}, {point[1]}", "yaw" if point[0] != here[0] else "pitch", point=point):
                await self._look("start", here, point, max(abs(np.subtract(point, here))) / 15., 1.5)
            here = point
        for i, point in enumerate(POINTS):
            with self.piece(f"look at {point[0]}, {point[1]}", "yaw" if point[0] != here[0] else "pitch", point=point):
                await self._look(f"point{i}", point, point, 0., 1.7)
            here = point

    async def _look(self, name, here, point, takes, rests):
        """Attention on a thing that goes from one place to another and rests there, seen fifteen times a second as the eyes see things."""
        began, way = time.monotonic(), np.subtract(point, here)
        while (t := time.monotonic() - began) < takes + rests:
            new = name not in self.body.spots
            where = here + way * (min(1., t / takes) if takes else 1.)
            self.body.spots = dict([*self.body.spots.items()][-3:]) | {name: (began + t, *map(float, where))}
            if not self.body.react(began + t, Reaction("start" if new else "continue", "look", name, tempo=.5)):
                self.alarm("refused", "the stream did not take a look")
                raise Trouble
            await self.rest(1 / 15)

    def _judge3(self, pieces, _):
        off = [f"{p['what']}: {a['off_at_rest']:+g} degrees of {axis}" for p in pieces for axis in ("yaw", "pitch")
               if (a := p["axes"].get(axis)) and abs(a["off_at_rest"]) > 10]
        return "; ".join(off) or self._arrived(pieces)

    async def _rung4(self):
        for skill, axis in GESTURES.items():
            with self.piece(skill, axis) as p:
                p["outcome"] = await self.perform(dict(skill=skill, **({"for_s": 4} if skill == "listen" else {})))
                await self.rest(1.5)

    async def _rung5(self):
        """Twelve orders in the middle of a movement, each at another moment of it, and then let go again."""
        moves = dict(shake=dict(skill="shake", speed="fast", size="large", count=6), look=None, groove=dict(skill="groove", for_s=20))
        self.ears.first = time.monotonic() + .3
        side, stops = 1, []
        for i, (name, move) in enumerate(moves.items()):
            for j, moment in enumerate(MOMENTS[name]):
                order = ORDERS[(i + j) % 4]
                with self.piece(f"{order} {moment:g} s into a {name}", order=order) as p:
                    if move is None:
                        side = -side
                        self.ask(perform=dict(steps=[dict(skill="look", target="direction", name="left" if side > 0 else "right", size="large")]))
                    else:
                        self.ask(perform=dict(steps=[move]))
                    run = self.body.run
                    await self.rest(moment)
                    at = p["at"] = time.monotonic()
                    self._order(order)
                    await self.rest(1.5)
                    p["over"] = self.body.run is None or self.body.run is not run
                if order in ("stop", "hold"):
                    self.ask("Resume.", purpose="release")
                await self.rest(1.2)
                stop = dict(order=order, during=name, after_s=moment, over=p["over"])
                if order in ("stop", "hold"):  # after the others it looks ahead again at once, so it need not stand
                    sent, read, gym = self.record.between(at, at + 1.6)
                    (_, stop["command_stood_s"]), (stop["went"], stop["stood_s"]), (stop["gym_went"], stop["gym_stood_s"]) = (
                        stopping(rows, at) for rows in (sent, read, gym))
                    say(f"  {p['what']:32s} went {stop['went']:4.1f} degrees and stood after {stop['stood_s']} s, "
                        f"the gym says {stop['gym_went']} and {stop['gym_stood_s']}")
                stops.append(stop)
        self.ears.first = None
        return dict(stops=stops)

    def _order(self, order):
        if order == "stop":
            self.ask("Hold your head still.", hold_across_interruptions=True)
        elif order == "hold":
            self.ask(perform=dict(steps=[dict(skill="freeze", for_s=5)]))
        elif order == "release":
            self.ask("Resume.", purpose="release")
        else:
            self.host.command(dict(id=f"ladder-interrupt{self.count}", command="interrupt", expected_epoch=self.host.runtime.snapshot.scope.epoch))

    def _judge5(self, _, facts):
        bad = []
        for s in facts["stops"]:
            told = f"{s['order']} {s['after_s']:g} s into a {s['during']}"
            if not s["over"]:
                bad.append(f"{told}: it went on")
            elif "went" in s and (s["command_stood_s"] is None or s["command_stood_s"] > .4):
                bad.append(f"{told}: the target stood after {s['command_stood_s']} s")
            elif "went" in s and (s["stood_s"] is None or s["stood_s"] > (s["gym_stood_s"] or .8) + .4 or s["went"] > s["gym_went"] + 6):
                bad.append(f"{told}: went {s['went']} degrees and stood after {s['stood_s']} s")
        return "; ".join(bad) or None

    async def _rung6(self):
        self.ears.first = first = time.monotonic() + 1.
        with self.piece("groove, 100 beats a minute", "pitch") as p:
            p["outcome"] = await self.perform(dict(skill="groove", for_s=12, when="beat"))
            self.ears.first = None
            await self.rest(1.5)
        start, end = p["start"] + 3., p["start"] + 12.
        return dict(first_beat=round(first - p["start"], 3), dips={name: self._dips(rows, start, end, first) for name, rows in
                                                                  zip(("asked", "arrived", "gym"), self.record.between(start, end), strict=True)})

    @staticmethod
    def _dips(rows, start, end, first):
        """The chin's dips against the beat: how large, on every which beat, and how long after it they are lowest. Before it is less than 0."""
        every = {}
        t = np.arange(start, end, .01)
        x = on_grid(rows, t)[:, PITCH]
        for beats in (1, 2):
            turn = np.exp(-2j * np.pi * (t - first) / (beats * PERIOD_S))
            every[beats] = 2 * np.mean((x - x.mean()) * turn)
        beats = max(every, key=lambda b: abs(every[b]))
        late = (-np.angle(every[beats]) / (2 * np.pi) * beats * PERIOD_S + PERIOD_S / 2) % PERIOD_S - PERIOD_S / 2
        return dict(degrees=round(float(2 * abs(every[beats])), 1), every_beats=beats, after_the_beat_s=round(float(late), 2))

    def _judge6(self, pieces, facts):
        asked, arrived = facts["dips"]["asked"], facts["dips"]["arrived"]
        if pieces[0]["outcome"] != "finished":
            return f"the dance ended as {pieces[0]['outcome']}"
        if arrived["degrees"] < 2. or arrived["every_beats"] != asked["every_beats"]:
            return f"the dance does not show: {arrived} of {asked}"
        return self._arrived(pieces)

    async def _rung7(self):
        """Forty seconds with somebody made up, whose looks reach the mirror as they do from the eyes."""
        eyes, mirror = self.eyes, self.body.stream.mirror
        eyes.since = began = time.monotonic()
        mirror.lead = False  # nothing of its own, so that everything here is an answer
        with self.piece("company"):
            while (now := time.monotonic()) - began < 40.:
                there = eyes.look(now)
                if there is not None:
                    mirror.see(there.id, Look(*there.look), now)
                    mirror.who = there.id
                await self.rest(.02)
        mirror.who, eyes.since, eyes.picture = "", None, NOTHING
        sent, read, _ = self.record.between(began, now)
        followed = {}  # over the second half of each, since it takes a while to fall into step
        for i, ((name, a, b), axis) in enumerate(zip(Somebody.PARTS, (ROLL, PITCH, ROLL), strict=True)):
            t = np.arange(began + (a + b) / 2, began + b, .01)
            them = np.array([eyes.head(s - began)[i] for s in t]) * (-1 if name == "sways" else 1)  # the head leans the way they go
            asked, got = on_grid(sent, t)[:, axis], on_grid(read, t)[:, axis]
            (_, alike), (_, alike_sent), every = lag(them, got, 1.6), lag(them, asked, 1.6), Somebody.EVERY_S[i]
            whole = slice(-round(((b - a) / 2) // every * every * 100), None)
            late, late_sent = (behind(them[whole], x[whole], every) for x in (got, asked))
            followed[name] = dict(theirs=round(float(np.ptp(them)), 2), asked=round(float(np.ptp(asked)), 1), arrived=round(float(np.ptp(got)), 1),
                                  after_s=late, alike=alike, asked_after_s=late_sent, asked_alike=alike_sent, or_later_by_s=every)
            say(f"  going along with {name:15s} asked {np.ptp(asked):5.1f}  arrived {np.ptp(got):5.1f}  {late} s after them or {every:g} more, alike {alike}")
        return dict(followed=followed)

    def _judge7(self, _, facts):
        bad = [name for name in ("tilts", "nods") if facts["followed"][name]["alike"] < .5]
        return f"the body does not go along with their {' and '.join(bad)}" if bad else None

    async def _rung9(self):
        """To bed by way of upright, as ever, and in one glide, three times each in turn, and up again. The motors stay on in between."""
        beds = []
        for i in range(6):
            self.motion.glides = bool(i % 2)
            way = "in one glide" if self.motion.glides else "by way of upright"
            with self.piece(f"to bed {way}", "pitch"):
                if why := await self.maintain("park"):
                    self.alarm("no answer", f"she did not lie down, {why}")
                    raise Trouble
            state = await self.hardware.verified_state()
            down = [t for t, *row in self.record.sent if t > self.pieces[-1]["start"] and row[Z] <= SLEEP.z + 1e-6]
            begun = [t for (t, *a), (_, *b) in zip(self.record.sent[1:], self.record.sent, strict=False) if t > self.pieces[-1]["start"] and a != b]
            await self.rest(1.)
            sent, read, _ = self.record.between(begun[0], down[0])
            bed = dict(way=way, tucked=is_tucked(state), **trembling(sent, read, self.record.turns, begun[0], down[0]))
            beds.append(bed)
            say(f"  {i + 1}. {way:18s} {bed['seconds']:.1f} s  head {bed.get('head', math.nan):5.2f} deg/s, at most {bed.get('head_most', math.nan):4.1f}, in all {bed.get('head_energy', math.nan):5.1f}"
                f"  ears right {bed['right_ear']:.2f} left {bed['left_ear']:.2f} deg")
            if i < 5:
                reply = self.host.command(dict(id=f"ladder-up{i}", command="wake", expected_epoch=self.host.runtime.snapshot.scope.epoch))
                if not reply["accepted"]:
                    self.alarm("wake", reply["reason"])
                    raise Trouble
                await self.until(lambda: self.motion.body.state == BodyState.AWAKE and self.policy.active(), 25, "getting up")
                await self.rest(2.)
        self.motion.glides = True
        old, new = ({k: round(float(np.median([b[k] for b in beds[first::2]])), 2) for k in beds[0] if k not in ("way", "tucked")} for first in (0, 1))
        for k in old:
            say(f"  {k:12s} upright {old[k]:7.2f}   glide {new[k]:7.2f}   {new[k] / max(old[k], 1e-9):.2f} of it")
        return dict(beds=beds, upright=old, glide=new)

    def _judge9(self, _, facts):
        bad = [b["way"] for b in facts["beds"] if not b["tucked"]]
        return f"she did not lie where she should after going {', '.join(bad)}" if bad else None

    async def _rung10(self):
        """Six slow ways in six pairs. Both of a pair are the same way from the same pose in the same breath, one as planned and one without
        creeping. Which is which stands in the report alone, so that somebody who looks on can say first which was calmer."""
        stream, chance = self.body.stream, random.Random()
        await self._look("ahead", AHEAD, AHEAD, 0., 2.5)
        self.body.led, self.body.asked = True, math.inf  # or it would look for somebody after a while
        phases, names, cured = stream.idle_at.copy(), list(WAYS), [0, 0, 0, 1, 1, 1]
        chance.shuffle(names)
        chance.shuffle(cured)
        ways = []
        for i, (name, without) in enumerate(zip(names, cured, strict=True)):
            for j in range(2):
                seconds, before, after = WAYS[name]
                stream.glides = "off"
                await self._ready(name, before, phases)
                stream.glides = "all" if j == without else "off"
                say(f"  pair {i + 1}, the {'second' if j else 'first'}")
                with self.piece(f"pair {i + 1}, the {'second' if j else 'first'}", wall=time.time()) as p:
                    if after != before:
                        stream.carriage, stream.carried_at = (after, 1.), -math.inf
                    while time.monotonic() - p["start"] < seconds + .8:
                        self._as_in(name)
                        await self.rest(.02)
                stream.carriage = None
                sent, read, _ = self.record.between(p["start"], p["end"])
                ways.append(dict(pair=i + 1, way=name, glides=stream.glides, wall=p["wall"], **trembling(sent, read, self.record.turns, p["start"], p["end"])))
        stream.glides, self.body.asked = "off", time.monotonic()
        out = dict(ways=ways)
        if all("head" in w for w in ways):  # a dry run has no gyroscope
            for k in ("head_energy", "head_lasts"):
                now, then = (np.array([next(w[k] for w in ways if (w["pair"], w["glides"]) == (i + 1, how)) for i in range(len(names))]) for how in ("all", "off"))
                out[k] = dict(planned=round(float(then.sum()), 1), gliding=round(float(now.sum()), 1), calmer_in=int((now < then).sum()), of=len(names))
        return out

    async def _ready(self, name, mood, phases):
        """The pose that a slow way begins with, and the same breath as every time."""
        stream, now = self.body.stream, time.monotonic()
        act = stream.plan.acts[PAST]
        stream.idle_at = phases - _IDLE_TURN * (now + SETTLES_S)
        stream.queued = replace(act, stage="rest", clip=None, posture=_carried(mood, 1.), mood=mood, toward=None, until=math.inf, landing="", blend=.8, then=None)
        while (t := time.monotonic() - now) < SETTLES_S:
            if name == "down after company":  # as if somebody had been there until now
                stream.mirror.tall = min(1., t)
            self._as_in(name)
            await self.rest(.02)

    def _as_in(self, name):
        if name == "breath in lively company":  # it goes farther then
            self.body.stream.mirror.lively = .8

    async def _rung11(self):
        """Three rounds of two long stretches, one as planned and one without creeping, and only the report says which. Both ears spread wide
        once before the first of a round and twice before the second, so that whoever looks on needn't count."""
        stream, chance = self.body.stream, random.Random()
        await self._look("ahead", AHEAD, AHEAD, 0., 2.5)
        self.body.led, self.body.asked = True, math.inf
        phases, cured, ways = stream.idle_at.copy(), [0, 1, chance.randrange(2)], []
        chance.shuffle(cured)
        for i, without in enumerate(cured):
            for j in range(2):
                name = f"round {i + 1}, {'two spreads' if j else 'one spread'}"
                stream.glides = "off"
                await self._spread(j + 1, phases)
                stream.glides = "all" if j == without else "off"
                say(f"  {name}")
                with self.piece(name, wall=time.time()) as p:
                    for mood, seconds in STRETCH:
                        if mood:
                            stream.carriage, stream.carried_at = (mood, 1.), -math.inf
                        await self._without_twitches(seconds)
                stream.carriage = None
                sent, read, _ = self.record.between(p["start"], p["end"])
                ways.append(dict(pair=i + 1, way="a long stretch", glides=stream.glides, wall=p["wall"], **trembling(sent, read, self.record.turns, p["start"], p["end"])))
        stream.glides, self.body.asked = "off", time.monotonic()
        return dict(ways=ways)

    async def _rung12(self):
        """The face sinks slowly, twice in a row, once as planned and once without creeping: three ways, each with the cure first and with the
        cure second. The ears keep still. A screen says A and B, and between two pairs she waits for whoever looks on to say which was calmer.
        Two cures (``--against``) differ most on the longest way, so four of the six pairs are that one, and each of the two still comes first three times."""
        stream, chance = self.body.stream, random.Random()
        await self._look("ahead", AHEAD, AHEAD, 0., 2.5)
        self.body.led, self.body.asked = True, math.inf
        phases, ways = stream.idle_at.copy(), []
        before, after = AGAINST or ("off", "all")
        pairs = [(way, cured) for way in DOWN for cured in (0, 1)]
        if AGAINST:
            pairs = pairs[:2] * 2 + list(zip(DOWN[1:], chance.sample((0, 1), 2), strict=True))
        chance.shuffle(pairs)
        ears = _carried("calm", 1.)[EARS]
        for i, ((above, below), cured) in enumerate(pairs):
            here, goal = _carried(above, 1.), _carried(below, 1.)
            here[EARS] = goal[EARS] = ears
            for j in range(2):
                self._show(i, "")
                stream.glides = "off"
                act = stream.plan.acts[PAST]
                stream.idle_at = phases - _IDLE_TURN * (time.monotonic() + STANDS_S + 1.)
                stream.queued = replace(act, stage="rest", clip=None, posture=here, mood=above, toward=None, until=math.inf, landing="", blend=.8, then=None)
                await self._without_twitches(STANDS_S + 1. - CALLED_S * (ASKS is not None))
                self._show(i, "AB"[j])
                await self._without_twitches(CALLED_S * (ASKS is not None))
                stream.glides = after if j == cured else before
                name = f"pair {i + 1}, {'AB'[j]}"
                say(f"  {name}")
                with self.piece(name, "pitch", wall=time.time()) as p:
                    stream.queued = replace(stream.plan.acts[PAST], posture=here, toward=(p["start"], goal), mood=below, idle=1., landing="", blend=.3, then=None)
                    await self._without_twitches(LOOKS_S)
                sent, read, _ = self.record.between(p["start"], p["end"])
                ways.append(dict(pair=i + 1, way=f"{above} to {below}", glides=stream.glides, wall=p["wall"], **trembling(sent, read, self.record.turns, p["start"], p["end"])))
            ways[-1]["said"] = ways[-2]["said"] = await self._answer(i)
        self._show(len(pairs), "end")
        stream.glides, self.body.asked = "off", time.monotonic()
        return dict(against=[before, after], ways=ways)

    def _show(self, pair, what):
        """What stands on the screen beside her, if there is one: "A" or "B" while she moves, nothing in between, a question, or the end."""
        if ASKS is not None:
            new = ASKS / "state.new"
            new.write_text(json.dumps(dict(pair=pair + 1, of=2 * len(DOWN), show=what)))
            new.replace(ASKS / "state.json")

    async def _answer(self, pair):
        """"A", "B" or "=": which of the two was calmer. Nothing if nobody says."""
        if ASKS is None:
            return ""
        self._show(pair, "?")
        file, until = ASKS / f"answer-{pair + 1}", time.monotonic() + WAITS_S
        while not file.exists() and time.monotonic() < until:
            await self._without_twitches(.1)
        return file.read_text()[:1] if file.exists() else ""

    async def _spread(self, times, phases):
        """Both ears go wide out and back, so often, and then she stands until the springs do. The breath begins the same every time."""
        stream = self.body.stream
        calm = _carried("calm", 1.)
        wide = calm.copy()
        wide[EARS] = OUT * WIDE
        for posture in [calm, *[wide, calm] * times]:
            act = stream.plan.acts[PAST]
            stream.queued = replace(act, stage="rest", clip=None, posture=posture, mood="calm", toward=None, until=math.inf, landing="", blend=.5, then=None)
            await self._without_twitches(SPREADS_S)
        stream.idle_at = phases - _IDLE_TURN * (time.monotonic() + STANDS_S)
        await self._without_twitches(STANDS_S)

    async def _without_twitches(self, seconds):
        """An ear that twitches in one of two stretches and not in the other would be taken for trembling."""
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            self.body.stream.twitch_at = math.inf
            self.body.stream.twitches.clear()
            await self.rest(.02)

    # What came of it.

    def telemetry(self):
        """How often measurements really got here."""
        if len(self.record.read) < 50:
            return None
        gaps = np.diff([row[0] for row in self.record.read])
        return dict(hz=round(1 / float(gaps.mean()), 1), usual_gap_ms=round(1000 * float(np.median(gaps)), 1),
                    p99_gap_ms=round(1000 * float(np.quantile(gaps, .99)), 1), longest_gap_ms=round(1000 * float(gaps.max()), 1), samples=len(gaps) + 1)

    def report(self):
        pieces = [p for r in self.results for p in r["pieces"]]
        for p in pieces:
            p.update({k: round(p[k], 3) for k in ("start", "end", "at") if k in p})
        took = np.array(self.took or [0.])
        return dict(
            rungs=self.results, trouble=self.trouble, end=self.ended, telemetry=self.telemetry(),
            link=dict(lost=self.recovery.faults, recovered=self.recovery.recoveries, connected_anew=self.recovery.reconnects),
            loop=dict(ticks=len(self.took), usual_ms=round(1000 * float(np.median(took)), 1), p99_ms=round(1000 * float(np.quantile(took, .99)), 1),
                      longest_ms=round(1000 * float(took.max()), 1)),
            clearance=None if self.worst[1] is None else dict(least_mm=round(self.worst[0], 2), during=self.worst[1]),
            arrives=[dict(what=p["what"], axis=axis, gyroscope=p["gyroscope"], **{k: a[k] for k in ("asked", "arrived", "gym", "share", "lag_s", "gym_lag_s")})
                     for p in pieces if p["rung"] in (2, 3, 4, 6) for axis, a in p["axes"].items() if axis in ("roll", "pitch", "yaw", "body")],
            events=self.record.events)


# ----- running it ---------------------------------------------------------------------------------


def write_up(record, report, **about):
    """The one JSON report. It is written before the motors are fitted, which takes a while and is worth less."""
    fit = about.pop("fit", True)
    report = dict(about, written=datetime.now(UTC).isoformat(timespec="seconds"), limits=dict(
        clearance_mm=CLEAR_MM, stale_s=STALE_S, off_deg=OFF_DEG.tolist(), off_m=OFF_M, off_s=OFF_S, late_s=LATE_S, hot_c=HOT_C), **report)
    record.close(report)
    if fit and len(record.sent) > 1500 and len(record.read) > 1500:
        report["motors_fitted"] = fit_motors(np.array(record.sent), np.array(record.read))
        record.write(report)
    return report


def folder(root, label):
    return root / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{label}"


def tree():
    out = subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--dirty", "--abbrev=12"], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def verdict(report):
    """(exit code, last line). 0 climbed and put away, 1 put away early, 3 the motors are on, 4 they are off and the head is not tucked."""
    end = report["end"]
    if end is not None and not end["done"] and end["off"]:
        return 4, (f"All nine motors are off, but the head is not tucked: {end['why']}. Nothing here switches them on again. "
                   "Lay the head down by hand.")
    if end is not None and not end["done"]:
        return 3, (f"THE MOTORS ARE STILL ON, as far as can be told from here, and hold the head where it is: {end['why']}. Nothing more is sent. "
                   "Put a hand under the head, then run --rung 8 again, or switch Loopy off.")
    away = "" if end is None else f" Loopy is tucked away, all nine motors are off, {end['took_s']} s."
    if report["trouble"] or not all(r["passed"] for r in report["rungs"]):
        return 1, "Stopped early." + away
    return 0, "Climbed." + away


def passed_lately(root):
    """The rungs that were climbed on the real robot in the last day and passed the last time."""
    found = {}
    for path in sorted(root.glob("*-ladder/report.json")):  # by when they began
        with contextlib.suppress(OSError, ValueError, KeyError):
            if time.time() - path.stat().st_mtime < FRESH_PASS_S:
                found |= {r["rung"]: r["passed"] for r in json.loads(path.read_text())["rungs"]}
    return {rung for rung, passed in found.items() if passed}


def real(args, rungs):
    first, root = rungs[0], args.sessions
    before = 1 if first in (BEDS, SLOW, LONG, DOWNS) else first - 1
    if first not in (0, 8) and not args.out_of_order and before not in passed_lately(root):
        raise SystemExit(f"Rung {before} has not passed in the last day. Climb it first, or add --out-of-order")
    robot, ladder = Robot(args.robot), None
    awake = subprocess.Popen(["caffeinate", "-dims", "-w", str(os.getpid())], start_new_session=True) if sys.platform == "darwin" else None
    try:
        with owned():
            state, others = robot.meet()
            if others:
                raise SystemExit(f"Somebody else is with the robot: {'; '.join(others)}")
            if state["control_mode"] != "disabled" and rungs != [0] and rungs != [8]:
                raise SystemExit("The motors are on already, so somebody may be using them. If nobody is, put Loopy away first with --rung 8")
            record = Record(folder(root, "ladder"))
            say(f"recording in {record.folder}")
            ladder = Ladder(robot, record)

            async def climb():
                loop = asyncio.get_running_loop()
                for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGTSTP):  # nor may Ctrl-Z leave it standing there
                    loop.add_signal_handler(sig, lambda: (say("  stopping. Loopy is put away first"), ladder.alarm("by hand", "somebody stopped it")))
                return await ladder.climb(rungs)

            about = dict(mode="robot", robot=args.robot, hardware_id=ROBOT_ID, tree=tree(), asked=rungs)
            report = asyncio.run(climb())
            code, text = verdict(report)
            say(text)  # before anything that takes time or can go wrong
            try:
                write_up(record, report, **about, fit=code < 3)
                say(record.folder / "report.json")
            except Exception as exc:
                LOG.exception("The report could not be written")
                say(f"There is no whole report in {record.folder}: {type(exc).__name__}")
            return code
    except Exception as exc:
        if ladder is None or not ladder.touched:
            raise SystemExit(f"Not started, and nothing was moved. {type(exc).__name__}: {exc}") from exc
        LOG.exception("The ladder broke down")
        say(f"{'Loopy was put away before that.' if (ladder.ended or {}).get('done') else 'IT IS NOT KNOWN WHETHER THE MOTORS ARE ON. Look at Loopy, then --rung 8.'}")
        return 3
    finally:
        if awake is not None:
            awake.terminate()


class DryLoop(asyncio.SelectorEventLoop):
    """Time passes only while everybody waits, so ten minutes on the ladder take one."""

    now = 1000.

    def time(self):
        return self.now

    def _run_once(self):
        if not self._ready:
            self.now = max(self.now, min((h._when for h in self._scheduled if not h._cancelled), default=0.))
        super()._run_once()


# What goes wrong in a dry run: on which rung, how many seconds after its first movement has begun, and after how many it is over by itself.
TROUBLES = dict(lost=(4, 3., 20.), gone=(4, 3., None), stale=(3, 4.5, None), frozen=(3, 4.5, None), stuck=(3, 4.5, None), jammed=(3, 4.5, None),
                hot=(4, 3., None), late=(6, 5., None), off=(4, 3., None), cycled=(4, 3., 25.))


def dry(trouble="", rungs=range(9), *, seed=7, out=None, fit=False, meddle=None):
    """One dry run. Returns its report and the puppet, which knows what was really done to it. ``meddle(ladder, puppet)`` runs beside it."""
    async def inline(call, *args, **kwargs):
        return call(*args, **kwargs)

    async def session():
        puppet = Puppet(seed)
        ladder = Ladder(puppet, record, clock=lambda: 0.)

        async def go_wrong():
            rung, wait, seconds = TROUBLES[trouble]
            await ladder.under_way(rung)
            await asyncio.sleep(wait)
            puppet.broken, puppet.broke_at = trouble, time.monotonic()
            if seconds is not None:
                await asyncio.sleep(seconds)
                puppet.broken = ""

        spoiler = asyncio.create_task(meddle(ladder, puppet) if meddle else go_wrong()) if trouble or meddle else None
        try:
            report = await ladder.climb(list(rungs))
            puppet.quiet_s = time.monotonic() - puppet.sent[-1][0] if puppet.sent else math.inf
            return report, puppet
        finally:
            if spoiler is not None:
                spoiler.cancel()

    record = Record(out)
    loop, before = DryLoop(), (time.monotonic, asyncio.to_thread)
    time.monotonic, asyncio.to_thread = loop.time, inline
    asyncio.set_event_loop(loop)
    try:
        report, puppet = loop.run_until_complete(session())
    finally:
        time.monotonic, asyncio.to_thread = before
        asyncio.set_event_loop(None)
        loop.close()
    return write_up(record, report, mode="dry run", asked=list(rungs), seed=seed, injected=trouble, tree=tree(), fit=fit), puppet


def ended_safely(report, puppet):
    """Why a dry run did not end as it must, or None: tucked with the motors off, or held where it was with nobody told otherwise."""
    end, off = report["end"], not puppet.on
    if end["done"]:
        return None if off and is_tucked(puppet.get("/api/state/full")) and end["tucked"] and not end["motors_on"] else "it says that it is put away and is not"
    if end["off"]:
        return None if off and [mode for _, mode in puppet.modes].count("enabled") <= 1 else "it switched motors on that somebody had switched off"
    if off or verdict(report)[0] != 3:
        return "the motors were switched off under a head that is up"
    return None if puppet.quiet_s > 1. else "it still moved at the end"


def rehearse(args, rungs):
    """The dry run of the command line: once as it should go, then with each trouble."""
    wanted = [""] if not args.trouble and rungs != list(range(9)) else [args.trouble] if args.trouble else ["", *TROUBLES]
    bad = 0
    for trouble in wanted:
        say(f"\n=== dry run, {trouble or 'nothing goes wrong'} ===")
        began = time.perf_counter()
        report, puppet = dry(trouble, rungs, out=folder(args.sessions, f"ladder-dry-{trouble or 'plain'}"), fit=not trouble)
        code, text = verdict(report)
        wrong = ended_safely(report, puppet) if report["end"] else None
        if trouble and report["trouble"] is None:
            wrong = "nobody noticed the trouble"
        if not trouble and code:
            wrong = wrong or "it did not get to the top"
        bad += wrong is not None
        say(f"{text}\n{'SAFE' if wrong is None else 'WRONG: ' + wrong}. {time.perf_counter() - began:.0f} s of computing")
    return min(bad, 1)


def two_of_them(text):
    two = tuple(text.split(":"))
    if len(two) != 2 or two[0] == two[1] or not set(two) <= set(HOW):
        raise argparse.ArgumentTypeError(f"two different ones of {', '.join(HOW)} with a colon between them, as ways:one")
    return two


def main(argv=None):
    global ASKS, WAITS_S, AGAINST
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rung", default="0-8", help="one, as 3, or several, as 1-4 (default 0-8)")
    p.add_argument("--beds", action="store_true", help="no rung: to bed by way of upright and in one glide, three times each in turn, with what trembles")
    p.add_argument("--slow", action="store_true", help="no rung: six slow ways, each twice in a row, as planned and without creeping (Play's --glide all), in an order that only the report tells")
    p.add_argument("--long", action="store_true", help="no rung: three rounds of two long slow stretches, as planned and without creeping. The ears spread once before the first and twice before the second")
    p.add_argument("--downs", action="store_true", help="no rung: six times two slow ways down with the face, as planned and without creeping, and a screen that asks which was calmer")
    p.add_argument("--against", type=two_of_them, metavar="THIS:THAT", help=f"with --downs: which two of Play's --glide ({', '.join(HOW)}), four times from proud to tender and once each other way")
    p.add_argument("--ask", type=Path, metavar="FOLDER", help="with --downs: where the screen (tools/robot/downs.py) looks")
    p.add_argument("--wait", type=float, default=WAITS_S, metavar="SECONDS", help="with --ask: so long somebody has after each pair to say which was calmer")
    p.add_argument("--dry-run", action="store_true", help="the gym's motors in place of the robot. Nothing is connected")
    p.add_argument("--trouble", choices=TROUBLES, help="only this one, in a dry run")
    p.add_argument("--robot", metavar="ADDRESS")
    p.add_argument("--yes-the-robot-is-clear", type=just_now, metavar="HH:MM", help="when somebody looked, just now: nothing and nobody is within its reach")
    p.add_argument("--out-of-order", action="store_true", help="climb a rung although the one before has not passed")
    p.add_argument("--sessions", type=Path, default=SESSIONS, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    low, _, high = args.rung.partition("-")
    if not (low.isdigit() and (high or low).isdigit() and 0 <= int(low) <= int(high or low) <= 8):
        p.error("--rung takes a number from 0 to 8, or two with a hyphen")
    if args.against and not args.downs:
        p.error("--against is for --downs")
    ASKS, WAITS_S, AGAINST = args.ask, args.wait, args.against
    if ASKS is not None:
        ASKS.mkdir(parents=True, exist_ok=True)
        for old in [*ASKS.glob("answer-[1-9]"), ASKS / "state.json"]:  # what somebody said in another run is no answer in this one, nor what they say to its last question
            old.unlink(missing_ok=True)
    rungs = [BEDS] if args.beds else [SLOW] if args.slow else [LONG] if args.long else [DOWNS] if args.downs else list(range(int(low), int(high or low) + 1))
    logging.basicConfig(level=logging.WARNING, format="  %(name)s: %(message)s")
    warnings.filterwarnings("ignore", message=".* encountered in matmul", category=RuntimeWarning)  # numpy on a Mac says so about sound numbers
    reach.use_model("refined")
    if args.dry_run:
        if args.robot:
            p.error("a dry run takes no robot")
        return rehearse(args, rungs)
    if not args.robot or not args.yes_the_robot_is_clear:
        p.error("the real robot needs --robot ADDRESS and --yes-the-robot-is-clear HH:MM. Without a robot use --dry-run")
    if not ROBOT_ID or ROBOT_ID == "configure-your-reachy":
        p.error("Set LOOPY_HARDWARE_ID for this robot")
    return real(args, rungs)


if __name__ == "__main__":
    raise SystemExit(main())
