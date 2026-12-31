"""A person on the MacBook's display, the real Loopy in front of it, and the Mac's camera on Loopy.

How late and how well do Loopy's eyes read somebody, how does its body go along with them, and does that look right?

    python -m tools.robot.stage --dry-run                                  the whole way against fakes, in minutes
    python -m tools.robot.stage --robot "$LOOPY_HOST" --yes-the-robot-is-clear 13:52 --eyes-only
    python -m tools.robot.stage --robot "$LOOPY_HOST" --yes-the-robot-is-clear 13:52 --company on off
    python -m tools.robot.stage --look FOLDER                              the report and the films of a run once more
    python -m tools.robot.stage --put-away FOLDER --robot "$LOOPY_HOST" --yes-the-robot-is-clear 13:52    end a run whose End did not go through

Start it in the Linux machine. The film for the display is drawn there and everything is worked out there. What needs the
robot, the display or the camera runs on the Mac, from a copy of this tree that nobody edits, apart from the terminal, and
puts Loopy away even if the terminal dies.

``--eyes-only`` opens Loopy's camera and nothing else. No motor is touched, so Loopy sees the display from where its head
rests. Without it the production app plays (``--body-motion stream``) with a silent System 2 and no cloud, started and ended
by the session manager: measured tuck, motors verified off. The app is unchanged. ``Witness`` stands beside it and writes
down what the eyes read, what the body did with it and where the head was. ``--company off`` is the control: the same person,
and a Loopy that keeps company with nobody.

Where the Mac has to stand. For the body: half a metre before Loopy, raised until the middle of the display is as high as Loopy's
eyes or a hand higher, the lid leaning towards it. When Loopy has to look down at somebody its chin has no room, and it goes along
with nothing. For ``--eyes-only``: on the same table, because the resting head looks at the table.

A run is one folder under ~/loopy-data/sessions of the machine it ran on:

    film/                  what was on the display, without and with its numbers, and the truth about it
    on/ off/ eyes/         shown.jsonl: when each picture was really there
    witness.jsonl          eyes, body and head. ``play/`` holds what the production recorder kept, ``camera/`` Loopy's pictures
    partner-camera/        Loopy, as the Mac saw it
    report.json, films/    the answers. ``films`` is ready for judge/blind/describe.sh
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import functools
import json
import math
import os
import queue
import re
import runpy
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, astuple, replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from tools.robot import person_screen as people
from tools.robot.looked import just_now
from tools.robot.preflight import copy_tree, kill_group, trouble

ROOT = Path(__file__).resolve().parents[2]
ROBOT, ROBOT_ID = os.environ.get("LOOPY_HOST", "configure-your-reachy"), os.environ.get("LOOPY_HARDWARE_ID", "configure-your-reachy")
MAC_HOME = Path(os.environ.get("LOOPY_MAC_HOME", Path.home()))  # the Mac's files as this side sees them
COPIES = Path(os.environ.get("LOOPY_COPIES", Path.home() / ".local/share/loopy/rehearsals/copies"))  # as in launch.sh
ANGLES = "roll", "pitch", "yaw"
FAR_S = 1.2  # a picture of the display cannot be older than this
# Play as it is, without a voice, a cloud, or anything else that would answer the person on the display.
SILENT = dict(body_motion="stream", body_stub=True, live_model="gemini-3.8-live", include_thoughts="off", er="off", er_track="off", pointer="off", hud="off",
              body_hud=False, diarization="off", voice_gallery=None, identity_gallery=None, behavior="off", interaction=False, cognition=False, memory=False,
              autonomy=False, memstore=False, coordination="off", live_history_mode="native", wake="off", sounds=False, recording=True, laptop_mic=False,
              line_reader=None, line_reader_python=None, quick_words=None, robot_outage="wait")  # an app that left when the link did could not put Loopy away


def say(text):
    """Print, also into a terminal that has been closed."""
    with contextlib.suppress(OSError, ValueError):
        print(text, flush=True)


# What the eyes read and the body did --------------------------------------------------------------


class Witness:
    """Writes down what passes between the eyes, the judgment and the body, by wrapping their methods as ``SessionRecorder`` does.

    Every row has its ``kind``. picture: one was offered to the eyes, received and taken then. eyes: what they read in it, known at
    ``t``. used: the body took it up. mind: whom it keeps company with, and what is playing. company: what that adds to the head now.
    began: a reaction. gesture: a nod, shake or wave, told again while it goes on. head: the measured pose. sent: the commanded one.
    While ``alone`` exists in the folder Loopy keeps company with nobody.
    """

    def __init__(self, folder):
        self.folder, self.patches, self.rows, self.failed = Path(folder), [], queue.SimpleQueue(), 0
        self.last = dict.fromkeys(("head", "sent", "company"), -math.inf)
        self.thread = threading.Thread(target=self._write, name="witness", daemon=True)
        self.thread.start()

    def _write(self):
        with (self.folder / "witness.jsonl").open("a", buffering=1) as out:
            while (row := self.rows.get()) is not None:
                out.write(json.dumps(row, default=float) + "\n")

    def tell(self, kind, t, **row):
        self.rows.put(dict(kind=kind, t=round(t, 5), **row))

    def install(self):
        from loopy.judgment.live import LiveScene
        from loopy.judgment.mind import LiveMind
        from loopy.motion.body_policy import BodyPolicy
        from loopy.motion.mirror import Mirror
        from loopy.perception.watching import Crowd, Watching

        for owner, method, after in ((Watching, "offer_frame", self._picture), (Crowd, "see", self._eyes), (Mirror, "see", self._used), (Mirror, "rows", self._company),
                                     (BodyPolicy, "note_pose", self._head), (LiveMind, "step", self._mind), (LiveMind, "took", self._began), (LiveScene, "gesture", self._gesture)):
            self._wrap(owner, method, after)
        return self

    def close(self):
        while self.patches:
            setattr(*self.patches.pop())
        self.rows.put(None)
        self.thread.join(5)

    def _wrap(self, owner, method, after):
        original = getattr(owner, method)

        @functools.wraps(original)
        def wrapper(*args, **kwargs):
            result = original(*args, **kwargs)
            try:
                changed = after(result, *args, **kwargs)
            except Exception as exc:  # a witness never gets in the way, but it says that it is missing something
                self.failed += 1
                if self.failed <= 20:
                    self.tell("failed", time.monotonic(), what=f"{owner.__name__}.{method}: {type(exc).__name__}: {exc}"[:200])
                return result
            return result if changed is None else changed
        self.patches.append((owner, method, original))
        setattr(owner, method, wrapper)

    def _picture(self, _, eyes, frame, *, received_at, sequence=None, pose=None, taken_at=None):
        if eyes.taken == received_at:  # it was taken in, and not skipped
            self.tell("picture", received_at, number=sequence, taken=round(eyes.exposed, 5), pose=None if pose is None else [round(float(v), 4) for v in pose])

    def _eyes(self, seen, crowd, at, pose, answer, now=None):
        self.tell("eyes", at if now is None else now, taken=round(at, 5), people=[dict(
            id=p.id, bearing=round(p.bearing, 2), elevation=round(p.elevation, 2), distance=round(p.distance, 3), sure=round(p.sure, 2), facing=p.facing,
            angles=None if p.look is None else [round(v, 2) for v in p.look[1:4]], roll=p.roll and round(p.roll, 1)) for p in seen if p.seen_at == at])

    def _used(self, _, mirror, name, look, now=None):
        self.tell("used", time.monotonic() if now is None else now, taken=round(look.at, 5), who=name)

    def _company(self, rows, mirror, times, tender=False):
        now = time.monotonic()
        if now - self.last["company"] > .06:
            self.last["company"] = now
            self.tell("company", now, at=round(float(times[0]), 4), who=mirror.who, strength=round(mirror.strength, 2), head=rows[0, :3].round(2).tolist(),
                      late=round(mirror.late, 3), following=mirror.coupling.following)

    def _head(self, _, policy, now):
        if policy.measured_poses and policy.measured_poses[-1][0] > self.last["head"]:
            self.last["head"], pose = policy.measured_poses[-1]
            self.tell("head", self.last["head"], pose=[round(float(v), 4) for v in pose])
        written = policy.host.motion.written
        if written and written[-1][0] > self.last["sent"]:
            self.last["sent"], pose = written[-1]
            self.tell("sent", self.last["sent"], pose=[round(float(v), 4) for v in pose])

    def _mind(self, said, mind, now, stream, **_):
        alone = (self.folder / "alone").exists()
        self.tell("mind", now, who=said.partner, strength=0. if alone else round(said.strength, 2), doing=mind.log.doing[-1] if mind.log.doing else None, reflex=said.reflex)
        return said._replace(strength=0.) if alone else None

    def _began(self, _, mind, now, reaction):
        self.tell("began", now, reaction=asdict(reaction))

    def _gesture(self, _, scene, event):
        self.gesture(event)

    def gesture(self, event):
        self.tell("gesture", event.noticed, what=event.kind, who=event.who, at=event.at, until=event.until, count=event.count, sure=round(event.sure, 2))


NARROW, TALL = "videocrop left=480 right=430 top=140 bottom=30", "videocrop left=440 right=390 top=0 bottom=0"


def inside(words):
    """Stands in for the Python that others start: the same program, but in the app a witness, and in the Mac's camera a taller
    picture. Loopy stands nearer here than at the partner's checks, and its ears reach up."""
    words = words[1:] if words[0] == "-u" else words
    if words[:2] == ["-m", "loopy.operator.mac_camera"]:
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init(None)  # before this there is no ``parse_launch`` to be had
        launch, sys.argv = Gst.parse_launch, words[1:]
        Gst.parse_launch = lambda pipe: launch(pipe.replace(NARROW, TALL))
        return runpy.run_module(words[1], run_name="__main__", alter_sys=True)
    witness = Witness(os.environ["LOOPY_STAGE"]).install() if "app-trace" in words else None
    sys.argv, sys.path[0] = words, str(Path(words[0]).resolve().parent)
    try:
        runpy.run_path(words[0], run_name="__main__")
    finally:
        if witness:
            witness.close()


# On the Mac: the robot, the display and the camera ------------------------------------------------


def refuse(args):
    """Why nothing may start, or None."""
    if not ROBOT or not ROBOT_ID or "configure-your-reachy" in (ROBOT, ROBOT_ID):
        return "Nothing was started. Set LOOPY_HOST and LOOPY_HARDWARE_ID and pass the same --robot explicitly."
    if args.robot != ROBOT or not args.clear:
        return f"Nothing was started. The real robot needs --robot {ROBOT} and --yes-the-robot-is-clear HH:MM, everything else --dry-run"
    if len(set(args.company)) < len(args.company):
        return "Nothing was started. Each of on and off can be shown once in a run"
    if not .3 <= args.distance <= 1.5:
        return "Nothing was started. --distance is in metres, from 0.3 to 1.5"
    return None


def the_lock():
    """The one lock of the project. A worktree seen from the Mac leads to another, which nobody else looks at. ``copy_tree`` mends that."""
    from loopy.devices.devices import owner_lock_path

    path = owner_lock_path(ROOT, ROBOT_ID)
    if path.name != ".reachy-app.lock":
        raise RuntimeError(f"{ROOT} does not lead to the project's lock but to {path}. Start this in the Linux machine")
    return path


def others(address, health):
    """Whoever controls the robot or listens to it, as far as it can be known: the daemon tells of its own apps, the Mac of its connections."""
    found = subprocess.run(["/usr/sbin/lsof", "-wnP", f"-iTCP@{address}", "-sTCP:ESTABLISHED"], capture_output=True, text=True, timeout=20)
    if found.stderr.strip():  # with nothing to tell it is silent
        raise RuntimeError(f"Nobody can say who else talks to the robot: {found.stderr.strip()[:200]}")
    who = {" ".join(line.split()[:2]) for line in found.stdout.splitlines()[1:] if line.split()[1] != str(os.getpid())}
    holder = health.get("/api/daemon/robot-app-lock-status")
    if holder.get("state") != "free":
        who.add(f"{holder.get('state')} {holder.get('holder_name') or ''}")
    if health.get("/api/move/running"):
        who.add("a movement of the daemon")
    return sorted(who)


async def nobody_else(args):
    """The identity of the robot, and that it lies there with its motors off and nobody uses it."""
    from loopy.devices.devices import robot_owner, shared_lock_path
    from loopy.devices.health import RobotHealth
    from loopy.runtime.app import health_snapshot
    from loopy.runtime.session import Paths, load_config, runtime_status

    if await runtime_status(load_config(Paths())):
        raise RuntimeError("Play is running. End it first")
    with robot_owner(the_lock(), shared_lock_path(ROBOT_ID)), RobotHealth(args.robot) as health:
        states = [health_snapshot(health, ROBOT_ID)]
        if who := others(args.robot, health):
            raise RuntimeError("Somebody else uses the robot: " + ", ".join(who))
        await asyncio.sleep(.6)
        states.append(health_snapshot(health, ROBOT_ID))
        if any(s["control_mode"] != "disabled" for s in states):
            raise RuntimeError("The motors are on and nobody here turned them on")
        if max(abs(states[0]["head_pose"][k] - states[1]["head_pose"][k]) for k in ANGLES) > math.radians(1):
            raise RuntimeError("Somebody is moving the head")
    return states[-1]


class Rests:
    """What ``camera_capture`` asks of the body policy, for a head that lies still."""

    streaming = False

    def __init__(self, eyes, read_pose, lag=.36):
        self.stream, self.read_pose, self.lag = SimpleNamespace(eyes=eyes), read_pose, lag

    def ready(self):
        return True

    def exposure(self, received, frame=None):
        return received - self.lag, astuple(self.read_pose())

    def offer_frame(self, *_):
        pass


async def with_open_eyes(media, eyes, read_pose, folder, during):
    """Loopy's production camera loop and live eyes, and nothing that could move it, while ``during(latest)`` runs."""
    from loopy.devices.devices import camera_capture
    from loopy.motion.motion import FaceTracker
    from loopy.recording.session_recorder import SessionRecorder

    folder.mkdir(exist_ok=True)
    witness, recorder, faults, told = Witness(folder).install(), SessionRecorder(folder), [], {}
    recorder.install((("loopy.perception.watching", "Watching", "offer_frame", "_camera"),))
    eyes.start()
    hub = SimpleNamespace(latest_video=None, withdraw_camera=faults.append)
    camera = asyncio.create_task(camera_capture(media, hub, None, body_policy=Rests(eyes, read_pose), fps=FaceTracker.FPS, video_enabled=False))
    task = asyncio.create_task(during(lambda: eyes.offered and eyes.offered[0]))
    try:
        while not task.done():
            await asyncio.sleep(.05)
            for event in eyes.events(-math.inf):
                if told.get(name := (event.who, event.kind, event.at)) != event:
                    told[name] = event
                    witness.gesture(event)
            if camera.done() or len(faults) > 20:
                raise RuntimeError(f"Loopy's camera gives no pictures: {faults[-1:] or camera.exception()}")
        return await task
    finally:
        for job in (task, camera):
            job.cancel()
        await asyncio.gather(task, camera, return_exceptions=True)
        await asyncio.to_thread(eyes.close)
        recorder.close(dict(camera_faults=faults[-5:], eyes=eyes.status()))
        witness.close()


async def watch(args, folder):
    """Eyes only. Without a film yet it shows the card and says where the display stands, otherwise it shows the film."""
    from reachy_mini import ReachyMini

    from loopy.devices.devices import robot_owner, shared_lock_path
    from loopy.motion.motion import pose_from_measurement
    from loopy.perception.watching import Watching

    class Listens(ReachyMini):
        def set_automatic_body_yaw(self, enabled):
            """Opening the SDK would set this policy. It is not ours to change."""

    before = await nobody_else(args)
    with robot_owner(the_lock(), shared_lock_path(ROBOT_ID)):
        with Listens(host=args.robot, connection_mode="network", spawn_daemon=False, media_backend="webrtc", log_level="WARNING") as mini:
            def read_pose():
                joints, ears = mini.get_current_joint_positions()
                return pose_from_measurement(mini.get_current_head_pose(), dict(body_yaw=joints[0], antennas_position=list(ears)))

            async with people.screen() as display:
                drawn = (folder / "film").exists()
                during = functools.partial(present, display, folder, ["eyes"]) if drawn else functools.partial(aim, display, folder, read_pose)
                found = await with_open_eyes(mini.media, Watching(), read_pose, folder if drawn else folder / "aim", during)
    after = await nobody_else(args)
    return dict(found=found, motors=[before["control_mode"], after["control_mode"]])


async def aim(display, folder, read_pose, latest):
    """Show the card until Loopy's camera has read it a few times."""
    from loopy.perception.fusion import MEASURED_FOCAL_720P, Calibration
    from loopy.perception.watching import turned

    card, found, mount = folder / "aim/card.png", [], Calibration.pinhole().T_head_cam[:3, :3]
    cv2.imwrite(str(card), people.card())
    await display.show(card)
    until = time.monotonic() + 25
    while len(found) < 8 and time.monotonic() < until:
        await asyncio.sleep(.25)
        if (picture := latest()) is None:
            continue
        cv2.imwrite(str(folder / "aim/last.jpg"), picture)
        if view := people.geometry(picture, MEASURED_FOCAL_720P, (640, 360), turned(*astuple(read_pose())[:3]) @ mount):
            found.append(view)
    if not found:
        raise RuntimeError(f"Loopy's camera does not see the display. What it saw last is {folder}/aim/last.jpg")
    middle = {k: round(float(np.median([f[k] for f in found])), 3) for k in ("distance", "left", "up", "turned", "marks")}
    where = middle | dict(in_view=np.median([f["in_view"] or (0, 0) for f in found], axis=0).tolist())
    (folder / "aim.json").write_text(json.dumps(where | dict(advice=advice(where))))
    return where


def centre_in(view):
    """Where on the display somebody's head has to be for Loopy to see all of it. ``view`` is the part of its height in the picture."""
    return .5, round(max(view[0] + .3, min(.5, view[1] - .35)), 3)


def advice(where):
    """What to change about the lid, in words for the owner."""
    out, (top, bottom) = [], where["in_view"]
    if not .38 <= where["distance"] <= .65:
        out.append(f"The display is {100 * where['distance']:.0f} cm from Loopy's eyes. Put it about 50 cm away")
    if where["turned"] > 20:
        out.append(f"Turn the lid {where['turned']:.0f} degrees so that it faces Loopy")
    if abs(where["left"]) > 15:
        out.append(f"Move the Mac to Loopy's {'right' if where['left'] > 0 else 'left'}. It stands {abs(where['left']):.0f} degrees to its {'left' if where['left'] > 0 else 'right'}")
    if bottom - top < .62:
        out.append(f"Loopy sees only the part of the display from {100 * top:.0f}% to {100 * bottom:.0f}% of its height. Lower the Mac, or move it back")
    return out


def in_words(where):
    stands = f"The display is {100 * where['distance']:.0f} cm away, {where['left']:.0f} degrees to Loopy's left and {where['up']:.0f} up, turned by {where['turned']:.0f}"
    return "\n    ".join([stands, *advice(where)])


async def present(display, folder, arms, latest=None, *, card_s=0.):
    """Play the film once for each arm, and write down when every picture was there."""
    film, done = json.loads((folder / "film/screen.json").read_text()), {}
    if card_s:
        cv2.imwrite(str(folder / "card.png"), people.card())
        await display.show(folder / "card.png")
        await asyncio.sleep(card_s)
    for arm in arms:
        (folder / arm).mkdir(exist_ok=True)
        (folder / "alone").touch() if arm == "off" else (folder / "alone").unlink(missing_ok=True)
        done[arm] = await display.show(folder / "film")
        await asyncio.sleep(3.)
        done[arm] |= await display.play(folder / arm / "shown.jsonl", film["frames"] / film["fps"])
    return done


async def healthy(manager):
    """Raises unless Loopy is awake and well. With a fault in the stream Play goes on with the old body, and that is another film."""
    from loopy.runtime.session import runtime_status

    state = await runtime_status(manager.config) or await runtime_status(manager.config)  # one answer may be late on a busy Mac
    if wrong := trouble(state)[0]:
        raise RuntimeError(f"Loopy is not well: {wrong}")
    if state["state"] != "engaged" or (state.get("body") or {}).get("state") != "awake":
        raise RuntimeError(f"Loopy did not stay awake: {state['state']}, body {(state.get('body') or {}).get('state')}")


async def as_long_as(check, job):
    """``job``, given up as soon as ``check`` raises."""
    task = asyncio.create_task(job)
    try:
        while not task.done():
            await asyncio.wait((task,), timeout=.4)
            await check()
        return await task
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@contextlib.contextmanager
def standing_in(folder):
    """Whoever starts a Python of ours meanwhile gets ``inside``."""
    mine, beside = sys.executable, folder / "python"
    beside.write_text(f'#!/bin/bash\nexec {shlex.quote(mine)} -m tools.robot.stage _inside "$@"\n')
    beside.chmod(0o700)
    sys.executable = str(beside)
    try:
        yield
    finally:
        sys.executable = mine


@contextlib.asynccontextmanager
async def tall_view(folder):
    """Loopy from the Mac's camera, through a Terminal that may use it. See ``mac_camera.side_view``."""
    from loopy.operator.mac_camera import side_view

    view = side_view(folder)
    with standing_in(folder):
        await view.__aenter__()
    say(f"The Mac films Loopy. Look at {folder}/partner-camera/000000.jpg: is all of it there, with room for its ears?")
    try:
        yield
    finally:
        await view.__aexit__(None, None, None)


def isolated(folder, robot=ROBOT):
    """A session manager with a home of its own, like the Mac test partner's, whose app has a witness beside it."""
    from loopy.runtime.session import Paths, SessionManager, atomic_json, load_config

    saved, sockets = load_config(Paths()), Path(tempfile.mkdtemp(prefix="loopy-stage-", dir="/private/tmp" if sys.platform == "darwin" else None))
    os.environ.update(LOOPY_CONFIG_HOME=str(folder / "config"), LOOPY_RUNTIME_DIR=str(sockets), LOOPY_SESSION_ROOT=str(folder / "play"),
                      LOOPY_PLAY_DATABASE=str(folder / "db/state.sqlite"), LOOPY_STAGE=str(folder), PYTHONUNBUFFERED="1", LOOPY_STATE_HZ="4",
                      **dict.fromkeys(("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"), "nobody-is-asked"))  # so that nothing can be bought by mistake
    paths = Paths()
    atomic_json(paths.config, saved | dict(settings=saved["settings"] | SILENT | dict(host=robot, hardware_id=ROBOT_ID), control_socket=str(sockets / "control.sock"), coordination_socket=str(sockets / "coord.sock")))

    class Manager(SessionManager):
        async def start_backend(self):
            with standing_in(folder):
                return await super().start_backend()
    return Manager(paths)


async def perform(args, folder, *, manager=None, camera=tall_view, screen=people.screen, check=healthy):
    """Loopy awake before the display, once for each arm, filmed by the Mac. The production End whatever happens."""
    if manager is None:
        await nobody_else(args)
        manager = isolated(folder, args.robot)
    async with camera(folder), screen() as display:
        await display.show(folder / "film")
        ended(folder, dict(put_away=False, why="It has not come to an End yet"))
        start = asyncio.create_task(manager.play())
        try:
            await asyncio.shield(start)
            say("Loopy is awake. The film begins")
            shown = await as_long_as(functools.partial(check, manager), present(display, folder, args.company, card_s=3.))
        finally:
            # Motors that are being switched on have to be on before they can be taken off.
            await asyncio.gather(start, return_exceptions=True)
            end = ended(folder, await put_away(manager, args.robot, folder))
            if hasattr(manager, "paths"):
                keep_logs(manager, folder, end["put_away"] and not end["app_left"])
    return dict(shown=shown, end=end)


def ended(folder, end):
    """Keep what is known of the End, from before Loopy moves until it lies there. Whoever starts this reads it, however this process went."""
    (folder / "end.json").write_text(json.dumps(end, default=str))
    return end


async def lies(robot):
    """What the robot says of itself: how it lies, and the torque of its nine motors, read from their registers. Changes nothing."""
    from loopy.runtime.hardware import HardwareController, is_tucked

    reads = HardwareController(None, None, robot, ROBOT_ID)
    state = await reads.verified_state()
    return dict(mode=state["control_mode"], tucked=is_tucked(state), torque_on=[m["name"] for m in await reads.read_motors() if m["torque"]])


async def put_away(manager, robot, folder, *, patience=90., pause=4.):
    """The production End: a measured tuck, motors off, nine registers read. It is asked again while the link comes back. Then the
    robot is asked, because a Play that never woke has ended by itself and says nothing, and an app that died cannot."""
    from loopy.runtime.session import runtime_status

    say("Putting Loopy away")
    end, until = {}, time.monotonic() + patience
    while True:
        try:
            end = await manager.end()
            break
        except Exception as exc:
            end = dict(error=f"{type(exc).__name__}: {exc}")
            say(f"The End did not get through: {exc}")
        if time.monotonic() > until:
            break
        await asyncio.sleep(pause)
    answers = False
    if "error" in end:
        with contextlib.suppress(RuntimeError):  # raised when it answers, but nonsense
            answers = True
            answers = (await runtime_status(manager.config) or await runtime_status(manager.config)) is not None
        if not answers:  # an app that hangs keeps every other one from putting Loopy away. The motors go on holding what they hold
            await asyncio.to_thread(kill_group, manager.get_state("backend"))
    for left in (2, 1, 0):
        try:
            end["robot"] = found = await lies(robot)
            off = found["mode"] == "disabled" and not found["torque_on"]
            break
        except Exception as exc:
            end["robot"], off = f"{type(exc).__name__}: {exc}", end.get("torque") == "disabled"
            await asyncio.sleep(pause if left else 0)
    end |= dict(put_away=off, app_left=answers)
    mine, other = f"python -m tools.robot.stage --put-away {folder.name}", "tools/robot/launch.sh --put-away"
    flags = f"--robot {ROBOT} --yes-the-robot-is-clear HH:MM"
    if off:
        say("Loopy's motors are off")
        if isinstance(end["robot"], dict) and not end["robot"]["tucked"]:
            say("But its head does not lie where it should. Look at it")
        if answers:
            say(f"But its app is still there and keeps others from the robot. Run {mine} {flags}")
    else:
        say(f"LOOPY MAY STILL BE UP WITH ITS MOTORS ON ({end}). {'Its app is left running, so that it goes on holding. ' if answers else ''}"
            f"Look at it, clear its way, and run\n    {mine if answers else other} {flags}")
    return end


def keep_logs(manager, folder, tidy):
    """What the starter of the app said lies beside its sockets, in a folder that nobody would find."""
    with contextlib.suppress(OSError, shutil.Error):
        shutil.copytree(manager.paths.runtime, folder / "backend", dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.sock*"))
        if tidy:
            shutil.rmtree(manager.paths.runtime)


async def rescue(args, folder):
    """End the app that a run had to leave running. That somebody has looked at Loopy is what the flag says, so its motors may be
    switched on where they stand if nothing else helps. Production refuses that while one of them reports a fault."""
    from loopy.runtime.session import Paths, SessionManager, runtime_status

    os.environ.pop("LOOPY_RUNTIME_DIR", None)  # the settings of that run know where its sockets are
    os.environ.update(LOOPY_CONFIG_HOME=str(folder / "config"), LOOPY_SESSION_ROOT=str(folder / "play"))
    if not (folder / "config/config.json").exists():
        raise RuntimeError(f"No app was ever started from {folder}")
    manager = SessionManager(Paths())
    try:
        state = await runtime_status(manager.config)
    except RuntimeError as exc:
        state = dict(fault=str(exc))
    wrong, mends = trouble(state)
    if state and wrong and not mends:
        say(f"{wrong}. Switching the motors on where they stand")
        try:
            await manager.hardware(dict(id=f"stage-{time.time():.0f}", action="recover_motors"))
        except Exception as exc:
            say(f"That did not work: {exc}")
    end = ended(folder, await put_away(manager, args.robot, folder))
    keep_logs(manager, folder, end["put_away"] and not end["app_left"])
    return dict(end=end)


async def guarded(job, *, parent=None):
    """Run it to its end. A signal, or the death of whoever started it, cancels it once, and then its ``finally`` has all the time it needs."""
    task, loop = asyncio.create_task(job), asyncio.get_running_loop()
    asked = []

    def stop(why):
        if not asked:
            asked.append(why)
            say(f"Stopping: {why}")
            task.cancel()
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        loop.add_signal_handler(number, stop, signal.Signals(number).name)
    while not task.done():
        await asyncio.wait((task,), timeout=.5)
        if parent is not None and os.getppid() != parent:
            stop("the terminal is gone")
    if task.cancelled():
        raise RuntimeError("Stopped before the film was over: " + ", ".join(asked))
    return task.result()


def wait_for(child):
    """``child.wait()`` that no signal gets lost in. The system may hand one to a thread of numpy's, and then a process that only
    waits hears of it when the wait is over: a Ctrl-C that comes when the film has ended."""
    while child.poll() is None:
        time.sleep(.1)
    return child.returncode


def there(words):
    """The Mac's half, called by ``ask_the_mac``. This process belongs to the terminal and may be killed with it, the one that it starts not."""
    if words[0] != "_apart":
        child = subprocess.Popen([sys.executable, "-u", "-m", "tools.robot.stage", "_there", "_apart", str(os.getpid()), *words], start_new_session=True, stdin=subprocess.DEVNULL)
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(number, lambda *_: child.send_signal(signal.SIGINT))
        return wait_for(child)
    parent, what, folder, args = int(words[1]), words[2], Path(words[3]).expanduser(), arguments(looked=str).parse_args(words[4:])
    if why := refuse(args):
        say(why)
        return 2
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    note = folder / "mac.json"
    note.write_text(json.dumps(dict(running=os.getpid())))
    awake = subprocess.Popen(["/usr/bin/caffeinate", "-dims", "-w", str(os.getpid())])
    try:
        answer, code = asyncio.run(guarded(dict(watch=watch, perform=perform, rescue=rescue)[what](args, folder), parent=parent)), 0
    except (Exception, KeyboardInterrupt) as exc:
        answer, code = dict(error=f"{type(exc).__name__}: {exc}"), 1
        say(answer["error"])
    finally:
        awake.terminate()
    note.write_text(json.dumps(answer, default=str))
    return code


def ask_the_mac(what, folder, words, tree, *, patience=300.):
    """Run ``there`` on the Mac, in ``tree`` and with the environment of ``scripts/loopy``. ``folder`` is the run's as this side sees it.

    Loopy's End does not hang on this line. If the line is cut, wait until the Mac says how it went."""
    setup = f"""set -eu
base="$HOME/.local/share/loopy"; sim="$base/simulator-venv"; gst="$sim/lib/python3.12/site-packages/gstreamer_python/lib"
export PY="$sim/bin/python" LOOPY_PYTHON="$sim/bin/python" REACHY_FACE_PYTHON="$base/simulator-face-venv/bin/python" LOOPY_GESTURE_PYTHON="$base/gesture-venv/bin/python"
export PYTHONPATH="$PWD/src:$PWD:$PWD/research/body-gym:$gst/python3.12/site-packages" GI_TYPELIB_PATH="$gst/girepository-1.0" HF_HUB_OFFLINE=1 LOOPY_WAKE_GUEST="${{LOOPY_WAKE_GUEST:-dev}}"
umask 077
exec "$PY" -u -m tools.robot.stage _there {shlex.join([what, f"~/loopy-data/sessions/{folder.name}", *words])}"""
    note = folder / "mac.json"
    note.unlink(missing_ok=True)
    child = subprocess.Popen(["mac", "bash", "-c", setup], cwd=tree, stdin=subprocess.DEVNULL)
    # Ctrl-C asks for the End and does not cut the line, so that what becomes of Loopy can be read here.
    kept = {number: signal.signal(number, lambda *_: child.send_signal(signal.SIGINT)) for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        code, tick = wait_for(child), 0
        while "running" in (state := whole(note) or {}) and tick < 2 * patience:
            tick += 1
            if tick == 4:  # before that, only the shared folder may lag behind
                say("The line to the Mac is cut. Waiting until it has put Loopy away")
            time.sleep(.5)
    finally:
        for number, handler in kept.items():
            signal.signal(number, handler)
    if (whole(folder / "end.json") or {}).get("put_away") is False:
        say(f"IT IS NOT KNOWN THAT LOOPY LIES THERE WITH ITS MOTORS OFF. Look at it. What is known is in {folder}/end.json")
        return 3
    if not state and code != 2:
        say(f"Nothing was started. The Mac could not be asked (mac ended with {code})")
        return 1
    return code if code in (0, 1, 2, 3) else int("error" in state or "running" in state)


def whole(path):
    """A JSON file, or None while there is none or only part of it."""
    with contextlib.suppress(OSError, ValueError):
        return json.loads(path.read_text())


# Without a robot ----------------------------------------------------------------------------------


class Lens:
    """What Loopy's camera makes of the display: a room, the display standing in it, blur and grain."""

    def __init__(self, scene, *, distance=.5, left=4., up=5., turned=8.):
        from body_gym.v70.stage import Stage

        self.room = Stage(replace(scene, actors=[]), size=(1280, 720))
        a, e, q = np.radians([left, up, turned])
        middle = distance * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        ahead = middle / distance
        right = np.cross(ahead, (0, 0, 1.))
        right /= np.linalg.norm(right)
        above = np.cross(right, ahead)
        right = right * math.cos(q) + ahead * math.sin(q)
        w, h = np.array(people.DISPLAY_MM) / 2000
        self.corners = np.array([middle + x * w * right + y * h * above for x, y in ((-1, 1), (1, 1), (1, -1), (-1, -1))])

    def picture(self, at, pose, display):
        """``display`` is what is on it at that moment, and ``pose`` where the head is."""
        pose = np.asarray(pose, float)[None]
        out = np.ascontiguousarray(self.room.picture(at, pose)[..., ::-1])
        small = cv2.resize(display, None, fx=.4, fy=.4, interpolation=cv2.INTER_AREA)
        u, v, deep = self.room.project(self.corners, pose[0])
        if deep.min() < .05:
            return out
        h, w = small.shape[:2]
        where = cv2.getPerspectiveTransform(np.float32([(0, 0), (w, 0), (w, h), (0, h)]), np.float32(np.stack([u, v], 1)))
        lit = cv2.warpPerspective(cv2.convertScaleAbs(small, alpha=.92, beta=6), where, (1280, 720), flags=cv2.INTER_LINEAR)
        there = cv2.warpPerspective(np.full((h, w), 255, np.uint8), where, (1280, 720))[..., None] / 255.
        return cv2.GaussianBlur(np.uint8(out * (1 - there) + lit * there), (3, 3), 0)


class Media:
    """The SDK's camera, on the clock of the rehearsal: pictures arrive late, unevenly and in order, each seen from where the head was."""

    def __init__(self, lens, film, shown, pose_now, seed=0):
        from body_gym.v70.plant import CameraDelay

        self.lens, self.film, self.pose_now, self.delay, self.began, self.last = lens, film, pose_now, CameraDelay(seed), time.monotonic(), None
        self.times, self.frames = [r["t"] for r in shown], [r["frame"] for r in shown]

    def tick(self):
        self.delay.record(time.monotonic() - self.began, self.pose_now())

    async def next(self):
        """As the SDK does, it waits up to 20 ms for a new picture."""
        for _ in range(5):
            found = self.delay.available(time.monotonic() - self.began)
            if found and found[0] != self.last:
                self.last, pose = found
                k = max(0, int(np.searchsorted(self.times, self.began + self.last, "right")) - 1)
                return self.lens.picture(self.began + self.last, pose, self.film.frame(self.frames[k]))
            await asyncio.sleep(.004)
        return None

    get_frame = next  # ``Rehearsal`` waits for it on the loop, where Play has a thread


def scene_of(film):
    from body_gym.v70.contract import situation

    return situation(film.situation)


def quick_eyes(on_the_mac=False):
    """The live eyes without a thread: the clock of a rehearsal stands still while they look. Their engine is the fallback of this
    machine, which finds small faces badly and guesses at hands, or that of the Mac, which is what Loopy has."""
    from body_gym.v70.people import FACE_LIBS, FACE_PYTHON

    from loopy.perception.watching import Watching

    class Eyes(Watching):
        LOOKS_S = .03  # what one picture takes on the Mac

        def start(self):
            self._open()

        def offer_frame(self, *args, **kwargs):
            before = self.offered
            super().offer_frame(*args, **kwargs)
            if self.offered is not before:
                asyncio.get_running_loop().call_later(self.LOOKS_S, self._look)

        def close(self):
            self.closing = True
            self._kill()

    worker = str(ROOT / "src/loopy/perception/watching_worker.py")
    command = ["env", f"LD_LIBRARY_PATH={FACE_LIBS}", FACE_PYTHON, "-I", "-u", worker, "--mediapipe"]
    if on_the_mac:
        command = ["mac", "bash", "-c", f'exec "$HOME/.local/share/loopy/simulator-venv/bin/python" -I -u "$HOME/OrbStack/dev"{shlex.quote(worker)} --vision']
    # This camera turns by exactly what the head does. The real one turns a tenth more as it rolls.
    return Eyes(roll_gain=1., clock=lambda: time.monotonic(), command=command)


@contextlib.contextmanager
def rehearsal_clock():
    """Time that passes only while everybody sleeps, so nothing here can be late because this machine is busy."""
    from tests.test_stream_body import VirtualLoop

    async def inline(call, *args, **kwargs):
        out = call(*args, **kwargs)
        return await out if asyncio.iscoroutine(out) else out

    loop, kept = VirtualLoop(), (time.monotonic, asyncio.to_thread)
    time.monotonic, asyncio.to_thread = loop.time, inline
    asyncio.set_event_loop(loop)
    try:
        yield loop.run_until_complete
    finally:
        time.monotonic, asyncio.to_thread = kept
        asyncio.set_event_loop(None)
        loop.close()


def showing(film, began, seed=0):
    """The rows that the window would write: refreshes 120 times a second, and one picture in fifty misses its own."""
    rng = np.random.default_rng(seed)
    return [people.shown(film, k, began + math.ceil((k / film.fps + (rng.random() < .02) / 120) * 120 - 1e-6) / 120, late=0) for k in range(film.frames)]


async def rehearse_eyes(folder, lens, eyes):
    """``--eyes-only`` with everything but the robot, the display and the network."""
    from loopy.motion.body import SLEEP

    (folder / "eyes").mkdir()
    shown = showing(film := people.Film(folder / "film"), time.monotonic() + 1.)
    media = Media(lens, film, shown, lambda: astuple(SLEEP))

    async def during(_):
        while time.monotonic() < shown[-1]["t"] + 1.5:
            media.tick()
            await asyncio.sleep(.02)
    await with_open_eyes(media, eyes, lambda: SLEEP, folder, during)
    write_rows(folder / "eyes/shown.jsonl", shown)


async def rehearse(folder, eyes, seed, up=5.):
    """Play's host, policy, stream body, writer and End around the gym's fitted motors, which answer as Loopy's do, before the display."""
    from body_gym.v70.bank import Bank
    from body_gym.v70.plant import Plant

    from loopy.devices.devices import camera_capture
    from loopy.judgment.mind import LiveMind
    from loopy.motion.body import BodyState, Pose
    from loopy.motion.body_policy import BodyPolicy
    from loopy.motion.motion import FaceTracker, Motion
    from loopy.motion.stream_body import StreamBody
    from loopy.recording.session_recorder import SessionRecorder
    from loopy.runtime.hardware import HardwareController, is_tucked
    from loopy.runtime.host import LoopyHost
    from tests.test_loopy_host import Audio, Provider, command

    motion = Motion(track=True, reach_model="refined")
    motion.now, plant, on = time.monotonic(), Plant(seed, astuple(motion.pose)), [True]

    def measured():
        return Pose(*map(float, plant.measured))

    def set_target(**_):  # the only way to the motors
        if on[0]:
            plant.step(astuple(motion.pose))
            plant.state[1] = min(plant.state[1], 32.) if plant.state[8] < -25 else plant.state[1]  # low down, the shell carries the head

    host = LoopyHost(Audio(), motion, lambda owner: Provider(owner), clock=time.monotonic, attention=SimpleNamespace(available=True, fault=None, frames=0, detections=0))
    motion.movements.read_pose = measured
    policy = host.body_policy = motion.body_policy = BodyPolicy(host, SimpleNamespace(uses_conversation=True, uses_words=True), measured, camera_lag=.36, fixes=True)
    policy.stream = StreamBody(policy, motion, Bank(), eyes=eyes, mind=LiveMind(None, seed=seed), seed=seed, clock=lambda: 0.)

    class Motors(HardwareController):
        async def verified_state(self):
            p = plant.measured.tolist()
            return dict(control_mode="enabled" if on[0] else "disabled", body_yaw=math.radians(p[3]), antennas_position=[math.radians(p[4]), math.radians(p[5])],
                        head_pose=dict(zip((*ANGLES, "x", "y", "z"), (*np.radians(p[:3]), *p[6:]), strict=True)))

        async def set_mode(self, mode):
            on[0] = mode == "enabled"

        async def read_motors(self):
            return [dict(id=m, torque=on[0], error=0) for m in range(10, 19)]

    motors = host.hardware = Motors(host, SimpleNamespace(set_target=set_target), "nowhere", ROBOT_ID)
    folder.mkdir(parents=True, exist_ok=True)
    witness, recorder = Witness(folder).install(), SessionRecorder(folder)
    recorder.install((("loopy.perception.watching", "Watching", "offer_frame", "_camera"),))
    eyes.start()
    await host.start()
    jobs = dict(watch=host.outputs.watch(), writer=motion.run(motors), policy=policy.run(), motors=motors.run())
    tasks = [asyncio.create_task(job, name=name) for name, job in jobs.items()]
    try:
        assert command(host, "wake", "wake")["accepted"]
        while motion.body.state != BodyState.AWAKE or not policy.active():
            await asyncio.sleep(.02)
        shown = showing(film := people.Film(folder.parent / "film"), time.monotonic() + 3., seed)
        media = Media(Lens(scene_of(film), up=up), film, shown, lambda: astuple(measured()), seed)
        tasks.append(asyncio.create_task(camera_capture(media, SimpleNamespace(latest_video=None, withdraw_camera=lambda _: None), motion, body_policy=policy,
                                                        fps=FaceTracker.FPS, video_enabled=False)))
        while time.monotonic() < shown[-1]["t"] + 2.:
            media.tick()
            await asyncio.sleep(.02)
            for task in tasks:
                if task.done():
                    task.result()
        failures = policy.stream.total_failures
        motors.submit("end", "release_all")
        while motors.current.get("status") not in ("completed", "failed"):
            await asyncio.sleep(.1)
        end = dict(status=motors.current["status"], reason=motors.current["reason"], tucked=is_tucked(await motors.verified_state()), motors_on=on[0])
    finally:
        await host.close()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        eyes.close()
        recorder.close()
        witness.close()
    write_rows(folder / "shown.jsonl", shown)
    (folder / "end.json").write_text(json.dumps(end | dict(stream_failures=failures)))


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def rows_of(path):
    """Every whole row of a log. The last one may have been cut off."""
    out = []
    for line in path.read_text().splitlines() if path.exists() else ():
        with contextlib.suppress(ValueError):
            out.append(json.loads(line))
    return out


def film_the_puppet(folder, show, spans):
    """What the Mac's camera would have kept of Loopy: the drawn robot, in the pose it had, in the same files."""
    from concurrent.futures import ProcessPoolExecutor

    from body_gym.v70.demo import _body

    camera, times = folder / "partner-camera", np.concatenate([np.arange(show.when(a), show.when(b), 1 / 15) for a, b in spans])
    camera.mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as pool, (camera / "frames.jsonl").open("w") as log:
        for i, picture in enumerate(pool.map(_body, [show.head(t) for t in times], chunksize=16)):
            cv2.imwrite(str(camera / f"{i:06d}.jpg"), picture)
            log.write(json.dumps(dict(t=float(times[i]), file=f"{i:06d}.jpg")) + "\n")


# What came of it ----------------------------------------------------------------------------------


def spread(x, digits=3):
    """Median, and between which values nine in ten are."""
    x = np.asarray([v for v in x if v is not None and math.isfinite(v)], float)
    return None if not len(x) else dict(median=round(float(np.median(x)), digits), low=round(float(np.percentile(x, 5)), digits),
                                        high=round(float(np.percentile(x, 95)), digits), n=len(x))


def cut(script, until):
    """A scene as far as it was shown, for a run that was stopped. What nobody saw was not missed, and an answer needs its time."""
    if until > script.seconds - .5:
        return script
    return replace(script, seconds=round(until, 2), events=[e for e in script.events if max(e.t, e.evident or 0., e.end or 0.) + 1.5 < until],
                   actors=[replace(actor, actions=[a for a in actor.actions if a[1] + 1.5 < until]) for actor in script.actors])


STRANGER = "somebody beside the display"


class Show:
    """One showing of a film, with everything on the clock of its script."""

    def __init__(self, film, shown, witness, pictures):
        """``pictures`` are (number, received, path) of Loopy's camera."""
        from body_gym.v70.contract import situation

        self.film, self.shown = film, shown
        self.t, self.s = np.array([r["t"] for r in shown]), np.array([r["s"] for r in shown])
        self.script = situation(film.situation)
        self.situation = cut(self.script, float(self.s[-1]))
        first, last = self.t[0] - 2., self.t[-1] + 2.5
        self.rows = {}
        for row in witness:
            if first <= row["t"] <= last:
                self.rows.setdefault(row["kind"], []).append(row)
        self.pictures = [p for p in pictures if first <= p[1] <= last]
        self._poses = {k: (np.array([r["t"] for r in self.rows.get(k, ())]), np.array([r["pose"] for r in self.rows.get(k, ())])) for k in ("head", "sent")}
        self._read_the_marks()
        self._who_is_who()

    def when(self, s):
        """The moment at which this second of the script was on the display."""
        return float(np.interp(s, self.s, self.t)) + min(0., s - self.s[0])

    def second(self, t):
        return float(np.interp(t, self.t, self.s)) + min(0., t - self.t[0])

    def head(self, t, which="head"):
        times, rows = self._poses[which]
        return np.array([np.interp(t, times, column) for column in rows.T])

    def poses(self, which="head"):
        """One row for each fiftieth of a second of the script."""
        t = np.array([self.when(s) for s in np.arange(round(self.situation.seconds * 50)) / 50])
        times, rows = self._poses[which]
        return np.column_stack([np.interp(t, times, column) for column in rows.T])

    def head_unknown(self):
        """For how many seconds nobody knows where the head was: no reading for a while, or the very same one over and over although
        Loopy was told to move, as when the link stalls and the SDK repeats its last. ``poses`` draws a line across both."""
        (times, rows), (told_at, sent), lost = self._poses["head"], self._poses["sent"], 0
        for t in np.arange(self.t[0], self.t[-1], .1):
            a, b = np.searchsorted(times, (t - .5, t + .5))
            c, d = np.searchsorted(told_at, (t - .5, t + .5))
            gap = b == a or np.abs(times[a:b] - t).min() > .25
            lost += gap or bool(d - c > 1 and np.ptp(rows[a:b], 0).max() == 0 and np.ptp(sent[c:d, :3], 0).max() > 2)
        return round(.1 * lost, 1)

    def _read_the_marks(self):
        """Which picture of the film each of Loopy's pictures shows, and when that one was on the display."""
        self.seen, corners = {}, []
        poses = {p["number"]: p["pose"] for p in self.rows.get("picture", ())}
        for number, received, path in self.pictures:
            about = int(np.searchsorted(self.t, received - .4)) - 1
            if about < 0 or (picture := cv2.imread(str(path))) is None or (found := people.read(picture, near=self.shown[about]["frame"] % 1000)) is None:
                continue
            i = next((i for i in range(max(0, about - 60), min(len(self.shown), about + 60)) if self.shown[i]["frame"] % 1000 == found[0]), None)
            if i is None:
                continue
            until = self.t[i + 1] if i + 1 < len(self.t) else self.t[i] + 1 / self.film.fps
            if -.02 < received - self.t[i] < FAR_S:
                self.seen[number] = SimpleNamespace(shown=float(self.t[i] + until) / 2, frame=self.shown[i]["frame"], received=received)
                if found[1] is not None and poses.get(number):
                    corners.append(self._in_the_room(found[1], poses[number], picture.shape))
        # The display stands still, so its place in the room is the middle of what all the pictures say.
        self.place = np.median(corners, axis=0) if corners else None

    def truth(self):
        """{person: rows of (roll, pitch, yaw)}, every 80 ms, NaN while the display does not show them."""
        out = {actor.id: np.full((int(self.situation.seconds / .08), 3), np.nan) for actor in self.situation.actors}
        for i in range(len(next(iter(out.values())))):
            for who, r in self.film.people[min(int(i * .08 * self.film.fps), self.film.frames - 1)].items():
                if 0 < (r["head"][0] + r["head"][2]) / 2 < 1:
                    out[who][i] = r["angles"]
        return out

    def _in_the_room(self, matrix, pose, shape):
        """Bearing and elevation of the display's corners."""
        from loopy.perception.fusion import MEASURED_FOCAL_720P, Calibration
        from loopy.perception.watching import View

        view = View(Calibration([[MEASURED_FOCAL_720P[0], 0, 640], [0, MEASURED_FOCAL_720P[1], 360], [0, 0, 1]], None, 1280, 720), pose)
        spots = cv2.perspectiveTransform(np.float64([[(0, 0), (1, 0), (1, 1), (0, 1)]]), matrix)[0]
        ahead, left, up = view.rays(spots / (shape[1], shape[0])).T
        return np.degrees(np.stack([np.arctan2(left, ahead), np.arctan2(up, np.hypot(ahead, left))], 1))

    def _spot(self, x, y):
        a, b, c, d = self.place
        return (1 - y) * ((1 - x) * a + x * b) + y * ((1 - x) * d + x * c)

    def _who_is_who(self):
        """For each picture, which of the people on the display each reading of the eyes was, and who was there besides."""
        self.readings, self.names, self.strangers, self.outside = [], {}, 0, set()
        by_taken = {p["taken"]: p["number"] for p in self.rows.get("picture", ())}
        if self.place is None:
            return
        wide = abs(self.place[0, 0] - self.place[1, 0])
        for row in self.rows.get("eyes", ()):
            mark = self.seen.get(by_taken.get(row["taken"]))
            if mark is None:
                continue
            truth, left = self.film.people[mark.frame], dict(self.film.people[mark.frame])
            left = {who: r for who, r in left.items() if 0 < (r["head"][0] + r["head"][2]) / 2 < 1}
            here, found = len(left), []
            for p in sorted(row["people"], key=lambda p: -p["sure"]):
                near = {who: float(np.hypot(*(self._spot((r["head"][0] + r["head"][2]) / 2, (r["head"][1] + r["head"][3]) / 2) - (p["bearing"], p["elevation"]))))
                        for who, r in left.items()}
                who = min(near, key=near.get, default=None)
                if who is None or near[who] > .3 * wide:
                    self.strangers += 1
                    self.outside.add(p["id"])
                    continue
                left.pop(who)
                angles, (chin, aside) = truth[who]["angles"], truth[who]["rest"]
                found.append((who, p, (angles[0], angles[1] + chin, angles[2] + aside)))
                self.names.setdefault(p["id"], []).append((row["taken"], who))
            self.readings.append(SimpleNamespace(mark=mark, taken=row["taken"], known=row["t"], here=here, found=found))

    def actor(self, name, t):
        """Whom one of Loopy's names meant at a moment, ``STRANGER`` for somebody who was never on the display, or ""."""
        return next((who for at, who in reversed(self.names.get(name, ())) if at <= t), STRANGER if name in self.outside and name not in self.names else "")


def ages(show):
    """How old a picture is, counted from the middle of the time it was on the display."""
    used = {}
    for row in show.rows.get("used", ()):
        used.setdefault(row["taken"], row["t"])
    taken = {p["number"]: p["taken"] for p in show.rows.get("picture", ())}
    known = {row["taken"]: row["t"] for row in show.rows.get("eyes", ())}
    seen = [(m, taken.get(n)) for n, m in show.seen.items()]
    during = [number for number, received, _ in show.pictures if show.t[0] + .6 < received < show.t[-1]]
    return dict(arrived=spread(m.received - m.shown for m, _ in seen), read=spread(known[t] - m.shown for m, t in seen if t in known),
                used=spread(used[t] - m.shown for m, t in seen if t in used),
                exposure_as_assumed_minus_shown=spread(t - m.shown for m, t in seen if t is not None),
                pictures_a_second=round(sum(show.t[0] <= at <= show.t[-1] for _, at, _ in show.pictures) / (show.t[-1] - show.t[0]), 1), display_readable=round(sum(n in show.seen for n in during) / max(1, len(during)), 3))


def fit(a, b):
    """Correlation, size and what remains between a truth and a reading, each from its own middle."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 20:
        return None
    a, b = a[ok] - np.median(a[ok]), b[ok] - np.median(b[ok])
    size = float(a @ b / max(a @ a, 1e-9))
    return dict(r=round(float(a @ b / math.sqrt(max((a @ a) * (b @ b), 1e-9))), 3), size=round(size, 3), left_deg=round(float(np.sqrt(np.mean((b - size * a)**2))), 2), n=int(ok.sum()))


def eyes_found(show):
    """What the live eyes made of the person: angles, and the nods, tilts, shakes and waves of the script that they found."""
    out = dict(angles={}, found={}, wrong_a_minute={}, readable=None, people_seen=None, strangers_a_picture=round(show.strangers / max(1, len(show.readings)), 3))
    here = sum(r.here for r in show.readings)
    if here:
        out["people_seen"] = round(sum(len(r.found) for r in show.readings) / here, 3)
        out["readable"] = round(sum(p["angles"] is not None for r in show.readings for _, p, _ in r.found) / max(1, sum(len(r.found) for r in show.readings)), 3)
    pairs = [(who, p["angles"], truth) for r in show.readings for who, p, truth in r.found if p["angles"] is not None]
    for i, axis in enumerate(ANGLES):
        out["angles"][axis] = fit([t[i] for who, _, t in pairs if who == "p1"], [a[i] for who, a, _ in pairs if who == "p1"])
    events = {}
    for e in show.rows.get("gesture", ()):
        events[e["who"], e["what"], e["at"]] = e  # as last told
    told = [dict(kind=e["what"], who=show.actor(e["who"], e["until"]), begin=show.second(e["at"]), end=show.second(e["until"])) for e in events.values()]
    told = [e for e in told if e["who"] != STRANGER]  # the owner may nod as well
    used, minutes = set(), show.situation.seconds / 60
    counts = {(actor.id, *action) for actor in show.situation.actors for action in actor.actions}  # one that was going on at the end is neither found nor wrong
    for kind in ("nod", "shake", "wave", "tilt"):
        done = [(actor.id, a, b, name) for actor in show.script.actors for a, b, name in actor.actions if name.startswith(kind)]
        hits, asked = 0, sum(one in counts for one in done)
        for who, a, b, name in done:
            if kind == "tilt":
                way = 1 if name == "tilt_right" else -1
                rolls = [p["roll"] for r in show.readings if a + .3 < show.second(r.mark.shown) < b for w, p, _ in r.found if w == who and p["roll"] is not None]
                hits += (who, a, b, name) in counts and len(rolls) > 3 and np.percentile(np.array(rolls) * way, 70) > 9  # degrees at which ``facts.signs_of`` calls it a tilt
                continue
            match = [i for i, e in enumerate(told) if e["kind"] == kind and e["who"] in (who, "") and e["begin"] < b + .4 and e["end"] > a - .4]
            used.update(match)
            hits += (who, a, b, name) in counts and bool(match)
        if asked:
            out["found"][kind] = [int(hits), asked]
        if kind != "tilt":
            out["wrong_a_minute"][kind] = round(sum(e["kind"] == kind for i, e in enumerate(told) if i not in used) / minutes, 2)
    return out


LAGS = range(7, 32)  # of 80 ms. Nothing that Loopy saw can show any sooner: the picture alone takes 0.4 s and the motors 0.2


def answer(show, them, which):
    """How the head went with the person at every delay up to 2.5 s: {axis: (correlation, size, delay)}, the best positive one."""
    from body_gym.v70.compare import _moves

    ours, out = show.poses(which)[::4], {}
    n = min(len(ours), len(them))
    for k, axis in enumerate(ANGLES):
        a, b = _moves(them[:n, k]), _moves(ours[:n, k])
        best = None
        for lag in LAGS:
            x, y = a[:n - lag], b[lag:]
            ok = np.isfinite(x)
            if ok.sum() > 60 and x[ok].std() > .8:
                r = float((x[ok] * y[ok]).sum() / math.sqrt(max(1e-9, (x[ok]**2).sum() * (y[ok]**2).sum())))
                best = max(best or (-1.,), (r, float((x[ok] * y[ok]).sum() / (x[ok]**2).sum()), lag * .08))
        out[axis] = best and dict(r=round(best[0], 3), size=round(best[1], 3), delay_s=round(best[2], 2))
    return out


def by_chance(show, them, every_s=4.):
    """The share of nods and of tilts that count as followed when the same head is held against the person of 12 s and more before
    or after. ``each_answer`` takes the best of many delays, so a head that merely moves scores as well."""
    ours, found = show.poses()[::4], {}
    for shift in np.arange(12., show.situation.seconds - 12., every_s):
        for x in each_answer(show, them, np.roll(ours, round(shift / .08), 0)):
            found.setdefault(x["what"][:4], []).append(x["followed"])
    return {what: round(float(np.mean(hits)), 2) for what, hits in found.items()}


def each_answer(show, them, ours=None):
    """Every nod and tilt of the first person by itself: how much later Loopy's head did the same, and how large.

    It has to go there and come back, as they did, and no sooner than it can have seen them. A head that only settles into
    another pose at that moment, or was on its way before, does not follow. Loopy lets go more slowly than people do, and has 0.8 s for it."""
    ours, out = show.poses()[::4] if ours is None else ours, []
    for a, b, name in show.situation.actors[0].actions:
        k = dict(nod=1, tilt_right=0, tilt_left=0).get(name)
        i, j = max(0, round((a - .4) / .08)), round((b + .5) / .08)
        if k is None or not np.isfinite(theirs := them[i:j, k]).all():
            continue
        theirs, best = theirs - np.median(theirs), (0., 0, 0., False)
        for lag in range(26):
            mine = ours[i + lag:j + lag, k]
            if len(mine) == len(theirs):
                size, end = float(np.ptp(mine)), i + lag + len(mine)
                then = ours[end - 4:end + 10, k]
                back = min(abs(np.mean(then[n:n + 4]) - np.mean(mine[:4])) for n in range(len(then) - 3))
                mine = mine - np.median(mine)
                best = max(best, (float(theirs @ mine) / max(1e-6, float(np.linalg.norm(theirs) * np.linalg.norm(mine))), lag, size, bool(back < size / 2)))
        r, lag, size, returned = best
        did = r > .6 and size > (4., 3.5)[k] and returned and lag >= LAGS[0]  # degrees that a person across the desk can see, as in ``score.VISIBLE``
        out.append(dict(what=name, at=round(a, 1), theirs_deg=round(float(np.ptp(theirs)), 1), loopy_deg=round(size, 1), delay_s=round(lag * .08, 2) if did else None, followed=bool(did)))
    return out


def trace_of(show):
    """The run in the gym's own form, so that the gym's own measures can judge it."""
    from body_gym.v70.arena import Trace

    def rows(kind):
        return [(round(show.second(r["t"]), 3), r) for r in show.rows.get(kind, ()) if show.t[0] <= r["t"] <= show.t[-1]]
    began = [dict(r["reaction"], t=s, seen_at=s) for s, r in rows("began")]
    partners = [(0., "")]
    for s, r in rows("mind"):
        if r["who"] != partners[-1][1]:
            partners.append((s, r["who"]))
    return Trace(show.situation.id, show.poses("sent"), show.poses("head"), issued=began, admissions=[dict(t=r["t"], skill=r["skill"]) for r in began],
                 labels=[dict(t=r["t"], skill=r["skill"], bearing=r["bearing"], note=r["note"]) for r in began if r["phase"] in ("start", "revise")],
                 doing=[dict(r["doing"], t=s) for s, r in rows("mind") if r["doing"]], reflexes=[dict(t=s, kind=r["reflex"][0]) for s, r in rows("mind") if r["reflex"]], partners=partners)


def card(show, trace, them_by_actor):
    """The gym's score card. Whom Loopy meant comes from where they were on the display."""
    from body_gym.v70 import compare
    from body_gym.v70.score import score
    from body_gym.v70.watch import accept_for

    def whom(track, s):
        return show.actor(track, show.when(s))

    def partner(s):
        return whom(next((who for since, who in reversed(trace.partners) if since <= s), ""), s)
    return score(show.situation, trace, accept_for(show.situation), compare.joined(them_by_actor)) | dict(
        lines=[], followed=compare.followed(show.situation, them_by_actor, trace.poses, partner))


def _in_the_gym(job):
    """The same script in the gym, with the rules on perfect senses, on one of the gym's bodies."""
    from body_gym.v70 import compare, episodes
    from body_gym.v70.arena import run
    from body_gym.v70.plant import Plant
    from body_gym.v70.soundscape import render
    from body_gym.v70.watch import RulesController

    script, plant, company = job
    people._teach_the_stage()
    _, library = episodes.assets()
    audio = render(script, library)
    hear, controller = episodes.features(audio.room, audio.own), RulesController()
    if not company:
        keep = controller._keep_company

        def alone(obs):
            keep(obs)
            obs.mirror.strength = 0.
        controller._keep_company = alone
    trace = run(script, controller, plant=Plant(plant), beats=episodes.pulse(hear), hear=hear, room=audio.room.reshape(-1, episodes.TICK))
    return compare.marked(script, trace) | dict(poses=trace.poses)


def examine(film, shows, *, here="robot", workers=2, plants=(1, 2)):
    """The report of a run: {arm: ..} and, side by side, the gym's measures of the same script here and in the gym."""
    from concurrent.futures import ProcessPoolExecutor

    from body_gym.v70 import compare
    from body_gym.v70.report import parts, pool, tallies

    people._teach_the_stage()
    report, cards = dict(arms={}), {}
    for arm, show in shows.items():
        found = dict(age_s=ages(show), eyes=eyes_found(show), display=None if show.place is None else dict(
            left=round(float(show.place[:, 0].mean()), 1), up=round(float(show.place[:, 1].mean()), 1), wide_deg=round(float(abs(show.place[0, 0] - show.place[1, 0])), 1),
            wide_deg_as_drawn=round(2 * people.half_view(film.distance), 1)), shown_s=round(float(show.s[-1]), 1),
            missing=[k for k in ("picture", "eyes", *(() if arm == "eyes" else ("used", "mind", "head", "sent"))) if not show.rows.get(k)])
        if min(len(show._poses[k][0]) for k in ("head", "sent")) > 50:
            found["head_unknown_s"] = show.head_unknown()
            trace = trace_of(show)
            truth = show.truth()
            them = truth["p1"]
            found |= dict(answer=answer(show, them, "head"), command=answer(show, them, "sent"), each=each_answer(show, them), by_chance=by_chance(show, them),
                          did=[(r["t"], r["skill"]) for r in trace.admissions], kept_company_with=[(s, show.actor(who, show.when(s)) or who) for s, who in trace.partners])
            cards[f"{here}, {arm}"] = [card(show, trace, truth)]
        if missed := show.rows.get("failed"):
            found["witness_missed"] = sorted({r["what"] for r in missed})
        report["arms"][arm] = found
    if cards:
        jobs = [(show.situation, p, arm == "on") for arm, show in shows.items() for p in plants]
        with ProcessPoolExecutor(workers) as run:
            for (_, _, company), row in zip(jobs, run.map(_in_the_gym, jobs), strict=True):
                row.pop("poses")
                cards.setdefault("gym, " + ("on" if company else "off"), []).append(row)
        told = {name: {k: float(np.ravel(v)[0]) for k, v in parts(pool(map(tallies, rows))).items()} for name, rows in cards.items()}
        for name, rows in cards.items():
            told[name] |= {f"{k} {what}": x for k, pair in compare.company(rows).items() for what, x in zip(("followed", "size"), pair, strict=True)}
        report["measures"] = {k: {name: None if (x := told[name].get(k)) is None or not math.isfinite(x) else round(float(x), 3) for name in cards}
                              for k in sorted(set().union(*told.values()), key=lambda k: (not k.endswith(("followed", "size")), k))}
        report["measures_from"] = {name: len(rows) for name, rows in cards.items()}
    return report


def told(report):
    """The report in a few lines."""
    out = []
    for arm, r in report["arms"].items():
        age, eyes = r["age_s"], r["eyes"]
        out.append(f"{arm}: a picture arrives {_s(age['arrived'])} after it was shown, is read after {_s(age['read'])} and used after {_s(age['used'])}. "
                   f"{age['pictures_a_second']} a second, {100 * age['display_readable']:.0f}% with a readable mark")
        if age["display_readable"] < .5:
            out.append("    IN MOST PICTURES THE DISPLAY COULD NOT BE READ. Do not trust the ages, the eyes or whom Loopy kept company with")
        if r["shown_s"] < report.get("seconds", 0) - 1:
            out.append(f"    IT WAS STOPPED AFTER {r['shown_s']:.0f} of {report['seconds']:.0f} s. Only what was shown by then is counted")
        if r["missing"]:
            out.append(f"    NOTHING WAS WRITTEN DOWN OF: {', '.join(r['missing'])}. What rests on it is missing or wrong here")
        if r.get("head_unknown_s", 0) > 1:
            out.append(f"    WHERE THE HEAD WAS IS NOT KNOWN FOR {r['head_unknown_s']:.0f} s. What it did then counts as nothing")
        if "witness_missed" in r:
            out.append(f"    THE WITNESS MISSED SOMETHING: {'; '.join(r['witness_missed'])}")
        out.append(f"    eyes: {', '.join(f'{k} {a} of {b}' for k, (a, b) in eyes['found'].items())}. Wrong ones a minute: {eyes['wrong_a_minute']}. "
                   f"Seen {eyes['people_seen']}, readable {eyes['readable']}. " + ", ".join(f"{k} r {v['r']} size {v['size']}" for k, v in eyes["angles"].items() if v))
        if "answer" in r:
            if r["display"] and r["display"]["up"] < 0:
                out.append(f"    THE DISPLAY STOOD TOO LOW, {-r['display']['up']:.0f} degrees below Loopy's eyes. Looking down leaves its head no room to go along. Raise the Mac")
            for what, key in (("head", "answer"), ("commanded", "command")):
                out.append(f"    {what}: " + ", ".join(f"{k} r {v['r']} size {v['size']} after {v['delay_s']} s" if v["r"] > .25 else f"{k} does not go along (r {v['r']})"
                                                      for k, v in r[key].items() if v))
            for what in ("nod", "tilt"):
                mine = [x for x in r["each"] if x["what"].startswith(what)]
                late = spread(x["delay_s"] for x in mine if x["followed"])
                out.append(f"    {what}s followed one by one: {sum(x['followed'] for x in mine)} of {len(mine)}" + (f", {late['median']} s later" if late else "")
                           + f", {np.median([x['loopy_deg'] for x in mine]):.0f} degrees for their {np.median([x['theirs_deg'] for x in mine]):.0f}"
                           + (f". By chance it would be {len(mine) * r['by_chance'][what]:.1f}" if what in r["by_chance"] else "") if mine else "")
    if "measures" in report:
        names = list(report["measures_from"])
        out.append(f"{'as compare.py measures':24s}" + "".join(f"{n:>16s}" for n in names))
        out += [f"{k:24s}" + "".join(f"{'-' if row[n] is None else format(row[n], '.2f'):>16s}" for n in names) for k, row in report["measures"].items()]
    out += [f"the End{'' if where == '.' else ', ' + where}: {end}" for where, end in report.get("end", {}).items()]
    return "\n".join(line for line in out if line.strip())


def _s(x):
    return "?" if x is None else f"{x['median']:.2f} s ({x['low']:.2f} to {x['high']:.2f})"


# For viewers --------------------------------------------------------------------------------------


def liveliest(film, count, seconds=15.):
    """(from, to) of the stretches in which the people move most, none twice. They depend on the script alone, so every arm shows the same."""
    angles = [{who: r["angles"] for who, r in row.items() if 0 < (r["head"][0] + r["head"][2]) / 2 < 1} for row in film.people]
    moved = np.array([0., *(sum(min(9., np.nansum(np.abs(np.subtract(b[w], a[w])))) for w in a.keys() & b.keys()) for a, b in zip(angles, angles[1:], strict=False))])
    n, spans = min(round(seconds * film.fps), len(moved)), []
    total = np.convolve(moved, np.ones(n), "valid")
    while len(spans) < count and np.isfinite(total).any() and total.max() > 0:
        k = int(np.argmax(total))
        spans.append((k / film.fps, (k + n) / film.fps))
        total[max(0, k - n + 1):k + n] = -math.inf
    return sorted(spans)


WIDE, HIGH, RATE = 1280, 552, 25
DARK = 24, 26, 28


def side_by_side(show, camera, span, path):
    """The person as they were shown, and beside them the real Loopy as in a mirror, so that both lean to the same side of the room."""
    rows = rows_of(camera / "frames.jsonl")
    times = np.array([r["t"] for r in rows])
    if not len(times) or times[0] > show.when(span[1]) or times[-1] < show.when(span[0]):
        return None
    person, at, seen, loopy = people.Film(show.film.path.parent, "person.mp4"), show.when(span[0]), None, None
    w, h = people.VIEWERS
    panel = WIDE - w - 72, HIGH - 48
    pipe = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WIDE}x{HIGH}", "-r", str(RATE), "-i", "-", "-c:v", "libx264",
                             "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    for i in range(int((span[1] - span[0]) * RATE)):
        t = at + i / RATE
        k = int(np.searchsorted(times, t, "right")) - 1
        if k >= 0 and k != seen:
            seen, picture = k, cv2.flip(cv2.imread(str(camera / rows[k]["file"])), 1)
            scale = min(panel[0] / picture.shape[1], panel[1] / picture.shape[0])
            loopy = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        canvas = np.full((HIGH, WIDE, 3), DARK, np.uint8)
        top = (HIGH - h) // 2
        canvas[top:top + h, 24:24 + w] = person.frame(min(int(show.second(t) * person.fps + 1e-6), person.frames - 1))
        if loopy is not None:
            y, x = (HIGH - loopy.shape[0]) // 2, 48 + w + (panel[0] - loopy.shape[1]) // 2
            canvas[y:y + loopy.shape[0], x:x + loopy.shape[1]] = loopy
        pipe.stdin.write(canvas.tobytes())
    pipe.stdin.close()
    if pipe.wait():
        raise RuntimeError(f"ffmpeg could not write {path}")
    return path


# One run ------------------------------------------------------------------------------------------


def load(folder):
    """(film, {arm: its showing}) of a run, wherever its recorders put things."""
    film, shows = people.Film(folder / "film"), {}
    for arm in ("on", "off", "eyes"):
        shown = rows_of(folder / arm / "shown.jsonl")
        if not shown:
            continue
        if shown[-1]["s"] < 10:
            say(f"{arm}: {shown[-1]['s']:.0f} s of the film were shown. That is too little to say anything about")
            continue
        own = folder / arm if (folder / arm / "witness.jsonl").exists() else folder  # a rehearsal has one of each for every arm
        logs = [own / "camera.jsonl"] if (own / "camera.jsonl").exists() else sorted(folder.glob("play/*/camera.jsonl"))
        pictures = [(r["sequence"], r["received_at"], log.parent / r["file"]) for log in logs for r in rows_of(log)]
        shows[arm] = Show(film, shown, rows_of(own / "witness.jsonl"), pictures)
    return film, shows


def look(folder, *, films=3, puppet=False, plants=(1, 2)):
    """Work out the report and cut the films of a run."""
    film, shows = load(folder)
    if not shows:
        raise RuntimeError(f"No film was shown for long enough in {folder}")
    report = dict(folder=str(folder), script=film.situation["id"], seconds=film.situation["seconds"], rehearsal=puppet,
                  shown_when="refresh that macOS had announced for the picture, up to 8 ms early. The light itself is seen only in Loopy's pictures") | examine(film, shows, here="rehearsal" if puppet else "robot", plants=plants)
    spans, made = liveliest(film, films), []
    (folder / "films").mkdir(exist_ok=True)
    for arm, show in shows.items():
        if arm == "eyes":
            continue
        camera = folder / arm if puppet else folder
        if puppet:
            film_the_puppet(camera, show, spans)
        for i, span in enumerate(spans):
            if span[1] > show.situation.seconds + .1:  # it was stopped before
                continue
            name = f"{dict(on='with', off='without')[arm]}-{re.sub('[^0-9]', '', film.situation['id'])}{'abcdefgh'[i]}.mp4"
            if side_by_side(show, camera / "partner-camera", span, folder / "films" / name):
                made.append(dict(film=name, script_s=[round(v, 1) for v in span]))
    report["films"] = made
    report["end"] = {str(path.parent.relative_to(folder)): json.loads(path.read_text()) for path in sorted(folder.glob("**/end.json"))}
    (folder / "report.json").write_text(json.dumps(report, indent=1, default=float))
    return report


def dry_run(args, folder):
    """Draw, show, watch, go along, put away, work out and cut, with everything real but the robot, the display and the two cameras' pictures."""
    from loopy.motion.body import SLEEP
    from loopy.perception.fusion import MEASURED_FOCAL_720P, Calibration
    from loopy.perception.watching import turned

    name, distance, centre = args.script or ("eyes" if args.eyes_only else "company"), args.distance, (.5, .5)
    script = people.script(name, args.seed, distance=distance)
    if args.eyes_only:  # the Mac stands on the table, and the head lies low
        lens = Lens(script, left=2., up=-13., turned=6.)
        where = people.geometry(lens.picture(0., astuple(SLEEP), people.card()), MEASURED_FOCAL_720P, (640, 360),
                                turned(*astuple(SLEEP)[:3]) @ Calibration.pinhole().T_head_cam[:3, :3])
        say(in_words(where))
        distance, centre = where["distance"], centre_in(where["in_view"])
        script = people.script(name, args.seed, distance=distance)
    say(f"Drawing {script.seconds:.0f} s of {name}")
    people.draw(script, folder / "film", distance=distance, centre=centre)
    with rehearsal_clock() as run:
        if args.eyes_only:
            run(rehearse_eyes(folder, lens, quick_eyes(args.mac_eyes)))
        for i, arm in enumerate(() if args.eyes_only else args.company):
            say(f"Loopy before the display, company {arm}")
            (folder / arm).mkdir()
            if arm == "off":
                (folder / arm / "alone").touch()
            run(rehearse(folder / arm, quick_eyes(args.mac_eyes), args.seed + i, args.up))
    return look(folder, films=args.films, puppet=True)


def on_the_robot(args, words):
    """Draw here, show there, work out here."""
    from loopy.devices.devices import RobotTaken, robot_owner, shared_lock_path

    name = args.script or ("eyes" if args.eyes_only else "company")
    folder = MAC_HOME / "loopy-data/sessions" / (args.put_away.name if args.put_away else f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-stage-{name}-{args.seed}")
    if args.put_away and not (folder / "config").is_dir():
        say(f"Nothing was started. {folder} is no run of this tool in which Loopy was woken")
        return 2
    # The Mac does not see a lock taken here, nor the other way round. The app holds the ones on the Mac.
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(robot_owner(the_lock(), shared_lock_path(ROBOT_ID), here_only=True))
        except RobotTaken:
            say("Nothing was started. Something in the Linux machine holds the robot's lock")
            return 2
        tree = copy_tree(ROOT, COPIES)
        if args.put_away:
            return ask_the_mac("rescue", folder, words, tree)
        folder.mkdir(mode=0o700, parents=True)
        distance, centre = args.distance, (.5, .5)
        if args.eyes_only:
            if code := ask_the_mac("watch", folder, words, tree):
                return code
            where = json.loads((folder / "aim.json").read_text())
            say(in_words(where))
            distance, centre = where["distance"], centre_in(where["in_view"])
        say("Drawing the film")
        with tempfile.TemporaryDirectory() as here:  # much quicker than over the shared folder
            people.draw(people.script(name, args.seed, distance=distance), Path(here) / "film", distance=distance, centre=centre)
            shutil.copytree(Path(here) / "film", folder / "film")
        code = ask_the_mac("watch" if args.eyes_only else "perform", folder, words, tree)
    if any((folder / arm / "shown.jsonl").exists() for arm in ("on", "off", "eyes")):
        try:
            say(told(look(folder, films=args.films)))
            say(f"{folder}/report.json and films/")
        except Exception as exc:  # half a film may not be enough for all of the report, and what became of Loopy matters more
            say(f"The report could not be worked out: {type(exc).__name__}: {exc}. Everything is kept in {folder}")
            code = code or 1
    return code


def arguments(looked=just_now):
    """``looked`` is str where the words come a second time, on the Mac after the film has been drawn."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="everything against fakes. Touches no robot, no camera and no display")
    p.add_argument("--robot", help="address of the real robot")
    p.add_argument("--yes-the-robot-is-clear", dest="clear", type=looked, metavar="HH:MM", help="when somebody looked, just now: nothing is in the way of head, ears and body")
    p.add_argument("--eyes-only", action="store_true", help="only Loopy's camera. Its motors stay off")
    p.add_argument("--company", nargs="+", choices=("on", "off"), default=["on"], help="show the film with company, without it, or both in that order")
    p.add_argument("--script", choices=tuple(people.SCRIPTS), help="company with the body and eyes without it, unless said")
    p.add_argument("--seed", type=int, default=102, help="who is on the display, and how large each movement is")
    p.add_argument("--distance", type=float, default=.5, help="metres from Loopy's camera to the display. --eyes-only measures it")
    p.add_argument("--mac-eyes", action="store_true", help="with --dry-run: read the drawn pictures with the Mac's own engine, as on the day. It opens no camera")
    p.add_argument("--up", type=float, default=5., help="with --dry-run: degrees from Loopy's eyes up to the middle of the display. On the same table it is -13")
    p.add_argument("--films", type=int, default=3, help="how many stretches of 15 s to cut for viewers, from each arm")
    p.add_argument("--put-away", type=Path, metavar="FOLDER", help="end the app that an earlier run had to leave running. Look at Loopy first")
    p.add_argument("--look", type=Path, metavar="FOLDER", help="work out the report and films of an earlier run again")
    p.add_argument("--out", type=Path, help="with --dry-run: a folder that does not exist yet. Otherwise a new one under ~/loopy-data/sessions")
    return p


def main(words=None):
    words = sys.argv[1:] if words is None else words
    if words[:1] == ["_inside"]:
        return inside(words[1:])
    if words[:1] == ["_there"]:
        return there(words[1:])
    args = arguments().parse_args(words)
    if args.look:
        say(told(look(args.look, films=args.films, puppet=(args.look / "rehearsal").exists())))
        return 0
    if not args.dry_run:
        if why := refuse(args):
            say(why)
            return 2
        return on_the_robot(args, words)
    folder = args.out or Path.home() / "loopy-data/sessions" / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-stage-rehearsal"
    folder.mkdir(parents=True, mode=0o700)
    (folder / "rehearsal").touch()
    report = dry_run(args, folder)
    say(told(report))
    say(f"{folder}/report.json and films/")
    return 0 if all(end["tucked"] and not end["motors_on"] for end in report["end"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
