"""The installed body, Gemma v62 as Play runs it, as a controller for ``arena.run``.

Everything between the devices and the motor command is Play's own code, put together as ``runtime.app`` does for the
owner's profile (``runtime.config.play_defaults``): host, audio bridge, camera reader, face and hand readers, sensor
dashboard, direction poller, ``BodyPolicy`` with its worker process, and ``Motion`` with all that moves the body beside
the plans. Simulated are the devices (``Desk``), the voice model (``Voice``) and the clock. Simulated time stands still
while a helper process works, and then passes as it does on the owner's Mac.

What this body lacks in Play it lacks here. Pictures carry the pose of their receipt, faces are placed with the SDK's
focal lengths, a noise that is no speech has no side, people's words come from the slow transcript and are never read for
orders, and Loopy wakes calm, with four moods that the voice model knows by name.

    python -m body_gym.v70.demo OUT.mp4 --seed 20021 --branch 1 --controller body_gym.v70.play_v62:Installed

``LOOPY_V62`` is the folder of the checkpoint. ``LOOPY_BODY_PYTHON`` runs the worker and ``REACHY_FACE_PYTHON``, which
has MediaPipe, the face and hand readers, as in Play.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import math
import multiprocessing
import os
import random
import subprocess
import sys
import time
import zlib
from contextlib import contextmanager
from dataclasses import astuple
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from loopy.devices.audio import FRAME_BYTES, AudioBridge
from loopy.devices.audio import RATE as SPEAKER_RATE
from loopy.devices.devices import camera_capture
from loopy.motion.body import AWAKE, BodyState, Pose
from loopy.motion.body_policy import DEMEANOR, PLAYFUL, BodyPolicy, PolicyWorker
from loopy.motion.idle import IdleMotion
from loopy.motion.motion import FaceTracker, Motion
from loopy.paths import CHECKOUT_ROOT
from loopy.perception.attention import (
    Attention,
    FaceYawFeedback,
    GazeFollower,
    Observation,
)
from loopy.perception.face_movement import FaceMovement
from loopy.perception.face_pursuit import FacePursuit
from loopy.perception.fusion import Calibration
from loopy.perception.hud import Body
from loopy.perception.perception import Perception
from loopy.perception.puppy_tilt import PuppyTilt, SDKFaceDetector
from loopy.runtime.app import direction_watch
from loopy.runtime.host import LoopyHost
from loopy.runtime.runtime import Channel, Effect, Source

from .arena import Lane
from .contract import (
    CAMERA_LAG_S,
    DELAY_SETS,
    HZ,
    MIC_LAG_S,
    RATE,
    TRACK_FPS,
)
from .demo import robot_model
from .episodes import assets
from .soundscape import _seed, directions, render
from .stage import Stage

CHECKPOINT = Path(os.environ.get("LOOPY_V62", Path.home() / "loopy-body-gym/trial-v62-wave-visibility"))
# What a pass takes on the owner's Mac. One that looks at the pictures and the dashboard took a median of 325 ms (RESULTS.md, 276 ms is without the
# dashboard) and 370 to 453 ms at p95. Reading a line took 60 ms and the small heads 23 to 59 ms (research/measurements, 23 and 24 November 2026).
PASSES = dict(look=Lane(0.325, 0.41), read=Lane(0.06, 0.08), heads=Lane(0.04, 0.08))
REHEARSED_S = 0.02  # walking a path through the shell check, beside the writer
FACE_S, HANDS_S = 0.015, 0.05  # MediaPipe, for each face and for each look at the hands. Guessed
RESERVE_S = 0.8  # Play schedules speech this far ahead
CLOUD_S = DELAY_SETS["cloud words"].words
BEGIN = 100.0  # what the app's clock shows as a scene opens
PICTURE = 1280, 720


# Time ---------------------------------------------------------------------------------------------


class Clock(asyncio.SelectorEventLoop):
    """Time jumps to the next thing that anybody waits for. ``until`` stops it."""

    now = BEGIN - 8

    def time(self):
        return self.now

    def _run_once(self):
        if not self._ready:
            self.now = max(self.now, min((h._when for h in self._scheduled if not h._cancelled), default=self.now))
        super()._run_once()

    def until(self, t):
        self.run_until_complete(asyncio.sleep(max(0.0, t - self.now)))
        self.now = t

    def run_in_executor(self, executor, call, *args):
        done = self.create_future()
        try:
            done.set_result(call(*args))
        except Exception as exc:
            done.set_exception(exc)
        return done


async def inline(call, *args, **kwargs):
    """``asyncio.to_thread`` without a thread."""
    out = call(*args, **kwargs)
    if asyncio.iscoroutine(out):  # the camera, which waits for its next picture
        out = await out
    if getattr(call, "__name__", "") in ("checked_performance", "decode_plan", "compile_request"):
        await asyncio.sleep(REHEARSED_S)
    return out


@contextmanager
def simulated(loop, spawn):
    """While this lasts Play's code goes by this clock and gets its helper processes from ``spawn``."""
    kept = time.monotonic, asyncio.to_thread, asyncio.create_subprocess_exec
    time.monotonic, asyncio.to_thread, asyncio.create_subprocess_exec = loop.time, inline, spawn
    asyncio.set_event_loop(loop)
    try:
        yield
    finally:
        time.monotonic, asyncio.to_thread, asyncio.create_subprocess_exec = kept
        asyncio.set_event_loop(None)


# Helper processes ---------------------------------------------------------------------------------


class Helper:
    """A process that answers every request with one line. It is slow to start, so it stays for the next scene."""

    def __init__(self, command, env=None):
        self.process = subprocess.Popen([str(c) for c in command], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)

    @cached_property
    def first(self):
        return self._line()

    def _line(self):
        out = b""
        while not out.endswith(b"\n") and (part := os.read(self.process.stdout.fileno(), 1 << 16)):
            out += part
        return out

    def ask(self, message):
        rest = memoryview(message)
        while rest:
            rest = rest[os.write(self.process.stdin.fileno(), rest) :]
        return self._line()


@lru_cache(maxsize=4)
def kept(*command):
    return Helper(command)


def brain(checkpoint=CHECKPOINT):
    """Play's own worker with the checkpoint, started through ``watched`` below."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(CHECKOUT_ROOT / p) for p in ("", "src", "research/body-gym")))
    env.pop("LOOPY_SPEECH_DIRECTOR", None)
    return Helper([env.get("LOOPY_BODY_PYTHON", sys.executable), "-u", "-c", "from body_gym.v70.play_v62 import watched; watched()", checkpoint], env)


class Brains:
    """Several workers on one GPU for scenes that run side by side. Start them before the processes that share them.

    A process stays with one worker, because the worker remembers which movement it proposed for a line that Loopy speaks."""

    first = b"READY\n"

    def __init__(self, count, checkpoint=CHECKPOINT):
        fork = multiprocessing.get_context("fork")
        self.helpers, self.locks, self.guests, self.mine = [brain(checkpoint) for _ in range(count)], [fork.Lock() for _ in range(count)], fork.Value("i", 0), None
        if any(helper.first != self.first for helper in self.helpers):
            raise RuntimeError("a worker did not start")

    def ask(self, message):
        if self.mine is None:
            with self.guests:
                self.mine, self.guests.value = self.guests.value % len(self.helpers), self.guests.value + 1
        with self.locks[self.mine]:
            return self.helpers[self.mine].ask(message)


def watched():
    """In the worker's process: ``live_worker`` as it is. Its answers also say what ran for them, as a pass that needs only the small heads is over at once."""
    import torch

    from body_gym import live_worker, policy, spoken_control
    from body_gym.command_policy import CommandMemory
    from body_gym.speech_motor import SpeechMotor
    from body_gym.style_language import StyleLanguage

    # On the GPU box the convolutions of oneDNN (torch 2.15, ARM) read memory that nobody has written. The head that glances at what moves then saw
    # nothing in one pass of a hundred, and something else than on other processors in all of them. The plain ones agree with double precision.
    torch.backends.mkldnn.enabled = False
    ran, reply = dict(look=0, read=0, texts=[]), live_worker.reply

    def note(owner, name, what):
        call = getattr(owner, name)

        def noted(*args, **kwargs):
            what(args)
            return call(*args, **kwargs)
        setattr(owner, name, noted)

    note(policy.Policy, "features", lambda _: ran.update(look=ran["look"] + 1))
    note(SpeechMotor, "propose", lambda _: ran.update(read=ran["read"] + 1))
    note(spoken_control.SpokenControl, "classify", lambda _: ran.update(read=ran["read"] + 1))
    for owner, name in ((StyleLanguage, "resolve"), (CommandMemory, "classify")):  # these read a text once and remember it
        note(owner, name, lambda args: ran["texts"].extend(args[2]))

    def told(request_id, result):
        if request_id is None:
            return reply(None, result)
        say(json.dumps(dict(body_request_id=request_id, result=result, ran=ran), allow_nan=False), flush=True)

    def say(*words, **options):  # READY too, and what it did to warm up is not part of the first answer
        print(*words, **options)
        ran.update(look=0, read=0, texts=[])
    live_worker.reply, live_worker.print = told, say
    live_worker.main()


class Piped:
    """A helper as ``asyncio.subprocess`` shows one. ``takes`` says how long an answer would have taken."""

    returncode = None

    def __init__(self, helper, takes):
        self.helper, self.takes, self.greeting, self.message, self.free = helper, takes, helper.first, b"", -math.inf
        self.stdin = self.stdout = self

    def write(self, data):
        self.message += data

    async def drain(self):
        pass

    async def readline(self):
        if self.greeting:
            line, self.greeting = self.greeting, b""
            return line
        message, self.message = self.message, b""
        line = self.helper.ask(message)
        self.free = max(self.free, time.monotonic()) + self.takes(message, line)  # after what it was still busy with when that was called off
        await asyncio.sleep(self.free - time.monotonic())
        return line

    def close(self):
        pass

    terminate = kill = close

    async def wait(self):
        return 0


# The robot and the voice --------------------------------------------------------------------------


def calibration():
    """The camera as the SDK describes it. The pictures are drawn with the focal lengths measured on the robot, which are longer."""
    from reachy_mini.media.camera_constants import (
        CameraResolution,
        ReachyMiniWirelessCamSpecs,
    )
    from reachy_mini.media.camera_utils import scale_intrinsics
    from reachy_mini.vision.look_at import default_head_to_camera_transform

    camera, full = ReachyMiniWirelessCamSpecs(), CameraResolution.R3840x2592at30fps.value
    *size, _, crop = camera.default_resolution.value
    return Calibration(scale_intrinsics(camera.K, full[:2], tuple(size), crop), camera.D, *size, default_head_to_camera_transform())


def flickering(rows, seed, voices, others):
    """``directions`` with a speech flag that comes and goes, for two or three readings at a time. It is on in the share ``voices`` of the readings of
    what it says is speech, and in the share ``others`` of the rest."""
    draws, stops, on = _seed("flicker", seed).random((len(rows) + 4) // 5), 0.4, False
    for poll, u in enumerate(draws):
        reading = rows[5 * poll : 5 * poll + 5]
        fresh = reading[0, 0] and reading[0, 3] < 0.01
        share = voices if fresh and reading[0, 2] else others
        on = u > stops if on else u < share * stops / (1 - share)
        reading[:, 2] = on and fresh
    return rows


class Desk:
    """Camera, microphone, speaker and direction sensor of the robot in one scene, as late as they were measured to be. ``flag``: the shares for
    ``flickering``. Without them the sensor is as sure of what is speech as the gym has it."""

    def __init__(self, situation, sound, flag=None):
        self.s, self.sound, self.stage, self.audio, self.flag = situation, sound, Stage(situation, size=PICTURE), self, flag
        self.packets = sound.room.reshape(-1, RATE // HZ).astype(np.float32) / 32768
        self.poses, self.heard, self.shown, self.queued = [], None, -1, 0.0

    @property
    def pose(self):
        return self.poses[-1] if self.poses else np.array(astuple(AWAKE))

    def read_pose(self):
        return Pose(*map(float, self.pose))

    def get_input_audio_samplerate(self):
        return RATE

    get_output_audio_samplerate = get_input_audio_samplerate

    def get_audio_sample(self):
        """The next 20 ms, once they are here. The room before the scene opened counts as its first instant."""
        complete = math.floor((time.monotonic() - BEGIN - MIC_LAG_S) * HZ + 1e-6)
        if self.heard is not None and complete <= self.heard:
            return None
        self.heard = complete if self.heard is None else self.heard + 1
        return self.packets[min(max(self.heard - 1, 0), len(self.packets) - 1)]

    async def get_frame(self):
        k = max(self.shown + 1, math.floor((time.monotonic() - BEGIN - CAMERA_LAG_S) * TRACK_FPS + 1e-6))
        await asyncio.sleep(max(0.0, BEGIN + CAMERA_LAG_S + k / TRACK_FPS - time.monotonic()))
        self.shown = k
        return np.ascontiguousarray(self.stage.picture(k / TRACK_FPS, np.array(self.poses))[..., ::-1])

    async def push_when_ready(self, sample, valid=None):
        now = time.monotonic()
        begin = self.queued if self.queued > now else now + RESERVE_S
        self.queued = begin + len(sample) / RATE
        return begin - now

    def clear_player(self):
        self.queued = 0.0

    def direction(self):
        """What the sensor says now. It keeps its last angle when the room goes quiet, but that is no speech any more."""
        n, tick = self.sound.levels.shape[1], math.floor((time.monotonic() - BEGIN) * HZ + 1e-6)
        if not 0 <= tick < n or not self.poses:
            return None
        yaw = np.zeros(n)  # what is still to come does not matter, since the sensor looks back
        yaw[: len(self.poses)] = np.array(self.poses)[:n, 2]
        rows = directions(self.sound, yaw, self.s.seed)
        valid, degrees, speech, age = (flickering(rows, self.s.seed, *self.flag) if self.flag else rows)[tick]
        return dict(angle=math.radians(90 - degrees), speech_detected=bool(speech and age < 0.1)) if valid else None


class Voice:
    """The live voice model as far as the host needs one. ``Script`` says and asks what the scene tells it to."""

    movement_updates = True
    rollover_requested, interaction_status, queued_audio_seconds = False, "IDLE", 0.0

    def __init__(self, host):
        self.host, self.over = host, asyncio.Event()

    @property
    def capabilities(self):
        return self.host.capabilities

    async def open(self):
        pass

    async def run(self):
        await self.over.wait()

    async def close(self):
        self.over.set()

    def interrupt(self):
        return self.host.runtime.interrupt()

    def try_offer_audio(self, observation):
        return True

    def enqueue_context(self, text, **options):
        return True

    def offer_movement(self, event, expiry):
        return True

    def request_greeting(self, pending_audio=()):
        pass


LOOKS = dict(left="look_left", right="look_right", up="look_up", down="look_down")
MOVES = frozenset({"nod", "shake", "wiggle"})


def mood(modes):
    """The voice model cannot give numbers. It has names for four moods, and this one is the nearest."""
    return min(DEMEANOR, key=lambda name: math.dist(DEMEANOR[name], modes))


def asked(d):
    """The body tool and its arguments with which the voice model passes on an order from the script. Play's voice model has a name for the simple
    movements and leaves the rest to Gemma in words."""
    if d.kind in ("stop", "hold"):
        return "direct_body", dict(instruction="Hold your head still.", hold_across_interruptions=True)
    if d.kind == "release":
        return "direct_body", dict(instruction="Resume.", purpose="release")
    if d.kind == "state":
        return "set_body_state", dict(affect=mood(d.modes))
    out, step = dict(instruction=d.text), d.steps[0] if len(d.steps) == 1 else {}
    name = step.get("name") if step.get("target") == "direction" else None
    move = dict(look=LOOKS.get(name), tilt=name and f"tilt_{name}").get(step.get("skill")) or (step["skill"] if step.get("skill") in MOVES else None)
    if step.get("skill") == "greet":
        out["instruction"] = "wave hello"
    if move and not step.get("when"):
        out |= dict(movement=move, cycles=step.get("count", 1), speed=step.get("speed", "normal"), size=step.get("size", "normal"))
        out |= dict(endpoint="return") if move in MOVES else {}
    return "direct_body", out


class Script:
    """Says Loopy's lines, passes on people's words and the orders, each when Play would have it."""

    def __init__(self, host, policy, situation, library):
        self.host, self.policy, self.library, self.effect, self.count = host, policy, library, None, 0
        own, others = ([x for x in situation.speech if (x.who == "loopy") == mine and x.words] for mine in (True, False))
        self.jobs = [self.say(n, x) for n, x in enumerate(own) if x.asset] + [self.heard(n, x) for n, x in enumerate(others, 1)]
        self.jobs += [self.order(d) for d in situation.directives]

    async def at(self, t):
        await asyncio.sleep(max(0.0, BEGIN + t - time.monotonic()))

    def tool(self, name, args):
        self.count += 1
        effect = Effect(f"ask{self.count}", self.host.runtime.snapshot.scope, Source.PRIMARY, Channel.MOTION, name, time.monotonic() + 20)
        return self.host.outputs.body_tool(effect, args)

    async def order(self, d):
        await self.at(d.t)
        self.tool(*asked(d))

    async def heard(self, n, line):
        """The transcript grows by a word at a time, each ``CLOUD_S`` after it was said. The voice model has routed it, so Gemma looks for no order in it."""
        scope = None
        for i, (_, _, stop) in enumerate(line.words):
            await self.at(line.t + stop + CLOUD_S)
            scope = scope or self.host.runtime.snapshot.scope
            last = i + 1 == len(line.words)
            self.host.observe_provider("user_text", utterance="", at=time.monotonic(), text=" ".join(w for w, *_ in line.words[: i + 1]), user_id=n,
                                       user_utterance=f"{scope.epoch}:{scope.revision}:u:{n}", provisional=not last, status="complete", tool_routed=True)

    async def say(self, n, line):
        """Speech comes in as fast as it is spoken, with its words, and waits in the speaker's reserve."""
        pcm = np.clip(resample_poly(np.asarray(self.library.say(line), float) * 1.4, SPEAKER_RATE // 8000, RATE // 8000), -1, 1)
        pcm, piece = (pcm * 32767).astype("<i2").tobytes(), 5 * FRAME_BYTES
        await self.at(line.t - RESERVE_S)
        scope, begin, told = self.host.runtime.snapshot.scope, time.monotonic(), 0
        turn = f"{scope.epoch}:{scope.revision}:a:{n}"
        if self.effect is None or self.effect.scope != scope:
            self.effect = Effect(f"voice{n}", scope, Source.PRIMARY, Channel.SPEECH, "pcm", time.monotonic() + 3600)
        effect = self.effect
        self.host.outputs.begin_utterance(turn)
        for at in range(0, len(pcm), piece):
            part = pcm[at : at + piece]
            part += bytes(-len(part) % FRAME_BYTES)
            await asyncio.sleep(max(0.0, begin + at / 2 / SPEAKER_RATE - time.monotonic()))
            self.host.observe_provider("pcm_receipt", utterance=turn, at=time.monotonic(), bytes=len(part))
            known = sum(stop <= (at + piece) / 2 / SPEAKER_RATE for *_, stop in line.words)
            if known > told:
                told, text = known, " ".join(w for w, *_ in line.words[:known])
                self.policy.marked_playback.words(turn, text)
                self.host.observe_provider("assistant_text", utterance=turn, at=time.monotonic(), text=text, holding=False, provisional=known < len(line.words))
            if not await self.host.outputs.speech(effect, part):
                return
        whole = self.library.voiced[Path(line.asset).stem]["words"]
        if len(line.words) < len(whole):  # somebody talked over it, and the voice model gives way
            await self.at(line.t + whole[len(line.words)][1])
            self.host.provider.interrupt()


# The controller -----------------------------------------------------------------------------------

SCENES = itertools.count(1)  # of this process, whichever ``Installed`` plays them, because they share the helpers


class Installed:
    """Play with v62 in one scene after another. Its pose is the command of Play's own writer.

    ``brains`` shares workers between processes. ``sound`` is the scene's ``soundscape.Audio`` if somebody has rendered it already, and ``passes``
    how long the worker takes. ``status`` is what Play tells of itself after a scene, with every pass of the worker: when, how long, what ran, and
    checksums of question and answer. ``flag`` is for ``Desk``. The mood in which a scene opens is not passed on, because Play has no way to know it.
    """

    privileged = True  # for the devices, the lines and the orders. The body itself gets only what they give

    def __init__(self, brains=None, *, sound=None, passes=PASSES, flag=None):
        self.brains, self.sound, self.passes, self.flag, self.loop, self.status = brains, sound, passes, flag, None, None

    def reset(self, situation):
        self.close()
        self.ticks, self.status, self.read = round(situation.seconds * HZ), None, {PLAYFUL}
        library = assets()[1]  # also chooses the reach model that Play uses
        robot_model()  # the dashboard draws it
        # The same dice in every branch of one opening, as in ``arena.Episode``.
        self.rng, idle = (np.random.default_rng([zlib.crc32((situation.opening or situation.id).encode()), k]) for k in range(2))
        self.desk = Desk(situation, self.sound or render(situation, library), self.flag)
        self.loop, self.services, self.jobs, self.host, self.seen, self.diary = Clock(), [], [], None, 0, []
        with self._playing():
            self.loop.run_until_complete(self._open(situation, library, random.Random(int(idle.integers(1 << 32)))))
            while self.motion.body.state != BodyState.AWAKE or not self.policy.active() or self.loop.now < BEGIN - 1:
                self._tick(self.loop.now + 1 / HZ)
                if self.loop.now > BEGIN - 1 / HZ:
                    raise RuntimeError("Loopy did not wake up")
            self.policy.issued -= idle.uniform(20, 120)  # it has been awake for a while

    @contextmanager
    def _playing(self):
        try:
            with simulated(self.loop, self.spawn):
                yield
        except BaseException:
            self.close()
            raise

    async def _open(self, situation, library, dice):
        """What ``runtime.app.run_connected`` does for the owner's profile, without what needs a network, a wake word or a request."""
        desk, view = self.desk, calibration()
        worker = PolicyWorker(CHECKPOINT)
        if worker.wave_reader is not None:
            worker.wave_reader.generation = next(SCENES) << 12  # the hand reader stays, and must not take this for a scene it has seen
        await worker.start()
        self.motion = motion = Motion(AWAKE, track=True, sway=False, libraries={}, body_assist=False, reach_model="refined")
        motion.gaze_follower, motion.object_follower = GazeFollower(max_speed=42, responsive=True), GazeFollower(max_speed=42)
        motion.idle_motion = IdleMotion(dice, responsive=True, assist=True)
        motion.attention = Attention(fixed_camera=False, responsive=True, conversational=True)
        motion.face_movement, motion.face_pursuit = FaceMovement(mirror_distance=True), FacePursuit.from_checkpoint(worker.checkpoint)
        motion.face_yaw_feedback, motion.puppy_tilt = FaceYawFeedback(), PuppyTilt("mirror")
        motion.movements.read_pose = desk.read_pose
        motion.observation = Observation(0, time.monotonic(), ())  # the detector always runs before Loopy wakes. Without this the writer would trip
        attention = FaceTracker(calibration=view)
        attention.detector = SDKFaceDetector()
        audio = AudioBridge(desk, motion, playback_lead_ms=round(1000 * RESERVE_S))
        self.host = host = LoopyHost(audio, motion, Voice, clock=time.monotonic, attention=attention, live_history_mode="native",
                                     supervisor_options=dict(initial_epoch=zlib.crc32(situation.id.encode())))
        self.policy = policy = host.body_policy = motion.body_policy = BodyPolicy(
            host, worker, desk.read_pose, hud=True, speech_gestures="auto", camera_geometry=view, camera_fps=4, camera_lag=0.0, fixes=False)
        audio.speech_listener, audio.interrupt_listener = policy.offer_playback, policy.interrupt_playback
        audio.marked_chunk_listener = policy.marked_playback.schedule
        host.connection_mode = "network"
        self.perception = host.perception = Perception.for_host(host, mode="on", camera_geometry=view, attention=attention, clock=time.monotonic)
        self.script = Script(host, policy, situation, library)
        await host.start()
        services = [audio.capture(), audio.playback(), host.outputs.watch(), policy.run(), self.perception.run(), attention.run_offered(None, motion),
                    direction_watch(host, "", sim_read=desk.direction),
                    camera_capture(desk, host.hub, motion, attention=attention, fps=FaceTracker.FPS, high_detail=lambda: True, body_policy=policy,
                                   consumers=(self.perception,), video_format="jpeg")]
        self.services = [asyncio.ensure_future(x) for x in services]
        self.jobs = [asyncio.ensure_future(x) for x in self.script.jobs]
        if not host.command(dict(id="wake", command="wake", expected_epoch=host.runtime.snapshot.scope.epoch))["accepted"]:
            raise RuntimeError("Loopy may not wake up")

    async def spawn(self, *command, env=None, **pipes):
        """The helper processes of Play. ``live_worker`` is started through ``watched``, to know which passes were quick."""
        if any(Path(str(c)).name == "live_worker.py" for c in command):
            return Piped(self.brains or _own_brain(), self._pass_s)
        return Piped(kept(*map(str, command)), lambda message, line: FACE_S if "--eye-landmarks" in command else HANDS_S)

    def _pass_s(self, message, line):
        ran = json.loads(line)["ran"]
        fresh = set(ran["texts"]) - self.read
        self.read |= fresh
        parts = ["look"] * bool(ran["look"]) + ["read"] * (ran["read"] + bool(fresh))
        took = sum(self.passes[p].draw(self.rng) for p in parts or ["heads"])
        self.diary.append((round(time.monotonic() - BEGIN, 3), round(took, 3), "+".join(parts) or "heads", zlib.crc32(message), zlib.crc32(line)))
        return took

    def _tick(self, now):
        self.loop.until(now)
        for task in (*self.services, *self.jobs):  # a part of Play that died would only look like a dull body
            if task.done() and (task in self.services or task.exception()):
                raise RuntimeError(f"part of Play ended: {task}") from task.exception()
        if self.policy.error or self.host.runtime.snapshot.fault or self.perception.faults or self.host.attention.fault:
            raise RuntimeError(f"Play reports {self.policy.error, self.host.runtime.snapshot.fault, self.perception.faults, self.host.attention.fault}")
        return self.motion.step(now, 1 / HZ)

    def step(self, tick, obs):
        now = BEGIN + tick / HZ
        if tick == 0:
            # Play's writer has kept the head clear of the shell already, so the arena's own lets everything through.
            obs.check.gap = obs.check.goal_gap = lambda pose: math.inf
        elif not np.array_equal(obs.command, self.sent):
            raise RuntimeError(f"the arena changed the command: {self.sent} became {obs.command}")
        with self._playing():
            self.desk.poses.append(np.array(obs.measured, float))
            self.perception.bodies.append(Body(tuple(map(float, obs.measured)), now))  # from the robot's own feed of its pose
            pose = astuple(self._tick(now))
            self.motion.movements.written(self.motion._movement_frame, now)
        if self.policy.admitted > self.seen:
            self.seen = self.policy.admitted
            obs.log.label(self.policy.last_plan_source)
        if tick + 1 == self.ticks:
            self.close()
        self.sent = np.array(pose, np.float32)
        return pose

    def close(self):
        """Puts Loopy down, and keeps what Play has to say about the scene in ``status``."""
        if self.loop is None:
            return
        loop, self.loop = self.loop, None
        if self.host is None:
            return loop.close()
        with simulated(loop, self.spawn):
            self.status = {k: v for k, v in self.policy.status().items() if isinstance(v, (int, float, str, dict, list, type(None)))}
            self.status |= dict(faces=self.host.attention.detections, pictures=self.host.attention.frames, dashboards=self.perception.metrics["rendered"],
                                state=str(self.host.runtime.snapshot.state), passes=self.diary)
            for task in (*self.services, *self.jobs):
                task.cancel()
            loop.run_until_complete(asyncio.gather(*self.services, *self.jobs, return_exceptions=True))
            loop.run_until_complete(self.host.close())
            loop.run_until_complete(self.policy.worker.close())
        loop.close()


@lru_cache(maxsize=1)
def _own_brain():
    return brain()
