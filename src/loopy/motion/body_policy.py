"""Adapt a local System 1 policy to the single motion writer."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import math
import os
import struct
import sys
import sysconfig
import traceback
from collections import Counter, OrderedDict, deque
from contextlib import suppress
from dataclasses import asdict, astuple
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from loopy.contracts.embodiment import BODY_MODES, COMPOSES, WAVE_VARIANTS
from loopy.contracts.listening_turn import ListeningTurn
from loopy.contracts.own_sound import SOUND_WAIT_S, VOICE, OwnSound, WaitingMove, noise
from loopy.contracts.performance import read_performance
from loopy.contracts.sound_direction import MAX_DIRECTION_AGE_S, direction_features
from loopy.motion.body import BodyState, Pose
from loopy.motion.dialogue import Dialogue
from loopy.motion.expression import CLAMP
from loopy.motion.gentle import unhurried
from loopy.motion.look_around import ASIDE_PITCH, Stay, Turn, reach
from loopy.motion.movement_events import movement_for_plan
from loopy.motion.pose_goals import ConversationalGoals, PoseGoals
from loopy.motion.speech_motion import ACCENTS, QUOTED, RESPONSES
from loopy.motion.stream_body import ASKED_FOR, read_reaction
from loopy.paths import CHECKOUT_ROOT
from loopy.perception.attention import Attention, Face, Visibility
from loopy.perception.track import LagEstimator, small_gray
from loopy.runtime.runtime import Source, State

LOG = logging.getLogger("loopy.body_policy")
PROMPT = "You are Loopy. You are curious, observant and playful. Listen before you respond. Use your head, body and antennas to carry out the latest instruction."
PLAYFUL = "You are Loopy. Be playful and a little shy. Notice with one antenna first, then gently lean in. Let uncertainty linger."
ATTEND = "Attend to the conversation and the room."
RESTART_DELAYS = (2., 10., 30.)  # seconds before each attempt to bring a lost worker back
SPOKEN_HOLD_S = 20.  # "hold still" lasts this long when nobody says anything else
# The lag estimate and uneven receipt leave a few hundredths of a second of error. Above
# this head speed that shifts a still room enough between two pictures to pass for an object.
STEADY_HEAD_DPS = 15.
KNOWN_S = .25  # between two readings farther apart than this the head may have been anywhere
SPOKEN_WAVES = {
    "wave goodbye": "goodbye wave", "wave": "wave", "wave hello": "greeting wave",
    "wave back": "return wave", "give me a wave": "wave",
}
# Valence, arousal and exploratory drive carried by each System 2 demeanor.
DEMEANOR = {
    "calm": (0.1, 0.35, 0.2),
    "curious": (0.45, 0.65, 0.9),
    "joyful": (0.9, 0.8, 0.65),
    "concerned": (-0.6, 0.65, 0.2),
}


def empty_plan(width=7):
    return dict(
        count=0,
        axes=np.zeros((4, width), int).tolist(),
        target=np.zeros((4, width)).tolist(),
        seconds=np.zeros((4, 2)).tolist(),
    )


def decode_plan(action, measured, commanded, goal_type=PoseGoals, *, writer_origin=False, fit_check=None):
    """Validate the policy wire format before touching any active reference."""
    if not isinstance(action, dict) or set(action) != {
        "count",
        "axes",
        "target",
        "seconds",
    }:
        raise ValueError("invalid body action")
    names = tuple(goal_type.axes)
    width = len(names)
    n = action["count"]
    axes, target, seconds = (
        np.asarray(action[k]) for k in ("axes", "target", "seconds")
    )
    if (
        type(n) is not int
        or not 0 <= n <= 4
        or axes.shape != (4, width)
        or target.shape != (4, width)
        or seconds.shape != (4, 2)
        or not np.isin(axes, [0, 1]).all()
        or any(
            v.dtype.kind not in "if" or not np.isfinite(v).all()
            for v in (target, seconds)
        )
        or (abs(target) > 1).any()
        or (seconds < 0).any()
        or seconds[:n].sum() > 2.00001
    ):
        raise ValueError("invalid body action")
    if not n:
        return None
    goals = [
        dict(
            frame="absolute",
            target=[
                dict(axis=axis, value=float(target[i, j] * goal_type.limits[axis]))
                for j, axis in enumerate(names)
                if axes[i, j]
            ],
            move_s=round(float(seconds[i, 0]), 5),
            hold_s=round(float(seconds[i, 1]), 5),
        )
        for i in range(n)
    ]
    origin = asdict(measured)
    fitted = goal_type.parse({"goals": goals}).clamp_targets(origin, asdict(commanded))
    playback_origin = asdict(commanded) if writer_origin else origin
    if writer_origin:
        # On hardware, backlash can leave more travel from the writer than from
        # the measured pose used for training. Preserve the target and retime it.
        from loopy.motion.generated import limit_goal_speed
        fitted = limit_goal_speed(fitted, playback_origin)
    if fit_check is not None:
        # This runs off the writer loop. Use the same per-leg shell fit as
        # generated gestures and feed the actual waypoints back to Gemma.
        from loopy.motion.generated import fit_pose_goals
        fitted = fit_pose_goals(fitted, commanded if writer_origin else measured, fit_check)
    samples = tuple(
        Pose(**sample) for sample in fitted.samples(playback_origin, samples_per_tick=2)
    )
    if len(samples) > 101:
        raise ValueError("body policy horizon exceeded")
    feedback = empty_plan(width)
    feedback["count"] = n
    for i, waypoint in enumerate(fitted.waypoints):
        feedback["seconds"][i] = [waypoint.travel / 25, waypoint.hold / 25]
        for axis, value in waypoint.target:
            j = names.index(axis)
            feedback["axes"][i][j] = 1
            feedback["target"][i][j] = float(value / goal_type.limits[axis])
    return samples, feedback


def checked_performance(decoded, measured, commanded, check, gesture, accompany=False):
    """Rehearse off the event loop. Keep a checkpoint fallback at the same origin."""
    from loopy.motion.generated import rehearsal_check, validate_path
    from loopy.motion.speech_motion import fit_acting_tilts, playful_plan

    packet = playful_plan(gesture, decoded[1], commanded, accompany=accompany) if gesture else None
    # Keep checkpoint decisions for agreement and disagreement. An early
    # nod can claim a phrase before its meaning is clear. For acting, fit
    # the constrained legs independently and keep the antenna targets.
    acting = accompany and (gesture in ACCENTS or (packet is not None and gesture in (
        "delivery-curiosity", "delivery-pleased", "delivery-disappointment",
    )))
    original = rehearsal_check(check) if packet is not None or acting else check
    try:
        validate_path(decoded[0], commanded, original, {})
    except ValueError as exc:
        if not acting or str(exc) != "clearance":
            raise
        adjusted = fit_acting_tilts(packet or decoded[1], commanded, check.goal_clear)
        fitted = decode_plan(adjusted, measured, commanded, ConversationalGoals,
                             writer_origin=True, fit_check=check)
        return fitted, packet is not None
    if packet is not None:
        try:
            candidate = decode_plan(packet, measured, commanded, ConversationalGoals, writer_origin=True)
            validate_path(candidate[0], commanded, check, {})
        except ValueError:
            # E.g. too little pitch left for a bow from a low gaze.
            pass
        else:
            return candidate, True
    return decoded, False


class WorkerFailed(RuntimeError):
    """The model process died or broke its protocol. The rest of the body still works."""


class PolicyWorker:
    """One inference in flight over private pipes. The SDK process never imports Torch.

    With the stream nobody asks the model anything, so it is not started then, and this only tells what its folder holds."""

    def __init__(self, checkpoint):
        self.checkpoint = Path(checkpoint).expanduser()
        self.started = False
        self.speech_director = None
        self.process = None
        self._request_id = 0
        self._exchange_lock = asyncio.Lock()
        self.discarded_replies = 0
        spec = self.checkpoint / "backbone.json"
        config = json.loads(spec.read_text()) if spec.is_file() else {}
        self.uses_conversation = bool(config.get("conversation"))
        self.speech_gestures = config.get("speech_gestures")
        self.uses_words = (self.checkpoint / "playback-words.json").is_file()
        self.uses_visual_interest = (self.checkpoint / "visual-interest.pt").is_file()
        self.uses_listener_tone = (self.checkpoint / "listener-tone.pt").is_file()
        self.uses_room_impact = (self.checkpoint / "impact-temporal.pt").is_file()
        self.uses_celebration = (self.checkpoint / "speech-celebration.npz").is_file()
        self.uses_phrases = self.uses_words and bool(config.get("speech_phrases"))
        self.uses_reactions = bool(config.get("reactions"))  # answers with a Reaction for the stream
        clock_path = self.checkpoint / "speech-clock.json"
        self.speech_clock = (
            json.loads(clock_path.read_bytes())
            if self.uses_phrases and clock_path.is_file()
            else None
        )
        self.uses_direction = self.uses_conversation or bool(config.get("spatial"))
        self.uses_spoken_control = self.uses_conversation and (self.checkpoint / "spoken-control.npz").is_file()
        self.uses_social_gestures = (self.checkpoint / "social-gestures.npz").is_file()
        self.wave_reader = None
        self.wave_camera = None
        wave_path = self.checkpoint / "wave-reader.npz"
        timed_wave_path = self.checkpoint / "timed-wave.joblib"
        if timed_wave_path.is_file() and self.uses_social_gestures:
            from loopy.perception.timed_wave import TimedWaveReader

            self.wave_camera = self.wave_reader = TimedWaveReader(timed_wave_path)
        elif wave_path.is_file() and self.uses_social_gestures:
            from loopy.perception.hand_wave import WaveReader

            self.wave_reader = WaveReader(wave_path)

    async def start(self):
        python = os.environ.get("LOOPY_BODY_PYTHON") or str(
            Path.home() / "loopy-body-gym/env/bin/python"
        )
        if (
            not (self.checkpoint / "head.pt").is_file()
            or not (self.checkpoint / "adapter/adapter_config.json").is_file()
        ):
            raise ValueError(f"Missing trained body checkpoint in {self.checkpoint}")
        env = os.environ.copy()
        env.pop("LOOPY_SPEECH_DIRECTOR", None)
        if self.speech_director is not None:
            if not self.uses_celebration or not self.uses_phrases:
                raise ValueError("A speech director requires a v62-compatible speech checkpoint")
            env["LOOPY_SPEECH_DIRECTOR"] = str(self.speech_director)
        if sys.platform == "darwin":
            # The v62 worker rehearses paths with the same SDK as the writer.
            # Keep the worker's own torch and NumPy ahead of the Mac app.
            env["LOOPY_SDK_PACKAGES"] = sysconfig.get_path("purelib")
        self.process = await asyncio.create_subprocess_exec(
            python,
            "-u",
            CHECKOUT_ROOT / "research/body-gym/body_gym/live_worker.py",
            self.checkpoint,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        if (
            await asyncio.wait_for(
                self.process.stdout.readline(), 180 if self.uses_conversation else 120
            )
            != b"READY\n"
        ):
            raise RuntimeError("body policy failed to load")
        if self.wave_reader is not None:
            try:
                await self.wave_reader.start()
            except BaseException:
                await self.close()
                raise
        self.started = True

    async def predict(self, observation):
        stamp = None
        if self.wave_reader is not None:
            stamp = await self.wave_reader.observe(observation)
            if stamp is not None:
                observation = dict(observation, hand_wave_stamp=stamp)
        metadata = {
            k: v
            for k, v in observation.items()
            if k not in ("rgb", "audio", "own_audio", "hud_jpeg")
        }
        result = await self._exchange(
            metadata,
            rgb=observation["rgb"],
            audio=observation["audio"],
            **(
                {"own_audio": observation["own_audio"]}
                if "own_audio" in observation
                else {}
            ),
            **(
                {"hud_jpeg": np.frombuffer(observation["hud_jpeg"], dtype=np.uint8)}
                if "hud_jpeg" in observation
                else {}
            ),
        )
        if stamp is not None:
            result["offered_hand_wave_stamp"] = stamp
        return result

    async def classify_user(self, text):
        response = await self._exchange({"microphone_transcript": text})
        return response.get("spoken_control")

    async def _exchange(self, metadata, **arrays):
        async with self._exchange_lock:
            self._request_id += 1
            request_id = self._request_id
            payload = io.BytesIO()
            np.savez(payload, metadata=json.dumps(dict(metadata, body_request_id=request_id)), **arrays)
            message = payload.getvalue()
            self.process.stdin.write(struct.pack(">I", len(message)) + message)
            async with asyncio.timeout(15):
                await self.process.stdin.drain()
                while True:
                    line = await self.process.stdout.readline()
                    if not line:
                        raise RuntimeError("body policy worker exited")
                    reply = json.loads(line)
                    received = reply.get("body_request_id")
                    if type(received) is not int or not 0 < received <= request_id:
                        raise ValueError("Invalid body policy reply ID")
                    # Cancellation can leave an older reply in the private pipe.
                    if received == request_id:
                        return reply["result"]
                    self.discarded_replies += 1

    async def close(self):
        if self.wave_reader is not None:
            await self.wave_reader.close()
        if self.process and self.process.returncode is None:
            self.process.stdin.close()
            try:
                await asyncio.wait_for(self.process.wait(), 2)
            except TimeoutError:
                self.process.kill()
                await self.process.wait()


def resolve_speech_gestures(worker, declares=True):
    """What ``auto`` means for this checkpoint. v62 predates the field and is known by its folder. Without the fixes
    the field is not asked."""
    if getattr(worker, "speech_director", None):
        return "playful"
    declared = getattr(worker, "speech_gestures", None) if declares else None
    if declared not in (None, "playful", "checkpoint"):
        raise ValueError("backbone.json speech_gestures must be playful or checkpoint")
    checkpoint = Path(getattr(worker, "checkpoint", None) or "")
    v62 = checkpoint.name == "trial-v62-wave-visibility" or checkpoint.parts[-2:] == ("v62", "checkpoint")
    return declared or ("playful" if v62 else "checkpoint")


class BodyPolicy:
    def __init__(self, host, worker, read_pose, *, hud=False, camera_geometry=None, camera_fps=None,
                 speech_gestures="checkpoint", camera_lag=0., fixes=False):
        """``fixes`` turns on four repairs of the plans that the stream always has: pictures carry the pose of their
        exposure, a lost worker is brought back, paths are rehearsed against where the torso has been, and a checkpoint
        may say which speech gestures it wants."""
        self.host, self.worker, self.read_pose = host, worker, read_pose
        self.stream = None  # a StreamBody plays everything but named movements when set
        self.lifted = False  # whether the last lift was only for a lost link
        self.lookout = None  # what looks around for it, remembers the pictures and tells System 2
        self.fixed_plans = fixes
        self.movements = getattr(getattr(host, "motion", None), "movements", None)
        self.visual_camera = None
        self.camera_geometry = camera_geometry  # a ``fusion.Calibration``, for the lookout
        if camera_geometry is not None:
            scale = np.diag([320 / camera_geometry.width, 180 / camera_geometry.height, 1])
            self.visual_camera = {
                "k": (scale @ camera_geometry.K).tolist(),
                "mount": camera_geometry.T_head_cam.tolist(),
            }
        self.hud = hud
        self.hud_decisions = 0
        self.celebration_bursts = [0, 0, 0]
        self.conversation = getattr(worker, "uses_conversation", False)
        self.speech_gestures = resolve_speech_gestures(worker, fixes) if speech_gestures == "auto" else speech_gestures
        LOG.info("Speech gestures: %s", self.speech_gestures)
        self.playful_admissions = 0
        # A short accent can start and finish between two status snapshots.
        # Keep its decision separate from evidence of actual movement.
        self.speech_decisions = deque(maxlen=12)
        self.speech_continuations = 0
        self.narration_beats = 0
        self.last_narration = None
        legacy_conversation = self.conversation and not getattr(worker, "uses_visual_interest", False)
        self.camera_fps = camera_fps if camera_fps is not None else (1 if legacy_conversation else 4)
        if self.camera_fps not in (1, 4):
            raise ValueError("body camera rate must be 1 or 4 fps")
        self.frames = deque(maxlen=5 * self.camera_fps + 1 if self.conversation else 18)
        # Exposure to receipt, refitted from the head's own motion. Zero means pictures
        # arrive with the pose at receipt, as in a simulator without a room camera.
        self.camera_lag = LagEstimator(camera_lag, window=480, bounds=(.15, .6),
                                       lags=np.arange(.14, .62, .02)) if camera_lag and fixes else None
        self.lag_fitted_at = float("-inf")
        self.measured_poses = deque(maxlen=720)  # (receipt time, pose) at camera rate
        self.glimpse = None  # a few pixels of the last picture, and where the head was
        self.unsteady_views = 0
        self.audio = deque(maxlen=256)
        self.playback = deque(maxlen=256)
        self.goal_type = ConversationalGoals if self.conversation else PoseGoals
        self.personality = os.environ.get("LOOPY_BODY_PERSONALITY") or PLAYFUL
        self.last_seq = None
        self.decisions = self.admitted = self.continued = self.discarded = (
            self.rejected
        ) = 0
        self.discard_reasons = Counter()
        self.inference_s = deque(maxlen=240)
        self.error = None  # The host withdraws all motion when this is set. A lost worker does not set it.
        self.worker_state = "running" if getattr(worker, "started", True) else "left out"  # or restarting, failed
        self.worker_fault = self.last_decision_fault = self._restarting = None
        self.worker_restarts = self.decision_faults = 0
        self.worker_ready_at = float("-inf")
        self.room_onsets = self.room_responses = 0
        self.tracker_updates = 0
        self.last_plan_source = self.last_rejected_source = None
        self.last_directive_decision = None
        self.recent_wave_variants = deque(maxlen=2)
        self.last_wave_decision = None
        self.marked_playback = None
        if getattr(worker, "uses_words", False):
            from loopy.contracts.playback_words import MarkedPlayback

            self.marked_playback = MarkedPlayback(
                phrases=getattr(worker, "uses_phrases", False),
                timing=getattr(worker, "speech_clock", None),
            )
        self.hold_until = 0.0
        self.spoken_hold = False
        self.last_user_id = None
        self.decision_requested = asyncio.Event()
        self._decision = None
        self.worker_timeouts = 0
        self.dialogue_decisions = 0
        self.last_movement = None
        self.clear_demeanor()
        self.state_version = 0
        self.reset()

    def reset(self, *, interrupted_scope=None):
        if self.stream is not None:
            self.stream.end(self.host.clock(), "interrupted")
        if reader := getattr(self.worker, "wave_camera", None):
            reader.reset()
        # A requested pause in autonomous activity can outlast a speech turn. All
        # effect-owned plans and media still expire with their original scope.
        keep_still = (
            interrupted_scope is not None and self.scope is not None
            and interrupted_scope.epoch == self.scope.epoch
            and interrupted_scope.revision > self.scope.revision
            and self.hold_until > self.host.clock()
        )
        if self.stream is not None and self.hold_until > self.host.clock():
            if self.host.outputs.motion_ready:
                keep_still |= self.spoken_hold  # whoever said it has not gone, though System 2 may just be replaced
            elif (snapshot := self.host.runtime.snapshot).state == State.ENGAGED:
                # The link to the body is lost, or she rises after that. Whoever asked for it still wants it.
                keep_still, interrupted_scope = True, snapshot.scope
        self.scope = interrupted_scope if keep_still else None
        if not keep_still:
            self.hold_until = 0.0
            self.spoken_hold = False
        self.pending_user_text = None
        if interrupted_scope is None:
            self.last_spoken_control = None
        self.effect = None
        self.directive_token = None
        self.directive_pose = None
        self.evaluated_directive = None
        self.reported_rejection = None
        self.single_gesture = None
        self.directive_started = None
        self.instruction = "Hold your head still." if keep_still else ""
        self.affect, self.modes = self.demeanor
        self.joy_onset = float("-inf")
        self.purpose = "request"
        self.pending_cue = None
        self.active_cue = None
        self.cue_receipts = OrderedDict()
        self.motion_window = deque()
        self.clear_plan()
        self.started = self.issued = self.host.clock()
        self.frames.clear()
        self.next_camera_at = None
        self.audio.clear()
        self.playback.clear()
        self.dialogue = Dialogue()
        if self.marked_playback is not None:
            self.marked_playback.clear()
        self.last_playback_cut = float("-inf")
        self.scheduled_reply = None
        self.pending_preview_end = float("-inf")
        self.playback_revision = getattr(self, "playback_revision", 0) + 1
        self.last_seen = np.full(5, -np.inf)
        self.direction = None
        self.voice_headings = deque(maxlen=8)
        self.speaker_target = None
        self.last_room_voice = None
        self.listening_turn = ListeningTurn()
        self.last_listener_tone = float("-inf")
        self.last_seq = None
        self.room_level = None
        self.room_onset = self.handled_onset = float("-inf")
        self.last_tracker_sent = float("-inf")
        tracker = getattr(getattr(self.host, "motion", None), "face_movement", None)
        if tracker is not None:
            tracker.reset()

    def wake(self, again=False):
        """The body begins to rise. Its live senses start anew. ``again`` if she was up a moment ago, before the link was lost."""
        self.lifted = again
        if self.stream is not None:
            self.stream.wake(self.host.clock(), again)
        if self.lookout is not None:
            self.lookout.anew(wakes=True)

    @property
    def fixes(self):
        return self.fixed_plans or self.stream is not None

    @property
    def streaming(self):
        """The stream drives the body. After repeated faults the plans below take over again, if there is a model to make them."""
        return self.stream is not None and self.stream.fault is None

    @property
    def stands_by(self):
        """The stream has given up and no model is there to take over. She holds still until it is back, but for what somebody asks for by name."""
        return self.stream is not None and not self.streaming and self.worker_state == "left out"

    @property
    def stops_itself(self):
        """Whether the stream brings the body to rest, whoever moved it last. It knows what the writer sent."""
        return self.streaming and self.host.motion._view_hold is None

    @property
    def cut_off(self):
        """The link to the body was lost while Loopy was awake and is being looked after. She hears on, so that a song
        goes on for her, and a stop said meanwhile counts once she can move."""
        motion = self.host.motion
        return (self.streaming and not self.error and not motion.enabled and self.host.runtime.snapshot.state == State.ENGAGED
                and motion.body.state == BodyState.HELD and motion.body.before == BodyState.AWAKE)

    @property
    def rising(self):
        """She was up when the link was lost, had sunk meanwhile and is being lifted. A stop said now counts as soon as she stands."""
        return self.lifted and self.streaming and not self.error and self.host.motion.body.state == BodyState.WAKING and self.host.runtime.snapshot.state == State.ENGAGED

    @property
    def hears(self):
        """Whether what people say counts for the body. Never while it sleeps."""
        return self.stream is not None and (self.ready() or self.cut_off or self.rising)

    @property
    def in_doubt(self):
        """Somebody may have said stop. Whatever moves the body stands still until that is known, and nobody is told."""
        return self.streaming and self.stream.doubt is not None

    def wait(self, seconds):
        """A planned movement stands still for so long, and what is told of it goes on."""
        self.started += seconds
        if self.movement is not None:
            self.movement.duration += seconds

    def brake(self, now):
        """This tick of coming to rest, before the writer gives the body to somebody else."""
        return self.stream.brake(now)

    def lend(self, now, pose, there):
        """This tick on the way to ``there``, (yaw, pitch), for Robotics ER, or at rest where it has got to once that is None."""
        return self.stream.lend(now, pose, *(there or self.stream.lent or (pose.yaw, pose.pitch)))

    def revoke(self, ident):
        """The request with this id was taken back, perhaps long after its turn."""
        if isinstance(self.pending_cue, WaitingMove) and self.pending_cue.effect.id == ident:
            self.pending_cue = None
        if self.stream is not None:
            self.stream.revoke(ident, self.host.clock())

    @property
    def performance_cues(self):
        return self.stream.cues if self.streaming else ()

    @property
    def reactions(self):
        if self.streaming:
            return (COMPOSES,)
        features = (("uses_phrases", "word-timed speech gestures"), ("uses_listener_tone", "listening to vocal tone"),
                    ("uses_room_impact", "reacting to abrupt room sounds"), ("uses_visual_interest", "attention to scene motion"),
                    ("uses_direction", "orienting toward a recent sound bearing"))
        return tuple(label for attr, label in features if getattr(self.worker, attr, False))

    def clear_demeanor(self):
        self.explicit_demeanor = False
        self.demeanor = ("calm", DEMEANOR["calm"])
        self.affect, self.modes = self.demeanor
        self.joy_onset = float("-inf")
        if self.stream is not None:
            self.stream.forget(self.host.clock())
        if self.lookout is not None:
            self.lookout.anew()

    def set_state(self, args):
        if not self.conversation or not self.ready():
            raise ValueError("Conversational body unavailable")
        affect, modes = self.demeanor
        if "affect" in args:
            affect = args["affect"]
            modes = DEMEANOR[affect]
        modes = tuple(args.get(k, v) for k, v in zip(BODY_MODES, modes, strict=True))
        if affect != self.demeanor[0]:
            self.joy_onset = self.host.clock() if affect == "joyful" else float("-inf")
        self.demeanor = (affect, modes)
        self.explicit_demeanor = True
        self.affect, self.modes = self.demeanor
        self.state_version += 1
        self.decision_requested.set()
        return {"status": "set", "result": "Demeanor updated for this wake cycle.", "affect": affect,
                **dict(zip(BODY_MODES, modes, strict=True))}

    def wait_for_sound(self, effect, args, name, start):
        """Keep a movement back until Loopy's own voice makes the sound it belongs to, or does not in time. Then call ``start``."""
        now = self.host.clock()
        if not self.ready():
            raise ValueError("Gemma body controller unavailable")
        if self.stream.overruled(args):
            raise ValueError("Somebody has just told Loopy to stop, after this was asked for")
        if "perform" in args:  # what cannot be played is refused now, while it can still be repaired
            self.stream.check(read_performance(args["perform"]))
        self.pending_cue = WaitingMove(effect, OwnSound(name, self.marked_playback, now), start, now + SOUND_WAIT_S)
        about = "your voice" if name.casefold() == VOICE else f"your {name}" if noise(name) else f"your words '{name}'"
        return {"status": "accepted", "result": f"Ready. The body begins with {about}, or in {SOUND_WAIT_S:g} s without it.",
                "physical_completion": "unconfirmed"}

    def _await_sound(self, now):
        """Asked on every tick and with every sound. The movement begins between two ticks and not in the middle of one."""
        waiting = self.pending_cue
        if not isinstance(waiting, WaitingMove) or waiting.called:
            return
        if not self.ready() or not self.host.runtime.is_current(waiting.effect.scope):
            self.pending_cue = None
        elif waiting.due(now):
            waiting.called = True
            asyncio.get_running_loop().call_soon(self._begin_waiting, waiting)

    def _begin_waiting(self, waiting):
        if self.pending_cue is waiting:  # nobody has said stop or asked for something else since
            self.pending_cue = None
            waiting.start()

    def speech_cue(self, effect, args, turn):
        if (not self.ready() or self.worker_state != "running" or not getattr(self.worker, "uses_phrases", False)
                or not turn or self.streaming):
            raise ValueError("Word-timed speech accents unavailable")
        key = (turn, self.marked_playback.cue_phrase(turn, args["phrase"]), args["gesture"])
        if key in self.cue_receipts:
            return self.cue_receipt(key)
        if self.request_owns_body():
            raise ValueError("A requested movement has priority")
        self.pending_cue = (effect, args, turn)
        self.decision_requested.set()
        return {"status": "accepted", "result": "Waiting for that phrase in my audible reply.",
                "physical_completion": "unconfirmed"}

    def cue_receipt(self, key):
        observed = self.cue_receipts[key]
        return {"status": "observed" if observed else "admitted",
                "result": "Matching movement measured." if observed else "Matching gesture already admitted.",
                "physical_completion": "unconfirmed"}

    def request_owns_body(self):
        return (self.hold_until > self.host.clock()
                or (self.effect is not None and self.purpose == "request" and self.active()))

    def advance_cue(self, now):
        self._await_sound(now)
        if self.pending_cue is None or isinstance(self.pending_cue, WaitingMove):
            return
        effect, args, turn = self.pending_cue
        if (not self.ready() or not self.host.runtime.is_current(effect.scope)
                or not self.host.motion._permits(effect) or self.request_owns_body()):
            self.pending_cue = None
            return
        phrase = self.marked_playback.cue_phrase(turn, args["phrase"])
        key = (turn, phrase, args["gesture"])
        if key in self.cue_receipts:
            self.pending_cue = None
            return
        audible = self.marked_playback.observation(now)
        if (phrase is not None and (audible.get("playback_turn"), audible.get("playback_phrase", 0)) == key[:2]
                and args["phrase"].strip().casefold() in audible.get("playback_words", "").casefold()):
            self.direct(effect, args)
            self.active_cue = key

    def direct(self, effect, args, *, paired_turn=None):
        # Preserve same-session sensory context when replacing just the instruction.
        if not self.ready():
            raise ValueError("Gemma body controller unavailable")
        purpose = args.get("purpose", "request")
        if purpose in ("request", "release"):
            self.heed_stop(args)
        if purpose == "release":
            self.hold_until, self.spoken_hold = 0.0, False
            self.pending_cue = self.pending_user_text = None
            self.resume_attention()
            if self.stream is not None:
                self.stream.look_away(self.host.clock())
            self.decision_requested.set()
            if args.get("focus") == "speaker":
                self.scope = effect.scope
                self.speaker_target = self._speaker_target(self.host.clock())
                if self.stream is not None:
                    self.stream.call()
                return {"status": "released", "result": "Seeking the speaker. Wait for a visible face.",
                        "physical_completion": "unconfirmed"}
            return {"status": "released", "result": "Resumed autonomous attention.", "physical_completion": "unconfirmed"}
        if purpose != "request" and self.request_owns_body():
            raise ValueError("A requested movement has priority")
        plan = None
        if "perform" in args:
            if not self.streaming:
                raise ValueError("Composed performances unavailable")
            plan = read_performance(args["perform"])
            self.stream.check(plan)
            self.stream.rule(plan.rules, effect.id, self.host.clock())
            if not plan.steps:
                return {"status": "set", "result": "Standing reactions updated.", "physical_completion": "unconfirmed"}
        if self.stream is not None and self.stream.downs and purpose == "request" and not args.get("hold_across_interruptions"):
            raise ValueError("Somebody is putting Loopy down, and she keeps still until she stands")
        around = args.get("look_around")
        if around is not None and (not self.streaming or self.lookout is None):
            raise ValueError("Loopy cannot look around here")
        phrase = args["instruction"].strip().casefold().rstrip(".!")
        named = (phrase in SPOKEN_WAVES or args.get("movement") or args.get("hold_across_interruptions")
                 or plan is not None or around is not None)
        if self.streaming and not named and not getattr(self.worker, "uses_reactions", False):
            raise ValueError("This body needs a named movement, or perform for anything freer")
        if self.worker_state != "running" and not named:
            raise ValueError("Only named movements, looks and holds work while Gemma is unavailable")
        if self.stream is not None and args.get("hold_across_interruptions") and not args.get("movement"):
            self.stream.rule((), None, self.host.clock())  # told to stop
            self.host.motion._pending_head = None  # nor does a routine begin that waits for the body to come to rest
        self.pending_cue = self.active_cue = None
        self.speaker_target = None
        self.purpose = purpose
        if not self.conversation and any(key in args for key in BODY_MODES):
            raise ValueError("numeric demeanor requires a conversational checkpoint")
        if not self.conversation and args.get("hold_across_interruptions"):
            raise ValueError("holding across interruptions requires a conversational checkpoint")
        until = effect.expires_at if args.get("hold_across_interruptions") else 0.0
        # When System 2 only says once more what somebody's words have done already, the hold stays theirs: it lasts as long as they have counted,
        # and "carry on" ends it at once.
        self.spoken_hold = self.spoken_hold and self.stream is not None and not args.get("movement") and self.hold_until > self.host.clock() and until > 0
        self.hold_until = max(until, self.hold_until) if self.spoken_hold else until
        if self.spoken_hold:
            self.stream.stopped_by.add(("voice", effect.id))  # so two have understood it, and one of them alone does not take it back
        if self.stream is None:  # what was said before this may still turn out to be a stop, and then it counts
            self.pending_user_text = None
        self.scope = effect.scope
        self.effect, self.instruction, self.affect = (
            effect,
            args["instruction"].strip(),
            args.get("affect", self.demeanor[0]),
        )
        self.modes = tuple(
            args.get(k, v)
            for k, v in zip(BODY_MODES, DEMEANOR[self.affect] if "affect" in args else self.demeanor[1], strict=True)
        )
        self.issued = self.host.clock()
        self.directive_token = object()
        # The model can propose a continuation every 250 ms. A wave or
        # reaction is one gesture. It should finish and give way to normal
        # listening even if nothing else is said for the whole request lease.
        self.single_gesture = None
        if purpose == "request" and not self.hold_until and not args.get("movement"):
            if phrase in SPOKEN_WAVES:
                # A spoken wave, like a counted nod, works when Gemma is busy.
                # Replies to a visible hand wave stay learned.
                self.single_gesture = SPOKEN_WAVES[phrase]
                args = dict(args, movement="wave")
            elif phrase == "show how you feel with your head and antennas" and not self.streaming:
                self.single_gesture = "expressive reaction"
        self.directive_pose = None
        self.directive_started = None
        self.clear_plan()
        if plan is not None:
            self.stream.perform(plan, effect, self.issued)
        elif around is not None:
            self.stream.look_around(self.lookout.sweep(around), effect, self.issued)
        elif self.stream is not None and self.stream.run is not None:
            self.stream.end(self.issued, "a new request")
        if args.get('movement') and purpose == 'request':
            if self.stream is not None and self.stream.hatted(self.issued):
                args = unhurried(args)
            if self.stream is not None and (self.stream.taken or self.stream.stream.torso_dps):
                args = dict(args, speed="slow") if args["movement"].startswith("look_") else unhurried(args)
            self.precise_request = dict(args)
            self.paired_turn = paired_turn
            self.last_movement = dict(
                movement=args['movement'], cycles=args.get('cycles', 1), speed=args.get('speed', 'normal'),
                size=args.get('size', 'normal'), issued_at=self.issued, status='planning',
            )
            # Local trajectories do not need to wait for a model result. The
            # worker pipe rejects late replies by request ID on the next call.
            if self._decision is not None and not self._decision.done():
                self._decision.cancel()
        self.decision_requested.set()
        return {
            "status": "accepted",
            "result": ("Performance started. Movement updates follow each step." if plan is not None else
                       "Looking around. Each picture says where it was taken, and a receipt says what was covered." if around is not None else
                       "Movement accepted for local planning." if self.precise_request else
                       "Body instruction accepted for local inference."),
            "physical_completion": "unconfirmed",
        }

    def yield_completed_look(self, requested_at):
        """An explicit new object search supersedes an earlier directional endpoint."""
        intent = self.precise_request
        if self.stream is not None and self.stream.staying and self.active():
            self.stream.leave()
        if (intent and intent['movement'].startswith('look_') and intent.get('endpoint') == 'hold'
                and self.samples and self.started + len(self.samples) / 50 <= requested_at and self.active()):
            # "Stay there" blocks incidental speech and face tracking.
            # A later, deliberate "look at the ball" supplies a new endpoint.
            self.hold_until = 0.
            self.resume_attention()

    def resume_attention(self):
        self.clear_plan()
        self.speaker_target = None
        self.single_gesture = None
        self.effect = self.active_cue = self.directive_token = self.directive_pose = None
        self.purpose, self.instruction = "request", ATTEND
        self.affect, self.modes = self.demeanor
        self.issued = self.host.clock()

    @property
    def people_tool(self):
        """``follow`` while the body can carry it out. The fixed plans have no choice of a person."""
        return self.follow if self.streaming and self.stream.mind is not None else None

    @property
    def judging(self):
        """The judgment that body and voice share, or None with the fixed plans."""
        return self.stream.judging if self.streaming else None

    def follow(self, who, name="", for_s=None):
        """Somebody chooses whom Loopy looks at, follows and keeps company with. It is no movement with an end, so it takes the head from
        a hold, a look or an object that is being followed, but a performance goes on."""
        if not self.ready() or self.people_tool is None:
            return dict(status="unavailable", result="Loopy cannot follow anybody now.")
        if who != "by_itself" and self.stream.overruled({}):
            return dict(status="rejected", result="Somebody has just told Loopy to stop, after this was asked for.")
        if who != "by_itself":  # a direction that she has been told to look in gives way to a person
            self.yield_completed_look(self.host.clock())
        chosen, words = self.stream.follow(who, name, for_s)
        if chosen and who != "by_itself" and self.stream.run is None:
            self.scope, self.hold_until, self.spoken_hold = self.host.runtime.snapshot.scope, 0., False
            self.pending_cue = None
            self.resume_attention()
            self._take_back_the_gaze()
        return dict(status="set" if chosen else "rejected", result=words + ".")

    def _take_back_the_gaze(self):
        """From Robotics ER, and from what it still works out, which was asked for before."""
        for lease, _ in tuple(self.host.motion._effects.values()):
            if lease.source == Source.EMBODIED:
                self.host.runtime.revoke_effect(lease.id)
        self.host.outputs.last_primary_motion_at = self.host.clock()

    def busy(self):
        """Whether something that somebody asked for is going on: a request, what a standing rule has begun, a routine, or a look that Robotics ER leads."""
        motion = self.host.motion
        still = self.hold_until > self.host.clock() and self.precise_request is None
        return (self.stream.run is not None or self.effect is not None and not still
                or isinstance(self.pending_cue, WaitingMove)
                or getattr(getattr(self.host, "embodied", None), "seeking", False)
                or motion.take is not None or motion._pending_head is not None or motion.embodied_gaze())

    def keep_still(self, at):
        """Somebody in the room says so: the ordinary stop, from the next tick on, whatever is going on and whoever asked for it.

        The hold is theirs and not System 2's, so whoever says that Loopy may move again ends it.
        """
        host, now = self.host, self.host.clock()
        self.resume_attention()
        self.pending_cue = None
        asked = self.hold_until if self.spoken_hold else 0.  # whoever says it again does not want less of it than the two minutes from before
        self.scope, self.spoken_hold, self.hold_until = host.runtime.snapshot.scope, True, max(asked, at + SPOKEN_HOLD_S)
        self.instruction = "Hold your head still."
        self.stream.rule((), None, now)
        self._end_all("told to stop")

    def rest(self, why):
        """Whatever goes on ends here, whoever asked for it, though nobody has said stop. ``StreamBody`` knows how long she then keeps still.
        Whoever has been told to be still stays so."""
        if self.stream.frozen or self.hold_until > self.host.clock() and self.precise_request is None:
            return
        self.resume_attention()
        self.pending_cue = None
        self._end_all(why)

    def _end_all(self, why):
        motion = self.host.motion
        if self.stream.run is not None:
            self.stream.end(self.host.clock(), why)
        motion._pending_head = None
        motion._preempt_take(motion.now)
        self._take_back_the_gaze()
        self.decision_requested.set()

    def heed_stop(self, args):
        """Refuse a request that was made before somebody said stop and only arrives now, a dance routine as well."""
        if self.stream is not None and self.stream.overruled(args):
            raise ValueError("Somebody has just told Loopy to stop, after this was asked for")

    def let_go(self):
        """End a spoken hold. One that System 2 asked for is not for anybody else to end."""
        if self.spoken_hold:
            self.hold_until, self.spoken_hold = 0., False
            self.resume_attention()
            self.decision_requested.set()

    @property
    def performing(self):
        """A performance goes on by itself, so what becomes of the model or of one decision does not touch it."""
        return self.stream is not None and self.stream.run is not None

    def ready(self):
        return self.host.outputs.motion_ready and not self.error

    def offer_words(self, utterance, text, at, *, mic_interval=None):
        """What somebody has said so far, again with every new word."""
        if self.hears and isinstance(text, str):
            self.stream.offer_words(utterance, text, at, mic_interval=mic_interval)

    def offer_user_text(self, utterance, text, at):
        if not getattr(self.worker, "uses_spoken_control", False) or not self.ready():
            return
        scope = self.host.runtime.snapshot.scope
        prefix = f"{scope.epoch}:{scope.revision}:u:"
        if not isinstance(utterance, str) or not utterance.startswith(prefix):
            return
        number = utterance[len(prefix):]
        if not number.isascii() or not number.isdecimal() or len(number) > 16:
            return
        number = int(number)
        if not number or not self.host.runtime.is_current(scope):
            return
        if self.last_user_id and self.last_user_id[0] == scope and number <= self.last_user_id[1]:
            return
        self.last_user_id = (scope, number)
        self.pending_user_text = None
        if isinstance(text, str) and 0 < len(text.strip()) <= 1024:
            self.pending_user_text = (scope, number, text, at)
            self.decision_requested.set()

    async def _read_user_text(self):
        request = self.pending_user_text
        scope, _, text, at = request
        # With the stream a stop is obeyed whatever is going on, as ``keep_still`` can end all of it.
        taken = self.stream is None and (self.effect is not None or self.hold_until and not self.spoken_hold)
        if taken or not 0 <= self.host.clock() - at < 2.0:
            self.pending_user_text = None
            return
        result = await self._ask_worker(self.worker.classify_user(text))
        now = self.host.clock()
        if request is not self.pending_user_text:
            return
        self.pending_user_text = None
        if (result not in ("hold", "release", "none") or self.stream is None and self.effect is not None
                or not self.host.runtime.is_current(scope) or not self.ready() or not 0 <= now - at < 2.0):
            return
        applied = result == "hold" or (result == "release" and self.spoken_hold)
        if applied and self.stream is not None:
            self.keep_still(at) if result == "hold" else self.let_go()
        elif applied:
            self.spoken_hold = result == "hold"
            self.hold_until = at + 20.0 if self.spoken_hold else 0.0
            self.scope, self.issued = scope, now
            self.instruction = "Hold your head still." if self.spoken_hold else ATTEND
            self.clear_plan()
        self.last_spoken_control = dict(decision=result, applied=applied, latency_s=round(now-at, 3))

    def offer_frame(self, frame, stamp, pose):
        if not self.ready():
            return
        if (reader := getattr(self.worker, "wave_camera", None)) and self.active():
            reader.offer(frame, stamp)
        if pose is None and self.fixes:
            if self.stream is None or not self.measured_poses or stamp > self.measured_poses[-1][0] + .01:
                self.measured_poses.append((stamp, astuple(self.read_pose())))
            self._fit_camera_lag(frame, stamp)
        period = 1 / self.camera_fps
        if self.frames:
            elapsed = stamp - self.frames[-1][0]
            if self.camera_fps == 1:
                if elapsed < 0.96:
                    return
            elif elapsed < 0.18 or stamp < self.next_camera_at - 0.015:
                return
        import cv2

        values = (pose.values if pose is not None else self.pose_at_exposure(stamp) if self.fixes
                  else astuple(self.read_pose()))
        rgb = cv2.cvtColor(
            cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2RGB,
        )
        if self.effect is not None and self.directive_started is None and (
            not self.frames or stamp - self.frames[-1][0] > self.max_camera_age
        ):
            self.decision_requested.set()
        self.frames.append((stamp, rgb, values))
        # Keep the fast sampler on its clock despite early/late input frames.
        # A stall consumes its missed slots instead of publishing a burst.
        if self.next_camera_at is None:
            self.next_camera_at = stamp + period
        else:
            slots = max(1, math.floor((stamp - self.next_camera_at) / period) + 1)
            self.next_camera_at += slots * period
        self.last_seen[np.digitize(values[2], [-14, -5, 5, 14])] = stamp

    def _fit_camera_lag(self, frame, stamp):
        """Match the picture's own shifts to the measured head motion every two seconds."""
        if self.camera_lag is None:
            return
        self.camera_lag.observe(stamp, small_gray(frame, 160))
        if stamp - self.lag_fitted_at >= 2.:
            self.lag_fitted_at = stamp
            times, yaw, pitch = np.array([(t, p[2], p[1]) for t, p in self.measured_poses]).T
            self.camera_lag.fit(times, yaw, pitch)

    def offer_room(self, samples, audible_at, rate):
        """Everything the speaker plays, sound effects too, so that the ears can take it out of the room."""
        if self.stream is not None and self.stream.ears is not None:
            self.stream.ears.played(samples, audible_at, rate)
        if self.stream is not None and self.stream.words is not None:
            self.stream.words.played(samples, audible_at, rate)

    def pose_at_exposure(self, received):
        """Where the head was when a picture received now was taken, not where it is now."""
        rows = self.measured_poses
        if not rows or received - rows[-1][0] > .5:  # just woken
            return astuple(self.read_pose())
        at = received - (self.camera_lag.value if self.camera_lag else 0.)
        after = next((i for i, (t, _) in enumerate(rows) if t >= at), len(rows) - 1)
        (t0, before), (t1, later) = rows[max(0, after - 1)], rows[after]
        share = min(1., max(0., (at - t0) / (t1 - t0))) if t1 > t0 else 1.
        return tuple(a + (b - a) * share for a, b in zip(before, later, strict=True))

    def note_pose(self, now):
        """The stream reads the head on its own tick as well, so a gap in the video is none in what is known of the head."""
        if not self.measured_poses or now - self.measured_poses[-1][0] >= .06:
            with suppress(AssertionError, ValueError, RuntimeError, OSError):  # no reading is better than a wrong one
                self.measured_poses.append((now, astuple(self.read_pose())))

    def exposure(self, received, frame=None):
        """When a picture received then was taken, and the head's pose at that moment, or None when nobody can say.

        Such a picture tells nothing about the room: whatever Loopy's head did would pass for somebody moving. The same
        is true of ``frame`` when it shows what the last one showed although the head has turned since.
        """
        at, after = received - (self.camera_lag.value if self.camera_lag else 0.), None
        for t, pose in reversed(self.measured_poses):
            if t <= at:
                break
            after = t, pose
        else:
            return at, None
        if (after[0] if after else at) - t >= KNOWN_S:
            return at, None
        if after:
            share = (at - t) / (after[0] - t)
            pose = tuple(a + (b - a) * share for a, b in zip(pose, after[1], strict=True))
        if frame is not None:
            few = frame[::16, ::16]
            if self.glimpse is None or not np.array_equal(few, self.glimpse[0]):
                self.glimpse = few.copy(), pose
            elif max(abs(a - b) for a, b in zip(pose[:3], self.glimpse[1][:3], strict=True)) > 1.:
                return at, None
        return at, pose

    def steady_view(self):
        """Whether the head was slow enough over the last three exposures to compare them."""
        if self.camera_lag is None:
            return True
        first, last = (self.frames[i][0] - self.camera_lag.value for i in (-min(3, len(self.frames)), -1))
        rows = [(t, p[1], p[2]) for t, p in self.measured_poses if first - .1 <= t <= last + .1]
        if len(rows) < 2 or rows[0][0] > first:
            return False
        steps = np.diff(np.array(rows), axis=0)
        # A camera stall also leaves the pose between two readings unknown.
        return steps[:, 0].max() < .25 and (np.abs(steps[:, 1:]).max(1) / steps[:, 0]).max() <= STEADY_HEAD_DPS

    def observe_dialogue(self, kind, utterance, at, text):
        if not self.conversation or not self.ready() or not text:
            return
        previous = self.dialogue.current(at)
        self.dialogue.observe(kind, utterance, at, text)
        if self.effect is None and self.hold_until <= at and previous != self.dialogue.current(at):
            self.decision_requested.set()

    def conversational_state(self, now):
        if self.effect is not None or self.hold_until > now or self.spoken_hold:
            return [], self.affect, self.modes
        cues = self.dialogue.current(now)
        if not self.explicit_demeanor:
            for cue in reversed(cues):
                if cue.affect:
                    return cues, cue.affect, DEMEANOR[cue.affect]
        return cues, self.affect, self.modes

    def shared_context(self, now):
        """Publish current ownership separately from measured movement reports."""
        if not self.active():
            return {"body": "unavailable"}
        # The conversation model already knows its words. Only report a
        # lasting demeanor change, never each affect inferred from a phrase.
        state = dict(body="attending")
        if self.people_tool is not None and (company := self.stream.mind.company_for_system_2()):
            state["company"] = company
        if self.stream is not None and (figure := self.stream.figure(now)):
            state["dancing"] = figure
        if self.explicit_demeanor:
            state["affect"] = self.demeanor[0]
        if self.spoken_hold or self.hold_until > now:
            state["body"] = "still requested"
        elif self.precise_request:
            state.update({k: self.precise_request[k] for k in ("movement", "cycles", "speed", "size", "endpoint")
                          if k in self.precise_request})
            state["body"] = "movement requested"
            if self.samples:
                state["body"] = ("holding target" if now >= self.started + len(self.samples) / 50
                                 else "movement scheduled")
        elif self.stream is not None and self.stream.staying:
            state.update({k: v for k, v in self.stream.run.request.items() if k in ("movement", "size", "endpoint")}, body="holding target")
            if self.stream.watch is not None and self.stream.watch.thing:
                state["looking_at"] = self.stream.watch.thing
        elif self.effect is not None:
            state["body"] = "directed" if self.stream is None or self.stream.run is None else "performing"
        return state

    def schedule_reply(self, turn, audible_at):
        """The speaker has scheduled the first packet of this specific reply."""
        self.scheduled_reply = (turn, audible_at)
        if self.paired_turn == turn:
            self.decision_requested.set()

    def offer_playback(self, samples, audible_at):
        if self.conversation and self.ready():
            # The audio bridge submits complete 20 ms mono chunks at 24 kHz.
            self.playback.append(
                (audible_at, resample_poly(samples, 2, 3).astype(np.float32))
            )
            self.dialogue.offer(samples, audible_at)

    def interrupt_playback(self):
        now = self.host.clock()
        self.scheduled_reply = None
        if self.paired_turn:
            self.resume_attention()
        self.dialogue = Dialogue()
        self.last_playback_cut = now
        if self.stream is not None and self.stream.ears is not None:
            self.stream.ears.hush(now)
        if self.stream is not None and self.stream.words is not None:
            self.stream.words.hush(now)
        if self.marked_playback is not None:
            self.marked_playback.interrupt(now)
        if self.speech_performance is not None:
            self.clear_plan()
            self.playback_revision += 1
        elif now < self.pending_preview_end:
            self.playback_revision += 1
        # Keep the already audible prefix, remove revoked samples scheduled ahead.
        self.pending_cue = None
        if self.active_cue is not None:
            self.resume_attention()
        self.playback = deque(
            (
                (stamp, data[: max(0, round((now - stamp) * 16000))])
                for stamp, data in self.playback
                if stamp < now
            ),
            maxlen=256,
        )

    def offer_direction(self, bearing, speech):
        now = self.host.clock()
        self.direction = (bearing, speech, now)
        mine = self.stream is not None and self.stream.offer_direction(bearing, speech, now)
        if direction_features(bearing, speech, 0)[1] and not mine:
            heading = self.read_pose().yaw + bearing
            self.voice_headings.append((now, heading))
            if not getattr(self.worker, "uses_listener_tone", False):
                return
            self.last_room_voice = (heading, now)
            if self.listening_turn.observe(heading, now):
                self.last_listener_tone = float("-inf")
                if self.listener_tone:
                    self.clear_plan()
                    self.decision_requested.set()

    def offer_audio(self, obs):
        self._await_sound(self.host.clock())  # also while something else than the stream moves the body
        hears = self.hears
        if hears:
            self.stream.listen(self.host.clock())  # also while something else than the stream moves the body
        if hears and self.stream.ears is not None and obs.pcm:
            self.stream.ears.hear(obs.pcm, obs.captured_at)
        if hears and self.stream.words is not None and obs.pcm:
            self.stream.words.hear(obs.pcm, obs.captured_at)
        if self.ready():
            if self.last_seq is not None and self.last_seq + 1 != obs.sequence:
                self.audio.clear()
                self.room_level = None
                self.room_onset = float("-inf")
            self.last_seq = obs.sequence
            self.audio.append(obs)
            if getattr(self.worker, "uses_room_impact", False) and obs.pcm:
                samples = np.frombuffer(obs.pcm, dtype="<i2").astype(np.float32) / 32768
                level = float(np.sqrt(np.mean(samples * samples)))
                if self.room_level is None:
                    self.room_level = level
                # Wake inference on an abrupt rise above recent room level. The
                # learned impact classifier still decides whether to perform.
                if level > max(.045, 3.5 * self.room_level) and obs.captured_at - self.room_onset > .75:
                    self.room_onset = obs.captured_at
                    self.room_onsets += 1
                    self.decision_requested.set()
                self.room_level += .08 * (level - self.room_level)

    def observation(self, now):
        from loopy.contracts.camera_history import six_exposures

        history = six_exposures(list(self.frames))
        missing = 6 - len(history)
        stamps = [-1.0] * missing + [t for t, _, _ in history]
        history = [history[0]] * missing + history
        pcm = np.zeros(32000, np.float32)
        # Ingress stamps mark receipt of a completed mono packet. Keep gaps silent.
        for item in self.audio:
            data = np.frombuffer(item.pcm, dtype="<i2")
            end = len(pcm) - round((now - item.captured_at) * 16000)
            start = end - len(data)
            a, b = max(start, 0), min(end, len(pcm))
            if a < b:
                pcm[a:b] = data[a - start : b - start] / 32768.0
        remaining = max(0.0, (len(self.samples) - 1) / 50 - (now - self.started))
        measured = self.read_pose()
        observation = dict(
            system=self.personality if self.conversation else PROMPT,
            instruction=self.instruction,
            affect=self.affect,
            time=[now],
            issued=[self.issued],
            rgb=np.stack([im for _, im, _ in history]),
            exposure=stamps,
            poses=[list(p) for _, _, p in history],
            state=list(astuple(measured)),
            audio=pcm,
            plan=self.plan,
            remaining=[remaining],
        )
        if self.conversation:
            motion = getattr(self.host, "motion", None)
            cues, affect, modes = self.conversational_state(now)
            if cues:
                observation["system"] += " Current exchange. " + ". ".join(c.describe() for c in cues) + "."
                observation["affect"] = affect
                self.dialogue_decisions += 1
            if getattr(self.worker, "uses_social_gestures", False):
                observation["recent_wave_variants"] = list(self.recent_wave_variants)
                observation["wave_plan_owner"] = self.last_plan_source if remaining > .06 else None
                observation["wave_may_interrupt"] = (
                    remaining > .06 and self.last_plan_source in ("moving_object", "autonomous")
                    and self.effect is None and self.instruction == ATTEND
                    and self.active_cue is None and not self.speech_performance and not self.visual_yields(now)
                )
            if (getattr(self.host, "connection_mode", None) == "network"
                    and getattr(self.worker, "uses_social_gestures", False)):
                observation["wave_command_origin"] = list(astuple(motion.pose))
            attention = getattr(motion, "attention", None)
            if self.reacquiring_upper_face(now):
                observation["reacquiring_upper_face"] = True
            if (getattr(motion, "tracking", False) and attention is not None
                    and attention.visibility == Visibility.VISIBLE and 0 <= now - attention.last_seen <= Attention.FRESH_S):
                observation["tracking_face"] = True
                face = getattr(attention, "selected", None)
                if face is not None:
                    observation["tracked_face_error_deg"] = face.yaw - measured.yaw
                    if abs(attention.last_seen - history[-1][0]) <= .22:
                        observation["tracked_face_box"] = [face.x, face.y, face.width, face.height]
                movement = getattr(motion, "face_movement", None)
                if movement is not None and movement.note and 0 <= now - movement.note_at <= 1.25:
                    observation["tracker_update"] = movement.note
                    observation["tracker_update_at"] = movement.note_at
                    observation["new_tracker_update"] = movement.note_at > self.last_tracker_sent
            if self.room_onset > self.handled_onset and 0 <= now - self.room_onset <= .6:
                observation["room_onset_age"] = now - self.room_onset
            if self.mirroring_face_tilt():
                observation["mirroring_face_tilt"] = True
            if self.effect is not None:
                # Reuse the first measured decision pose throughout this instruction,
                # including after its initial camera exposures leave the window.
                if self.directive_pose is None:
                    self.directive_pose = tuple(observation["state"])
                observation["directive_pose"] = self.directive_pose
            if self.visual_camera is not None:
                if self.steady_view():
                    observation["visual_camera"] = self.visual_camera
                else:
                    self.unsteady_views += 1
                if self.visual_owned and self.samples:
                    observation["visual_settled_for"] = (
                        now - self.started - (len(self.samples) - 1) / 50
                    )
            own = np.zeros_like(pcm)
            ahead = min(
                0.3,
                max(
                    (stamp + len(data) / 16000 - now for stamp, data in self.playback),
                    default=0.0,
                ),
            )
            ahead = max(0.0, ahead)
            for stamp, data in self.playback:
                start = len(own) + round((stamp - now - ahead) * 16000)
                a, b = max(0, start), min(len(own), start + len(data))
                if a < b:
                    own[a:b] = data[a - start : b - start]
            observation.update(
                own_audio=own,
                preview=ahead,
                system2_directed=self.effect is not None,
                system2_first_observation=self.directive_token is not self.evaluated_directive,
                directive_elapsed=0.0 if self.directive_started is None else now - self.directive_started,
                playback_cut_age=(
                    now - self.last_playback_cut
                    if now - self.last_playback_cut <= 2
                    else -1.0
                ),
                modes=modes,
                coverage=np.minimum(1, (now - self.last_seen) / 30).tolist(),
            )
        if getattr(self.worker, "uses_listener_tone", False):
            observation["listener_acknowledged"] = sorted(self.listening_turn.acknowledged)
            if self.listening_turn.started is not None:
                observation["listener_turn_age"] = max(0., now - self.listening_turn.started)
            if self.last_room_voice is not None:
                heading, stamp = self.last_room_voice
                observation["listener_voice_age"] = max(0., now - stamp)
                if 0 <= now - stamp <= MAX_DIRECTION_AGE_S:
                    observation["recent_speaker"] = direction_features(
                        heading - measured.yaw, True, now - stamp
                    )
            if np.isfinite(self.last_listener_tone):
                observation["listener_tone_age"] = now - self.last_listener_tone
            if self.listener_tone and remaining > 0:
                observation["listener_tone_active"] = True
        if self.room_impact_owned and remaining > 0:
            observation["room_impact_owned"] = True
        if self.marked_playback is not None:
            observation.update(self.marked_playback.observation(now))
        if getattr(self.worker, "uses_direction", False):
            bearing, speech, received = self.direction or (None, False, now)
            observation["sound_direction"] = direction_features(
                bearing, speech, now - received
            )
        if self.hud:
            frame = self.host.hub.hud_video
            if (
                frame is not None
                and frame.live_jpeg
                and frame.camera_rect is not None
                and frame.captured_at >= self.frames[0][0]
                and frame.fresh(now, 1.5)
            ):
                observation.update(
                    hud_jpeg=frame.live_jpeg, hud_age=now - frame.captured_at
                )
        return observation

    def report_motion(self, now, pose):
        if self.movements:
            self.movements.measure(pose, now)
        if self.measuring_cue:
            key, origin, excursion = self.measuring_cue
            # Compare displacement along the admitted axes and their intended direction.
            delta = (np.asarray(pose) - origin) * np.sign(excursion)
            threshold = np.array([2, 2, 2, 2, 4, 4, .002, .002, .002])
            matched = (abs(excursion) >= threshold) & (delta >= threshold)
            # Auxiliary antenna motion alone cannot substantiate a nod or a shake.
            axis = {"nod": 1, "shake": 2}.get(key[2])
            if (matched[axis] if axis is not None else matched.any()):
                self.cue_receipts[key] = True
                self.measuring_cue = None
                provider = getattr(self.host, "provider", None)
                if provider is not None and not getattr(provider, "movement_updates", False):
                    scope = self.scope
                    provider.enqueue_context(
                        f"Measured body movement during my {key[2]} speech gesture.",
                        provenance="body_speech_gesture", expires_at=now + 4, response=False,
                        applicable=lambda: self.host.runtime.is_current(scope),
                    )

        if getattr(getattr(self.host, "provider", None), "movement_updates", False):
            return
        self.motion_window.append((now, pose))
        if now - self.motion_window[0][0] < 3:
            return
        poses = np.array([p for _, p in self.motion_window])
        self.motion_window.clear()
        self.motion_window.append((now, pose))
        ranges = np.ptp(poses, axis=0)
        thresholds = np.array([4, 4, 5, 5, 12, 12, 0.004, 0.004, 0.004])
        provider = getattr(self.host, "provider", None)
        if provider is None or not (ranges >= thresholds).any():
            return
        names = (
            "roll",
            "pitch",
            "yaw",
            "torso",
            "right antenna",
            "left antenna",
            "forward",
            "lateral",
            "height",
        )
        summary = []
        for i in np.flatnonzero(ranges >= thresholds):
            unit, scale = ("°", 1) if i < 6 else (" mm", 1000)
            summary.append(
                f"{names[i]} spanned {ranges[i] * scale:.0f}{unit}, now {pose[i] * scale:+.0f}{unit}"
            )
        scope = self.scope
        provider.enqueue_context(
            "Measured body motion over the last few seconds. "
            + ", ".join(summary)
            + ".",
            provenance="body_measurement",
            expires_at=now + 4,
            response=False,
            applicable=lambda: self.host.runtime.is_current(scope),
        )

    def active(self):
        return (
            self.scope is not None
            and self.ready()
            and self.host.runtime.is_current(self.scope)
            and (self.effect is None or self.host.motion._permits(self.effect))
        )

    def clear_plan(self):
        self.movement = None
        self.precise_request = None
        self.turn = None  # the turn by so many degrees that is under way
        self.paired_turn = self.waiting_samples = None
        self.measuring_cue = None
        self.room_impact_owned = False
        self.listener_tone = None
        self.ear_plan = False
        self.visual_owned = False
        self.speech_performance = None
        self.samples = ()
        self.plan = empty_plan(len(self.goal_type.axes))

    def describe_plan(self, origin, *, gesture=None):
        if not self.movements or self.scope is None:
            return
        self.movement = movement_for_plan(
            self.scope, self.started, self.samples, origin, source=self.last_plan_source,
            request=self.precise_request, gesture=gesture, directed=self.effect is not None)
        if self.movement:
            self.movement.holds = self.stream is not None and bool(self.precise_request) and self.precise_request.get("endpoint") == "hold"
            self.movements.expect(self.movement, self.started)

    def visual_yields(self, now):
        if self.direction is not None:
            bearing, speech, received = self.direction
            if bearing is not None and speech and 0 <= now - received <= 1:
                return True
        return self.marked_playback is not None and bool(
            self.marked_playback.observation(now).get("playback_turn")
        )

    def mirroring_face_tilt(self):
        mirror = getattr(getattr(self.host, "motion", None), "puppy_tilt", None)
        return mirror is not None and (mirror.phase in ("tilted", "return")
                                       or getattr(mirror, "pending", None) in ("left", "right"))

    def _competes_with_face(self, poses, now):
        """Check again on admission. A tilt can start during inference."""
        motion = self.host.motion
        if self.mirroring_face_tilt() or self.seeking_speaker(now):
            return True
        if not getattr(getattr(motion, "idle_motion", None), "assist", False):
            return False
        attention = motion.attention
        face = attention.selected
        if not motion.tracking or face is None or not 0 <= now - attention.last_seen <= .35:
            return False
        yaw = motion.pose.yaw
        destination = poses[-1].yaw
        if abs(destination - yaw) < 8 or abs(destination - face.yaw) <= abs(yaw - face.yaw):
            return False
        # Single microphone direction estimates can point at the keyboard
        # or flip sides. A consistent new speaker still gets a turn.
        headings = [(t, h) for t, h in self.voice_headings if 0 <= now - t <= MAX_DIRECTION_AGE_S]
        return not (len(headings) >= 3 and headings[-1][0] - headings[-3][0] >= .15
                    and all(abs(h - headings[-1][1]) <= 12 and (h - yaw) * (destination - yaw) > 0
                            for _, h in headings[-3:]))

    def reacquiring_upper_face(self, now):
        motion = getattr(self.host, "motion", None)
        return (getattr(motion, "face_pursuit", None) is not None and motion.tracking
                and motion.attention.reacquiring_upper_face(motion.observation, now))

    def _speaker_target(self, now):
        """A short search cue for the normal follower, never a face observation."""
        motion = self.host.motion
        attention = motion.attention
        if not motion.tracking or attention.visibility == Visibility.VISIBLE:
            return None
        # A request is settled a little after speech ends. Use a cluster of
        # voice readings from that turn, in the robot base's frame.
        bearings = [h for t, h in self.voice_headings if 0 <= now - t <= 2.]
        recent = attention.selected if 0 <= now - attention.last_seen <= 60. else None
        yaw = recent.yaw if recent else 0.
        if len(bearings) >= 3:
            median = float(np.median(bearings))
            if (sum(abs(h - median) <= 12 for h in bearings) >= max(3, len(bearings) * .7)
                    and (recent is None or abs(yaw - median) <= 25)):
                yaw = median
        pitch = min(-8., max(-15., recent.pitch)) if recent else -13.
        return Face(yaw, pitch, now)

    def seeking_speaker(self, now):
        if self.speaker_target is None:
            return False
        if now - self.speaker_target.seen >= 4. or self.host.motion.attention.visibility == Visibility.VISIBLE:
            self.speaker_target = None
            return False
        return True

    def ears_in_motion(self, now):
        return self.ear_plan and now < self.started + (len(self.samples) - 1) / 50

    def can_follow_face(self, now):
        """Yield idle gaze only after the active learned trajectory and any directed hold."""
        return (not self.streaming and not self.stands_by and self.active() and self.effect is None and now >= self.hold_until
                and bool(self.frames) and now - self.frames[-1][0] <= self.max_camera_age
                and (not self.samples or self.ear_plan or now >= self.started + (len(self.samples) - 1) / 50))

    @property
    def exploration(self):
        return self.conversational_state(self.host.clock())[2][BODY_MODES.index("exploration")]

    def sample(self, now, hold):
        self._await_sound(now)
        if self.stream is not None and self.samples and self.ready():
            self.stream.listen(now)
            if self.precise_request is not None:
                self.stream.goes_on_judging(now)
        if self.streaming and not (self.active() and self.samples):
            return self.stream.target(now, hold)
        if not self.active() or not self.samples:
            return hold
        # Only learned plans depend on a fresh camera observation. A fixed
        # nod or turn is rehearsed from the writer pose and still passes
        # active(), the effect lease and all per-tick writer checks.
        if self.precise_request is None and (not self.frames or now - self.frames[-1][0] > self.max_camera_age):
            if self.movements and self.movement:
                self.movements.interrupt(self.movement, "camera stopped providing fresh frames", now)
            if self.single_gesture:
                # An interrupted wave must not start over when video resumes.
                self.resume_attention()
            else:
                self.clear_plan()
            return hold
        # The writer is nominally 50 Hz too, but even 1 ms of drift can make
        # rounding repeat one sample or jump over the next. Follow elapsed time.
        position = max(0., (now - self.started) * 50)
        nearest = round(position)
        if abs(position - nearest) < 1e-7:
            return self.samples[min(nearest, len(self.samples) - 1)]
        index = int(position)
        if index >= len(self.samples) - 1:
            return self.samples[-1]
        a, b = self.samples[index:index+2]
        fraction = position - index
        return Pose(*(getattr(a, k) + (getattr(b, k) - getattr(a, k)) * fraction
                      for k in Pose.__dataclass_fields__))

    @property
    def max_camera_age(self):
        return 1.35 if self.conversation else 1.0

    def mark_directive_evaluated(self, token):
        if token is not self.evaluated_directive:
            self.evaluated_directive = token
            self.directive_started = self.host.clock()

    async def _requested_motion(self, now):
        from loopy.motion.generated import torso_history
        from loopy.motion.requests import compile_request

        intent = self.precise_request
        while (self.streaming and not self.samples and not self.host.motion.at_rest()
               and self.host.clock() - self.issued < 1. and self.precise_request is intent):
            await asyncio.sleep(.02)  # a named movement is planned from where the stream comes to rest
        if self.precise_request is not intent:
            return
        if self.samples:
            self.report_motion(now, astuple(self.read_pose()))
            self._turn_exactly(now)
            if (self.turn is None and now >= self.started + len(self.samples) / 50 + Stay.STILL_S and self.effect is not None
                    and self._stays(intent)):
                self.clear_plan()
                self.stream.stay(self.effect, now, intent)
                return
            if now >= self.started + len(self.samples) / 50 and not (
                    intent.get('endpoint') == 'hold' or self.hold_until > now):
                self.resume_attention()
            return
        origin, measured = self.host.motion.pose, self.read_pose()
        torso = torso_history(self.host.motion) if self.fixes else None
        far = ()
        if self._aside(intent):  # then the torso may come along as far as for a look around
            far = (ASIDE_PITCH, reach(self.stream.stream, ASIDE_PITCH)),
        if self.stream is not None and self.stream.taken:
            far = None, ASKED_FOR
        try:
            if self.waiting_samples and self.waiting_samples[0] == origin:
                samples = self.waiting_samples[1]
            else:
                samples = await asyncio.to_thread(compile_request, intent, origin, self._rehearsal(), *far)
        except ValueError as exc:
            if torso and np.ptp(torso) > 1. and now - self.issued < 1.:
                return  # The torso is still arriving. The same movement usually fits once it has.
            if self.precise_request is intent:
                self.rejected += 1
                self.last_rejection = str(exc)
                self.last_movement.update(status='rejected', reason=str(exc))
                if self.movements:
                    self.movements.reject(self.scope, intent["movement"], str(exc), self.host.clock())
                self.resume_attention()
            return
        if self.precise_request is not intent or not self.active():
            return
        now = self.host.clock()
        start = now
        if self.paired_turn:
            # The RTC reply may arrive on either side of caption settlement.
            # Pair only on an exact turn, including the configured playback
            # reserve. Neither wait for a measured pose nor delay the speaker.
            scheduled = self.scheduled_reply
            if scheduled and scheduled[0] == self.paired_turn:
                axis = "pitch" if intent["movement"] == "nod" else "yaw"
                onset = next((i / 50 for i, p in enumerate(samples)
                              if abs(getattr(p, axis) - getattr(origin, axis)) >= 1.), 0.)
                # On the wireless speaker, matched "yes" onsets followed the
                # SDK estimate by ~410 ms and joint feedback followed planned
                # onset by ~230 ms. Compensate only the paired movement.
                offset = .18 if getattr(self.host, "connection_mode", None) == "network" else -.1
                start = max(now, scheduled[1] + offset - onset)
                self.last_movement.update(scheduled_speech_at=scheduled[1], planned_onset_s=onset,
                                          pairing_offset_s=offset)
            elif now - self.issued < 2.5:
                self.waiting_samples = origin, samples
                return
            else:
                self.last_movement.update(pairing="no matching speech before deadline")
        self.waiting_samples = None
        self.samples = samples
        self.started = start
        farthest = far and intent.get('size') == "maximum"
        if (intent.get('degrees') or farthest) and intent.get('endpoint') == 'hold':
            field = "yaw" if intent['movement'] in ("look_left", "look_right") else "pitch"
            self.turn = Turn(field, getattr(measured, field), getattr(samples[-1], field) - getattr(origin, field))
        self.last_movement.update(status='admitted', started_at=self.started, duration_s=len(samples) / 50)
        self.last_plan_source = 'request'
        self.describe_plan(origin, gesture=self.single_gesture)
        self.mark_directive_evaluated(self.directive_token)
        self.admitted += 1

    def _held_look(self, intent):
        return self.streaming and intent["movement"].startswith("look_") and intent.get("endpoint") == "hold" and intent.get("cycles", 1) == 1

    def _aside(self, intent):
        """Whether that is a turn to one side which is held there."""
        return self._held_look(intent) and intent["movement"] in ("look_left", "look_right")

    def _stays(self, intent):
        """Whether somebody wants her to look there, and not to hold still as well: a direction is held alive (``look_around.Stay``)."""
        return self._held_look(intent) and not intent.get("hold_across_interruptions")

    def _turn_exactly(self, now):
        """Correct a turn by so many degrees once the head has come to rest, then take a picture and tell how far it went."""
        from loopy.motion.generated import validate_path

        turn = self.turn
        if turn is None or now < self.started + len(self.samples) / 50 + turn.SETTLE_S:
            return
        rest = self.samples[-1]
        way = turn.correct(rest, self.read_pose())
        if way is not None:
            try:
                wide = {**CLAMP, "yaw": max(CLAMP["yaw"], reach(self.stream.stream, rest.pitch))} if self._aside(self.precise_request) else CLAMP
                validate_path(way, rest, self._rehearsal(), {}, limits=wide)
            except ValueError:  # there is no room for the last degree
                way = None
        if way is not None:
            self.samples, self.started = way, now
            return
        self.turn = None
        if self.lookout is not None:
            ends = self._aside(self.precise_request) and abs(rest.yaw) > reach(self.stream.stream, rest.pitch) - 2 * Turn.NEAR_DEG
            self.lookout.turned(turn, self.precise_request, ends=ends)

    def _finish_response(self, observation, current, gesture, started):
        """One late result can land just after its final word. No new reads."""
        now = self.host.clock()
        previous = observation.get("playback_previous_gesture")
        if (
            not getattr(self.worker, "speech_director", None)
            or not getattr(self.worker, "finish_response", True)
            or self.speech_gestures != "playful" or gesture not in RESPONSES
            or previous not in QUOTED or not current.get("playback_words_tail")
            or observation.get("playback_gesture_done") or observation.get("playback_words_tail")
            or not 0 <= observation.get("playback_words_age", 1.) <= .25
            or not 0 <= now - started <= .35 or self.last_playback_cut >= started
            or self.spoken_hold or self.hold_until > now or self.pending_cue or self.active_cue
            or self.effect is not None or self.directive_token is not None or self.mirroring_face_tilt()
            or self.room_onset > started
            or (self.last_room_voice is not None and now - self.last_room_voice[1] < .32)
        ):
            return False
        return self.marked_playback.just_finished(
            now, observation.get("playback_turn"), observation.get("playback_phrase"),
            observation.get("playback_words", ""), previous, limit=.12,
        )

    def _continue_speech(self, observation, now):
        """Let one automatic beat finish across punctuation, still cancellable.

        Phase 3 keeps the worker listening for an interruption. Advance only
        the cancellation key. Never re-mark the words or restart the motion.
        """
        turn, phrase, phase = self.speech_performance
        following = observation.get("playback_phrase")
        if (
            self.speech_gestures != "playful" or phase != 3 or self.last_plan_source != "own_speech"
            or not self.samples or observation["remaining"][0] <= 0
            or self.effect is not None or self.directive_token is not None
            or self.pending_cue is not None or self.active_cue is not None
            or self.hold_until > now or self.precise_request is not None
            or (self.last_room_voice is not None and now - self.last_room_voice[1] < .32)
            or observation.get("playback_turn") != turn or phrase is None
            or following is None or following <= phrase or observation.get("playback_words_tail")
            or observation.get("playback_gesture_done")
            or observation.get("playback_previous_gesture") not in (
                "nod", "shake", "delivery-pleased", "delivery-curiosity", "delivery-disappointment", "uncertain",
                *ACCENTS,
            )
        ):
            return
        self.speech_performance = (turn, following, phase)
        self.speech_continuations += 1

    def _reading_action(self, observation, reading):
        """Give an explicit acting direction one beat on its audible reply."""
        from loopy.motion.speech_motion import directed_plan

        if (reading == "neutral" or observation.get("playback_previous_gesture")
                or observation.get("playback_gesture_done") or observation.get("mirroring_face_tilt")
                or observation["remaining"][0] > .06 or observation.get("playback_turn_age", 0) < .18
                or not observation.get("playback_words", "").strip()):
            return empty_plan(9)
        pose = self.host.motion.pose
        packet = directed_plan(reading, pose)
        if packet is None:
            return empty_plan(9)
        return dict(packet, playback_turn=observation["playback_turn"],
                    playback_phrase=observation["playback_phrase"], playback_gesture=reading)

    def _rehearsal(self):
        """A private copy of the writer's shell check to rehearse a path with."""
        from loopy.motion.generated import rehearsal_check, torso_history

        return rehearsal_check(self.host.motion.reach, torso_history(self.host.motion) if self.fixes else None)

    async def _ask_worker(self, call):
        """Tell a lost worker apart from a fault in our own code."""
        if not self.fixes:
            return await call
        try:
            return await call
        except TimeoutError:
            raise
        except Exception as exc:
            raise WorkerFailed(type(exc).__name__) from exc

    def _discard(self, reason):
        self.discarded += 1
        self.discard_reasons[reason] += 1

    async def decide(self):
        now = self.host.clock()
        if self.active_cue and self.active_cue not in self.cue_receipts:
            playing = self.marked_playback.observation(now)
            cue_expired = (playing.get("playback_turn"), playing.get("playback_phrase", 0)) != self.active_cue[:2]
        else:
            cue_expired = False
        if self.purpose != "request" and (cue_expired or (self.samples and now >= self.started + (len(self.samples)-1)/50)):
            self.report_motion(now, astuple(self.read_pose()))
            self.resume_attention()
        self.advance_cue(now)
        if self.pending_user_text is not None:
            if self.worker_state == "running":
                await self._read_user_text()
            else:
                self.pending_user_text = None
        if self.in_doubt:
            return
        if self.effect is None and self.hold_until:
            if self.active() and self.host.clock() < self.hold_until:
                return
            self.reset()
        if not self.active():
            if self.scope is not None:
                self.reset()
            scope = self.host.runtime.snapshot.scope
            if not self.ready() or not self.host.runtime.is_current(scope):
                return
            self.scope, self.issued = scope, self.host.clock()
            self.instruction = ATTEND if self.conversation else "Rest quietly."
        now = self.host.clock()
        if self.seeking_speaker(now):
            return
        if self.precise_request is not None:
            await self._requested_motion(now)
            return
        if self.streaming:
            await self._judge(now)
            return
        if self.stands_by:
            return
        if self.single_gesture:
            if self.samples:
                self.report_motion(now, astuple(self.read_pose()))
                if now >= self.started + len(self.samples) / 50:
                    self.resume_attention()
                return
            if now - self.issued >= 4:
                if self.movements:
                    reason = ("no fresh camera observation" if not self.frames or now - self.frames[-1][0] > self.max_camera_age
                              else "Gemma produced no movement before the deadline")
                    self.movements.reject(self.scope, self.single_gesture, reason, now, timed_out=True)
                self.resume_attention()
                return
        if not self.frames or now - self.frames[-1][0] > self.max_camera_age:
            return
        if self.effect is None and (getattr(self.host.motion, 'take', None) is not None
                                    or getattr(self.host.motion, 'embodied_gaze', lambda _: False)(now)):
            self.clear_plan()
            return
        effect, scope = self.effect, self.scope
        directive_token = self.directive_token
        if (self.visual_owned or (self.samples and self.last_plan_source == "hand_wave")) and self.visual_yields(now):
            self.clear_plan()
        elif self.visual_owned and self.reacquiring_upper_face(now):
            self.clear_plan()
        observation = self.observation(now)
        if (getattr(self.worker, "uses_social_gestures", False) and 0 <= now - self.joy_onset <= 1.
                and effect is None and observation["remaining"][0] <= .06
                and not self.visual_yields(now) and not self.mirroring_face_tilt()):
            observation["joy_onset"] = True
        observed_onset = self.room_onset
        if self.speech_performance is not None:
            self._continue_speech(observation, now)
            turn, phrase, phase = self.speech_performance
            current_turn = observation.get("playback_turn")
            if current_turn is not None and (
                current_turn != turn or observation.get("playback_phrase") != phrase
            ):
                self.clear_plan()
                observation.update(plan=self.plan, remaining=[0.0])
            elif phase == 3 and observation["remaining"][0] <= 0 and (
                current_turn is None or (self.speech_gestures == "playful" and not observation.get("playback_gesture_done"))
            ):
                self.speech_performance = None
            else:
                observation["celebration_phase"] = phase
        pending_performance = self.speech_performance
        if self.conversation:
            self.report_motion(now, observation["state"])
        state_version = self.state_version
        revision = self.playback_revision
        listening_turn = self.listening_turn.number
        self.pending_preview_end = now + observation.get("preview", 0.0)
        reading = None
        if (self.speech_gestures == "playful" and observation.get("playback_phrase") is not None
                and effect is None and directive_token is None and not self.active_cue and not self.pending_cue
                and (pending_performance is None or pending_performance[2] == 3)):
            reading = self.dialogue.reading_for(observation.get("playback_turn"), now)
        # An explicit reading owns its reply. A speculative sound bearing
        # during our own playback must not turn the robot away halfway
        # through it. A real cut resets the dialogue and cancels the path.
        if reading:
            action = self._reading_action(observation, reading)
        elif self.worker_state != "running":
            return
        else:
            asked = self.host.clock()
            action = await self._ask_worker(self.worker.predict(observation))
            self.inference_s.append(self.host.clock() - asked)
        if observation.get("joy_onset") and self.state_version == state_version:
            self.joy_onset = float("-inf")
        if observation.get("new_tracker_update") and scope == self.scope:
            self.last_tracker_sent = observation["tracker_update_at"]
            self.tracker_updates += 1
        listener_tone = (
            action.pop("listener_tone", None)
            if getattr(self.worker, "uses_listener_tone", False) and isinstance(action, dict)
            else None
        )
        room_impact = (
            action.pop("room_impact", False) is True
            if getattr(self.worker, "uses_room_impact", False) and isinstance(action, dict)
            else False
        )
        plan_source = ("request" if effect is not None else "room_sound" if room_impact
                       else "listener" if listener_tone else "autonomous")
        visual_stamp = (
            action.pop("visual_exposure", None)
            if getattr(self.worker, "uses_visual_interest", False) and isinstance(action, dict)
            else None
        )
        wave_stamp = action.pop("hand_wave_stamp", None) if isinstance(action, dict) else None
        offered_wave = action.pop("offered_hand_wave_stamp", wave_stamp) if isinstance(action, dict) else None
        wave_variant = action.pop("wave_variant", None) if isinstance(action, dict) else None
        wave_shape = action.pop("wave_shape", None) if isinstance(action, dict) else None
        wave_deferred = action.pop("wave_deferred_reason", None) if isinstance(action, dict) else None
        wave_receipt = None
        if offered_wave is not None or wave_variant in WAVE_VARIANTS or wave_deferred:
            wave_receipt = self.last_wave_decision = dict(
                stamp=offered_wave, owner=observation.get("wave_plan_owner"),
                remaining_s=round(observation["remaining"][0], 3), variant=wave_variant,
                shape=wave_shape, result="not_selected" if wave_stamp is None and wave_variant is None else "pending",
            )
        claimed_turn = (
            action.pop("playback_turn", None)
            if self.marked_playback is not None and isinstance(action, dict)
            else None
        )
        claimed_phrase = (
            action.pop("playback_phrase", None) if claimed_turn is not None else None
        )
        claimed_gesture = (
            action.pop("playback_gesture", "") if claimed_turn is not None else ""
        )
        burst = None
        yield_performance = False
        if getattr(self.worker, "uses_celebration", False) and isinstance(action, dict):
            burst = action.pop("celebration_phase", None)
            yield_performance = action.pop("celebration_yield", False)
        self.hud_decisions += int("hud_jpeg" in observation)
        if wave_stamp is not None:
            plan_source = "hand_wave"
        elif visual_stamp is not None:
            plan_source = "moving_object"
        elif claimed_turn is not None:
            plan_source = "own_speech"
        if wave_receipt and wave_receipt["result"] == "not_selected":
            wave_receipt["reason"] = wave_deferred or (plan_source if action.get("count") else "empty_proposal")
        self.decisions += 1

        def stale():
            """Why this answer no longer applies, or None."""
            if reading and (self.dialogue.reading != reading
                            or self.dialogue.reading_turn != observation["playback_turn"]):
                return "reading_changed"
            if observation.get("joy_onset") and self.room_onset > observed_onset:
                return "room_sound"
            if wave_stamp is not None and (
                type(wave_stamp) not in (int, float)
                or wave_stamp != observation["exposure"][-1]
                or not 0 <= self.host.clock() - wave_stamp <= .80
                or self.room_onset > observed_onset
                or self.visual_yields(self.host.clock())
                or self.mirroring_face_tilt()
            ):
                return "wave_expired"
            if self.active_cue and self.active_cue not in self.cue_receipts:
                audible = self.marked_playback.observation(self.host.clock())
                if (audible.get("playback_turn"), audible.get("playback_phrase", 0)) != self.active_cue[:2]:
                    return "phrase_passed"
            if listener_tone in ("warm", "downcast") and (
                listening_turn != self.listening_turn.number
                or self.listening_turn.pending_heading is not None
                or listener_tone in self.listening_turn.acknowledged
                or (self.marked_playback is not None
                    and self.marked_playback.observation(self.host.clock()).get("playback_turn"))
            ):
                return "speaker_changed"
            if visual_stamp is not None and (
                not self.frames
                or visual_stamp != self.frames[-1][0]
                or self.visual_yields(self.host.clock())
                or self.mirroring_face_tilt()
                or self.reacquiring_upper_face(self.host.clock())
            ):
                return "glance_expired"
            if pending_performance is not None:
                current = self.marked_playback.observation(self.host.clock())
                if current.get("playback_turn") is not None and (
                    current["playback_turn"], current.get("playback_phrase")
                ) != pending_performance[:2]:
                    return "phrase_passed"
            if claimed_turn is not None:
                current = self.marked_playback.observation(self.host.clock())
                if (self.speech_gestures == "playful" and self.active_cue is None
                        and (claimed_turn, claimed_phrase, "double-take") in self.cue_receipts):
                    return "gesture_done"
                if current.get("playback_gesture_done") and not observation.get("playback_gesture_done"):
                    return "gesture_done"
                claim = (claimed_turn, claimed_phrase)
                if (observation.get("playback_turn"), observation.get("playback_phrase")) != claim:
                    return "phrase_passed"
                if ((current.get("playback_turn"), current.get("playback_phrase")) != claim
                        and not self._finish_response(observation, current, claimed_gesture, now)):
                    return "phrase_passed"
            for reason, changed in (
                ("plan_replaced", pending_performance != self.speech_performance),
                ("demeanor_changed", state_version != self.state_version),
                ("playback_changed", revision != self.playback_revision),
                ("new_directive", directive_token is not self.directive_token or effect is not self.effect),
                ("revoked", scope != self.scope or not self.active()),
                ("too_late", self.host.clock() - now > 1.0),
            ):
                if changed:
                    return reason
            return None

        def speech_result(result, reason=None):
            if plan_source == "own_speech" and claimed_gesture:
                self.speech_decisions.append(dict(
                    t=self.host.clock(), gesture=claimed_gesture, phrase=claimed_phrase,
                    result=result, reason=reason,
                ))

        if reason := stale():
            speech_result("discarded", "stale")
            if wave_receipt and wave_receipt["result"] == "pending":
                wave_receipt["result"] = "stale"
            self._discard(reason)
            return
        # Gemma can propose an incidental turn while a spoken beat is
        # still playing. Let the beat finish. Cuts and new directives
        # already invalidate it and listener/room reactions keep priority.
        if (pending_performance is not None and pending_performance[2] == 3
                and self.speech_gestures == "playful" and plan_source == "autonomous"
                and burst is None and not yield_performance and self.active_cue is None
                and self.pending_cue is None and isinstance(action, dict) and action.get("count")
                and self.host.clock() < self.started + (len(self.samples) - 1) / 50):
            self._discard("beat_playing")
            return
        measured = self.read_pose()
        played = False
        aside = None
        try:
            if burst is not None and (
                type(burst) is not int
                or not action.get("count")
                or not (
                    (burst == 0 and claimed_turn is not None and claimed_gesture == "delivery-delight")
                    or (burst in (1, 2) and pending_performance is not None and burst == pending_performance[2])
                )
            ):
                raise ValueError("invalid celebration phase")
            commanded = self.host.motion.pose
            physical = getattr(self.host, "connection_mode", None) == "network"
            if self.single_gesture and self.conversation:
                decoded = await asyncio.to_thread(
                    decode_plan, action, measured, commanded, self.goal_type, writer_origin=physical,
                    fit_check=self._rehearsal())
                if reason := stale():
                    self._discard(reason)
                    return
            else:
                decoded = decode_plan(action, measured, commanded, self.goal_type, writer_origin=physical)
            free_speech = (
                self.speech_gestures == "playful" and self.conversation and not self.single_gesture
                and self.active_cue is None and self.pending_cue is None and effect is None
                and pending_performance is None and burst is None and not yield_performance
                and wave_receipt is None and not listener_tone and not room_impact
                and observation["remaining"][0] <= .06
            )
            ears_free = getattr(self.host.motion, "speech_antennas_available", None)
            accompany = bool(free_speech and ears_free and ears_free(self.host.clock()))
            directed = bool(
                (reading or getattr(self.worker, "speech_director", None))
                and claimed_turn is not None and claimed_gesture in ACCENTS
            )
            if directed and (not accompany or self.spoken_hold or directive_token is not None
                             or (self.last_room_voice is not None and now - self.last_room_voice[1] < .32)):
                speech_result("discarded", "busy")
                self._discard("body_busy")
                return
            if (accompany and not reading and decoded is None and plan_source == "autonomous"
                    and getattr(self.worker, "uses_celebration", False)
                    and not getattr(self.worker, "chooses_narration", False)
                    and not self.spoken_hold and directive_token is None
                    and (self.last_room_voice is None or now - self.last_room_voice[1] >= .32)):
                from loopy.motion.speech_motion import narration, narration_plan

                aside = narration(observation)
                if aside:
                    claimed_turn = observation["playback_turn"]
                    claimed_phrase = observation["playback_phrase"]
                    claimed_gesture = aside
                    plan_source = "own_speech"
                    if (claimed_turn, claimed_phrase, aside) not in self.cue_receipts and not stale():
                        packet = narration_plan(aside, commanded)
                        if packet is not None:
                            decoded = decode_plan(packet, measured, commanded, self.goal_type, writer_origin=True)
            if decoded is not None and self.conversation and not self.single_gesture:
                # The clearance table already includes measured sag and backlash for each command.
                check = self._rehearsal()
                automatic = free_speech and plan_source == "own_speech" and claimed_phrase is not None and not aside
                if automatic or aside:
                    from loopy.motion.speech_motion import cache_rehearsal_boxes
                    cache_rehearsal_boxes(check)
                decoded, played = await asyncio.to_thread(
                    checked_performance, decoded, measured, commanded, check,
                    claimed_gesture if automatic else None, accompany,
                )
                ears_taken = (accompany and (aside or directed or (played and claimed_gesture == "nod"))
                              and not ears_free(self.host.clock()))
                if reason := stale() or ("body_busy" if ears_taken else None):
                    speech_result("discarded", "superseded")
                    if wave_receipt and wave_receipt["result"] == "pending":
                        wave_receipt["result"] = "stale"
                    self._discard(reason)
                    return
        except ValueError as exc:
            if reason := stale():
                speech_result("discarded", "stale")
                if wave_receipt and wave_receipt["result"] == "pending":
                    wave_receipt["result"] = "stale"
                self._discard(reason)
                return
            if wave_receipt and wave_receipt["result"] == "pending":
                wave_receipt.update(result="rejected", reason=str(exc))
            self.mark_directive_evaluated(directive_token)
            self.rejected += 1
            self.last_rejection = str(exc)
            self.last_rejected_source = plan_source
            speech_result("rejected", str(exc))
            if self.movements and effect is not None and self.reported_rejection is not directive_token:
                self.reported_rejection = directive_token
                self.movements.reject(scope, self.single_gesture or claimed_gesture or plan_source, str(exc), self.host.clock())
            if self.single_gesture:
                self.resume_attention()
            if pending_performance is not None and (burst is not None or yield_performance):
                self.clear_plan()
            return
        self.mark_directive_evaluated(directive_token)
        if yield_performance and pending_performance is not None:
            self.clear_plan()
        if decoded is not None:
            if (plan_source == "autonomous" and self.instruction == ATTEND and self.active_cue is None
                    and self._competes_with_face(decoded[0], self.host.clock())):
                self._discard("following_face")
                return
            cue = self.active_cue
            if claimed_turn is not None:
                cue = (claimed_turn, claimed_phrase or 0, claimed_gesture)
            if cue is not None:
                if cue in self.cue_receipts and not (burst is not None and burst > 0):
                    speech_result("discarded", "duplicate")
                    if wave_receipt and wave_receipt["result"] == "pending":
                        wave_receipt["result"] = "duplicate"
                    return
                self.cue_receipts.setdefault(cue, False)
                if len(self.cue_receipts) > 32:
                    self.cue_receipts.popitem(last=False)
                origin = np.asarray(astuple(measured))
                deltas = np.array([astuple(sample) for sample in decoded[0]]) - origin
                excursion = deltas[np.abs(deltas).argmax(axis=0), np.arange(len(origin))]
                self.measuring_cue = (cue, origin, excursion)
                if self.active_cue is not None:
                    self.marked_playback.mark(*cue)
            else:
                self.measuring_cue = None
            if burst is not None:
                self.celebration_bursts[burst] += 1
            if burst == 0:
                self.speech_performance = (claimed_turn, claimed_phrase, 1)
            elif burst is not None:
                self.speech_performance = (*pending_performance[:2], burst + 1)
            elif (
                claimed_turn is not None
                and claimed_phrase is not None
                and claimed_gesture
                and getattr(self.worker, "uses_celebration", False)
            ):
                # Single-burst speech gestures keep the owning phrase so a playback
                # cut or a new speaker can interrupt the admitted movement.
                self.speech_performance = (claimed_turn, claimed_phrase, 3)
            else:
                self.speech_performance = None
            self.listener_tone = listener_tone if listener_tone in ("warm", "downcast") else None
            if self.listener_tone:
                self.last_listener_tone = self.host.clock()
                self.listening_turn.acknowledged.add(self.listener_tone)
            self.room_impact_owned = room_impact
            if room_impact:
                self.room_responses += 1
                if "room_onset_age" in observation:
                    self.handled_onset = observed_onset
            self.last_plan_source = plan_source
            if wave_variant in WAVE_VARIANTS:
                self.recent_wave_variants.append(wave_variant)
            if wave_receipt and wave_receipt["result"] == "pending":
                wave_receipt["result"] = "admitted"
            self.visual_owned = visual_stamp is not None
            self.samples, self.plan = decoded
            self.playful_admissions += int(played)
            speech_result("admitted")
            moving = np.any(self.plan["axes"], axis=0)
            self.ear_plan = all(axis in ("right_antenna_deg", "left_antenna_deg")
                                for axis, used in zip(self.goal_type.axes, moving, strict=True) if used)
            if aside:
                self.narration_beats += 1
                self.last_narration = aside
            if claimed_turn is not None and aside != "quotation":
                self.marked_playback.mark(
                    claimed_turn, claimed_phrase or 0,
                    "delivery-disappointment" if aside == "double-take" else claimed_gesture
                )
            self.started = self.host.clock()
            self.describe_plan(commanded, gesture=self.single_gesture or claimed_gesture or (cue[2] if cue else None))
            self.admitted += 1
        else:
            if wave_receipt and wave_receipt["result"] == "pending":
                wave_receipt.update(result="not_selected", reason="empty_proposal")
            self.continued += 1
        if effect is not None:
            self.last_directive_decision = dict(
                instruction=observation["instruction"],
                elapsed_s=round(now - self.issued, 2),
                measured_roll_deg=round(measured.roll, 2),
                measured_yaw_deg=round(measured.yaw, 2),
                waypoints=action["count"],
                proposed=[
                    {
                        axis: round(
                            float(action["target"][i][j] * self.goal_type.limits[axis]),
                            2,
                        )
                        for j, axis in enumerate(self.goal_type.axes)
                        if action["axes"][i][j]
                    }
                    for i in range(action["count"])
                ],
                admitted_roll_deg=round(self.samples[-1].roll, 2)
                if self.samples
                else None,
                admitted_yaw_deg=round(self.samples[-1].yaw, 2)
                if self.samples
                else None,
            )

    async def _judge(self, now):
        """Ask a checkpoint that answers in reactions. The stream refuses one that a stop has overtaken."""
        if (not getattr(self.worker, "uses_reactions", False) or self.worker_state != "running"
                or self.stream.run is not None or not self.frames or now - self.frames[-1][0] > self.max_camera_age):
            return
        epoch, scope, directive, seen = self.stream.stream.epoch, self.scope, self.directive_token, self.frames[-1][0]
        tracks = {ident: (now - seen, yaw, pitch) for ident, (seen, yaw, pitch) in self.stream.people.tracks.items()}
        reply = await self._ask_worker(self.worker.predict(dict(self.observation(now), tracks=tracks)))
        answered = self.host.clock()
        self.inference_s.append(answered - now)
        self.decisions += 1
        if scope != self.scope or directive is not self.directive_token:
            self._discard("new_directive")
            return
        if answered - now > 1. or answered - seen > self.max_camera_age:  # newer pictures do not make this answer newer
            self._discard("too_late")
            return
        self.mark_directive_evaluated(directive)
        if self.stream.react(answered, read_reaction(reply.get("reaction")), epoch=epoch):
            self.admitted += 1
        else:
            self.continued += 1

    def _worker_lost(self, reason):
        """Give up only what Gemma was doing. Named movements, holds and face following go on."""
        now = self.host.clock()
        if now - self.worker_ready_at > 600:
            self.worker_restarts = 0
        self.worker_fault, self.worker_state = reason, "restarting"
        LOG.error("Gemma stopped (%s). Named movements, holds and face following continue.", reason)
        self.pending_cue = self.pending_user_text = None
        if self.stream is not None:
            self.stream.lose_model(now, "the model stopped")
        if self.precise_request is None and not self.performing:
            if self.movements:
                self.movements.fail(f"Gemma stopped ({reason})", now)
                if self.effect and not self.samples and self.hold_until <= now:
                    self.movements.reject(self.scope, self.single_gesture or "body request", "Gemma stopped", now)
            if self.hold_until > now:
                self.clear_plan()
            else:
                self.resume_attention()
        self._restarting = asyncio.create_task(self._restart_worker())

    async def _restart_worker(self):
        while self.worker_restarts < len(RESTART_DELAYS):
            delay = RESTART_DELAYS[self.worker_restarts]
            self.worker_restarts += 1
            try:
                await self.worker.close()
                await asyncio.sleep(delay)
                await self.worker.start()
            except Exception as exc:
                self.worker_fault = type(exc).__name__
                LOG.warning("Gemma restart %d of %d failed (%s)", self.worker_restarts, len(RESTART_DELAYS),
                            self.worker_fault)
            else:
                self.worker_state, self.worker_ready_at = "running", self.host.clock()
                LOG.info("Gemma is back after restart %d", self.worker_restarts)
                self.decision_requested.set()
                return
        self.worker_state = "failed"
        LOG.error("Gemma stays off until the app restarts. Named movements, holds and face following continue.")
        await self.worker.close()

    def _decision_failed(self, exc):
        """A fault in our own code costs one decision, never the app or the rest of the session."""
        where = traceback.extract_tb(exc.__traceback__)[-1]
        fault = f"{type(exc).__name__} at {Path(where.filename).name}:{where.lineno}"
        self.decision_faults += 1
        if fault != self.last_decision_fault or self.decision_faults % 100 == 0:
            LOG.error("Body decision failed (%s), %d so far", fault, self.decision_faults)
        self.last_decision_fault = fault
        now = self.host.clock()
        if self.performing:
            return
        if self.effect and self.movements and not self.samples and self.scope is not None:
            self.movements.reject(self.scope, self.single_gesture or "body request", "the body decision failed", now)
        if self.hold_until > now:
            self.clear_plan()
        else:
            self.reset()

    async def run(self):
        try:
            while True:
                self.decision_requested.clear()
                start = self.host.clock()
                self._decision = asyncio.create_task(self.decide())
                try:
                    await self._decision
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling():
                        raise
                    self._discard("preempted")
                    continue
                except TimeoutError:
                    # Preserve direct control and face following during a slow
                    # inference. Expired observations are never replayed.
                    self.worker_timeouts += 1
                    if self.effect and self.movements and not self.samples and not self.performing:
                        self.movements.reject(self.scope, self.single_gesture or "body request",
                                              "Gemma inference timed out", self.host.clock(), timed_out=True)
                    if self.single_gesture:
                        self.resume_attention()
                    if self.stream is not None:
                        self.stream.lose_model(self.host.clock(), "the model gave no answer in time")
                    self.pending_user_text = None
                    LOG.warning("Body inference timed out. Dropping stale observation.")
                except Exception as exc:
                    if not self.fixes:
                        raise
                    if isinstance(exc, WorkerFailed):
                        self._worker_lost(str(exc))
                    else:
                        self._decision_failed(exc)
                finally:
                    self._decision = None
                remaining = 0.25 - (self.host.clock() - start)
                if remaining <= 0:
                    await asyncio.sleep(0)
                else:
                    try:
                        await asyncio.wait_for(self.decision_requested.wait(), remaining)
                    except TimeoutError:
                        pass
        except (OSError, RuntimeError, TimeoutError, ValueError, EOFError) as exc:
            self.error = type(exc).__name__
            if self.movements:
                self.movements.fail(f"Gemma stopped ({self.error})", self.host.clock())
            LOG.error("Gemma body policy stopped (%s)", self.error)
            await self.worker.close()
            self.reset()
            # Keep Live conversation available; no more proposals after a broken pipe.
            await asyncio.Future()
        finally:
            if self._restarting is not None:
                self._restarting.cancel()
                await asyncio.gather(self._restarting, return_exceptions=True)

    def _inference_ms(self):
        if not self.inference_s:
            return None
        p50, p95 = np.percentile(self.inference_s, (50, 95)) * 1000
        return dict(p50=round(float(p50)), p95=round(float(p95)), count=len(self.inference_s))

    def status(self):
        wave_reader = getattr(self.worker, "wave_reader", None)
        cues, affect, _ = self.conversational_state(self.host.clock())
        return dict(
            mode="gemma",
            **({} if self.stream is None else {"stream": self.stream.status(self.host.clock())}),
            **({} if self.lookout is None else {"lookout": self.lookout.status()}),
            speech_gestures=self.speech_gestures,
            speech_director=bool(getattr(self.worker, "speech_director", None)),
            playful_admissions=self.playful_admissions,
            speech_decisions=list(self.speech_decisions),
            speech_continuations=self.speech_continuations,
            narration_beats=self.narration_beats,
            last_narration=self.last_narration,
            camera_fps=self.camera_fps,
            camera_lag_s=round(self.camera_lag.value, 3) if self.camera_lag else 0.,
            camera_lag_r2=round(self.camera_lag.fit_r2, 2) if self.camera_lag else None,
            unsteady_views=self.unsteady_views,
            hud_enabled=self.hud,
            visual_camera_calibrated=self.visual_camera is not None,
            hud_decisions=self.hud_decisions,
            discarded_worker_replies=getattr(self.worker, "discarded_replies", 0),
            worker=dict(state=self.worker_state, restarts=self.worker_restarts, last_fault=self.worker_fault),
            worker_timeouts=self.worker_timeouts,
            inference_ms=self._inference_ms(),
            decision_faults=self.decision_faults,
            last_decision_fault=self.last_decision_fault,
            active=self.active(),
            instruction=self.instruction,
            affect=self.affect,
            dialogue=dict(cues=[c.describe() for c in cues], affect=affect, decisions=self.dialogue_decisions),
            modes=dict(zip(BODY_MODES, self.modes, strict=True)),
            decisions=self.decisions,
            admitted_plans=self.admitted,
            last_plan_source=self.last_plan_source,
            last_movement=dict(self.last_movement) if self.last_movement else None,
            last_wave_decision=self.last_wave_decision,
            recent_wave_variants=list(self.recent_wave_variants),
            room_onsets=self.room_onsets,
            room_sound_plans=self.room_responses,
            tracker_updates=self.tracker_updates,
            continue_decisions=self.continued,
            discarded=self.discarded,
            discard_reasons=dict(self.discard_reasons),
            rejected=self.rejected,
            last_rejection=getattr(self, "last_rejection", None),
            last_rejected_source=self.last_rejected_source,
            last_directive_decision=self.last_directive_decision,
            **({"hand_wave": wave_reader.status()} if wave_reader is not None else {}),
            **({"last_spoken_control": self.last_spoken_control} if getattr(self.worker, "uses_spoken_control", False) else {}),
            fault=self.error or (self.worker_fault if self.worker_state != "running" else None),
            **({"speech_celebration_bursts": list(self.celebration_bursts)}
               if getattr(self.worker, "uses_celebration", False) else {}),
        )
