"""Immutable intents in; one 50 Hz motor writer out. Angles here are degrees."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import deque
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial.transform import Rotation

from loopy.motion.assist import (
    BODY_LAG_S,
    GAZE_YAW_MAX,
    REL_MAX,
    BodyAssist,
    assisted_reach_clamp,
    assisted_reachable,
    gaze_reach,
    turn_margin,
)
from loopy.motion.body import Body, BodyState, Pose, glide, glide_seconds
from loopy.motion.expression import (
    CLAMP,
    FIELDS,
    GESTURES,
    HEAD_FIELDS,
    POSES,
    SLEW,
    Expression,
    Offsets,
    ant,
    persona_allowed,
)
from loopy.motion.gentle import PACE, calm
from loopy.motion.movement_events import Movement, MovementEvents
from loopy.motion.reach import (
    CLEARANCE_MM,
    WriterCheck,
    escape_shell,
    hold_toward_shell,
    pose_clamp,
    reach_clamp,
    reachable,
    tilt_apex,
)
from loopy.motion.view import (
    OPTICAL_TO_HEAD,
    SequencePlan,
    ViewPlan,
    camera_delta,
    plan_sequence,
    plan_view,
)
from loopy.motion.view import blend as view_blend
from loopy.motion.view import duration as view_duration
from loopy.motion.view import ease as view_ease
from loopy.perception.attention import (
    Attention,
    Candidate,
    Face,
    FaceDetector,
    GazeFollower,
    Observation,
    Visibility,
)
from loopy.runtime.runtime import Effect, Source

try:
    from loopy.motion.moves import DANCES, MOVE_PALETTE, MoveSpec, MoveTake, pick_move
except Exception:  # pragma: no cover - palette import is local
    DANCES = ()
    MOVE_PALETTE = {}
    MoveSpec = None
    MoveTake = None
    pick_move = None


@dataclass(frozen=True, slots=True)
class RecordedRequest:
    # Loaded library data is a static reference; no playback clock exists yet.
    move: object
    spec: MoveSpec
    expressiveness: float


@dataclass(frozen=True, slots=True)
class Intent:
    action: str
    value: float = 0.0
    created: float = 0.0
    ttl: float = 3.0
    effect: Effect | None = None
    expression: bool = False
    recorded: RecordedRequest | None = None
    pitch: float = 0.0  # absolute gaze pitch for look_at; value carries yaw
    view: ViewPlan | SequencePlan | None = None


ACTIONS = (
    "nod",
    "shake",
    "antennas",
    "look_left",
    "look_right",
    "look_up",
    "look_down",
    "center",
    "track_face",
    "stop",
)


def approach(current: float, target: float, step: float) -> float:
    return current + max(-step, min(step, target - current))


def antenna_step(current: float, velocity: float, goal: float, dt: float, field: str) -> float:
    """Accelerate into a sweep and leave enough travel to brake at the endpoint."""
    if dt <= 0:
        return current
    # Restart after a missed tick from rest. Catching up to a gesture's
    # wall clock by two steps at once makes the first visible step snap.
    if dt >= .04:
        velocity, dt = 0., .02
    # A full-speed reversal now takes about 200 ms. Keep the top speed for
    # longer sweeps. Include this tick and each remaining whole braking step
    # so a fractional last frame doesn't force an abrupt stop at the clamp.
    acceleration = 2400.
    change = acceleration * dt
    distance = goal - current
    steps = max(1, math.ceil((math.sqrt(1 + 8 * abs(distance) / (change * dt)) - 1) / 2))
    braking_speed = abs(distance) / (steps * dt) + change * (steps - 1) / 2
    desired = math.copysign(min(braking_speed, SLEW[field]), distance)
    speed = approach(velocity, desired, change)
    step = min(SLEW[field], max(-SLEW[field], speed)) * dt
    return min(CLAMP[field], max(-CLAMP[field], current + step))


def offsets_to_pose(off: Offsets) -> Pose:
    return Pose(*(getattr(off, f) for f in FIELDS))


_SHELL_KEYS = ("roll", "pitch", "yaw", "body", "x", "y", "z")
# Lifecycle phases that put the head in the shell on purpose: the tuck's final seating and
# the rest. Every other command, wake and sleep included, keeps the head off the rim.
SEATING_PHASES = frozenset({"tuck", "asleep"})
LOG = logging.getLogger("reachy.motion")
# With ``Motion.halfway``: a step is worked out within LEAD_S as a rule, so what it makes can go out on time that long after
# its moment, the pose halfway first and the step itself 10 ms later. Two targets are never closer than GAP_S.
STEP_S, LEAD_S, GAP_S = .02, .005, .005
NEAR_HOME, TORSO_S = 20., .26  # degrees: a torso turned farther than this comes home before she lies down. And how late it is behind its orders
SET_OFF_S = .6  # a routine that stood still for a stop that was none takes so long to get going again


def head_error_deg(commanded: Pose, head: dict) -> float:
    """Geodesic rotation error in degrees between commanded and measured head."""
    cmd = Rotation.from_euler(
        "xyz", [commanded.roll, commanded.pitch, commanded.yaw], degrees=True
    )
    meas = Rotation.from_euler(
        "xyz",
        [
            math.degrees(head["roll"]),
            math.degrees(head["pitch"]),
            math.degrees(head["yaw"]),
        ],
        degrees=True,
    )
    return float(np.degrees(np.abs((cmd.inv() * meas).magnitude())))


# Health watch: how far the measured head may sit from its command before a read
# counts as a miss (loopy_app.health_watch). 15 deg covers the ~7 deg yaw backlash
# and ~6 deg pitch sag at rest; 0.08 s of the head's own speed covers telemetry lag.
# The physical body lags its command by about 0.2 s (up to 9.8 deg at 40 deg/s in the
# motion auditions), and a head held in the world frame shows that lag as head error,
# so body turns (takes and the body assist) add 0.3 s of the body's speed. The speeds
# are held for a moment after they drop, because the body is still catching up.
TRACKING_BASE_DEG = 15.0
TRACKING_HEAD_S = 0.08
TRACKING_BODY_S = 0.3
BODY_SPEED_HOLD_S = 0.6


class Motion:
    # Only handoffs use these deceleration limits. Do not filter or stretch a
    # gesture after it has started. Angles are deg/s²; translations are m/s².
    BRAKE = {f: 60.0 if f in ("roll", "pitch", "yaw", "body") else .08
             for f in (*HEAD_FIELDS, "body")}
    # An admitted embodied (ER) look owns gaze for its ttl; the head then stays
    # still this long, for a quiet camera frame, before face tracking resumes.
    # Keep it under the 1 s margin loopy_er adds to the effect's lifetime.
    EMBODIED_SETTLE_S = 0.5
    # An embodied object track follows a local tracker's target through the
    # face-tracking path. It may hold the gaze longer than a one-shot look;
    # its owner ends it early when the object is lost or out of reach.
    TRACK_TTL_S = (1.0, 30.0)
    glides = True  # to bed in one movement, with the stream. False is by way of upright, as without it

    def __init__(
        self,
        initial: Pose | None = None,
        *,
        enabled=True,
        track=True,
        expressiveness=1.0,
        sway=False,
        clips_under_speech=False,
        force_state=None,
        libraries=None,
        body_assist=False,
        reach_model=None,
        halfway=False,
    ):
        self.enabled = enabled
        self.tracking = track
        self.intents: asyncio.Queue[Intent] = asyncio.Queue(maxsize=8)
        self.face: Face | None = None
        self.observation: Observation | None = None
        self.attention = Attention()
        self.gaze_follower = GazeFollower()
        self.search_requests = 0
        self.pose = initial or Pose()
        self.vel = Pose()
        self.omega_held = 0.0
        self.omega_until = 0.0
        self.body_speed_held = 0.0
        self.body_speed_until = 0.0
        # Set while the head starts a move already too close to the shell (a re-seed after an
        # outage, a hold released by wake or sleep): only moves that widen the gap are taken.
        self.unclear_start: dict | None = None
        self.unclear_starts = 0
        self.tracking_relief: Pose | None = None
        self.active: Intent | None = None
        self.energy = 0.0
        self.energy_at = 0.0
        self.parking = False
        self.paused = False
        self.ticks = 0
        self.stalls = None  # counts the orders that go out late, see motion/stalls.py
        self.settle_until = 0.0
        self.now = time.monotonic()
        self.libraries = libraries or {}
        self.take = None
        self._take_origin: tuple[MoveTake, Offsets] | None = None
        self.last_take_at = -1e9
        self._applied = None
        self.expression = Expression(
            expressiveness=expressiveness,
            sway=sway,
            clips_under_speech=clips_under_speech,
            force_state=force_state,
        )
        self.expression.tracking = track
        self.expression.current_pose = Offsets(*(getattr(self.pose, f) for f in FIELDS))
        # Body-yaw gaze assist (reachy_assist), off by default. It adds a body offset
        # in this writer only; everything upstream sees the authored body.
        self.body_assist = bool(body_assist)
        # The shell check: the worst-case table, or the refined model's servo model of this
        # writer's own commands (reachy_reach.use_model / --reach-model; default the active one).
        self.reach = WriterCheck(reach_model)
        self.assist = BodyAssist()
        self._body_history: deque[tuple[float, float]] = deque(maxlen=64)  # (t, commanded body), S4
        # The last commands, whoever made them: (when, pose in FIELDS order). What stops the body or takes it over goes by this.
        self.written: deque[tuple[float, tuple]] = deque(maxlen=32)
        # Whether the pose between two steps goes out as well (``run``), and the pose that is going out or went out last. None
        # when the robot need not have it any more.
        self.halfway = halfway
        self.sent: Pose | None = None
        self._lagged_body: float | None = None  # the body as commanded BODY_LAG_S ago, while it differs
        if self.body_assist:
            self.expression.yaw_limit = GAZE_YAW_MAX
        self.body = Body()
        self.body_policy = None
        self.movements = MovementEvents()
        self._take_movement = self._movement_frame = None
        self.puppy_tilt = None
        self.idle_motion = None
        self.face_pursuit = None
        self.face_yaw_feedback = None
        self.face_movement = None
        self.mirror_session = None
        self.effect_permitted = None
        self._effects: dict[str, tuple[Effect, object]] = {}
        self.performance_listener = None
        self.target_listener = None
        self.generating = None
        self.gesture_listener = None
        self._finished_gesture = None
        self._started_effects = {}
        self._local_tracking = track
        self._braking = False
        self._pending_head: Intent | None = None
        self._waited = None  # when a record last stood still because somebody may have said stop, and how far from its way the body rested
        self._embodied_gaze: tuple[Effect, float] | None = None
        # Object track: latest absolute target from the local tracker, pursued
        # by its own bounded follower while the embodied lease holds.
        self.object_follower = GazeFollower()
        self._track_target: Face | None = None
        self._tracking_object = False
        self._view_plan = None
        self._view_effect = None
        self._view_started = None
        self._view_hold = None
        self.view_listener = None
        self._view_correction_pending = None
        self._view_tail = ()
        self._view_completed = 0
        self.view_optical = OPTICAL_TO_HEAD.copy()
        self.hat = None  # a ``perception.hat.Hat`` that she may be wearing. With it on nothing is fast or deep, and she does not lie down
        self.hat_held = self.waits_for_hat = False  # whether she keeps still for it, and whether she is to lie down once it is off

    def view_status(self):
        return {'held': self._view_hold is not None,
                'moving': self._view_effect is not None,
                'queued_moves_remaining': len(self._view_tail) + int(self._view_effect is not None),
                'target': None if self._view_hold is None else {
                    'horizontal': -self._view_hold.yaw, 'vertical': -self._view_hold.pitch,
                    'torso': -self._view_hold.body, 'reference': 'absolute_base_degrees_right_up_positive'},
                'emotion': self.expression.mood.emotion.summary() if self.expression.mood.emotion else None,
                'last_move': getattr(self, '_view_result', None)}

    def reset_view(self):
        self._view_plan = self._view_effect = self._view_started = self._view_hold = None
        self._view_result = None
        self._view_correction_pending = None
        self._view_tail = ()
        self._view_completed = 0
        self.expression.view_held = False
        self.expression.mood.emotion = None
        self.expression.mood.set('none', 0.)

    def move_view(self, horizontal, vertical, effect, *, prepared=None):
        if not self.enabled or self.body.state != BodyState.AWAKE:
            raise ValueError('Body unavailable')
        plan = prepared if prepared is not None else plan_view(self.pose, horizontal, vertical, self.reach.goal_clear, self.view_optical)
        return self._enqueue_view(plan, effect, 'move_view')

    def queue_moves(self, moves, effect, *, prepared=None):
        if not self.enabled or self.body.state != BodyState.AWAKE:
            raise ValueError('Body unavailable')
        plan = prepared if prepared is not None else plan_sequence(
            self.pose, moves, self.reach.goal_clear, self.view_optical, writer_check=self.reach)
        return self._enqueue_view(plan, effect, 'queue_moves')

    def _enqueue_view(self, plan, effect, action):
        if self.intents.full():
            raise ValueError('Motion queue full')
        # Latest intentional view supersedes pending head work, never replays a delta.
        if self.body_policy is not None:
            self.body_policy.reset()
        self._cancel_view_move()
        self.clear()
        self.intents.put_nowait(Intent(action, created=self.now, ttl=30., effect=effect, view=plan))
        result = plan.result()
        self._view_result = result
        return result

    def _cancel_view_move(self):
        self._view_tail = ()
        if self._view_effect is not None:
            self._view_effect = None
            self._view_hold = self.pose
            self._view_started = None
            self._start_brake()

    def _view_sample(self, now):
        if self._view_started is None:
            self._view_hold = self.pose if self._braking else self._view_hold
            return self._view_hold
        u = (now-self._view_started)/view_duration(self._view_plan.origin, self._view_hold)
        target = view_blend(self._view_plan.origin, self._view_hold, view_ease(u))
        return target

    def at_rest(self) -> bool:
        """The last command moved neither the head nor the torso noticeably."""
        v = self.vel
        return max(abs(v.roll), abs(v.pitch), abs(v.yaw), abs(v.body), *(1000 * abs(m) for m in (v.x, v.y, v.z))) < 1.

    def _mind_the_hat(self, now):
        """Hands at her hat, or a sleep that waits for it to come off, end whatever goes on. And once it is off, she lies down if that was asked for."""
        still = self.hat.still(now)
        if still and not self.hat_held and self.body.state == BodyState.AWAKE and self.body_policy is not None:
            self.body_policy.rest("she waits for her hat to come off" if self.hat.waited_for else "somebody's hands are at her hat")
        self.hat_held = still
        if self.body.state == BodyState.WINDING_DOWN and self.hat.keeps_her_up(now):  # somebody puts it on her as she lies down
            self.hold_body()
            self.waits_for_hat = True
        if self.waits_for_hat and self.enabled and not self.hat.keeps_her_up(now):
            self.waits_for_hat = False
            self.wind_down()

    def _permits(self, effect: Effect | None) -> bool:
        return self.effect_permitted(effect) if self.effect_permitted else effect is None

    def _authored_pose(self) -> Pose:
        """The last command without the body assist's offset: what composition, takes
        and brakes work from. The same as ``pose`` with the assist off or at home."""
        return replace(self.pose, body=self.pose.body - self.assist.offset)

    def _authored_offsets(self) -> Offsets:
        pose = self._authored_pose()
        return Offsets(*(getattr(pose, f) for f in FIELDS))

    def gaze_reachable(self, yaw: float, pitch: float) -> bool:
        """A gaze target this writer can face: at the current body, or anywhere the
        body assist can turn to when it is on."""
        if self.body_assist or self.body_policy is not None:
            return assisted_reachable(yaw, pitch)
        return reachable(yaw, pitch, self.pose.body)

    def embodied_gaze(self, now: float | None = None) -> bool:
        """True while an admitted EMBODIED look leases gaze; face tracking waits.

        Bounded by its effect: revocation (PRIMARY preemption, ER cancel),
        expiry, interrupt, sleep and fault end the lease at once.
        """
        lease = self._embodied_gaze
        if lease is not None and (self.now if now is None else now) < lease[1] and self._permits(lease[0]):
            return True
        self._embodied_gaze = None
        if self._tracking_object:
            self._tracking_object = False
            self._track_target = None
            held = self._effects.get("gaze")
            if lease is not None and held is not None and held[0].id == lease[0].id:
                # A finished track leaves nothing held: tracking returns to its
                # local setting, exactly as when the channel's effect expires.
                del self._effects["gaze"]
                self.tracking = self._local_tracking
                self.expression.tracking = self.tracking
        return False

    @property
    def tracking_object(self) -> bool:
        """True while an admitted embodied object track owns the gaze."""
        return self._tracking_object and self.embodied_gaze()

    def speech_antennas_available(self, now):
        """Can an automatic head gesture include an antenna accent?"""
        lease = self._effects.get("antennas")
        return (self.take is None and now >= self.expression.antenna_until
                and (lease is None or not self._permits(lease[0])))

    def _can_start(self, effect, action=None):
        if not self._permits(effect):
            return False
        if self._view_hold is not None and action != 'antennas' and (effect is None or effect.source != Source.PRIMARY):
            return False
        if effect is None:
            return True
        if effect.start_before is not None and self.now >= effect.start_before:
            return False
        if effect.source == Source.PRIMARY:
            return True
        if self.hat is not None and self.hat.still(self.now):
            return False
        if self.body_policy is not None and self.body_policy.request_owns_body():
            return False
        if not self.intents.empty():
            return False
        # An embodied look answers the person who just spoke; only local
        # accompaniment yields to listening.
        if (effect.source == Source.LOCAL_BEHAVIOR and action != "antennas"
                and self.expression.env.is_listening(self.now) and not self.expression.streaming_behavior):
            return False
        # A local request never replaces another live effect. Head-only work
        # may coexist with an independently leased antenna channel.
        for channel, (owner, token) in self._effects.items():
            if owner.id == effect.id or not self._permits(owner):
                continue
            if token != self._channel_owner(channel):
                continue
            if action == "antennas" and channel == "gaze":
                continue
            return False
        pending = self._pending_head
        return pending is None or pending.effect == effect or not self._permits(pending.effect)

    @staticmethod
    def _source(effect):
        return "local" if effect is not None and effect.source == Source.LOCAL_BEHAVIOR else "tool"

    def _emitted(self, effect):
        if effect is not None:
            self._started_effects[effect.id] = effect
        if self.performance_listener is not None and effect is not None:
            self.performance_listener(effect, self.now)

    def revoke_outputs(self, *, interrupted_scope=None):
        """Forget semantic actions; local gaze/mood remain owned by this writer."""
        if self.body_policy is not None:
            self.body_policy.reset(interrupted_scope=interrupted_scope)
        self._cancel_view_move()
        self.clear()
        self.active = None
        self.take = None
        self._take_origin = None
        self._applied = None
        self._effects.clear()
        self._started_effects.clear()
        self.paused = False
        self.tracking = self._local_tracking
        self.expression.tracking = self.tracking
        self.expression.revoke_output(self.now)
        self.expression.hold_head()
        self._pending_head = None
        self._embodied_gaze = None
        self._tracking_object = False
        self._track_target = None
        # The stream stops the body itself, whoever moved it: sooner, and checked against the shell.
        self._braking = (self.body.state == BodyState.AWAKE and not self.expression.head_is_still
                         and not getattr(self.body_policy, "stops_itself", False))
        if self.body.state != BodyState.AWAKE:
            self.expression.release_look(self.now, return_to=False)

    def _claim(self, channel: str, effect: Effect | None):
        # Admission replaces only a conflicting channel. Ordinary nod/look/pose
        # requests never flush prosody or revoke the conversational generation.
        if effect is not None:
            self._effects[channel] = (effect, self._channel_owner(channel))

    def revoke_invalid_effects(self):
        """Synchronous revocation before the next tick; never writes hardware."""
        if self.body_policy is not None and self.body_policy.effect is not None and not self.body_policy.active():
            self.body_policy.reset()
        if self._view_effect is not None and not self._permits(self._view_effect):
            self._cancel_view_move()
        retained = []
        while not self.intents.empty():
            item = self.intents.get_nowait()
            if self._permits(item.effect):
                retained.append(item)
        for item in retained:
            self.intents.put_nowait(item)
        self._started_effects = {k: e for k, e in self._started_effects.items() if self._permits(e)}
        self._expire_channels()
        if self._pending_head is not None and not self._permits(self._pending_head.effect):
            self._pending_head = None
        if self.active is not None and not self._permits(self.active.effect):
            self.active = self._applied = None

    def _channel_owner(self, channel):
        expr = self.expression
        if channel == "base":
            return (self.take, expr.player._target, expr.player._started)
        if channel == "beat":
            return expr.beats.beat
        if channel == "antennas":
            return (expr.antenna_hold, expr.antenna_until)
        if channel == "gaze":
            return (expr.gaze_yaw, expr.gaze_pitch, expr.gaze_until,
                    expr.look_override, expr.tracking, self.tracking)
        if channel == "stop":
            return (self.paused, self.tracking)
        behavior = getattr(expr, channel)
        return (behavior, behavior.t0)

    def _transfer_base(self, previous_owner):
        lease = self._effects.get("base")
        if lease is not None and lease[1] == previous_owner:
            self._claim("base", lease[0])

    def _expire_channels(self):
        for channel, (effect, owner) in tuple(self._effects.items()):
            yielding = (effect.source == Source.LOCAL_BEHAVIOR and channel != "antennas"
                        and self.expression.env.is_listening(self.now) and not self.expression.streaming_behavior)
            if self._permits(effect) and not yielding:
                continue
            del self._effects[channel]
            if owner != self._channel_owner(channel):
                continue  # A newer local/automatic behavior already owns it.
            if channel == "base" and self.take and self.take.spec.library == "generated":
                self._start_brake()
            self.expression.release_channel(channel, self.now)
            if channel == "base":
                self.expression.head_interrupted |= self.take is not None
                self.take = None
                self._take_origin = None
            if channel in ("gaze", "stop"):
                self.tracking = self._local_tracking
                self.expression.tracking = self.tracking
            if channel == "stop":
                self.paused = False
            if self.active is not None and self.active.effect == effect:
                self.active = self._applied = None

    def wake_body(self, rates: dict | None = None, again=False) -> bool:
        """Lift out of the shell to the awake pose. ``rates`` (deg/s, m/s) slow it (default SLEW), and ``again`` is for a body that was up a moment ago."""
        waited, self.waits_for_hat = self.waits_for_hat, False
        if not self.enabled:
            if self.body.before == BodyState.AWAKE:
                self.body.before = BodyState.WAKING  # a new day, and it begins with the lift once the body can move
            return False
        if waited and self.body.before == BodyState.AWAKE:  # she never lay down, so she has no need to rise
            self.body.go_on()
            changed = True
        else:
            changed = self.body.request(True, self.now, self.pose, rates or SLEW)
        if changed:
            self.reset_view()
            self.revoke_outputs()
            if self.body_policy is not None:
                self.body_policy.wake(again)
        return changed

    def wind_down(self, rates: dict | None = None) -> bool:
        """Clear the shell, bring the body home, then tuck. ``rates`` slow it (default SLEW)."""
        if not self.enabled:
            return False
        if self.hat is not None and self.hat.keeps_her_up(self.now) and self.body.state not in (BodyState.ASLEEP, BodyState.WINDING_DOWN):
            if not self.waits_for_hat:
                self.hold_body()
                self.waits_for_hat = True
            return False
        self.reset_view()
        if self.body_policy is not None:
            self.body_policy.clear_demeanor()
        changed = self.body.request(False, self.now, self.pose, rates or SLEW, self._way_to_bed())
        if changed:
            self.revoke_outputs()
        return changed

    def _way_to_bed(self) -> str:
        """With the stream she lies down in one movement (``body.LOW``). It is straight if the shell is clear all the way to where she goes into it,
        with the torso as late as it is. Ears that are folded farther than they ever are by day wait for the head to be up."""
        ears = max(abs(self.pose.right), abs(self.pose.left))
        if not (self.glides and getattr(self.body_policy, "streaming", False)) or ears > CLAMP["left"]:
            return "upright"
        if abs(self.pose.body) > NEAR_HOME:
            return "glide"
        seconds, there = glide_seconds(self.pose, SLEW), []
        while not there or not there[-1][1]:
            there.append(glide(self.pose, seconds, TORSO_S / 5 * len(there)))
        for i, (pose, _) in enumerate(there[:-1]):
            for body in {pose.body, there[max(0, i - 5)][0].body}:
                if self.reach.escape_gap({key: getattr(pose, key) for key in _SHELL_KEYS} | {"body": body}) < CLEARANCE_MM + 1.5:
                    return "glide"
        return "straight"

    def hold_body(self):
        self.tracking_relief = None
        self.reset_view()
        self.revoke_outputs()
        self.body.hold(self.pose)

    def reseed(self, measured: Pose) -> None:
        """Adopt a verified measured pose as this writer's origin and hold it.

        Used only while writes are disabled, before a verified recovery. It
        writes nothing: the next enabled tick commands exactly ``measured``.
        Queued, active and pending motion and the old trajectory are forgotten,
        so no stale target can be replayed; velocity starts from rest.
        """
        if self.enabled:
            raise RuntimeError("Re-seed only while motor writes are disabled")
        if not all(math.isfinite(getattr(measured, f)) for f in FIELDS):
            raise ValueError("Measured pose must be finite")
        self.reset_view()
        self.pose = measured
        self.vel = Pose()
        self.assist.reset()
        self._body_history.clear()
        self.written.clear()
        self.written.append((self.now, tuple(getattr(measured, f) for f in FIELDS)))  # the stream goes on from here, a stop too
        self.omega_held = 0.0
        self.omega_until = 0.0
        self.body_speed_held = 0.0
        self.body_speed_until = 0.0
        # The composer's origin must be the measured pose before it is held.
        self.expression.current_pose = Offsets(*(getattr(measured, f) for f in FIELDS))
        self.expression.current_velocity = Offsets()
        self.expression.current_gaze = (measured.yaw, measured.pitch)
        self.expression.current_gaze_velocity = (0.0, 0.0)
        self.revoke_outputs()
        self._braking = False
        self.body.hold(measured)
        # Nothing is known of how the head got there: the refined model starts from its full deadband.
        pose = {key: getattr(measured, key) for key in _SHELL_KEYS}
        self.tracking_relief = None
        self.reach.reset(pose, self.now)
        self.reach.now = self.now
        if not self.reach.clear(pose):
            # Held where it is. The first move (wake's lift, or sleep's centring) may only
            # widen the gap: Motion.step's escape rule, not "keep going".
            self._note_unclear({key: getattr(measured, key) for key in _SHELL_KEYS}, "reseed")

    def take_up(self, awake: bool, near: bool) -> str:
        """After a verified recovery, from the pose just measured. ``near`` is whether the body is where it was sent last.

        Whoever was awake and still is up has no need to rise: the stream goes on from there like after anything else that has
        moved the body, from rest and with nothing that was asked for before. Whoever is to sleep and was not lying yet lies down.
        Everything else lifts or stays as ever.
        """
        before, streams = self.body.before, getattr(self.body_policy, "streaming", False)
        if awake and near and streams and self.enabled and before == BodyState.AWAKE and self.unclear_start is None:
            self.body.go_on()
            return "go_on"
        if awake:
            return "wake_lift" if self.wake_body(again=before == BodyState.AWAKE) else "hold"
        return "lie_down" if streams and before not in (None, BodyState.ASLEEP) and self.wind_down() else "hold"

    def _note_unclear(self, pose: dict, reason: str) -> None:
        """Latch (and log once per episode) a start too close to the shell."""
        if self.unclear_start is not None:
            return
        gap = self.reach.gap(pose)
        self.unclear_start = {"at": self.now, "reason": reason, "phase": self.body.phase,
                              "gap_mm": round(gap, 2), **{k: round(v, 4) for k, v in pose.items()}}
        self.unclear_starts += 1
        LOG.warning("Head starts too close to the shell (%s, %.1f mm predicted, phase %s); only moves "
                    "that widen the gap until clear", reason, gap, self.body.phase)

    def relieve_tracking_error(self):
        """One bounded retreat near the rim, held until the next health read."""
        if (not self.enabled or self.body.state != BodyState.AWAKE
                or self.parking or self.paused or self.tracking_relief is not None):
            return False
        before = {k: getattr(self.pose, k) for k in _SHELL_KEYS}
        if self.reach.goal_gap(before) > CLEARANCE_MM + 1.:
            return False
        # Keep yaw and torso fixed. Only take steps that open room or
        # straighten a pose where the shell model reports no gradient.
        target = dict(before)
        for _ in range(5):
            trial = dict(target, pitch=approach(target["pitch"], 0., .8),
                         roll=approach(target["roll"], 0., .8),
                         z=approach(target["z"], max(0., target["z"]), .0004))
            target = escape_shell(trial, target, self.reach.escape_gap)
        if target == before:
            return False
        self.movements.fail("head tracking error near shell, backing off", self.now)
        self.revoke_outputs()
        self.tracking_relief = replace(self.pose, **target)
        return True

    def submit(self, action: str, value: float = 15.0, *, effect=None) -> str:
        if not self.enabled:
            return "Motion is disabled; no movement queued."
        if not self._can_start(effect, action) or self.body.state != BodyState.AWAKE:
            return "Body unavailable; no movement queued."
        if action not in ACTIONS:
            raise ValueError("Unknown robot action")
        if (
            isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not math.isfinite(value)
        ):
            raise ValueError("Motion value must be a finite number")
        if not 0 <= value <= 30:
            raise ValueError("Motion value must be between 0 and 30 degrees")
        if action == "stop":
            self.clear()
        if self.intents.full():
            if effect is not None:
                return "Busy. Nothing queued."
            self.intents.get_nowait()
        self.intents.put_nowait(Intent(action, float(value), self.now, effect=effect))
        return f"Queued {action}."

    def can_look(self, effect) -> bool:
        return self.enabled and self.body.state == BodyState.AWAKE and self._can_start(effect, "look_at")

    def look_at(self, yaw: float, pitch: float, *, effect, ttl: float = 3.0) -> str:
        """Queue an absolute gaze target in degrees; the writer clamps and slews it."""
        if not self.enabled:
            return "Motion is disabled; no movement queued."
        if not self._can_start(effect, "look_at") or self.body.state != BodyState.AWAKE:
            return "Body unavailable; no movement queued."
        values = (yaw, pitch, ttl)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise ValueError("Gaze target must be finite")
        if not 1 <= ttl <= 6:
            raise ValueError("Gaze lifetime must be 1 to 6 seconds")
        if self.intents.full():
            return "Busy. Nothing queued."
        self.intents.put_nowait(Intent("look_at", float(yaw), self.now, ttl, effect=effect, pitch=float(pitch)))
        return "Queued look_at."

    def track_at(self, yaw: float, pitch: float, *, effect, ttl: float = 8.0) -> str:
        """Queue an embodied object track: initial absolute target, then updates.

        Only an EMBODIED effect may own a track. The writer pursues the latest
        target at the follower's speed cap for at most ``ttl``; the owner ends
        it sooner with ``end_track``. Revocation ends it at once.
        """
        if not self.enabled:
            return "Motion is disabled; no movement queued."
        if effect is None or effect.source != Source.EMBODIED:
            return "Expired or not owner; nothing queued."
        if not self._can_start(effect, "look_at") or self.body.state != BodyState.AWAKE:
            return "Body unavailable; no movement queued."
        values = (yaw, pitch, ttl)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise ValueError("Track target must be finite")
        low, high = self.TRACK_TTL_S
        if not low <= ttl <= high:
            raise ValueError("Track lifetime out of range")
        if self.intents.full():
            return "Busy. Nothing queued."
        self.intents.put_nowait(Intent("track_at", float(yaw), self.now, ttl, effect=effect, pitch=float(pitch)))
        return "Queued track_at."

    def update_track(self, effect, yaw: float, pitch: float, seen: float) -> bool:
        """Latest tracked gaze from the lease owner; never admits anything."""
        lease = self._embodied_gaze
        if (not self._tracking_object or lease is None or effect is None or lease[0].id != effect.id
                or not self.embodied_gaze()):
            return False
        values = (yaw, pitch, seen)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            return False
        self._track_target = self._reachable_target(yaw, pitch, seen)
        return True

    def _reachable_target(self, yaw: float, pitch: float, seen: float) -> Face:
        """A track target the head can reach: CLAMP, then the body-contact limits."""
        pitch = max(-CLAMP["pitch"], min(CLAMP["pitch"], float(pitch)))
        limit = self.expression.yaw_limit
        yaw = max(-limit, min(limit, float(yaw)))
        if self.body_assist or self.body_policy is not None:
            yaw, pitch = assisted_reach_clamp(yaw, pitch)
            if self.body_policy is not None and pitch < 0:
                # At maximum elevation a tiny change in torso angle can
                # leave no valid first sample for the next deliberate turn.
                body = max(-CLAMP["body"], min(CLAMP["body"], yaw))
                pitch = self._settled_pitch(dict(roll=0., pitch=pitch, yaw=yaw, body=body,
                                                  x=0., y=0., z=0.))
        else:
            yaw, pitch = reach_clamp(yaw, pitch, self.pose.body)
        return Face(yaw, pitch, float(seen))

    def _settled_pitch(self, goal):
        """Leave only the interpolation margin needed to move away again."""
        pitch = goal["pitch"]
        gap = self.reach.goal_gap(goal)
        if gap < CLEARANCE_MM + .25:
            eased = min(0., pitch + min(.5, 1.4 * (CLEARANCE_MM + .25 - gap)))
            if self.reach.goal_gap(dict(goal, pitch=eased)) > gap:
                return eased
        return pitch

    def _free_idle_pose(self, target):
        """Back out of a tight resting pose before the next gesture starts.

        The torso and the last learned translation can change the clearance
        after face acquisition. Undo the dip or lean first, keeping the eyes
        on target. The ordinary writer still slews and checks every step.
        """
        goal = {field: getattr(target, field) for field in _SHELL_KEYS}
        gap = self.reach.goal_gap(goal)
        if gap >= CLEARANCE_MM + .25:
            return target
        for fields in (dict(z=max(0., target.z)), dict(x=0., y=0.)):
            candidate = dict(goal, **fields)
            if candidate != goal and (room := self.reach.goal_gap(candidate)) > gap:
                goal, gap = candidate, room
                if gap >= CLEARANCE_MM + .25:
                    break
        if goal["pitch"] < 0:
            goal["pitch"] = self._settled_pitch(goal)
        return replace(target, **goal)

    def _reachable_face(self, face: Face) -> Face:
        """Settle at the same reachable gaze used for acquisition.

        Mirrored tilt makes room only while the gesture is under way.
        Reserving the full roll in both directions here lowers the head
        as soon as a high face moves into the middle of the frame.
        """
        if self.body_assist:
            target = self._reachable_target(face.yaw, face.pitch, face.seen)
            return self._face_expression_room(target)
        pitch = max(-CLAMP["pitch"], min(CLAMP["pitch"], float(face.pitch)))
        limit = self.expression.yaw_limit
        yaw = max(-limit, min(limit, float(face.yaw)))
        _roll, pitch, yaw, *_ = pose_clamp(0.0, pitch, yaw, self.pose.body, gap=self.reach.goal_gap)
        if self.body_policy is not None and pitch < 0:
            # A hold right on the rim can become an invalid first sample
            # for the next nod as the servo history settles. Allow for the
            # interpolation error only at the edge, never a full gesture.
            goal = dict(roll=self.pose.roll, pitch=pitch, yaw=yaw, body=self.pose.body,
                        x=self.pose.x, y=self.pose.y, z=self.pose.z)
            pitch = self._settled_pitch(goal)
        target = face if (yaw, pitch) == (face.yaw, face.pitch) else Face(yaw, pitch, face.seen)
        return self._face_expression_room(target)

    def _fit_mirrored_tilt(self, pose, requested):
        goal = {field: getattr(pose, field) for field in _SHELL_KEYS}
        return tilt_apex(goal, requested, self.reach.goal_clear)

    def _face_expression_room(self, face: Face) -> Face:
        """Only the classic behavior controller needs its fixed reaction envelope."""
        if not self.expression.behavior_controlled or self.puppy_tilt is not None:
            return face
        origin = self._authored_pose()
        base = {field: getattr(origin, field) for field in _SHELL_KEYS}
        base.update(yaw=face.yaw)
        steps = max(1, math.ceil(abs(face.pitch) / 2))
        excursions = ((-12., 0.), (0., 0.), (12., 0.), (0., -2.))
        for index in range(steps + 1):
            pitch = face.pitch * (1 - index / steps)
            # Actual gesture extrema: the tilt has no pitch accent; the
            # check-in has no roll. Do not reserve an unused combination.
            if all(self.reach.goal_clear({**base, "pitch": pitch + accent, "roll": roll})
                   for roll, accent in excursions):
                return Face(face.yaw, pitch, face.seen)
        return face

    def end_track(self, effect) -> bool:
        """The tracker gave up: hold still for a quiet frame, then tracking resumes."""
        lease = self._embodied_gaze
        if not self._tracking_object or lease is None or effect is None or lease[0].id != effect.id:
            return False
        self._track_target = None
        self._embodied_gaze = (lease[0], min(lease[1], self.now + self.EMBODIED_SETTLE_S))
        return True

    def express(self, name: str, intensity: float = 1.0, *, effect=None) -> str:
        if not self.enabled:
            return "Motion is disabled; no movement queued."
        if not self._can_start(effect, name) or self.body.state != BodyState.AWAKE:
            return "Body unavailable; no movement queued."
        if (
            isinstance(intensity, bool)
            or not isinstance(intensity, (float, int))
            or not math.isfinite(intensity)
            or not 0 <= intensity <= 1
        ):
            raise ValueError("Intensity must be a finite number between 0 and 1")
        if name in ("detective", "explorer", "counsel") and not persona_allowed(
            self.expression.ease.value
        ):
            return "Too shy for that bit."
        if name == "behavior_still" and effect is not None and effect.source == Source.LOCAL_BEHAVIOR:
            item = Intent(name, intensity, self.now, effect=effect, expression=True)
            if self._prepare_head(item):
                return self._express_now(name, intensity, effect=effect)
            return "Queued stillness."
        if name in GESTURES or name in POSES or name in ("startle", "sulk", "command"):
            item = Intent(name, intensity, self.now, effect=effect, expression=True)
            if name != "blink" and not self._prepare_head(item):
                return f"Queued {name}."
            return self._express_now(name, intensity, effect=effect)
        if pick_move and name in MOVE_PALETTE:
            return self._start_take(name, intensity, self.now, effect=effect)
        if name in {spec.name for spec in DANCES}:
            return self._start_named_move(name, intensity, self.now, dance=True, effect=effect)
        return f"Unknown expression {name}."

    def _express_now(self, name: str, intensity: float, *, effect=None) -> str:
        if not self._can_start(effect, name):
            return "Expired or busy. Nothing queued."
        now = self.now
        expr = self.expression
        if name == "behavior_still":
            expr.hold_head()
            self.paused = True
            self.tracking = expr.tracking = False
            self._claim("stop", effect)
            self._emitted(effect)
            return "Holding still."
        self.paused = False
        self._preempt_take(now)
        if name == "startle":
            expr.startle.fire(now)
            self._claim("startle", effect)
            self._emitted(effect)
            return "Startle."
        if name == "sulk":
            expr.sulk.start(now)
            self._claim("sulk", effect)
            self._emitted(effect)
            return "Sulk."
        if name == "command":
            expr.command.start(now)
            self._claim("command", effect)
            self._emitted(effect)
            return "Pause."
        if name in GESTURES:
            if not expr.beats.trigger(name, now, GESTURES[name].max_amp * intensity, self._source(effect)):
                return "Busy. Nothing queued."
            self._claim("beat", effect)
            self._emitted(effect)
            return f"Queued {name}."
        if name in POSES:
            result = expr.go_pose(name, now)
            if result.startswith("Pose "):
                self._claim("base", effect)
                self._emitted(effect)
            return result
        return f"Unknown expression {name}."

    def _start_take(self, label: str, intensity: float, now: float, *, effect=None) -> str:
        spec = pick_move(label, self.expression.rng)
        if spec is None:
            return "No move for that."
        return self._play_spec(spec, intensity, now, effect=effect)

    def _start_named_move(self, name: str, intensity: float, now: float, dance=False, *, effect=None):
        spec = None
        if dance:
            spec = next((s for s in DANCES if s.name == name), None)
        if spec is None:
            for variants in MOVE_PALETTE.values():
                for item in variants:
                    if item.name == name:
                        spec = item
                        break
        if spec is None:
            return f"Unknown move {name}."
        return self._play_spec(spec, intensity, now, effect=effect)

    def _preempt_take(self, now: float) -> None:
        if self.take is None:
            return
        owner = self._channel_owner("base")
        # The sampled clip target may be ahead of the final slew-limited pose.
        # Hold what this writer last commanded, never jump to that future sample.
        self.expression.hold_offsets(
            self._authored_offsets(), now,
            keep_gaze=self.take.spec.keep_gaze,
        )
        self.take = None
        self._take_origin = None
        self._transfer_base(owner)

    def _wait(self, now, dt):
        """Whatever is played from a record stands still, because somebody may have said stop. No time passes for it."""
        self._waited = now, None
        self._movement_frame = getattr(self.body_policy, "movement", None)
        if self.take is not None:
            self.take.start += dt
            if self._take_movement is not None:
                self._take_movement.duration += dt
            self._movement_frame = self._take_movement
        if self._pending_head is not None:
            self._pending_head = replace(self._pending_head, created=self._pending_head.created + dt)
        self.body_policy.wait(dt)

    def _set_off_again(self, target, now, dt):
        """Nobody had said stop. The record goes on from where the body has come to rest, slowly at first."""
        since, off = self._waited
        share = (now - since) / SET_OFF_S
        if share >= 1 or self.take is None and not self.body_policy.samples or self._braking:
            self._waited = None
            return target
        rest = 1 - share * share * (3 - 2 * share)
        if off is None:
            off = tuple(getattr(self.pose, f) - getattr(target, f) for f in FIELDS)
            self._waited = since, off
        if self.take is not None:
            self.take.start += rest * dt
        self.body_policy.wait(rest * dt)
        return Pose(*(getattr(target, f) + rest * x for f, x in zip(FIELDS, off, strict=True)))

    def _start_brake(self) -> None:
        self._preempt_take(self.now)
        self.expression.hold_head()
        self._braking = True

    def _prepare_head(self, item: Intent) -> bool:
        if not self._can_start(item.effect, item.action):
            return False
        self._preempt_take(self.now)
        if self._braking or not self.expression.head_is_still:
            if not self._braking:
                self._start_brake()
            self._pending_head = item  # Latest head request wins during braking.
            return False
        # A stationary special still owns its timer. Retire that path before
        # accepting its replacement, just as the moving/braking branch does.
        self.expression.hold_head()
        self._pending_head = None
        return True

    def _brake_target(self, dt: float) -> Pose:
        # Authored frame: the body assist stops its own offset (BodyAssist.stop).
        pose = self._authored_pose()
        vel = replace(self.vel, body=self.vel.body - self.assist.velocity)
        values = {}
        for field, acceleration in self.BRAKE.items():
            speed = approach(getattr(vel, field), 0, acceleration * dt)
            values[field] = getattr(pose, field) + speed * dt
        # Consume audible samples while holding off new cues, never replay them.
        self.expression.prosody.at(self.now)
        return replace(pose, **values)

    def _play_spec(self, spec, intensity: float, now: float, *, effect=None) -> str:
        if MoveTake is None:
            return "Moves unavailable."
        lib = self.libraries.get(spec.library)
        if lib is None:
            return "Move library is not loaded."
        try:
            move = lib.get(spec.name)
        except Exception:
            return f"Move {spec.name} missing."
        try:
            # Validate the local data before preemption. This temporary object
            # is never sampled, retained, or used as the actual playback take.
            MoveTake(move, spec, intensity, self.expression.expressiveness, now)
        except Exception:
            return f"Move {spec.name} invalid."
        # Preparation can fail; do it before changing an existing path. Keep
        # the validated local asset on the same bounded pending head request.
        prepared = RecordedRequest(move, spec, self.expression.expressiveness)
        item = Intent(spec.name, intensity, now, effect=effect, recorded=prepared)
        if self._prepare_head(item):
            self._start_prepared_take(item)
        return f"Queued {spec.name}."

    @property
    def braking(self):
        return self._braking

    def reserve_gesture(self, effect):
        if not self._can_start(effect, "perform_gesture"):
            return False
        self.generating = effect
        self._start_brake()
        return True

    def can_start_generated(self, effect):
        return (self.generating == effect and self._can_start(effect, "perform_gesture") and not self._braking
                and self._pending_head is None and self.expression.head_is_still and self.take is None)

    def start_generated(self, effect, clip):
        self.generating = None
        self.expression.hold_head()
        self._start_prepared_take(Intent("perform_gesture", 1., self.now, effect=effect, recorded=clip))
        self._emitted(effect)

    def _start_prepared_take(self, item: Intent) -> None:
        prepared = item.recorded
        take = MoveTake(prepared.move, prepared.spec, item.value,
                        prepared.expressiveness, self.now)
        self.paused = False
        self.take = take
        self._take_movement = None
        if item.effect is not None and getattr(item.effect, "value", None) == "direct_body":
            self._take_movement = Movement(item.effect.scope, take.spec.name, "performance",
                                           self.now, take.duration)
            self.movements.expect(self._take_movement, self.now)
        self._take_origin = (take, self._authored_offsets())
        self.last_take_at = self.now
        self._claim("base", item.effect)

    def _take_offsets(self, now: float) -> Offsets | None:
        off = self.take.offsets(now)
        if off is not None and self._take_origin is not None and self._take_origin[0] is self.take:
            # MoveTake is relative to its first recorded frame. Anchor that
            # single authored path to the settled command, not absolute zero.
            off = self._take_origin[1] + off
        return off

    def clear(self):
        while not self.intents.empty():
            self.intents.get_nowait()
        self.active = None
        self._pending_head = None
        self.expression.head_interrupted |= self.expression.beats.beat is not None
        self.expression.beats.clear()
        self.expression.prosody.flush()
        if self.take is not None:
            self.take.fade(self.now)

    def _apply_intent(self, item: Intent, now: float, *, ready: bool = False) -> None:
        if not self._can_start(item.effect, item.action):
            return
        # A new track taking over from a track the follower is still driving
        # continues the same bounded pursuit; it needs no brake to a stop.
        handover = item.action == "track_at" and self.object_follower.active and not self._braking
        if item.action != "antennas" and not ready and not handover and not self._prepare_head(item):
            return
        self._emitted(item.effect)
        if item.view is not None:
            old = item.view
            # Planning runs outside the motor loop. Braking never reinterprets the
            # relative request: keep its absolute target, with per-tick revalidation.
            first = old.legs[0] if isinstance(old, SequencePlan) else old
            plan = replace(first, origin=self.pose)
            self.assist.reset()
            self._view_reference = old
            self._view_tail = old.legs[1:] if isinstance(old, SequencePlan) else ()
            self._view_completed = 0
            self._view_plan, self._view_hold = plan, plan.target
            self._view_effect, self._view_started = item.effect, now
            self.expression.view_held = True
            self.expression.head_interrupted = False
            self.paused = False
            self.tracking = self.expression.tracking = False
            return
        expr = self.expression
        channel = ("beat" if item.action in ("nod", "shake") else
                   "antennas" if item.action == "antennas" else
                   "stop" if item.action == "stop" else "gaze")
        if item.action == "stop":
            self.paused = True
            self.tracking = False
            expr.tracking = False
            self._claim(channel, item.effect)
            return
        self.paused = False
        if item.action == "track_face":
            self.tracking = True
            expr.tracking = True
            expr.release_look(now)
        elif item.action == "center":
            self.tracking = False
            expr.tracking = False
            expr.go_pose("neutral", now, absolute=True)
            self._claim("base", item.effect)
        elif item.action == "look_left":
            expr.look(item.value, 0.0, now, item.ttl)
        elif item.action == "look_right":
            expr.look(-item.value, 0.0, now, item.ttl)
        elif item.action == "look_at":
            embodied = item.effect is not None and item.effect.source == Source.EMBODIED
            # An embodied look holds its target for its whole ttl, not a glance.
            expr.look(item.value, item.pitch, now, item.ttl, pinned=embodied)
            if embodied:
                if getattr(self.body_policy, "streaming", False):  # a look right after a track is no part of it, or the head would stay where that ended
                    self._tracking_object, self._track_target = False, None
                self._embodied_gaze = (item.effect, now + item.ttl + self.EMBODIED_SETTLE_S)
        elif item.action == "track_at":
            # Carried by the tracking path of compose(); face tracking waits.
            expr.release_look(now, return_to=False)
            self.tracking = expr.tracking = True
            self._tracking_object = True
            self._track_target = self._reachable_target(item.value, item.pitch, now)
            self._embodied_gaze = (item.effect, now + item.ttl)
        elif item.action == "look_up":
            expr.look(0.0, -item.value, now, item.ttl)
        elif item.action == "look_down":
            expr.look(0.0, item.value, now, item.ttl)
        elif item.action == "nod":
            expr.beats.trigger("nod", now, min(item.value, 12.0), self._source(item.effect))
        elif item.action == "shake":
            expr.beats.trigger("shake", now, min(item.value, 8.0), self._source(item.effect))
        elif item.action == "antennas":
            right, left = ant(item.value)
            expr.antenna_hold = Offsets(right=right, left=left)
            expr.antenna_until = now + item.ttl
        self._claim(channel, item.effect)

    def step(self, now: float, dt: float) -> Pose:
        self.now = now
        self._movement_frame = None
        # Composition sees the authored body; stillness counts the assist's motion too.
        self.expression.current_pose = self._authored_offsets()
        self.expression.current_velocity = Offsets(*(getattr(self.vel, f) for f in FIELDS))
        self.expression.current_gaze = (self.pose.yaw, self.pose.pitch)
        self.expression.current_gaze_velocity = (self.vel.yaw, self.vel.pitch)
        self._expire_channels()
        if self._view_effect is not None and not self._permits(self._view_effect):
            self._cancel_view_move()
        if self.expression.head_interrupted and self._view_hold is None:
            self._start_brake()
        while not self.intents.empty():
            item = self.intents.get_nowait()
            if (now - item.created < item.ttl and self._permits(item.effect)
                    and self.body.state == BodyState.AWAKE):
                self.active = item
                self._apply_intent(item, now)
                self._applied = item
        a = self.active
        if a and now - a.created >= a.ttl:
            self.active = a = None
            self._applied = None
        elif a is not None and self._applied is not a:
            self._apply_intent(a, now)
            self._applied = a
        self.now = now
        dt = min(max(dt, 0), 0.04)
        if self.hat is not None:
            self._mind_the_hat(now)
        body_target = self.body.target(now, self.pose)
        doubt = body_target is None and getattr(self.body_policy, "in_doubt", False)
        if doubt:
            self._wait(now, dt)
        if body_target is not None:
            self._pending_head = self._waited = None
            self.tracking_relief = None
            self._braking = False  # Lifecycle/fault holding always takes precedence.
        elif self._braking and self.expression.head_is_still and not doubt:
            self._braking = False
            self.expression.hold_head()
            if self._view_hold is not None and self._view_started is None:
                self._view_hold = self.pose
                if self._view_correction_pending is not None:
                    effect, reference, completed = self._view_correction_pending
                    self._view_correction_pending = None
                    result = reference.result('corrected', 'writer_clearance_limit')
                    accepted = camera_delta(reference.origin, self.pose, self.view_optical)
                    result.update(clamped=True)
                    if isinstance(reference, SequencePlan):
                        result.update(planned_moves=result.pop('accepted'), commanded_from_start=accepted,
                                      completed_moves=completed, stopped_during_move=completed+1,
                                      cancelled_tail=len(reference.legs)-completed-1)
                        result['result'] = (f"Sequence stopped during move {completed+1}/{len(reference.legs)} by current clearance; "
                                            f"unfinished steps cancelled. Holding {accepted['horizontal']:+.1f}° horizontal, "
                                            f"{accepted['vertical']:+.1f}° vertical from the starting view.")
                    else:
                        result['accepted'] = accepted
                        result['result'] = (f"Requested {reference.horizontal:+.1f}° horizontal, {reference.vertical:+.1f}° vertical. "
                                        f"Current clearance allowed {accepted['horizontal']:+.1f}° horizontal, "
                                        f"{accepted['vertical']:+.1f}° vertical; holding this commanded view.")
                    self._view_result = result
                    if self.view_listener and effect:
                        self.view_listener(effect, result)
            pending, self._pending_head = self._pending_head, None
            if (pending is not None and now - pending.created < pending.ttl
                    and self._can_start(pending.effect, pending.action)):
                if pending.recorded is not None:
                    self._start_prepared_take(pending)
                elif pending.expression:
                    self._express_now(pending.action, pending.value, effect=pending.effect)
                else:
                    self._apply_intent(pending, now, ready=True)
        # An admitted embodied look supersedes local face tracking and search
        # for its lease; tracking then resumes from the held pose, eased.
        embodied = self.embodied_gaze(now)
        if embodied and self._tracking_object and getattr(self.body_policy, "streaming", False) and self.body_policy.stream.watches(now, self._track_target):
            embodied = False  # what she is to watch stands still, so her body looks there by itself and lives on
        seeking = False
        gaze_face = None if embodied else self.face
        idle_body_gaze = (self.body_policy is not None and self.tracking
                          and self.body_policy.can_follow_face(now))
        if self.puppy_tilt is not None and not idle_body_gaze:
            self.puppy_tilt.reset()
        if self.mirror_session is not None and (not idle_body_gaze or embodied):
            self.mirror_session.reset()
        if self.observation is not None:
            attention_allowed = (
                self.enabled and body_target is None
                and self._view_hold is None
                and not self.parking and not self.paused
                and not self._braking
                and now >= self.settle_until and self.tracking
                and self.expression.tracking and self.take is None
                and (self.body_policy is not None or not self.expression.owns_gaze(now))
                and not embodied
                and (self.body_policy is None or idle_body_gaze)
            )
            self.face = self.attention.step(
                self.observation, now,
                searching=self.expression.searching,
                # The stream reads bearings from the exposure's own pose, so its moves blur none.
                can_correct=getattr(self.body_policy, "streaming", False) or (
                    attention_allowed
                    and (max(abs(self.vel.yaw), abs(self.vel.pitch), abs(self.vel.roll))
                         < self.gaze_follower.max_speed + 2)
                ),
            )
            if self.face_movement is not None and self.body_policy is not None:
                single = self.attention.visibility == Visibility.VISIBLE and len(self.observation.candidates) == 1
                if self.face_movement.observe(self.attention.selected if single else None,
                                              self.observation.received_at):
                    self.body_policy.decision_requested.set()
            if self.expression.searching and self.attention.visibility == Visibility.VISIBLE:
                self.expression.finish_search(now)
            direction = self.attention.search_direction(
                now, allowed=(self.body_policy is None and attention_allowed and self.expression.expressiveness > 0
                              and 0 <= now - self.observation.received_at <= Attention.FRESH_S),
            )
            if direction is not None:
                self.search_requests += 1
                self.expression.search_face(direction, now)
                attention_allowed = False
            # Pursue a reachable target, as object tracks do, so the follower slows into the
            # envelope's edge instead of the writer stopping it there in one tick.
            target_face = self.face
            follow_ready = self.attention.ready
            if self.face_pursuit is not None:
                learned_face = self.face_pursuit.step(
                    self.observation, now, (self.pose.yaw, self.pose.pitch),
                    (self.vel.yaw, self.vel.pitch), self.pose.body, attention_allowed,
                )
                use_learned = not self.face_pursuit.prefer_association(self.observation, now)
            else:
                use_learned = False
            if use_learned:
                target_face = learned_face
                # Gemma can decline a track. In conversation, honor the same
                # dwell and comfort zone on both axes after it accepts one.
                # A raw model proposal used to bypass these on every frame.
                associated = (self.face is not None and self.body_policy is not None
                              and self.attention.visibility == Visibility.VISIBLE
                              and len(self.observation.candidates) == 1
                              and now - self.attention.last_aim <= .35)
                if self.attention.conversational:
                    target_face = self.face if associated and learned_face is not None else None
                elif learned_face is not None and associated:
                    target_face = replace(learned_face, pitch=self.face.pitch)
                if (attention_allowed and self.body_policy is not None and not self.body_policy.visual_yields(now)
                        and (self.puppy_tilt is None or self.puppy_tilt.phase == "waiting")):
                    upper_face = self.attention.upper_face_target(self.observation, now)
                    if upper_face is not None and (not self.attention.conversational or not self.observation.candidates):
                        target_face = upper_face
                follow_ready = target_face is not None
            elif self.face_yaw_feedback is not None:
                target_face = self.face_yaw_feedback.adjust(
                    target_face, self.observation, now, allowed=attention_allowed,
                    candidate=self.attention.selected if follow_ready else None,
                )
                # During a quick roll, keep pursuing the recent trusted bearing
                # while the camera settles. A loss or a new owner still stops pursuit.
                follow_ready |= (self.gaze_follower.active and self.attention.visibility == Visibility.VISIBLE
                                 and now - self.attention.last_aim <= .35)
            if (idle_body_gaze and attention_allowed and getattr(self.body_policy, "speaker_target", None)
                    and self.body_policy.seeking_speaker(now)
                    and 0 <= now - self.observation.received_at <= Attention.FRESH_S):
                # Only a fresh camera can drive reacquisition. A visible face
                # supersedes this guess through normal association.
                target_face = self.body_policy.speaker_target
                seeking = follow_ready = True
            reach_face = None if target_face is None else self._reachable_face(target_face)
            # Keep observing the person during a tilt, then resume pursuit
            # from the actual pose rather than chasing the gesture itself.
            mirroring = self.puppy_tilt is not None and self.puppy_tilt.phase != "waiting"
            gaze_face = self.gaze_follower.step(
                reach_face, dt, (self.pose.yaw, self.pose.pitch),
                (self.vel.yaw, self.vel.pitch),
                active=attention_allowed and follow_ready and not mirroring,
            )
            if not self.gaze_follower.active:
                gaze_face = None
        track = embodied and self._tracking_object and self._track_target is not None
        self.expression.object_tracking = track
        if track:
            # The same bounded pursuit as face tracking, toward the tracked object.
            follow = (self.enabled and body_target is None and not self.parking and not self.paused
                      and not self._braking and self.take is None and not self.expression.owns_gaze(now))
            gaze_face = self.object_follower.step(
                self._track_target, dt, (self.pose.yaw, self.pose.pitch),
                (self.vel.yaw, self.vel.pitch), active=follow)
            if not self.object_follower.active:
                gaze_face = None
        else:
            self.object_follower.step(None, dt, (self.pose.yaw, self.pose.pitch), (0.0, 0.0), active=False)
        composed = False
        idle_applied = False
        if body_target is not None:
            target = body_target
        elif self.tracking_relief is not None:
            target = self.tracking_relief
        elif self._braking or doubt or self.hat_held and not getattr(self.body_policy, "streaming", False):  # the stream keeps still by itself
            target = self.body_policy.brake(now) if getattr(self.body_policy, "stops_itself", False) else self._brake_target(dt)
        elif self.generating is not None and self._permits(self.generating):
            target = self._authored_pose()
        elif self._view_hold is not None:
            ears = self.expression.compose(now, dt)
            target = replace(self._view_sample(now), right=ears.right, left=ears.left)
            self.expression.head_interrupted = False
        elif self.parking or self.paused or now < self.settle_until:
            target = Pose()
        elif self.body_policy is not None and embodied:
            # An object lease owns both gaze and stance. Follow the bounded
            # gaze with the torso, without adding offsets to later Gemma plans.
            if track and gaze_face is not None:
                look = gaze_face
            elif self._tracking_object:
                look = self.pose
            else:
                look = self.expression.compose(now, dt)
            heading = max(-CLAMP['body'], min(CLAMP['body'], look.yaw))
            target = Pose(yaw=look.yaw, pitch=look.pitch,
                          body=approach(self.pose.body, heading, SLEW['body'] * dt),
                          right=self.pose.right, left=self.pose.left)
            if not self._tracking_object and getattr(self.body_policy, "streaming", False):
                target = self.body_policy.lend(now, self.pose, self.expression.gaze_destination)
            elif getattr(self.body_policy, "streaming", False) and self.body_policy.stream.keeps_looking:
                self.body_policy.stream.goes_on_judging(now)  # it moves, and she hears what they say meanwhile
        elif self.body_policy is not None and self.take is None:
            target = self.body_policy.sample(now, self.pose)
            if (getattr(self.body_policy, "movement", None) is not None and self.body_policy.active()
                    and now >= self.body_policy.movement.start):
                self._movement_frame = self.body_policy.movement
            if idle_body_gaze:
                # Keep the attained gaze when a face leaves the image. A completed
                # Gemma trajectory can still hold antennas, roll and translation.
                face = gaze_face if self.gaze_follower.active else None
                target = replace(target, yaw=face.yaw if face else self.pose.yaw,
                                 pitch=face.pitch if face else self.pose.pitch)
                ears_busy = self.body_policy.ears_in_motion(now)
                if self.idle_motion is not None:
                    dialogue = getattr(self.body_policy, "dialogue", None)
                    speech = dialogue.emphasis(now) if dialogue and self.idle_motion.responsive else 0.
                    phrasing = speech > 0. or self.idle_motion.emphasis > .01
                    quiet = (self.enabled and not embodied and not ears_busy and self.body_policy.pending_cue is None
                             and (phrasing or not self.body_policy.visual_yields(now))
                             and (self.puppy_tilt is None or self.puppy_tilt.phase == "waiting"))
                    empty_view = (self.observation is not None
                                  and 0 <= now - self.observation.received_at <= Attention.FRESH_S
                                  and not self.observation.candidates
                                  and self.attention.visibility == Visibility.ABSENT)
                    person = self.attention.selected
                    watching = (self.observation is not None and attention_allowed and person is not None
                                and self.attention.visibility == Visibility.VISIBLE
                                and len(self.observation.candidates) == 1)
                    if quiet:
                        fixation = None
                        if watching and (self.idle_motion.assist or abs(self.vel.yaw) < 6. and abs(self.vel.pitch) < 8.):
                            fixation = (person.yaw, person.pitch, self.attention.last_seen)
                        target = self.idle_motion.step(now, target,
                                                       current=self.pose, fixation=fixation,
                                                       explore=self.body_policy.exploration,
                                                       speech=speech, can_glance=empty_view and not phrasing and not seeking,
                                                       goal_clear=self.reach.goal_clear,
                                                       can_balance=not watching and (face is None or (
                                                           max(abs(self.vel.yaw), abs(self.vel.pitch)) < 2.
                                                           and abs(face.yaw - self.pose.yaw) < .25
                                                           and abs(face.pitch - self.pose.pitch) < .25)))
                    elif ears_busy:
                        self.idle_motion.reset()
                    else:
                        target = self.idle_motion.pause(now, target, current=self.pose)
                    if self.idle_motion.assist and attention_allowed:
                        target = self.idle_motion.assist_gaze(
                            now, dt, target, self.pose, watching=watching or seeking,
                            empty=empty_view and not seeking and not phrasing)
                    idle_applied = True
                if self.mirror_session is not None and not embodied:
                    self.mirror_session.frame(now, self)
                if self.puppy_tilt is not None:
                    selected = self.attention.selected if self.attention.visibility == Visibility.VISIBLE else None
                    target = self.puppy_tilt.step(now, target, selected, self.attention.last_seen,
                                                  allowed=not embodied, ears_free=not ears_busy,
                                                  fit_tilt=self._fit_mirrored_tilt)
                if self.face_movement is not None:
                    single = (self.observation is not None and len(self.observation.candidates) == 1
                              and self.attention.visibility == Visibility.VISIBLE
                              and (self.puppy_tilt is None or self.puppy_tilt.phase == "waiting"))
                    direction = self.mirror_session.lean if self.mirror_session is not None else None
                    target = self.face_movement.lean(now, dt, target, visible=single, direction=direction)
                if (self.enabled and not ears_busy
                        and (self.puppy_tilt is None or self.puppy_tilt.phase == "waiting")):
                    target = self._free_idle_pose(target)
            elif self.face_movement is not None:
                self.face_movement.release()
        else:
            take_off = None
            if self.take is not None:
                self._movement_frame = self._take_movement
                if self.take.held(now):
                    lease = self._effects.get("base")
                    generated = lease is not None and self.take.spec.library == "generated"
                    owner = self._channel_owner("base")
                    last = self._take_offsets(now)
                    if last is not None:
                        if generated and self.take.spec.timed_goals:
                            # Emit the final timed waypoint before returning the antennas to the composer.
                            take_off = last
                        self.expression.hold_offsets(
                            last, now, keep_gaze=self.take.spec.keep_gaze
                        )
                    self.take = None
                    self._take_origin = None
                    if generated:
                        self._finished_gesture = lease[0]
                        self._effects.pop("base", None)
                    else:
                        self._transfer_base(owner)
                else:
                    take_off = self._take_offsets(now)
                    if take_off is None:
                        if self.body_policy is not None and self._take_origin is not None:
                            # A returning dance ends at its starting pose. Don't
                            # insert one frame of unrelated composer motion just
                            # before handing control back to the learned policy.
                            take_off = self._take_origin[1]
                        self.take = None
                        self._take_origin = None
            pending = self.expression.pending_take
            if pending and self.take is None:
                self.expression.pending_take = None
                if pending in MOVE_PALETTE and self.libraries:
                    self._start_take(pending, self.expression.mood.strength, now)
                    if self.take is not None:
                        take_off = self._take_offsets(now)
            if take_off is not None:
                off = take_off
                # Recorded movement owns the head until its handoff completes.
            else:
                off = self.expression.compose(now, dt, gaze_face)
                composed = True
            target = offsets_to_pose(off.clamped(self.expression.yaw_limit))
            if self.expression.head_interrupted or self._braking:
                # Listening can interrupt an automatic cue during compose().
                # Brake from the last command in this same tick, not its target.
                self.expression.current_pose = self._authored_offsets()
                if self.expression.head_interrupted:
                    self._start_brake()
                target = self._brake_target(dt)
                composed = False
        if self.idle_motion is not None and not idle_applied:
            self.idle_motion.reset()
        if self._waited is not None and not doubt:
            target = self._set_off_again(target, now, dt)
        goals, slew = {}, SLEW
        for field in Pose.__dataclass_fields__:
            goal = getattr(target, field)
            if body_target is None:
                limit = (GAZE_YAW_MAX if self._view_hold is not None else self.expression.yaw_limit) if field == "yaw" else CLAMP[field]
                goal = max(-limit, min(limit, goal))
            goals[field] = goal
        if self.hat is not None and body_target is None and self.hat.worn(now) and not self.hat.still(now):  # while she is to keep still she brakes as ever
            calm(goals, self.pose)
            slew = PACE
        self.reach.now = now  # the shell check reads candidates for this tick
        authored_body = goals["body"]
        shell_body = goals["body"]
        assisted = (self.body_assist and body_target is None and self._view_hold is None
                    and self.tracking_relief is None)
        frozen = self._braking or self.take is not None or (self.generating is not None and self._permits(self.generating))
        if self.body_assist and body_target is not None:
            self.assist.reset()  # wake, sleep and holds are absolute trajectories
        elif assisted:
            sustained = composed and self.expression.gaze_sustained
            shell_body, planned = self._assist_goals(goals, now, dt, sustained=sustained, frozen=frozen)
        if body_target is None:
            # Never command the head into the shell: pitch cap, then full-pose clearance (reachy_reach);
            # with the assist turning, over the body as commanded BODY_LAG_S ago as well (S4), except
            # for face and object pursuit (see _assist_goals).
            pursuing = composed and self.expression.gaze_sustained and self.expression.gaze_destination is None
            lagged = (self._lagged_body,) if assisted and self._lagged_body is not None and not pursuing else ()
            if self._view_hold is not None or (embodied and self.body_policy is not None):
                lagged = (self._body_at(now-BODY_LAG_S, self.pose.body),)
            elif idle_applied and (self.idle_motion.turn is not None or self.idle_motion.aligning):
                lagged = (self._body_at(now-BODY_LAG_S, self.pose.body),)
            for b in (shell_body, *lagged):
                goals["roll"], goals["pitch"], goals["yaw"], goals["x"], goals["y"], goals["z"] = pose_clamp(
                    goals["roll"], goals["pitch"], goals["yaw"], b, goals["x"], goals["y"], goals["z"],
                    gap=self.reach.goal_gap)
        values = {field: approach(getattr(self.pose, field), goals[field], slew[field] * dt)
                  for field in Pose.__dataclass_fields__}
        if (body_target is None and self.body_policy is not None and not self._braking
                and not self.parking and not self.paused and not embodied
                and not (self.take and self.take.spec.timed_goals)):
            for field in ("right", "left"):
                current = getattr(self.pose, field)
                if abs(current) <= CLAMP[field]:
                    values[field] = antenna_step(current, getattr(self.vel, field), goals[field], dt, field)
        values["body"] = max(
            values["yaw"] - 65, min(values["yaw"] + 65, values["body"])
        )
        seating = body_target is not None and self.body.phase in SEATING_PHASES
        check = self.reach
        if not seating and not check.clear(values):
            # On the way there too, lifecycle moves included: take the moves that widen the gap,
            # and narrowing ones only while the head stays clear.
            before = {key: getattr(self.pose, key) for key in _SHELL_KEYS}
            if check.clear_hold(before):
                held = hold_toward_shell(values, before, check.gap)
                values.update(held if check.clear_hold(held) else before)
            elif any(abs(values[key] - before[key]) > 1e-12 for key in _SHELL_KEYS):
                # Already too close (a re-seed after an outage, a hold released by wake or
                # sleep, a stricter table): only moves that widen the gap, until clear.
                self._note_unclear(before, "lifecycle" if body_target is not None else "move")
                values.update(escape_shell(values, before, check.escape_gap, check.escape_noise))
        elif self.unclear_start is not None and not seating:
            LOG.info("Head clear of the shell again (%s start)", self.unclear_start["reason"])
            self.unclear_start = None
        if assisted:
            # The authored body moves as it would alone; the assist owns the rest,
            # including whatever a clamp or the shell hold cut from its step. While a
            # take or a brake owns the head the offset keeps its own stop profile, so
            # a cut lands on their path, exactly as without the assist.
            authored = approach(self.pose.body - self.assist.offset, authored_body, SLEW["body"] * dt)
            self.assist.settle(planned if frozen else values["body"] - authored, dt)
        previous = self.pose
        self.pose = Pose(**values)
        if self._view_started is not None and not self._braking and any(
                abs(values[k]-getattr(target,k)) > .05 for k in ('yaw','pitch','body')):
            self._view_correction_pending = (self._view_effect, self._view_reference, self._view_completed)
            self._cancel_view_move()
        if (self._view_started is not None and not self._braking
                and now-self._view_started >= view_duration(self._view_plan.origin, self._view_hold)
                and all(abs(values[k]-getattr(self._view_hold,k)) < .001 for k in ('yaw','pitch','body'))):
            self._view_completed += 1
            if self._view_tail:
                leg, *tail = self._view_tail
                self._view_tail = tuple(tail)
                self._view_plan = replace(leg, origin=self.pose)
                self._view_hold, self._view_started = leg.target, now
            else:
                self._view_effect = None
                self._view_started = None
        check.commit({key: values[key] for key in _SHELL_KEYS}, now)
        self._body_history.append((now, self.pose.body))
        self.written.append((now, tuple(values.values())))
        if dt > 0:
            self.vel = Pose(
                *((getattr(self.pose, f) - getattr(previous, f)) / dt for f in FIELDS)
            )
            omega = math.sqrt(
                self.vel.roll**2 + self.vel.pitch**2 + self.vel.yaw**2
            )
            if omega >= self.omega_held:
                self.omega_held = omega
                self.omega_until = now + 0.4
            elif now > self.omega_until:
                self.omega_held = omega
            body_speed = abs(self.vel.body)  # authored and assist motion alike
            if body_speed >= self.body_speed_held:
                self.body_speed_held = body_speed
                self.body_speed_until = now + BODY_SPEED_HOLD_S
            elif now > self.body_speed_until:
                self.body_speed_held = body_speed
        self.expression.current_gaze = (self.pose.yaw, self.pose.pitch)
        self.expression.current_gaze_velocity = (self.vel.yaw, self.vel.pitch)
        self.expression.current_pose = self._authored_offsets()
        self.expression.current_velocity = Offsets(*(getattr(self.vel, f) for f in FIELDS))
        return self.pose

    def tracking_allowance_deg(self) -> float:
        """Head error (deg) the health watch tolerates now: base, plus head and body speed terms."""
        v = self.vel
        omega = max(math.sqrt(v.roll**2 + v.pitch**2 + v.yaw**2), self.omega_held)
        body = max(abs(v.body), self.body_speed_held)
        return TRACKING_BASE_DEG + TRACKING_HEAD_S * omega + TRACKING_BODY_S * body

    def _assist_goals(self, goals: dict, now: float, dt: float, *, sustained: bool,
                      frozen: bool) -> tuple[float, float]:
        """Body-assist step inside the writer: the body goal, and a head yaw goal it allows.

        Returns this tick's slewed body, which the envelope clamp then uses, and the
        offset the assist planned for this tick. The head stays within REL_MAX of that
        body. For a sustained gaze beyond the envelope the head keeps its pitch and waits
        at the edge while the body turns (as object tracks do), instead of trading the
        pitch away. pose_clamp and the shell hold still decide.
        """
        assist = self.assist
        destination = None
        if frozen:
            assist.stop()  # a take or a handoff brake owns the head: stop smoothly and hold
        else:
            # A pinned look's destination is known at once: plan for it, not its travel.
            destination = self.expression.gaze_destination if sustained else None
            want, goal = goals["yaw"], goals
            if destination is not None:
                want = max(-self.expression.yaw_limit, min(self.expression.yaw_limit, destination[0]))
                goal = {**goals, "pitch": destination[1]}
            assist.plan(now, want, goal, goals["body"], self.vel.yaw, sustained=sustained)
        planned = assist.advance(dt)
        goals["body"] = max(-CLAMP["body"], min(CLAMP["body"], goals["body"] + planned))
        body = approach(self.pose.body, goals["body"], SLEW["body"] * dt)
        yaw = max(body - REL_MAX, min(body + REL_MAX, goals["yaw"]))
        lagged = self._body_at(now - BODY_LAG_S, body)
        self._lagged_body = lagged if abs(lagged - body) > 1e-6 else None
        if sustained:
            # Wait at the edge over this tick's body. A pinned look, planned for its destination, also
            # waits over the body as commanded BODY_LAG_S ago while it turns, a speed-ramped margin
            # inside it (S4). Face and object pursuit are left to their stance's comfort: clamping a
            # pursuing head holds back the gaze the stance is planned from, and the body then stops
            # and restarts (test_pursuit_against_a_lagging_body_is_measured_not_clamped measures it).
            speed = (body - self.pose.body) / dt if dt > 0 else 0.0
            edges = [(body, 0.0)]
            if self._lagged_body is not None and destination is not None:
                edges.append((lagged, turn_margin(speed)))
            for b, margin in edges:
                if margin or not self.reach.goal_clear({**goals, "yaw": yaw, "body": b}):
                    reach = max(0.0, gaze_reach(goals, b, yaw - b) - margin)
                    yaw = max(b - reach, min(b + reach, yaw))
        goals["yaw"] = yaw
        return body, planned

    def _body_at(self, t: float, default: float) -> float:
        """The body this writer commanded at time ``t`` (interpolated), or ``default`` without history."""
        history = self._body_history
        if not history or t >= history[-1][0]:
            return default if not history else history[-1][1]
        if t <= history[0][0]:
            return history[0][1]
        for (t0, b0), (t1, b1) in zip(history, list(history)[1:], strict=False):
            if t0 <= t <= t1:
                return b0 + (b1 - b0) * (t - t0) / (t1 - t0) if t1 > t0 else b1
        return history[-1][1]

    async def run(self, mini):
        """The only writer: a step every 20 ms, sent at once.

        The robot takes the newest target 50 times a second by a clock of its own and smooths nothing, so a target that comes a
        little early or late is skipped or held twice, and that is seen as a tremor. With ``halfway`` the steps keep to an even
        clock, and between two of them the pose halfway goes out too. Then something new arrives every 10 ms.
        """
        previous = clock = time.monotonic()
        self.sent = None
        while True:
            now = time.monotonic()
            if getattr(mini, 'pause_motion', False):
                previous = clock = now
                self.sent = None
                if self.stalls is not None:
                    self.stalls.rest()
                await asyncio.sleep(.02)
                continue
            before = self.pose
            p = self.step(now, now - previous)
            previous = now
            if self.halfway:
                if now - clock > STEP_S / 2:
                    clock = now  # held up for that long, the clock goes on from here. It never catches up
                # Only from a pose that the robot has: not after a rest, a lost link or a new start from where the body was measured.
                middle = self._between(before, p) if before is self.sent and self.enabled else None
                due = clock + LEAD_S + STEP_S / 2
                if middle is not None:
                    await _until(clock + LEAD_S)
                    if time.monotonic() + GAP_S < due and self._may_send(mini, p):
                        self._send(mini, middle)
                        due = max(due, time.monotonic() + GAP_S)
                await _until(due)
            if self._may_send(mini, p):
                self._send(mini, p)
                self.movements.written(self._movement_frame, now)
                if self._finished_gesture:
                    if self.gesture_listener and self._permits(self._finished_gesture):
                        self.gesture_listener(self._finished_gesture, "completed")
                    self._finished_gesture = None
                for ident, effect in tuple(self._started_effects.items()):
                    if self.gesture_listener and effect.value == "perform_gesture" and self._permits(effect):
                        self.gesture_listener(effect, "first_writer_output")
                    if self._permits(effect) and self.target_listener is not None:
                        self.target_listener(effect, now)
                    self._started_effects.pop(ident, None)
            else:
                self.sent = None
                if self.stalls is not None:
                    self.stalls.rest()
            self.ticks += 1
            # Never issue two writes back-to-back after a slow SDK call.
            if self.halfway:
                clock += STEP_S
                if time.monotonic() > clock:
                    clock = time.monotonic() + GAP_S
                await _until(clock)
            else:
                await asyncio.sleep(max(.01, 0.02 - (time.monotonic() - now)))

    def _may_send(self, mini, p: Pose) -> bool:
        """Whether this step still counts. While it waited for its moment the motors may have been taken away, or the body
        taken up anew from where it was measured."""
        return self.enabled and self.pose is p and not getattr(mini, 'pause_motion', False)

    def _between(self, a: Pose, b: Pose) -> Pose | None:
        """The pose halfway from one step to the next, or None when there is no way to go or the shell is in it.

        Half the way in half the time is no faster than the step, and every limit on an axis or between two holds. The room
        above the shell need not: there may be less in the middle than at both ends. Then the step goes out by itself.
        """
        if a == b:
            return None
        middle = Pose(*((getattr(a, f) + getattr(b, f)) / 2 for f in FIELDS))
        first, gap, last = (self.reach.escape_gap({k: getattr(p, k) for k in _SHELL_KEYS}) for p in (a, middle, b))
        return middle if gap >= min(CLEARANCE_MM, first, last) - self.reach.escape_noise else None

    def _send(self, mini, p: Pose) -> None:
        from reachy_mini.utils import create_head_pose

        self.sent = p
        try:
            mini.set_target(
                head=create_head_pose(
                    x=p.x,
                    y=p.y,
                    z=p.z,
                    roll=p.roll,
                    pitch=p.pitch,
                    yaw=p.yaw,
                    degrees=True,
                ),
                body_yaw=math.radians(p.body),
                antennas=np.deg2rad([p.right, p.left]),
            )
        except Exception as exc:
            self.movements.fail("motor writer failed (" + type(exc).__name__ + ")", time.monotonic())
            raise
        if self.stalls is not None:
            self.stalls.order(up=self.body.state is not BodyState.ASLEEP)


async def _until(at: float) -> None:
    await asyncio.sleep(max(0., at - time.monotonic()))


def pose_from_measurement(matrix, state: dict) -> Pose:
    """SDK head matrix plus daemon body yaw/antennas (radians) as a writer Pose."""
    matrix = np.asarray(matrix, dtype=float)
    r, p, y = Rotation.from_matrix(matrix[:3, :3]).as_euler("xyz", degrees=True)
    antennas = state.get("antennas_position") or [0, 0]
    return Pose(
        float(r),
        float(p),
        float(y),
        math.degrees(state.get("body_yaw") or 0),
        *(float(a) for a in np.rad2deg(antennas)),
        *(float(t) for t in matrix[:3, 3]),
    )


def initial_pose(mini, state: dict) -> Pose:
    return pose_from_measurement(mini.get_current_head_pose(), state)


@dataclass(frozen=True, slots=True)
class FrameSnapshot:
    sequence: int
    received_at: float  # receipt estimate, not exposure timestamp
    frame: np.ndarray


class FaceTracker:
    FPS = 15
    AIM_HEIGHT = 0.40

    def __init__(self, *, calibration=None):
        self.calibration = calibration
        self.detector = FaceDetector()
        self.frames = 0
        self.detections = 0
        self.last_frame = time.monotonic()
        self._frame = None
        self._detected_frame = None
        self._frame_sequence = 0
        self._offered = None
        self._frame_ready = asyncio.Event()
        self._detecting = False
        self.last_detection = -math.inf
        self.fault = None

    @property
    def available(self):
        return (self._detecting and self.fault is None
                and 0 <= time.monotonic() - self.last_detection <= Attention.FRESH_S)

    def offer_frame(self, frame, *, received_at, sequence, pose=None, commanded_yaw=None):
        """Latest-only ingress from the runtime's sole camera reader."""
        if self.fault is not None or sequence <= self.frames:
            return
        self.frames = sequence
        self.last_frame = received_at
        self._frame_sequence = sequence
        self._frame = (received_at, frame)
        self._offered = (sequence, received_at, frame, pose, commanded_yaw)
        self._frame_ready.set()

    async def run_offered(self, mini, motion):
        """Detect offered frames only; a detector fault leaves camera/voice alive."""
        try:
            await self.detector.start()
            self._detecting = True
            while True:
                await self._frame_ready.wait()
                self._frame_ready.clear()
                item, self._offered = self._offered, None
                if item is None:
                    continue
                sequence, received, frame, pose, commanded_yaw = item
                if not 0 <= time.monotonic() - received <= Attention.FRESH_S:
                    continue
                candidates = await self.detect(frame, received, mini, pose=pose)
                if 0 <= time.monotonic() - received <= Attention.FRESH_S:
                    self._detected_frame = FrameSnapshot(sequence, received, frame)
                    motion.observation = Observation(sequence, received, candidates, commanded_yaw,
                                                     pose[2] if commanded_yaw is not None else None)
                    self.last_detection = received
                    self.detections += bool(candidates)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.fault = "face_detector_failed"
            # The stream's own eyes find faces without this detector, so whether to follow them stays as it was asked.
            eyes = getattr(getattr(getattr(motion, "body_policy", None), "stream", None), "eyes", None)
            if eyes is None:
                motion.tracking = motion.expression.tracking = False
                motion._local_tracking = False
            logging.getLogger("reachy.attention").warning(
                "Face detector unavailable; %s until app restart",
                "local tracking disabled" if eyes is None else "only the live eyes find faces"
            )
        finally:
            self._detecting = False
            self._frame = self._offered = self._detected_frame = None
            motion.observation = motion.face = None
            await self.detector.close()
        # A handled detector failure must not terminate the supervising app.
        await asyncio.Future()

    def get_snapshot(self, *, detected=False):
        latest = self._detected_frame if detected else (
            FrameSnapshot(self._frame_sequence, *self._frame) if self._frame is not None else None)
        if latest is None or not 0 <= time.monotonic()-latest.received_at <= Attention.FRESH_S:
            return None
        # A view protects downstream consumers from accidental in-place writes.
        view = latest.frame.view()
        view.setflags(write=False)
        return FrameSnapshot(latest.sequence, latest.received_at, view)

    def get_frame(self):
        """Non-consuming latest camera frame for the conversational vision feed."""
        latest = self._frame
        if latest is None or time.monotonic() - latest[0] > Attention.FRESH_S:
            return None
        return latest[1]

    async def detect(self, frame, received_at, mini, *, pose=None):
        candidates = []
        width, height = self.detector.SIZE
        for detection in await self.detector.detect(frame, received_at):
            bx, by, bw, bh, confidence, *landmarks = detection
            tilt = None
            if landmarks and pose is not None and self.calibration is not None:
                from loopy.perception.puppy_tilt import eye_line_tilt
                tilt = eye_line_tilt(landmarks[0], pose, self.calibration)
            x, y = bx / width, by / height
            w, h = bw / width, bh / height
            # Use a stable upper-face anchor if Mesh misses a frame. A valid
            # eye pair refines the bearing without adding a pitch offset.
            center_x = x + w * 0.5
            center_y = y + h * self.AIM_HEIGHT
            if tilt is not None:
                # Keep the stable box center as the anchor when the person turns
                # or Mesh drops a frame. The eye midpoint refines half the offset.
                eye_center = (landmarks[0][0][0] + landmarks[0][1][0]) / 2
                center_x = (center_x + eye_center) / 2
                eye_y = (landmarks[0][0][1] + landmarks[0][1][1]) / 2
                if y + .2 * h <= eye_y <= y + .6 * h:
                    center_y = eye_y
            u = max(1, min(frame.shape[1] - 1, center_x * frame.shape[1]))
            v = max(1, min(frame.shape[0] - 1, center_y * frame.shape[0]))
            if self.calibration is not None and pose is not None:
                yaw, pitch = self.calibration.gaze(pose, v * 1000 / frame.shape[0], u * 1000 / frame.shape[1])
            else:
                matrix = mini.look_at_image(u, v, perform_movement=False)
                _, pitch, yaw = Rotation.from_matrix(matrix[:3, :3]).as_euler("xyz", degrees=True)
            candidates.append(Candidate(x, y, w, h, confidence, float(yaw), float(pitch), tilt))
        return tuple(candidates)

    async def run(self, mini, motion):
        try:
            await self.detector.start()
            while True:
                started = time.monotonic()
                # Supported GStreamer backends pull a fresh sample (not a cached
                # image). No frame queue or image copy is retained by attention.
                frame = await asyncio.to_thread(mini.media.get_frame)
                if frame is not None:
                    self.frames += 1
                    self.last_frame = time.monotonic()
                    self._frame_sequence = self.frames
                    self._frame = (self.last_frame, frame)
                    candidates = await self.detect(frame, self.last_frame, mini)
                    self._detected_frame = FrameSnapshot(self.frames, self.last_frame, frame)
                    motion.observation = Observation(self.frames, self.last_frame, candidates)
                    self.detections += bool(candidates)
                await asyncio.sleep(max(0, 1 / self.FPS - (time.monotonic() - started)))
        finally:
            self._frame = self._detected_frame = None
            await self.detector.close()
