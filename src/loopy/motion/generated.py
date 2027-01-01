"""Simulator gesture generation and preflight, outside the motor writer."""
from __future__ import annotations

import asyncio
import copy
import json
import math
import os
import re
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from loopy.motion.body import Pose
from loopy.motion.expression import CLAMP, SLEW
from loopy.motion.pose_goals import FPS, MAX_SECONDS, PoseGoals
from loopy.motion.view import PATH_AXES, safe_pose

TORSO_TICKS = 13  # the head must also clear a torso still 0.26 s behind its command


class GestureWorker:
    def __init__(self, root, *, pose_goals=False):
        self.root = root
        self.pose_goals = pose_goals
        self.process = None
        self.info = {}
        self.lock = asyncio.Lock()
        self.jobs = set()

    async def start(self):
        python = os.environ.get("LOOPY_GESTURE_PYTHON") or str(
            Path.home() / ".local/share/loopy/gesture-venv/bin/python")
        self.process = await asyncio.create_subprocess_exec(
            python, "-u", self.root / "tools/dev/gesture_worker.py",
            *(["--pose-goals"] if self.pose_goals else []),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, limit=2**22)
        hello = await asyncio.wait_for(self.read(), 600)
        expected = "pose-goals-residual-500" if self.pose_goals else "gesture-intent-v8-step-20-residual-500"
        if hello.get("models") != expected or not hello.get("ready"):
            raise RuntimeError("gesture_worker_not_ready")
        self.info = hello
        return hello

    async def read(self):
        line = await self.process.stdout.readline()
        if not line:
            raise RuntimeError("gesture_worker_closed")
        return json.loads(line)

    async def generate(self, instruction, pose):
        # Cancel waiting requests freely. Once sent, always drain the matching reply.
        await self.lock.acquire()
        async def exchange():
            try:
                origin = asdict(pose)
                payload = {"pose": origin}
                if isinstance(instruction, PoseGoals):
                    payload.update(instruction.conditioning(origin))
                else:
                    payload["instruction"] = instruction
                self.process.stdin.write(json.dumps(payload, allow_nan=False).encode() + b"\n")
                await self.process.stdin.drain()
                return await self.read()
            finally:
                self.lock.release()
        job = asyncio.create_task(exchange())
        self.jobs.add(job)
        def finished(done):
            self.jobs.discard(done)
            if not done.cancelled():
                done.exception()
        job.add_done_callback(finished)
        return await asyncio.shield(job)

    async def close(self):
        if self.process and self.process.returncode is None:
            self.process.kill()
            await self.process.wait()
        if self.jobs:
            await asyncio.gather(*self.jobs, return_exceptions=True)


def same_pose(a, b):
    return all(abs(getattr(a, k) - getattr(b, k)) <= (.001 if k in ("x", "y", "z") else 2.)
               for k in CLAMP)


def relative_degrees(instruction):
    """A literal 'by N degrees' is a relative distance even if ER paraphrases it."""
    match = re.search(r"\b(?:turn|look|rotate|tilt|nod|shake|pitch|yaw|roll)\b[^.!?;]{0,100}?"
                      r"\bby\s+(\d+(?:\.\d+)?)\s*(?:degrees?\b|°)", instruction, re.I)
    return float(match[1]) if match else None


def measured_pose(state):
    head = state["head_pose"]
    right, left = state["antennas_position"]
    if state["control_mode"] != "enabled":
        raise ValueError("motors_unavailable")
    pose = Pose(*(math.degrees(head[k]) for k in ("roll", "pitch", "yaw")),
                *(math.degrees(v) for v in (state["body_yaw"], right, left)),
                *(head[k] for k in ("x", "y", "z")))
    if not all(map(math.isfinite, asdict(pose).values())):
        raise ValueError("pose_unavailable")
    return pose


def prepare_clip(data, origin, check, scale=1., schedule=()):
    from reachy_mini.motion.recorded_move import RecordedMove

    from loopy.motion.motion import RecordedRequest
    from loopy.motion.moves import MoveSpec, MoveTake

    times = np.asarray(data["time"])
    if not (2 <= len(times) <= 751 and np.allclose(times, np.arange(len(times)) / 25)):
        raise ValueError("invalid_duration")
    move = RecordedMove(data)
    spec = MoveSpec("generated", "perform_gesture", scale=scale, keep_gaze=False, auto=False,
                    timed_goals=bool(schedule))
    expected = {tick: target for _, arrival, end, target in schedule for tick in range(arrival * 2, end * 2 + 1)}
    if schedule and len(times) != schedule[-1][2] + 1:
        raise ValueError("invalid_duration")
    take = MoveTake(move, spec, 1., 1., 0.)

    def samples():
        for tick in range(2 * len(times) - 1):
            off = take.offsets(tick / 50)
            yield Pose(**{k: getattr(origin, k) + getattr(off, k) for k in CLAMP})

    validate_path(samples(), origin, check, expected)
    return RecordedRequest(move, spec, 1.)


def torso_history(motion):
    """The torso as this writer commanded it over the last 0.26 s, oldest first. None if unrecorded."""
    recorded = getattr(motion, "_body_at", None)
    return recorded and [recorded(motion.now - (TORSO_TICKS - i) / 50, motion.pose.body) for i in range(TORSO_TICKS)]


def validate_path(samples, origin, check, expected, torso=None, limits=CLAMP):
    """Raise unless every sample clears the shell, the slew limits and the linkage.

    ``torso`` is the commanded body yaw of the ticks before the first sample, oldest
    first. It defaults to the check's own history, else to a torso at rest at ``origin``.
    ``limits`` are wider only for a turn that takes the torso along as far as it goes.
    """
    from reachy_mini.kinematics.analytical_kinematics import AnalyticalKinematics

    ik = AnalyticalKinematics(automatic_body_yaw=False)
    previous = origin
    if torso is None:
        torso = getattr(check, "torso", None) or [origin.body]
    lag = list(torso)[-TORSO_TICKS:]
    lag = lag[:1] * (TORSO_TICKS - len(lag)) + lag
    matrix = np.eye(4)
    start = check.now
    for tick, p in enumerate(samples):
        at = tick / 50
        if tick in expected and any(abs(getattr(p, k) - expected[tick][k]) > (
                .0005 if k in ("x", "y", "z") else .5) for k in CLAMP):
            raise ValueError("pose_goal_missed")
        if any(not math.isfinite(getattr(p, k)) or abs(getattr(p, k)) > max(limit, abs(getattr(origin, k))) + 1e-12
               or abs(getattr(p, k) - getattr(previous, k)) > SLEW[k] / 50 + 1e-6
               for k, limit in limits.items()):
            raise ValueError("pose_or_rate_limit")
        v = {k: getattr(p, k) for k in PATH_AXES}
        check.now = start + at
        if (not safe_pose(p, check.goal_clear) or not safe_pose(replace(p, body=lag.pop(0)), check.goal_clear)
                or not check.clear(v)):
            raise ValueError("clearance")
        check.commit(v, check.now)
        lag.append(p.body)
        matrix[:3, :3] = Rotation.from_euler("xyz", [p.roll, p.pitch, p.yaw], degrees=True).as_matrix()
        matrix[:3, 3] = (p.x, p.y, p.z)
        if not np.all(np.isfinite(ik.ik(matrix, body_yaw=math.radians(p.body)))):
            raise ValueError("inverse_kinematics")
        previous = p


def rehearsal_check(check, torso=None):
    """A private copy of the writer's shell check, with its recent torso history if given."""
    rehearsal = copy.copy(check)
    rehearsal.servo = copy.deepcopy(check.servo)
    if torso is not None:
        rehearsal.torso = list(torso)
    return rehearsal


def limit_goal_speed(goals, origin, limits=CLAMP):
    """Lengthen only travel that exceeds the per-axis slew in the eased reference."""
    previous = origin
    steps = []
    for waypoint, (_, _, _, target) in zip(goals.waypoints, goals.schedule(origin), strict=True):
        # A look around or a followed object may have left the head farther aside. It may stay there.
        if any(abs(target[k]) > max(limits[k], abs(origin[k])) + 1e-12 for k in limits):
            raise ValueError("pose_or_rate_limit")
        # The steepest 50 Hz step is adjacent to the midpoint of the cosine ease.
        travel = waypoint.travel
        distance_s = max(abs(target[k] - previous[k]) / SLEW[k] for k in SLEW)
        if distance_s * FPS * math.sin(math.pi / (2 * travel)) > 1 + 1e-9:
            travel = math.ceil(distance_s * FPS * math.pi / 2)
        steps.append(replace(waypoint, travel=travel) if travel != waypoint.travel else waypoint)
        previous = target
    if sum(w.travel + w.hold for w in steps) > FPS * MAX_SECONDS:
        raise ValueError("pose_or_rate_limit")
    return goals if tuple(steps) == goals.waypoints else type(goals)(tuple(steps))


def fit_pose_goals(goals, origin, check, anchor=None, limits=CLAMP):
    """Shorten shell-limited legs until the reference clears from both origins."""
    state = asdict(origin)
    delta = {k: getattr(anchor, k) - v for k, v in state.items()} if anchor and anchor != origin else {}

    def clears(plan):
        poses = (Pose(**sample) for sample in plan.samples(state, samples_per_tick=2))
        try:
            validate_path(poses, origin, rehearsal_check(check), {}, limits=limits)
            if delta:
                # Generated moves are offsets from the measurement, played from the writer pose.
                shifted = (Pose(**{k: v + delta[k] for k, v in sample.items()})
                           for sample in plan.samples(state, samples_per_tick=2))
                validate_path(shifted, anchor, rehearsal_check(check), {}, limits=limits)
        except ValueError as exc:
            if str(exc) != "clearance":
                raise
            return False
        return True

    if clears(goals):
        return goals
    accepted = []
    previous = state
    for waypoint in goals.waypoints:
        prefix = type(goals)((*accepted, waypoint))
        if not clears(prefix):
            low, high = 0., 1.
            for _ in range(8):
                mid = (low + high) / 2
                candidate = waypoint.shorten(state, previous, mid, goals.axes)
                if clears(type(goals)((*accepted, candidate))):
                    low = mid
                else:
                    high = mid
            # Leave a small margin for measured vs commanded anchor error.
            waypoint = waypoint.shorten(state, previous, low * .98, goals.axes)
            prefix = type(goals)((*accepted, waypoint))
            if not clears(prefix):
                raise ValueError("clearance")
        accepted.append(waypoint)
        previous = tuple(prefix.schedule(state))[-1][3]
    if all(target == state for _, _, _, target in prefix.schedule(state)):
        raise ValueError("clearance")
    return prefix


def fit_clip(result, origin, check, schedule=()):
    # Preserve explicit amplitudes and absolute endpoints. For an unspecified
    # excursion, try smaller versions only after the full trajectory fails.
    fixed = {"absolute_deg", "excursion_deg"} & result["intent"].keys()
    for scale in ((1.,) if fixed or schedule else (1., .75, .5)):
        rehearsal = rehearsal_check(check)
        try:
            return prepare_clip(result["move"], origin, rehearsal, scale, schedule)
        except ValueError as exc:
            if str(exc) not in {"clearance", "pose_or_rate_limit", "inverse_kinematics"}:
                raise
            failure = exc
    raise failure


class GeneratedGestures:
    def __init__(self, worker, read_state, host, report):
        self.worker, self.read_state, self.host, self.report = worker, read_state, host, report
        self.effect = self.task = None
        self.last = "none"
        self.last_gesture = None

    def note(self, status, **details):
        self.last = status
        self.report(self.effect, status, details)

    def cancel(self, reason):
        effect = self.effect
        if effect is None:
            return
        if self.task:
            self.task.cancel()
        self.note(reason)
        self.effect = None
        self.host.motion.generating = None
        self.host.runtime.revoke_effect(effect.id, scope=effect.scope)

    def submit(self, effect, instruction, *, user_words=""):
        self.effect = effect
        self.last_gesture = None
        self.note("queued")
        requested = relative_degrees(user_words)
        if isinstance(instruction, str):
            if requested is None:
                requested = relative_degrees(instruction)
            if requested is not None:
                instruction += f" The relative excursion must be exactly {requested:g} degrees."
        self.task = asyncio.create_task(self.run(effect, instruction, requested))

    async def sample(self):
        return measured_pose(await asyncio.to_thread(self.read_state))

    async def run(self, effect, instruction, requested):
        motion = self.host.motion
        try:
            async with asyncio.timeout(max(0., effect.start_before - time.monotonic())):
                while motion.braking:
                    await asyncio.sleep(.02)
                origin = await self.sample()
                await asyncio.sleep(.1)
                if not same_pose(origin, await self.sample()) or not same_pose(origin, motion.pose):
                    raise ValueError("pose_moving")
                schedule = ()
                warning = None
                if isinstance(instruction, PoseGoals):
                    state = asdict(origin)
                    requested_goals = instruction
                    if requested is not None and not instruction.has_excursion(state, requested):
                        raise ValueError("angle_constraint_lost")
                    planned_anchor = motion.pose
                    bounded = instruction.clamp_targets(state, asdict(planned_anchor))
                    if bounded != instruction:
                        changed = {axis for before, after in zip(instruction.waypoints, bounded.waypoints, strict=True)
                                   for (axis, value), (_, bound) in zip(before.target, after.target, strict=True)
                                   if value != bound}
                        self.note("clamped", reason="height_limit" if changed == {"height_mm"} else "axis_limit",
                                  requested=instruction.trace_goals()["goals"],
                                  accepted=bounded.trace_goals()["goals"])
                        instruction = bounded
                    timed = limit_goal_speed(instruction, state)
                    if timed != instruction:
                        self.note("retimed", reason="rate_limit", requested=instruction.trace_goals()["goals"],
                                  accepted=timed.trace_goals()["goals"])
                        instruction = timed
                    fitted = await asyncio.to_thread(fit_pose_goals, instruction, origin, rehearsal_check(motion.reach),
                                                     planned_anchor)
                    if fitted != instruction:
                        self.note("clamped", reason="clearance", requested=instruction.trace_goals()["goals"],
                                  accepted=fitted.trace_goals()["goals"])
                    instruction = fitted
                    warning = requested_goals.clamp_warning(fitted)
                    schedule = tuple(instruction.schedule(state))
                result = await self.worker.generate(instruction, origin)
                if "error" in result:
                    raise ValueError(result["error"])
                self.last_gesture = result["intent"]["gesture"]
                self.note("generated", generation_s=result["generation_s"], intent=result["intent"])
                if not schedule and requested is not None and result["intent"].get("excursion_deg") != [requested, requested]:
                    raise ValueError("angle_constraint_lost")
                check = rehearsal_check(motion.reach)
                anchor = motion.pose
                try:
                    clip = await asyncio.to_thread(fit_clip, result, anchor, check, schedule)
                except ValueError as exc:
                    if str(exc) not in {"clearance", "pose_or_rate_limit"} or not schedule or "reference_move" not in result:
                        raise
                    # Remove the learned residual when it alone crosses the shell.
                    # Verify the eased motion at the playback anchor, including holds.
                    clip = await asyncio.to_thread(prepare_clip, result["reference_move"], anchor,
                                                   rehearsal_check(check), schedule=schedule)
                    self.note("residual_limited", reason=str(exc))
                if not same_pose(origin, await self.sample()) or motion.pose != anchor:
                    raise ValueError("pose_changed")
                if not self.host.outputs.start_gesture(effect, clip):
                    raise ValueError("busy_or_expired")
                self.note("admitted", amplitude_scale=clip.spec.scale, **({"warning": warning} if warning else {}))
            # The writer reports its own first write and completion. A revoked effect
            # or a displaced take must never acquire a completed receipt.
            take = motion.take
            while motion.take is take and self.host.runtime.permits(effect):
                await asyncio.sleep(.02)
            if self.effect == effect:
                self.note("interrupted")
        except TimeoutError:
            self.note("expired")
        except ValueError as exc:
            reason = str(exc)
            self.note("rejected", reason=reason if reason in {
                "pose_moving", "pose_changed", "motors_unavailable", "pose_unavailable", "generation_failed",
                "pose_goal_missed", "angle_constraint_lost", "unsupported_or_infeasible", "invalid_duration",
                "pose_or_rate_limit", "clearance", "inverse_kinematics", "busy_or_expired"} else "invalid_clip")
        except Exception as exc:
            self.note("unavailable", reason=type(exc).__name__)
        finally:
            if self.effect == effect:
                self.effect = None
                motion.generating = None

    def writer_event(self, effect, status):
        if self.effect == effect:
            self.note(status)
            if status == "completed":
                self.effect = None
