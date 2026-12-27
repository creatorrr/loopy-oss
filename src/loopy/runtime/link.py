"""Verified motion recovery after a robot link loss, and the outage policy.

On the lossy Wi-Fi link the SDK declares its connection dead whenever no state
message arrives for about one second (``WSClient._check_alive``). The socket
normally stays open and recovers by itself a few seconds later, but the guarded
motor service latched motion off until a manual restart. Evidence and design:
research/measurements/network-blip-recovery-2026-09-27.md.

``MotionRecovery`` re-enables the single ``Motion.run`` writer only from
independent evidence that the link is healthy again and the robot is where the
writer will command it:

- the SDK receives fresh state messages continuously for a settle window
  (observed through its public receive event), its own alive flag is not false,
  and its socket and receiver thread are up;
- a fresh daemon read: same hardware id, no other app, daemon ready, and the
  motors still enabled (this module never changes torque);
- a sane, still, measured pose on which the SDK stream and the daemon agree.

Motion is then re-seeded from that measured pose, so no stale target or old
trajectory can replay, and the same writer resumes. Asleep stays held where it
is. With the streaming body, one that was awake and is still where it was sent
goes on from there, and one that was told to sleep meanwhile lies down; any
other awake body lifts with the ordinary wake trajectory from the measured pose.
Recoveries are bounded; when verification fails the latch stays.
Nothing here writes a target, calls goto_target/play_move, changes gains or
torque, or edits vendor code. A dead SDK socket may be replaced by a new SDK
client to the same daemon, verified against the same hardware id.
"""
from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from loopy.motion.motion import head_error_deg, pose_from_measurement
from loopy.runtime.runtime import State

LOG = logging.getLogger("loopy.link")

# Motion withdrawn for these reasons may come back after verification. Every
# other withdrawal (motor control changed, tracking fault, telemetry missing,
# local fault) keeps its latch until an attended restart.
RECOVERABLE_MOTION_FAULTS = frozenset({"sdk_connection_lost", "robot_health_unavailable",
                                       "robot_unavailable"})
# Sanity bounds for a measured pose, in degrees and metres. They reject garbage
# (NaN, wrong units, a wild reading), not unusual but real poses: the tucked
# sleep pose has antennas near +-175 degrees and is well inside them.
POSE_LIMITS_DEG = {"roll": 45.0, "pitch": 45.0, "yaw": 120.0, "body": 190.0,
                   "right": 200.0, "left": 200.0}
TRANSLATION_LIMIT_M = 0.08
SOCKET_STATES = frozenset({"CONNECTING", "OPEN", "CLOSING", "CLOSED"})
NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve".split()


@dataclass(frozen=True, slots=True)
class RecoveryConfig:
    look_s: float = 0.1              # how often it looks whether motion is latched
    interval_s: float = 1.0          # pause after a check that failed, but for a window that did not hold
    settle_s: float = 3.0            # continuous fresh SDK state; longer than one SDK alive cycle (~2 s)
    max_gap_s: float = 0.5           # longest gap between state messages inside the window
    max_recoveries: int = 3          # automatic recoveries per window
    window_s: float = 600.0
    probation_s: float = 10.0        # a new transport fault this soon means the recovery did not hold
    max_failed_recoveries: int = 2   # consecutive recoveries that did not hold before giving up
    stale_reconnect_s: float = 30.0  # an open but silent SDK socket is replaced after this long
    max_reconnects: int = 3          # SDK reconnection attempts per window
    still_head_deg: float = 1.5      # head must not move during the settle window
    agree_head_deg: float = 3.0      # SDK stream and daemon HTTP head orientation
    agree_translation_m: float = 0.005
    agree_antenna_deg: float = 6.0
    near_deg: float = 5.0            # head and torso this near to the last command have stayed up
    near_m: float = 0.01
    ears_deg: float = 110.0          # farther round than she puts an ear herself, and from there only the lift is gentle


@dataclass(frozen=True, slots=True)
class OutagePolicy:
    """Robot-unavailable state instead of exiting (``--robot-outage wait``)."""
    grace_s: float = 15.0        # voice continues this long with fresh microphone audio
    poll_s: float = 3.0          # health poll period while the robot is unavailable
    mic_return_s: float = 30.0   # after the robot verifies again, wait this long for its microphone
    stall_verdict_s: float = 10.0  # a microphone stall with a healthy-looking link is fatal after this


def sdk_transport(client) -> dict:
    """Bounded SDK facts through getattr; None when this SDK version hides one."""
    socket = getattr(client, "_ws", None)
    state = getattr(getattr(socket, "state", None), "name", None)
    receiver = getattr(client, "_recv_thread", None)
    alive = getattr(client, "_is_alive", None)
    close_code = getattr(socket, "close_code", None)
    return {"sdk_alive": alive if type(alive) is bool else None,
            "socket_state": state if state in SOCKET_STATES else ("CLOSED" if client is not None
                                                                 and socket is None else None),
            "close_code": close_code if type(close_code) is int and 1000 <= close_code <= 4999 else None,
            "receiver_alive": receiver.is_alive() if receiver is not None else None}


def _finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _rotation_deg(a, b) -> float:
    return float(np.degrees((Rotation.from_matrix(a).inv() * Rotation.from_matrix(b)).magnitude()))


def daemon_head_matrix(head: dict) -> np.ndarray:
    """The daemon's /api/state/full head_pose (radians, metres) as a 4x4 matrix."""
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("xyz", [head["roll"], head["pitch"], head["yaw"]]).as_matrix()
    matrix[:3, 3] = [head["x"], head["y"], head["z"]]
    return matrix


def _moved(before, after, config: RecoveryConfig) -> bool:
    """Whether the head is somewhere else than before. A sample that cannot be read counts as moved."""
    try:
        return not (_rotation_deg(before[:3, :3], after[:3, :3]) <= config.still_head_deg
                    and float(np.max(np.abs(before[:3, 3] - after[:3, 3]))) <= config.agree_translation_m)
    except (IndexError, TypeError, ValueError):  # nothing there, or no pose
        return True


def verify_measurement(before, after, state: dict, sdk_antennas, config: RecoveryConfig) -> str | None:
    """None when two SDK head samples and a daemon read describe one still, sane pose."""
    if before is None or after is None:
        return "pose_unavailable"
    before, after = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    if before.shape != (4, 4) or after.shape != (4, 4) or not (
            np.all(np.isfinite(before)) and np.all(np.isfinite(after))):
        return "pose_not_finite"
    head = state.get("head_pose")
    if not isinstance(head, dict) or not all(_finite(head.get(k)) for k in ("x", "y", "z", "roll", "pitch", "yaw")):
        return "daemon_pose_incomplete"
    antennas = state.get("antennas_position")
    if (not isinstance(antennas, (list, tuple)) or len(antennas) != 2 or not all(map(_finite, antennas))
            or not _finite(state.get("body_yaw"))):
        return "daemon_pose_incomplete"
    if _moved(before, after, config):
        return "pose_moving"
    daemon = daemon_head_matrix(head)
    if (_rotation_deg(after[:3, :3], daemon[:3, :3]) > config.agree_head_deg
            or float(np.max(np.abs(after[:3, 3] - daemon[:3, 3]))) > config.agree_translation_m):
        return "pose_disagrees"
    if sdk_antennas is not None:
        try:
            gap = max(abs(math.degrees(float(a) - float(b))) for a, b in zip(sdk_antennas, antennas, strict=True))
        except (TypeError, ValueError):
            return "antennas_unavailable"
        if not math.isfinite(gap) or gap > config.agree_antenna_deg:
            return "antennas_disagree"
    pose = pose_from_measurement(after, state)
    if any(abs(getattr(pose, field)) > limit for field, limit in POSE_LIMITS_DEG.items()) or any(
            abs(getattr(pose, field)) > TRANSLATION_LIMIT_M for field in ("x", "y", "z")):
        return "pose_out_of_range"
    return None


def _disconnect(client) -> None:
    try:
        client.disconnect()
    except Exception:
        pass


class SdkLink:
    """Read-only view of the SDK control client, plus bounded replacement.

    Freshness uses the client's public ``head_pose_received`` event, which the
    SDK sets for every head-pose message and otherwise only waits on during its
    initial connection. Clearing it never touches the SDK's own heartbeat.
    """

    def __init__(self, mini, *, host: str, port: int = 8000, expected_id: str | None = None,
                 connect=None, simulator=False):
        self.mini, self.host, self.port, self.expected_id = mini, host, port, expected_id
        self.simulator = simulator
        self._connect = connect or self._default_connect

    @property
    def client(self):
        return getattr(self.mini, "client", None)

    def transport(self) -> dict:
        return sdk_transport(self.client)

    def dead(self) -> bool:
        """Definitively gone: the socket closed or its receiver thread ended."""
        facts = self.transport()
        return facts["socket_state"] in ("CLOSING", "CLOSED") or facts["receiver_alive"] is False

    def stream_fresh(self, window_s: float, max_gap_s: float, *, still=lambda: True, clock=time.monotonic) -> bool:
        """Blocking (run off-loop): a head-pose message at least every max_gap_s for window_s, and ``still()`` at every one."""
        event = getattr(self.client, "head_pose_received", None)
        if not isinstance(event, threading.Event):
            return False
        end = None
        while True:
            event.clear()
            if not event.wait(max_gap_s) or not still():
                return False
            now = clock()
            end = now + window_s if end is None else end  # the window starts at the first fresh message
            if now >= end:
                return True

    def head_matrix(self):
        try:
            return np.array(self.mini.get_current_head_pose(), dtype=float)
        except Exception:
            return None

    def antennas(self):
        try:
            return list(self.client.get_current_joints()[1])
        except Exception:
            return None

    def connect(self):
        """Blocking (run off-loop): a new verified client; not yet installed."""
        return self._connect()

    def install(self, client):
        """Loop thread only, motion disabled: the writer now reaches ``client``."""
        old = self.client
        self.mini.client = client
        return old

    def _default_connect(self):
        from reachy_mini.io.ws_client import WSClient

        client = WSClient(self.host, self.port)
        try:
            client.wait_for_connection(timeout=5.0)
            status = client.get_status(wait=True, timeout=5.0)
            if self.simulator:
                from loopy.devices.health import verify_mockup
                verify_mockup(status.model_dump())
            else:
                hardware = getattr(status, "hardware_id", None)
                if self.expected_id is not None and hardware is not None and hardware != self.expected_id:
                    raise RuntimeError("Robot hardware identity mismatch")
        except BaseException:
            _disconnect(client)
            raise
        return client


class MotionRecovery:
    """One bounded verifier beside the writer; it flips state, never writes."""

    STABLE = (State.ASLEEP, State.OPENING, State.ENGAGED, State.CLOSING)
    AT_ONCE = ("sdk_state_stale", "pose_moving")  # the window did not hold, so the next one begins with the next message

    def __init__(self, host, sdk: SdkLink, read_health, *, config: RecoveryConfig | None = None,
                 clock=time.monotonic, wall=time.time):
        self.host, self.sdk, self.read_health = host, sdk, read_health
        self.config = config or RecoveryConfig()
        self.clock, self.wall = clock, wall
        self.state, self.reason = "idle", None
        self._recoveries: deque[float] = deque()
        self._reconnect_attempts: deque[float] = deque()
        self.recoveries = self.reconnects = self.faults = self.failed = 0
        self.last_recovered_at: float | None = None
        self.latched_at: float | None = None
        self._stale_since: float | None = None

    # -- facts ---------------------------------------------------------------
    def status(self) -> dict:
        now = self.clock()
        self._prune(now)
        return {"state": self.state, "reason": self.reason, "faults": self.faults,
                "recoveries": self.recoveries, "reconnects": self.reconnects,
                "failed_in_a_row": self.failed,
                "budget_remaining": max(0, self.config.max_recoveries - len(self._recoveries)),
                "latched_s": round(now - self.latched_at, 1) if self.latched_at is not None else None}

    def eligible(self) -> bool:
        host = self.host
        return (not getattr(host, "_closed", False) and getattr(host, "local_fault", None) is None
                and not host.motion.enabled and getattr(host, "motion_fault", None) in RECOVERABLE_MOTION_FAULTS
                and self.state not in ("exhausted", "blocked")
                and getattr(host, "robot_unavailable", None) is None)

    def note_fault(self) -> None:
        """Synchronous, from the writer's transport guard after it latched."""
        now = self.clock()
        self.faults += 1
        self.latched_at = now
        self._stale_since = None
        if self.state in ("exhausted", "blocked"):
            return
        if self.last_recovered_at is not None and now - self.last_recovered_at < self.config.probation_s:
            self.failed += 1
            if self.failed >= self.config.max_failed_recoveries:
                self._give_up("recovery_did_not_hold")
                return
        else:
            self.failed = 0
        self.state, self.reason = "waiting", "sdk_connection_lost"

    # -- lifetime --------------------------------------------------------------
    async def run(self) -> None:
        while True:
            await asyncio.sleep(self.config.look_s)
            if not self.eligible():
                continue
            if self.latched_at is None:
                self.latched_at = self.clock()
            if not await self.attempt() and self.reason not in self.AT_ONCE:
                await asyncio.sleep(self.config.interval_s)

    async def attempt(self) -> bool:
        """One bounded verification pass; True only when motion was re-enabled."""
        config, now = self.config, self.clock()
        self._prune(now)
        if len(self._recoveries) >= config.max_recoveries:
            self._give_up("recovery_budget_exhausted")
            return False
        if self.host.runtime.snapshot.state not in self.STABLE:
            return self._wait("runtime_transition")
        if self.sdk.dead() or (self._stale_since is not None
                               and now - self._stale_since >= config.stale_reconnect_s):
            await self._reconnect()
            return False
        before, moved = None, False

        def still() -> bool:
            """Asked at every message, so the window begins with a pose that came in it and ends with the first movement. What was
            known until now is from before the loss, and what comes first may have waited on the way since then."""
            nonlocal before, moved
            pose = self.sdk.head_matrix()
            before = pose if before is None else before
            moved = moved or _moved(before, pose, config)
            return not moved

        fresh = await asyncio.to_thread(self.sdk.stream_fresh, config.settle_s, config.max_gap_s, still=still)
        if not self.eligible():
            return False
        if not fresh and not moved:
            if self._stale_since is None:
                self._stale_since = self.clock()
            return self._wait("sdk_state_stale")
        self._stale_since = None
        if moved:
            return self._wait("pose_moving")
        if self.sdk.transport()["sdk_alive"] is False:
            return self._wait("sdk_alive_flag_false")
        try:
            state = await asyncio.to_thread(self.read_health)
        except Exception:
            # The health service owns fatal classification and its own logging.
            return self._wait("health_unverified")
        # The daemon may have taken its time, so what is taken up is a pose that came after its answer.
        fresh = await asyncio.to_thread(self.sdk.stream_fresh, 0.0, config.max_gap_s, still=still)
        if not self.eligible():
            return False
        if not isinstance(state, dict) or state.get("control_mode") != "enabled":
            self._block("motor_control_not_enabled")
            return False
        if not fresh:
            return self._wait("pose_moving" if moved else "sdk_state_stale")
        after = self.sdk.head_matrix()
        problem = verify_measurement(before, after, state, self.sdk.antennas(), config)
        if problem is not None:
            return self._wait(problem)
        # Re-check everything that can change across the awaits above.
        if self.host.runtime.snapshot.state not in self.STABLE:
            return self._wait("runtime_transition")
        if getattr(self.host, "health_fault", None) is not None:
            return self._wait("health_watch_unverified")  # Its latest periodic read failed.
        facts = self.sdk.transport()
        if facts["sdk_alive"] is False or self.sdk.dead():
            return self._wait("sdk_state_stale")
        self._resume(pose_from_measurement(after, state), now=self.clock())
        return True

    # -- transitions -----------------------------------------------------------
    def _resume(self, pose, *, now: float) -> None:
        host, motion = self.host, self.host.motion
        latched, fault = motion.pose, host.motion_fault
        offset = head_error_deg(latched, {"roll": math.radians(pose.roll), "pitch": math.radians(pose.pitch),
                                          "yaw": math.radians(pose.yaw)})
        near = (max(offset, abs(pose.body - latched.body)) <= self.config.near_deg
                and max(abs(getattr(pose, f) - getattr(latched, f)) for f in ("x", "y", "z")) <= self.config.near_m
                and max(abs(pose.right), abs(pose.left)) <= self.config.ears_deg)
        motion.reseed(pose)          # writes nothing; the next tick commands `pose`
        motion.enabled = True
        host.motion_fault = None
        self._recoveries.append(now)
        self.recoveries += 1
        self.last_recovered_at = now
        snapshot = host.runtime.snapshot
        resume = motion.take_up(snapshot.desired_awake and snapshot.state in (State.OPENING, State.ENGAGED), near)
        latched_s = now - self.latched_at if self.latched_at is not None else None
        host.motion_diagnostics = {**(host.motion_diagnostics or {}),
                                   "recovered_at_unix_s": round(self.wall(), 3),
                                   "recovered_from": fault,
                                   "latched_s": round(latched_s, 2) if latched_s is not None else None,
                                   "measured_vs_latched_head_deg": round(offset, 2),
                                   "resume": resume,
                                   "recoveries": self.recoveries}
        host.last_notice = "motion_recovered_from_measured_pose"
        self.state, self.reason = "recovered", None
        self.latched_at = self._stale_since = None
        if resume in ("go_on", "wake_lift") and latched_s:  # which is never less than the window
            self._tell(round(latched_s))
        LOG.info("Motion recovered after %s: SDK stream, daemon identity and motors verified; re-seeded from "
                 "measured pose (%.1f deg from last command), %s; %d of %d recoveries in window used",
                 fault, offset, resume.replace("_", " ") + " from measured pose",
                 len(self._recoveries), self.config.max_recoveries)

    def _tell(self, seconds: int) -> None:
        """One quiet line, once she can move again. Whoever is asked why she stood still then knows it, and need not say it otherwise."""
        host = self.host
        if host.provider is None or not getattr(host.motion.body_policy, "streaming", False):
            return
        host.provider.enqueue_context(
            f"Your body was gone for {NUMBERS[seconds] if seconds < len(NUMBERS) else seconds} seconds. The Wi-Fi had dropped.",
            provenance=f"link:{self.recoveries}", response=False, expires_at=self.clock() + 20)

    async def _reconnect(self) -> None:
        config, now = self.config, self.clock()
        while self._reconnect_attempts and now - self._reconnect_attempts[0] > config.window_s:
            self._reconnect_attempts.popleft()
        if len(self._reconnect_attempts) >= config.max_reconnects:
            self._give_up("sdk_reconnect_budget_exhausted")
            return
        try:
            await asyncio.to_thread(self.read_health)
        except Exception:
            self._wait("health_unverified")
            return
        if not self.eligible():
            return
        self._reconnect_attempts.append(now)
        try:
            client = await asyncio.to_thread(self.sdk.connect)
        except (ConnectionError, TimeoutError, OSError):
            self._wait("sdk_reconnect_failed")
            return
        if not self.eligible():
            await asyncio.to_thread(_disconnect, client)
            return
        old = self.sdk.install(client)
        self.reconnects += 1
        self._stale_since = None
        LOG.warning("SDK control socket replaced after link loss (%d of %d attempts in window); "
                    "verifying before any motion", len(self._reconnect_attempts), config.max_reconnects)
        if old is not None and old is not client:
            await asyncio.to_thread(_disconnect, old)
        self._wait("sdk_reconnected")

    def _prune(self, now: float) -> None:
        while self._recoveries and now - self._recoveries[0] > self.config.window_s:
            self._recoveries.popleft()

    def _wait(self, reason: str) -> bool:
        if (self.state, self.reason) != ("waiting", reason):
            LOG.info("Motion recovery waiting: %s", reason)
        self.state, self.reason = "waiting", reason
        return False

    def _give_up(self, reason: str) -> None:
        if self.state != "exhausted":
            LOG.warning("Motion recovery gave up (%s); motion stays disabled until a verified restart", reason)
        self.state, self.reason = "exhausted", reason
        self.host.last_notice = "motion_recovery_exhausted; restart_after_recovery"

    def _block(self, reason: str) -> None:
        if self.state != "blocked":
            LOG.warning("Motion recovery blocked (%s); torque is never changed here, restart when resolved", reason)
        self.state, self.reason = "blocked", reason
        self.host.last_notice = f"motion_recovery_blocked:{reason}; restart_after_recovery"
