"""Host-owned Robotics ER session for gaze and gesture proposals.

ER opens while Loopy is engaged, alongside live conversation or independently
in ER-only mode. The host closes ER on sleep and admits its tool effects
through the shared motion boundary.
"""
from __future__ import annotations

import asyncio
import base64
import datetime
import hashlib
import json
import logging
import math
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from dataclasses import field as _field
from pathlib import Path
from typing import Protocol

import numpy as np

from loopy.contracts.object_gaze import gaze_subject
from loopy.motion.expression import reachable
from loopy.motion.pose_goals import (
    AXES,
    AXIS_LIMITS,
    PoseGoals,
    suggested_upward_pitch,
)
from loopy.perception.fusion import (
    GESTURE_SYSTEM,
    POSE_GOAL_SYSTEM,
    SYSTEM,
    TRACK_SYSTEM,
    Addressed,
    Calibration,
    Direction,
    ErRequest,
    FactRings,
    Frame,
    FrameRef,
    GeometryPolicy,
    Outcome,
    PoseHistory,
    Segmenter,
    Transcript,
    Utterance,
    body_note,
    camera_look_args,
    eligible_frames,
    frame_parts,
    frame_ref,
    heartbeat_parts,
    jpeg_size,
    normalize_text,
    regrounding_parts,
    superseded,
    tools,
    utterance_parts,
    validate_look,
    validate_track,
)
from loopy.perception.track import color_point, inside_box
from loopy.perception.views import OTHER, thing
from loopy.providers.er_accounting import Budget as Budget
from loopy.providers.er_accounting import Trace as Trace
from loopy.providers.er_accounting import Writer as Writer
from loopy.providers.er_glance import Unanswered
from loopy.providers.gemini_runtime import Transport, input_transcription
from loopy.providers.pointer import nameable
from loopy.runtime.runtime import Channel, Effect, Scope, Source, State

LOG = logging.getLogger("loopy.er")
MODEL = "gemini-robotics-er-2-streaming-preview"
# ER answered looks 1.0-1.7 s after a [TRACKING] turn went out (stage A); a
# track waits this long for an answer already being given before giving up.
REGROUND_GRACE_S = 3.0
RESCUE = ":ptr"  # call-id suffix of a look the pointer re-aimed for ER (--pointer-mode on)
RESCUE_WAIT_S = 2.5  # how long a re-aim may wait for a quiet frame after ER's look was refused
# An "on" pointer re-ground acts only when it agrees with the tracker in the same frame:
# inside the tracker's box, or within this many degrees of its point.
POINTER_AGREE_DEG = 5.0
STANDS_DEG = 4.  # what has not moved farther than this since ER has pointed at it needs no other look from there
BLIND_S = .9  # the camera brings two pictures a second here, so without one for longer than this it is silent
STATES = ("closed", "opening", "idle", "listening", "reasoning", "executing", "awaiting_result", "interrupted")


class ErFault(RuntimeError):
    """A connection-level failure; the session reconnects or stops, never the host."""


@dataclass(frozen=True, slots=True)
class ErConfig:
    mode: str = "shadow"  # shadow: validate and trace, never move; on: admit gaze
    arm: str = "transcript"  # transcript | audio
    model: str = MODEL
    thinking_level: str = "low"
    heartbeat_s: float = 2.0  # 0 disables visual heartbeats
    request_ttl: float = 8.0  # evidence lifetime from send, not from creation
    heartbeat_ttl: float = 8.0
    pending_ttl: float = 6.0  # how long a request may wait for an idle socket
    transcript_wait_s: float = 3.0
    turn_timeout: float = 15.0
    setup_timeout: float = 15.0
    compression_trigger: int = 16000
    compression_target: int = 8000
    daily_budget_usd: float = 100.0
    echo_tail_s: float = .5
    preroll_s: float = .5
    audio_grace_s: float = 0.0  # >0: nudge once if no server turn after audioStreamEnd (can interrupt; off)
    speech_quiet_s: float = 6.0  # heartbeats pause while people talk; spoken requests carry frames
    look_ttl: float = 3.0
    hfov: float = 80.0
    max_frames: int = 2
    reconnects_per_10min: int = 6
    # Ring 1: LOW cut prompt tokens about 4x (4-5k vs 16-20k a turn) with equal grounding.
    media_resolution: str | None = "MEDIA_RESOLUTION_LOW"
    paid_tier: bool = False
    # Local object tracking (--er-track): a look seeds a camera-rate tracker
    # that the head follows; ER re-grounds it on a timer or low confidence.
    find_again: bool = False
    track: bool = False
    track_s: float = 8.0  # give up this long after ER last grounded the track
    track_cap_s: float = 30.0  # one admitted lease, however often ER re-grounds it
    reground_s: float = 3.0  # 0: no timed re-grounding (low confidence still asks)
    # Perceptron pointer (--pointer): off | shadow (ask and log, never act) | on (re-grounds
    # tracks by name and re-aims refused looks, through the same gates). ER stays the decider.
    pointer: str = "off"
    pointer_reground_s: float = 1.5  # a pointer re-ground this long after the track was last grounded

    gestures: bool = False
    pose_goals: bool = False
    standalone: bool = False
    fixed_camera: bool = False
    sim_room: bool = False
    dashboard: bool = False
    transcript_source: str = "gemini_live"

    def __post_init__(self):
        if self.pose_goals and not self.gestures:
            raise ValueError("Pose goals require gesture ownership")
        if self.mode not in ("shadow", "on"):
            raise ValueError("ER mode is shadow or on")
        if self.arm not in ("transcript", "audio"):
            raise ValueError("ER input arm is transcript or audio")
        if self.thinking_level not in ("minimal", "low", "medium", "high"):
            raise ValueError("Unsupported ER thinking level")
        if not self.paid_tier:
            # The key cannot report its tier; the operator must assert it.
            raise ValueError("ER requires an explicit paid-tier assertion")
        numbers = (self.heartbeat_s, self.request_ttl, self.heartbeat_ttl, self.pending_ttl, self.transcript_wait_s,
                   self.turn_timeout, self.setup_timeout, self.daily_budget_usd, self.echo_tail_s,
                   self.preroll_s, self.look_ttl, self.hfov, self.audio_grace_s,
                   self.speech_quiet_s)
        if not all(math.isfinite(v) and v >= 0 for v in numbers):
            raise ValueError("ER timings and limits must be finite and nonnegative")
        if 0 < self.heartbeat_s < .5:
            raise ValueError("Heartbeats are at least 0.5 s apart")
        if not 1 <= self.look_ttl <= 6 or self.turn_timeout <= 0 or self.daily_budget_usd <= 0:
            raise ValueError("Invalid ER lifetimes or budget")
        if not 0 < self.compression_target < self.compression_trigger <= 131072:
            raise ValueError("Compression target must be below its trigger, within the ER window")
        if self.media_resolution not in (None, "MEDIA_RESOLUTION_LOW", "MEDIA_RESOLUTION_MEDIUM",
                                         "MEDIA_RESOLUTION_HIGH"):
            raise ValueError("Unknown media resolution")
        if type(self.max_frames) is not int or not 1 <= self.max_frames <= 4:
            raise ValueError("One to four frames per request")
        if not (all(math.isfinite(v) for v in (self.track_s, self.track_cap_s, self.reground_s))
                and 1 <= self.track_s <= self.track_cap_s <= 30
                and (self.reground_s == 0 or 1 <= self.reground_s <= 30)):
            raise ValueError("Tracking needs 1 <= track_s <= track_cap_s <= 30 and reground_s 0 or 1-30")
        if self.pointer not in ("off", "shadow", "on"):
            raise ValueError("Pointer mode is off, shadow or on")
        if not (math.isfinite(self.pointer_reground_s) and .5 <= self.pointer_reground_s <= 30):
            raise ValueError("Pointer re-grounds are 0.5 to 30 s apart")


def setup_message(config: ErConfig, handle: str | None) -> dict:
    """ER setup: text out, BLOCKING tools, no search or maps, bounded context."""
    system = POSE_GOAL_SYSTEM if config.pose_goals else GESTURE_SYSTEM if config.gestures else SYSTEM
    if config.standalone:
        system += ("\nLoopy is silent. You receive microphone speech directly. A typed [USER] request is addressed to you. "
                   "After receiving the tool result, finish with the single plain-text word DONE. "
                   "This private completion is never spoken. Only call ack as your initial decision.")
    else:
        system += "\nA separate live provider handles Loopy's voice and conversation."
    if config.dashboard:
        system += ("\nEach tagged image is a motion dashboard. Point only inside the upper camera rectangle. "
                   "For look_at_point report [y,x] in 0–1000 across the entire square image. "
                   "The lower diagram renders Loopy from the measured pose at this frame. The signed "
                   "indicators use native pose signs. Pose unavailable means no matching reading. "
                   "Clearance depends on the whole pose. X/Y/Z show head translation "
                   "in millimetres, positive forward/left/up.")
        if config.pose_goals:
            system += " Use height_mm for Z. X and Y provide feedback only."
        if config.fixed_camera:
            system += " The laptop camera stays fixed as the simulated head turns."
    if config.find_again:
        system += ("\nTrack a visible object in a current tagged frame. Use its name and color consistently. "
                   "For [TARGET] call look_at_point on the named object, including a partly visible screen. "
                   "Aim inside the visible part. If absent call ack. Use native function calls. "
                   "Live handles requests to turn, tilt, nod, hold or release. For those requests just ack. "
                   "For [TRACKING] point only to the same visible thing. If missing, ack. "
                   "Never substitute a direction, container or background.")
    elif config.track:
        system += TRACK_SYSTEM
    setup = {
        "model": f"models/{config.model}",
        "generationConfig": {"responseModalities": ["TEXT"],
                             "thinkingConfig": {"thinkingLevel": config.thinking_level}},
        "systemInstruction": {"parts": [{"text": system}]},
        "tools": tools(track=config.track, gestures=config.gestures, pose_goals=config.pose_goals),
        "contextWindowCompression": {"triggerTokens": config.compression_trigger,
                                     "slidingWindow": {"targetTokens": config.compression_target}},
        "sessionResumption": {"handle": handle} if handle else {},
    }
    if config.media_resolution:
        setup["generationConfig"]["mediaResolution"] = config.media_resolution
    if config.arm == "audio":
        setup["realtimeInputConfig"] = {"automaticActivityDetection": {"disabled": False}}
        # Same hint as Live. This model accepted it at setup (setup-only probe, 2026-09-28);
        # its effect on ER's own transcripts is unmeasured.
        setup["inputAudioTranscription"] = input_transcription()
    return {"setup": setup}






class Handler(Protocol):
    def on_grounding(self, request: ErRequest, generation: int, text: str) -> None: ...
    def on_calls(self, request: ErRequest | None, generation: int, calls: list[dict]) -> list[dict]: ...
    def on_cancel(self, request: ErRequest | None, ids: list[str]) -> None: ...
    def on_turn_end(self, request: ErRequest, reason: str) -> None: ...
    def on_uncertain(self, request: ErRequest, reason: str) -> None: ...
    def on_usage(self, usage: dict) -> None: ...
    def on_event(self, kind: str, **values) -> None: ...


class ErSession:
    """One ER socket at a time, generation fenced, one outstanding turn.

    A request is submitted only when idle. A heartbeat or request that comes
    due while busy is suppressed by the caller. On GoAway the session drains
    and resumes; on socket loss or a turn timeout the outstanding request is
    abandoned, never replayed, and the handler revokes what it admitted.
    """

    def __init__(self, open_transport: Callable[[], Awaitable[Transport]], config: ErConfig,
                 handler: Handler, *, budget: Budget, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep):
        self._open, self.config, self.handler = open_transport, config, handler
        self.budget, self.clock, self._sleep = budget, clock, sleep
        self.state = "closed"
        self.generation = 0
        self.outstanding: ErRequest | None = None
        self._since = 0.0
        self._handle: str | None = None
        self._draining = False
        self._stopping = False
        self._ws: Transport | None = None
        self._outbox: deque[dict] = deque()
        self._motion_warnings: deque[tuple[Scope, str]] = deque(maxlen=8)
        self._wake = asyncio.Event()
        self._reconnects: deque[float] = deque()
        self._activity = self._nudged = False
        self._trailing_ack_ids: set[str] = set()
        self._overflow = False
        self._turn_usage: dict[str, int] = {}
        self._grounding: str | None = None
        self._settle_until = 0.0  # after `interrupted`, wait for the turn's terminal boundary
        self._drain_until = math.inf
        self.fault: str | None = None
        self.last_error: str | None = None
        self.metrics = {"connections": 0, "resumed": 0, "go_away": 0, "socket_errors": 0,
                        "turns": 0, "interrupted": 0, "timeouts": 0, "abandoned": 0,
                        "tool_calls": 0, "cancellations": 0, "text_parts": 0, "frame_tag_echo": 0,
                        "nudges": 0, "discarded_calls": 0}

    @property
    def idle(self) -> bool:
        return self.state == "idle" and not self._draining and self._ws is not None and not self._stopping

    MAX_OUTBOX = 256

    def _queue(self, message: dict) -> None:
        if len(self._outbox) >= self.MAX_OUTBOX:
            self._overflow = True  # the serve loop sheds this connection
            return
        self._outbox.append(message)
        self._wake.set()

    @property
    def admitting(self) -> bool:
        """New effects only on a live, undrained, unstopped, funded connection."""
        return (self._ws is not None and not self._draining and not self._stopping
                and not self.budget.exhausted)

    def note_motion_warning(self, scope: Scope, message: str) -> None:
        self._motion_warnings.append((scope, message))

    def _with_motion_warnings(self, request: ErRequest, parts: list[dict]) -> list[dict]:
        if not self._motion_warnings:
            return parts
        notes = [{"text": "[BODY RESULT] " + msg} for scope, msg in self._motion_warnings if scope == request.scope]
        self._motion_warnings.clear()
        if notes:
            self.handler.on_event("motion_warnings_sent", request=request.id, count=len(notes))
        return [*notes, *parts]

    def submit(self, request: ErRequest, parts: list[dict]) -> bool:
        """Send one ordered, complete turn. Refused unless idle."""
        if not self.idle or request.generation != self.generation:
            return False
        self.outstanding, self.state, self._since = request, "reasoning", self.clock()
        self._grounding = "" if self.config.find_again and request.kind in ("utterance", "regrounding") else None
        parts = self._with_motion_warnings(request, parts)
        self._queue({"clientContent": {"turns": [{"role": "user", "parts": parts}], "turnComplete": True}})
        return True

    def begin_audio(self, request: ErRequest, parts: list[dict]) -> bool:
        """Audio arm: ordered notes and frames inside the utterance window."""
        if not self.idle or request.generation != self.generation:
            return False
        self.outstanding, self.state, self._since = request, "listening", self.clock()
        parts = self._with_motion_warnings(request, parts)
        self._queue({"clientContent": {"turns": [{"role": "user", "parts": parts}], "turnComplete": False}})
        return True

    def add_context(self, request: ErRequest, parts: list[dict]) -> bool:
        if self.state != "listening" or self.outstanding is None or self.outstanding.id != request.id:
            return False
        self.outstanding = request
        self._queue({"clientContent": {"turns": [{"role": "user", "parts": parts}], "turnComplete": False}})
        return True

    def stream_audio(self, request_id: str, pcm: bytes) -> bool:
        if self.outstanding is None or self.outstanding.id != request_id or self.state != "listening":
            return False
        self._queue({"realtimeInput": {"audio": {"mimeType": "audio/pcm;rate=16000",
                                                 "data": base64.b64encode(pcm).decode()}}})
        return True

    def end_audio(self, request: ErRequest) -> bool:
        """Freeze the bundle at local end of speech and close the audio stream."""
        if self.outstanding is None or self.outstanding.id != request.id:
            return False
        self.outstanding = request
        if self.state == "listening":
            self.state, self._since = "reasoning", self.clock()
            self._activity = self._nudged = False
            self._queue({"realtimeInput": {"audioStreamEnd": True}})
        return True

    def stop(self) -> None:
        self._stopping = True
        self._wake.set()

    def _charge(self, usage: dict) -> dict:
        """At most one charge per turn: a repeated snapshot adds only its increase."""
        fields = ("promptTokenCount", "responseTokenCount", "candidatesTokenCount", "thoughtsTokenCount")
        delta = {}
        for field in fields:
            value = usage.get(field)
            if isinstance(value, (int, float)) and value >= 0:
                delta[field] = max(0, int(value) - self._turn_usage.get(field, 0))
                self._turn_usage[field] = max(int(value), self._turn_usage.get(field, 0))
        self.budget.charge(delta)
        return delta

    async def run(self) -> None:
        """Connect, serve and reconnect until stopped, budget exhausted or looping."""
        backoff = 1.0
        while not self._stopping:
            if self.budget.exhausted:
                self.fault = "er_budget_exhausted"
                self.handler.on_event("fault", reason=self.fault)
                return
            now = self.clock()
            while self._reconnects and now - self._reconnects[0] > 600:
                self._reconnects.popleft()
            if len(self._reconnects) >= self.config.reconnects_per_10min:
                self.fault = "er_reconnect_limit"
                self.handler.on_event("fault", reason=self.fault)
                return
            self._reconnects.append(now)
            clean = False
            try:
                await self._connect()
                backoff = 1.0
                clean = await self._serve()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - connection faults reconnect
                self.metrics["socket_errors"] += 1
                self.last_error = type(exc).__name__
                self.handler.on_event("socket_error", error=self.last_error)
            finally:
                await self._teardown()
            if self._stopping:
                break
            if not clean:
                await self._sleep(backoff)
                backoff = min(backoff * 2, 30.0)

    async def _connect(self) -> None:
        self.state = "opening"
        self.generation += 1
        self._draining = False
        self._outbox.clear()
        self._overflow = False
        self._drain_until = math.inf
        resuming = self._handle is not None
        try:
            ws = await self._open()
            self._ws = ws
            await ws.send(json.dumps(setup_message(self.config, self._handle)))
            async with asyncio.timeout(self.config.setup_timeout):
                while True:
                    event = json.loads(await ws.recv())
                    if "setupComplete" in event:
                        break
                    if "error" in event:
                        raise ErFault("setup_rejected")
        except BaseException:
            # A resumption that fails before setup completes, by error or close,
            # is not retried with the same handle: the next setup is fresh.
            self._handle = None
            raise
        self.metrics["connections"] += 1
        self.metrics["resumed"] += resuming
        self.state = "idle"
        self.handler.on_event("connected", generation=self.generation, resumed=resuming)

    async def _serve(self) -> bool:
        """Return True for a deliberate reconnect, False on timeout; raise on loss."""
        receiver = asyncio.create_task(self._receive(self._ws, self.generation), name="er-receive")
        try:
            while not self._stopping:
                if receiver.done():
                    receiver.result()
                    raise ErFault("receiver_ended")
                if self._overflow:
                    raise ErFault("outbound_backpressure")
                for _ in range(16):
                    if not self._outbox or self._stopping or self._deadline_passed():
                        break
                    message = self._outbox.popleft()
                    async with asyncio.timeout(max(.05, min(5.0, self._drain_until - self.clock()))):
                        await self._ws.send(json.dumps(message))
                if len(self._trailing_ack_ids) >= 2 and not self._outbox:
                    # The local action already has an outcome. Fence late provider calls
                    # on a fresh socket without cancelling or replaying that action.
                    self._handle = None
                    self._draining = True
                    self._end_turn("ack_loop_ended")
                    return True
                if self.state == "interrupted" and self.clock() >= self._settle_until:
                    # No terminal boundary arrived: a late one could end the next
                    # request. Fence it with a new connection, never by elapsed time.
                    self.metrics["timeouts"] += 1
                    return False
                if self._draining and self.clock() >= self._drain_until:
                    return True  # GoAway deadline: teardown abandons anything left
                if (self.config.audio_grace_s and self.outstanding is not None
                        and self.outstanding.arm == "audio" and self.state == "reasoning"
                        and not self._activity and not self._nudged
                        and self.clock() - self._since > self.config.audio_grace_s):
                    # Server VAD opened no turn: one ordered, complete turn asks for the tool.
                    self._nudged = True
                    self.metrics["nudges"] += 1
                    self.handler.on_event("audio_nudge", request=self.outstanding.id)
                    self._queue({"clientContent": {"turns": [{"role": "user", "parts": [
                        {"text": "[AUDIO] The person finished speaking. Call exactly one tool."}]}],
                        "turnComplete": True}})
                    continue
                if (self.outstanding is not None and self.state != "listening"
                        and self.clock() - self._since > self.config.turn_timeout):
                    self.metrics["timeouts"] += 1
                    # A late turnComplete could end the next request early:
                    # fence it by reconnecting rather than resending.
                    self._end_turn("timed_out")
                    return False
                if self._draining and self.outstanding is None:
                    return True
                self._wake.clear()
                try:
                    await asyncio.wait_for(self._wake.wait(), .05)
                except TimeoutError:
                    pass
            return True
        finally:
            receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)

    def _deadline_passed(self) -> bool:
        now = self.clock()
        return ((self._draining and now >= self._drain_until)
                or (self.state == "interrupted" and now >= self._settle_until)
                or (self.outstanding is not None and self.state != "listening"
                    and now - self._since > self.config.turn_timeout))

    def _end_turn(self, reason: str) -> None:
        self._trailing_ack_ids.clear()
        self._grounding = None
        request, self.outstanding = self.outstanding, None
        if self.state not in ("closed", "opening"):
            # `interrupted` precedes the turn's own turnComplete; a new request
            # submitted before it would be completed by the old boundary.
            self.state = "interrupted" if reason == "interrupted" else "idle"
            self._settle_until = self.clock() + 3.0
        if reason == "interrupted":
            # The server discarded the turn; replies queued for it are not sent.
            self._outbox = deque(m for m in self._outbox if "toolResponse" not in m)
        self._turn_usage = {}
        if request is not None:
            if reason == "interrupted":
                self.metrics["interrupted"] += 1
            elif reason == "abandoned":
                self.metrics["abandoned"] += 1
            elif reason == "complete":
                self.metrics["turns"] += 1
            self.handler.on_turn_end(request, reason)
        self._wake.set()

    async def _receive(self, ws: Transport, generation: int) -> None:
        while True:
            event = json.loads(await ws.recv())
            if generation != self.generation or self._ws is not ws:
                return  # fenced: an old connection's replies never act
            if "error" in event:
                raise ErFault("protocol_error")
            if "goAway" in event:
                self._draining = True
                self.metrics["go_away"] += 1
                left = _seconds((event.get("goAway") or {}).get("timeLeft"))
                self._drain_until = self.clock() + max(0.0, min(left, 10.0) - .5)
                self.handler.on_event("go_away", time_left=left)
                if self.outstanding is not None:
                    # Outcome uncertain across the reconnect: revoke now, reject later calls.
                    self.handler.on_uncertain(self.outstanding, "go_away")
                self._outbox = deque(m for m in self._outbox if "toolResponse" in m)
            update = event.get("sessionResumptionUpdate") or {}
            if update.get("resumable") and isinstance(update.get("newHandle"), str):
                self._handle = update["newHandle"]
            if isinstance(event.get("usageMetadata"), dict):
                charged = self._charge(event["usageMetadata"])
                self.handler.on_usage({**event["usageMetadata"], "charged": charged})
                if self.budget.exhausted:
                    self.fault = "er_budget_exhausted"
                    self.handler.on_event("fault", reason=self.fault)
                    self.stop()  # `admitting` is now false for calls in this same event
            ids = (event.get("toolCallCancellation") or {}).get("ids") or []
            if ids:
                self.metrics["cancellations"] += len(ids)
                self.handler.on_cancel(self.outstanding, [str(i) for i in ids])
            calls = (event.get("toolCall") or {}).get("functionCalls") or []
            server = event.get("serverContent") or {}
            # Some ER turns return a tagged point in outputTranscription
            # without a tool call. Never acknowledge this as a wire call,
            # or use it alongside a real call or a cancellation.
            if ids or calls or server.get("modelTurn"):
                self._grounding = None
            if self._grounding is not None:
                part = (server.get("outputTranscription") or {}).get("text", "")
                self._grounding = (self._grounding + part if isinstance(part, str)
                                   and len(self._grounding) + len(part) <= 512 else None)
            if calls or server.get("modelTurn") or server.get("turnComplete") or server.get("interrupted"):
                self._activity = True
            if calls:
                self.metrics["tool_calls"] += len(calls)
                if self.state == "interrupted":
                    self.metrics["discarded_calls"] += len(calls)  # belongs to a discarded turn
                else:
                    if self.state in ("reasoning", "listening", "awaiting_result"):
                        self.state = "executing"
                    responses = self.handler.on_calls(self.outstanding, generation, calls)
                    if self.config.standalone and self.outstanding is not None:
                        for reply in responses:
                            result = reply["response"]
                            if reply["name"] == "ack" and result.get("reason") == "turn_finished":
                                self._trailing_ack_ids.add(str(reply["id"]))
                            if result.get("status") in ("acknowledged", "queued"):
                                result["next"] = "Finish with plain text DONE."
                    self._queue({"toolResponse": {"functionResponses": responses}})
                    if self.state == "executing":
                        self.state = "awaiting_result"
            content = event.get("serverContent") or {}
            for part in (content.get("modelTurn") or {}).get("parts") or []:
                text = part.get("text")
                if isinstance(text, str) and not part.get("thought"):
                    self.metrics["text_parts"] += 1
                    self.metrics["frame_tag_echo"] += "[FRAME" in text
            if content.get("interrupted"):
                self._end_turn("interrupted")
            if content.get("turnComplete"):
                if self._grounding and self.outstanding and self.admitting and self.state == "reasoning":
                    self.handler.on_grounding(self.outstanding, generation, self._grounding)
                if self.state == "interrupted" and self.outstanding is None:
                    self.state = "idle"  # the interrupted turn's own terminal boundary
                else:
                    self._end_turn("complete")

    async def _teardown(self) -> None:
        ws, self._ws = self._ws, None
        if self.outstanding is not None:
            self._end_turn("abandoned")
        self.state = "closed"
        self._outbox.clear()
        if ws is not None:
            try:
                async with asyncio.timeout(3):
                    await ws.close()
            except Exception:  # noqa: BLE001 - closing a broken socket
                pass


@dataclass(slots=True)
class _BufferedSpeech:
    request: ErRequest
    pcm: bytearray
    last_capture: float
    sealed: bool = False
    next_send: float | None = None
    offset: int = 0
    after_ack_loop: bool = False


@dataclass(slots=True)
class _Ledger:
    request: ErRequest
    status: str = "sent"
    outcomes: dict[str, Outcome] | None = None
    effects: dict[str, Effect] | None = None
    acted: bool = False  # one action per request, across every toolCall message
    confirmed: bool = False  # a verified point can be followed by an ack even when motion is busy
    sent_at: float | None = None
    revision: int | None = None  # a [TRACKING] request: the ER target revision it asks about


@dataclass
class _Seed:
    """One look_at_point call's tracker seed (a candidate until promoted)."""
    tid: int
    state: str = "pending"  # pending | seeded | failed | promoted | dropped
    point: object = None
    reason: str = ""
    checks: int | None = None  # a [TRACKING] answer: the ER target revision of the track it checks
    retry_at: float = 0.


@dataclass
class _Track:
    """The live object track: one lease, re-grounded in place by later looks.

    ER's decisions and pointer freshness are kept apart. ``revision`` changes only when
    ER picks the target (a new track, or an ER re-ground in place, same label or not);
    anything asked about the target (a [TRACKING] turn, a pointer job) carries the revision
    it was asked under and is void once it changes. A pointer re-ground refreshes
    ``grounded`` (the give-up window) but never the revision, so it cannot outvote
    ER's own later answer about the same target, such as "gone".
    """
    tid: int
    effect: Effect | None  # None in shadow
    label: str
    request: str
    admitted: float
    grounded: float
    last_point: float
    revision: int = 0
    last_request: float = -math.inf
    er_grounded: float = -math.inf  # ER's own last grounding; its [TRACKING] timer (a pointer may refresh `grounded`)
    low_since: float | None = None
    out_since: float | None = None
    regrounds: int = 0
    points: int = 0
    last_sample: float = -math.inf
    confirmed: int = 0
    pointer_asked: float = -math.inf
    pointer_frame: int = 0
    pointer_regrounds: int = 0
    at: tuple | None = None  # with a lookout, where it was when ER last pointed at it
    strayed: bool = False  # and whether it has moved away from there
    denied: int = 0  # how often ER has not seen it since
    # Trusted tracker centres (camera receipt time, y, x), for checking a later
    # ER answer against where the track was in the frame ER saw.
    history: deque = _field(default_factory=lambda: deque(maxlen=256))




def addressedness(text: str | None) -> tuple[bool | None, str]:
    """Only a name mention is a positive local signal; otherwise unknown."""
    if text and "loopy" in text.lower():
        return True, "name"
    return None, "no_local_signal"


@dataclass
class Search:
    scope: Scope
    started: float
    due: float
    offsets: deque
    looking: bool = False
    owner_request: str | None = None
    live_utterance: str | None = None
    # A first search has a name and absolute candidate bearings, but no
    # reference image. Never use another object's picture as its reference.
    subject: str | None = None


_GAZE = r"(?:find|look for|track|follow|(?:take a )?look (?:over )?at|turn towards?|turn to|face)"


@dataclass
class RememberedObject:
    label: str
    yaw: float
    pitch: float
    seen: float
    image: bytes
    x: float
    y: float
    spoken_names: frozenset[str] = frozenset()

    @staticmethod
    def subject(label: str) -> set[str]:
        noun = re.split(r"\b(?:on|by|near|in|under|behind|beside)\b", normalize_text(label), maxsplit=1)[0]
        words = set(noun.split()) - {'a', 'an', 'the', 'of', 'with', 'to', 'and', 'my', 'your', 'is'}
        if words & {'monitor', 'display'}:
            words.add('screen')
        return words

    @classmethod
    def request_words(cls, text: str) -> set[str]:
        subject = gaze_subject(text)
        if subject:
            text = "find " + subject
        action = re.search(rf"\b(?:{_GAZE}|where)\b", text)
        if not action:
            return set()
        noun = text[action.end():].split(' with ', 1)[0]
        return cls.subject(noun) - {'that', 'this', 'again', 'now', 'please', 's', 'same', 'one', 'thing',
                                    'object', 'it', 'go', 'did', 'can', 'you'}

    def requested(self, text: str) -> bool:
        text = normalize_text(text)
        action = re.search(rf"\b(?:{_GAZE}|where)\b", text)
        if not action or re.search(r"\b(stop|cancel|forget|ignore|don t|do not)\b", text):
            return False
        # In "follow the red ball on the laptop", the laptop is a location.
        # Anchoring to it here would reject the new ball as a mismatched seed.
        words = self.subject(text[action.end():]) - {'that', 'this', 'again', 'now', 'please', 's'}
        return bool('it' in words or self.request_words(text) & (self.subject(self.label) | self.spoken_names)
                    or ('same' in words and words <= {'same', 'one', 'thing', 'object'}))

    @staticmethod
    def direct_request(words: str) -> bool:
        """Only an unambiguous instruction can claim gaze before Live replies."""
        return gaze_subject(words) is not None

    def reference(self):
        return [{"text": f"Earlier reference only. The {self.label} was at x={self.x:.0f}, y={self.y:.0f} "
                          "in this old image (0 to 1000). Never point into this image."},
                {"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(self.image).decode()}}]


class Embodied:
    """Host-side fusion: facts in, one ER request out, receipts back.

    Runs synchronously on the host loop (tick, on_audio, on_live); owns the ER
    session task. All motion goes through RuntimeOutputs.look_at.
    """

    def __init__(self, runtime, outputs, hub, motion, open_transport, *, config: ErConfig,
                 calibration: Calibration | None, clock: Callable[[], float] = time.monotonic,
                 trace: Trace | None = None, budget_path: Path | None = None,
                 live_ready: Callable[[], bool] = lambda: True,
                 live_decided: Callable[[str | None], bool] = lambda _utterance: False,
                 audible: Callable[[], bool] = lambda: False,
                 today: Callable[[], datetime.date] = datetime.date.today,
                 session_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                 tracker=None, pointer=None, pointer_trace: Trace | None = None, glances=None):
        self.gestures = None
        self.recent_reply = ""
        self.last_scene = None
        self.runtime, self.outputs, self.hub, self.motion = runtime, outputs, hub, motion
        # loopy_track.ObjectTracker (or a test double); used only with config.track.
        self.tracker = tracker if config.track else None
        # loopy_pointer.Pointer (or a test double); used only with config.pointer.
        self.pointer = pointer if config.pointer != "off" else None
        self._pointer_owned = self.pointer  # closed at shutdown even after a fault turned it off
        self.pointer_trace = pointer_trace or Trace(clock=clock)
        self.pointer_fault: str | None = None
        self.config, self.calibration, self.clock = config, calibration, clock
        self.trace = trace or Trace(clock=clock)
        self.budget = Budget(config.daily_budget_usd, budget_path, today)
        self._open_transport, self._session_sleep = open_transport, session_sleep
        self.live_ready, self.audible = live_ready, audible
        self.live_decided = live_decided
        # Keep the exact pixels for late ER replies. At Play's two frames
        # per second this covers the ten-second visual evidence lifetime.
        self.rings = FactRings({"frame": 24} if config.find_again else None)
        self.poses = PoseHistory()
        self.policy = GeometryPolicy(body_assist=config.find_again or bool(getattr(motion, "body_assist", False)))
        # The SDK's default laptop microphone can deliver clear speech well
        # below the robot array's RMS threshold. Keep the robot's calibration.
        self.segmenter = (Segmenter(threshold=.003, onset_s=.08)
                          if config.standalone and (config.fixed_camera or config.sim_room) and config.arm == "audio"
                          else Segmenter())
        self.session: ErSession | None = None
        self._task: asyncio.Task | None = None
        self._epoch: int | None = None
        self.fault: str | None = None
        self._stopped_reason: str | None = None
        self._pending: tuple[ErRequest, list[dict]] | None = None
        self._deferred: tuple[str, int, dict, str] | None = None
        self._ledger: dict[str, _Ledger] = {}
        self._calls: dict[str, str] = {}  # call id -> request id, for late cancellations
        self._order: deque[str] = deque()
        self._count = 0
        self._frame_seen = 0
        self._last_turn_end = -math.inf
        self._last_reground_end = -math.inf  # when a [TRACKING] turn last freed the socket
        self._last_heartbeat_frame = 0
        self._last_audible = -math.inf
        self._live_map: dict[str, tuple[str, bool]] = {}
        self._versions: dict[str, int] = {}
        self._ended: dict[str, float] = {}
        self._requested: dict[str, str | None] = {}  # utterance -> words requested; None for audio
        self._newest_spoken = -math.inf  # newest spoken request; older looks are superseded
        self._newest_onset = -math.inf
        self._transcript_count = 0
        self._preroll: deque[bytes] = deque()
        self._preroll_bytes = 0
        self._audio_request: ErRequest | None = None
        self._buffered_audio: _BufferedSpeech | None = None
        self._fallback: set[str] = set()
        self._last_speech = -math.inf
        self._last_audio_at = -math.inf
        self.counts = {"requests": 0, "object_requests": 0, "heartbeats": 0, "suppressed": 0, "replaced": 0,
                       "expired_pending": 0, "commanded": 0, "queued": 0, "shadow": 0, "rejected": 0,
                       "acknowledged": 0, "cancelled": 0, "revoked": 0, "echo_utterances": 0,
                       "unattached_transcripts": 0, "audio_fallbacks": 0, "deferred": 0,
                       "tracks": 0, "regrounds": 0, "regrounded": 0, "confirmed": 0, "seed_failures": 0,
                       "track_ends": 0, "pointer_requests": 0, "pointer_refused": 0, "pointer_unlabelled": 0,
                       "pointer_found": 0, "pointer_missed": 0, "pointer_regrounds": 0, "pointer_looks": 0}
        self._lookout = None
        self.glances = glances  # an ``er_glance.Glances``, for a lookout, which has many questions at once
        if glances is not None:
            glances.charge = self._charge
        self._object: RememberedObject | None = None
        self._search: Search | None = None
        self._track: _Track | None = None
        self._revisions = 0  # ER target revisions, never reused (see _Track)
        self._sought: str | None = None  # what was last looked for, for "find it again"
        self._kept = None  # the ``keepsake.Thing`` that is being followed
        self._glancing: asyncio.Task | None = None  # ER looks at the followed thing once more
        self._pictured_at = self._sees_since = -math.inf  # when the last picture came, and since when they come without a gap
        self._held: Effect | None = None  # a finished track's lease, holding its settle
        self._seeds: dict[str, _Seed] = {}  # ER call id -> seed
        self._seed_calls: dict[int, str] = {}  # tracker id -> ER call id
        self._lag_fit_at = -math.inf
        self._pointer_jobs: dict[str, dict] = {}  # job id -> what it was asked for, and when
        self._pointer_seed: tuple | None = None  # an on-mode re-ground waiting for its tracker seed
        self._rescue_wait: tuple | None = None  # a refused look waiting for a quiet frame to re-aim on
        self._rescued: dict[str, None] = {}  # request ids already re-aimed once (ordered, bounded)

    # ----- lifecycle -------------------------------------------------------

    @property
    def lookout(self):
        """A ``runtime.lookout.Lookout``. It takes sharp pictures and remembers where each was taken. Without it a search is as it was."""
        return self._lookout

    @lookout.setter
    def lookout(self, lookout):
        self._lookout, self.policy = lookout, replace(self.policy, reach_yaw=90.)  # what can only be seen aside is looked at as far as that goes
        if lookout.calibration is None:
            lookout.calibration = self.calibration
        self.calibration = lookout.calibration  # the SDK's puts what is at the edge of a picture 7 degrees too far aside and 10 too low

    def _charge(self, usage):
        self.budget.charge(usage)
        self.on_usage(usage)

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def _start(self, epoch: int) -> None:
        self._epoch = epoch
        self.recent_reply = ""
        self.last_scene = None
        if self.gestures:
            self.gestures.last = "none"
            self.gestures.last_gesture = None
        self.rings.clear()
        self._reset_utterances()
        self.session = ErSession(self._open_transport, self.config, self, budget=self.budget,
                                 clock=self.clock, sleep=self._session_sleep)
        self._task = asyncio.create_task(self._run_session(self.session), name="er-session")
        if self.tracker is not None:
            self.tracker.reset()
            self.tracker.enabled = True
        self._pointer_reset()
        self.trace.emit("er_start", epoch=epoch, mode=self.config.mode, arm=self.config.arm,
                        calibration=None if self.calibration is None else self.calibration.source,
                        pointer=self.config.pointer if self.pointer is not None else "off")

    async def _run_session(self, session: ErSession) -> None:
        try:
            await session.run()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - ER never faults the host
            session.fault = f"er_failed:{type(exc).__name__}"
        if session.fault:
            self.fault = session.fault
            self._revoke_all()  # a permanent end leaves nothing ER admitted behind
            LOG.warning("Robotics ER stopped (%s); Live and local attention continue", session.fault)

    def stop(self, reason: str) -> None:
        """Synchronous and non-throwing: refuse new work, revoke what ER admitted, close."""
        if self.session is not None:
            self.session.stop()
        running = self._task is not None and not self._task.done()
        if running:
            self._task.cancel()
        self._pending = None
        self._audio_request = None
        self._buffered_audio = None
        self._object = self._search = self._sought = self._kept = None
        self._stopped_reason = reason
        self._revoke_all()
        self._finish_track(f"stopped:{reason}", hold=False)
        self._pointer_reset()
        if self.tracker is not None:
            self.tracker.enabled = False
            self.tracker.reset()
        self._seeds.clear()
        self._seed_calls.clear()
        if running:
            self.trace.emit("er_stop", reason=reason)

    def _revoke_all(self) -> None:
        if self.gestures:
            self.gestures.cancel("interrupted")
        for entry in self._ledger.values():
            self._revoke_entry(entry)

    def _revoke_entry(self, entry) -> None:
        if self._deferred is not None and self._deferred[0] == entry.request.id:
            ident = self._deferred[3]
            entry.outcomes[ident] = Outcome("cancelled", "revoked")
            self._deferred = None
        for effect in tuple(entry.effects.values()):
            if self.gestures and self.gestures.effect == effect:
                self.gestures.cancel("interrupted")
            try:
                self.runtime.revoke_effect(effect.id, scope=effect.scope)
            except Exception:  # noqa: BLE001 - a revocation fault must not block closing
                pass
            self.counts["revoked"] += 1
        entry.effects.clear()

    async def close(self) -> None:
        self.stop("host_close")
        if self._task is not None:
            await asyncio.gather(self._task, return_exceptions=True)
            if self.session is not None:
                await self.session._teardown()
        self.budget.save(self.clock(), force=True)
        await asyncio.to_thread(self.budget.writer.close)
        await asyncio.to_thread(self.trace.close)
        if self.glances is not None:
            await self.glances.close()
        if self._pointer_owned is not None:
            await asyncio.to_thread(self._pointer_owned.close)
        await asyncio.to_thread(self.pointer_trace.close)

    def _reset_utterances(self) -> None:
        for phase, ident, at in self.segmenter.reset():
            del phase, ident, at
        self._live_map.clear()
        self._versions.clear()
        self._ended.clear()
        self._requested.clear()
        self._pending = None
        self._deferred = None
        self._audio_request = None
        self._buffered_audio = None
        self._fallback.clear()
        self._preroll.clear()
        self._preroll_bytes = 0

    # ----- facts in --------------------------------------------------------

    def _engaged(self) -> bool:
        return self.runtime.snapshot.state == State.ENGAGED and self.running

    def on_direction(self, bearing: float, speech: bool, *, at: float | None = None, source: str = "xvf3800") -> None:
        try:
            self._on_direction(bearing, speech, at=at, source=source)
        except Exception as exc:  # noqa: BLE001
            self._crash(exc)

    def _on_direction(self, bearing: float, speech: bool, *, at: float | None = None, source: str = "xvf3800") -> None:
        now = self.clock() if at is None else at
        if not isinstance(bearing, (int, float)) or not math.isfinite(bearing):
            return
        self.rings.publish(Direction(f"d{self.rings.published['direction'] + 1}", source, None, now,
                                     now + 2.0, float(bearing), bool(speech)))

    def _bearing(self, at: float) -> float | None:
        fact = self.rings.latest("direction", lambda d: d.speech and abs(d.received_at - at) <= .6)
        return None if fact is None else fact.bearing

    def _crash(self, exc: BaseException) -> None:
        """A local ER bug stops ER only; Live and the host continue."""
        self.fault = f"er_local_failed:{type(exc).__name__}"
        try:
            LOG.error("Robotics ER stopped after a local error (%s); Live continues", type(exc).__name__)
            self.trace.emit("er_local_failure", error=type(exc).__name__)
            self.stop("local_failure")
        except Exception:  # noqa: BLE001 - the fence itself never propagates
            pass

    def on_audio(self, observation) -> None:
        try:
            self._on_audio(observation)
        except Exception as exc:  # noqa: BLE001
            self._crash(exc)

    def on_live(self, kind: str, **values) -> None:
        try:
            self._on_live(kind, **values)
        except Exception as exc:  # noqa: BLE001
            self._crash(exc)

    def tick(self) -> None:
        try:
            self._tick()
        except Exception as exc:  # noqa: BLE001
            self._crash(exc)

    def _on_audio(self, observation) -> None:
        """Canonical capture, downstream of wake. Never feeds or gates it."""
        if not self._engaged() or (self.config.standalone and self.config.arm == "transcript"):
            return
        now = self.clock()
        if self.audible():
            self._last_audible = now
        echo = now - self._last_audible <= self.config.echo_tail_s
        events = self.segmenter.feed(observation.pcm, observation.captured_at, echo=echo)
        if self.config.arm == "audio":
            self._audio_ingress(observation.pcm, echo)
        for phase, ident, at in events:
            self._utterance_event(phase, ident, at, now)

    def _utterance_event(self, phase: str, ident: str, at: float, now: float) -> None:
        epoch_ident = f"{self._epoch}:{ident}"
        echo = self.segmenter.echo  # accumulated over the utterance until the next onset
        bearing = None if echo else self._bearing(at)
        onset = at if phase == "onset" else getattr(
            self.rings.latest("utterance", lambda u: u.utterance == epoch_ident), "onset_at", at)
        self.rings.publish(Utterance(f"{epoch_ident}:{phase}", "local_vad", at, now, now + 30,
                                     epoch_ident, phase, onset, at if phase == "end" else None,
                                     echo, bearing))
        if not echo:
            self._last_speech = now
            # Standalone ER has one listener. A second sound can be noise or
            # an utterance waiting for that listener. The next admitted tool
            # call decides whether to replace motion already in progress.
            if phase == "onset" and not self.config.standalone:
                if self.gestures:
                    self.gestures.cancel("interrupted")
                # An energy onset alone can be the motors or room noise.
                # A settled, explicit GPT search yields at the first new
                # caption instead. Ordinary looks still yield immediately.
                if not (self._search and self._search.live_utterance):
                    if self._search:
                        self._search = None
                        self._release_held()
                    self._newest_onset = at
        if phase == "onset":
            self.counts["echo_utterances"] += echo
            if self.config.arm == "audio" and not echo:
                self._audio_onset(epoch_ident, at, bearing, now)
        else:
            self._ended[epoch_ident] = now
            if self._buffered_audio and self._buffered_audio.request.utterance == epoch_ident:
                self._buffered_audio.sealed = True
            if self.config.arm == "audio" and self._audio_request is not None \
                    and self._audio_request.utterance == epoch_ident:
                self._audio_end(now)

    def _on_live(self, kind: str, *, utterance: str, at: float, **values) -> None:
        """Attach voice-provider transcripts to local utterances."""
        del utterance, at
        if self.gestures and kind == "assistant_text" and self._engaged() and not values.get("provisional"):
            self.recent_reply = str(values.get("text", ""))[-400:]
        if kind != "user_text" or not self._engaged():
            return
        live = values.get("user_utterance")
        text = values.get("text")
        if not isinstance(live, str) or not isinstance(text, str):
            return
        now = self.clock()
        if (self._search and not self.seeking and self._search.live_utterance  # one with a lookout goes on while people talk, until somebody stops it
                and self._search.live_utterance != live and text.strip()):
            self.trace.emit('search_end', reason='new_speech')
            self._search = None
            self._release_held()
            self._newest_spoken = now  # reject a late point from the superseded search
        canonical, ambiguous = self._live_map.get(live, (None, False))
        if canonical is None:
            # A ring retains old onsets beyond the lifetime of their end
            # bookkeeping. A missing end only means "still speaking" for
            # a live onset. Otherwise stale room noise can make every new
            # instruction ambiguous a minute into a session.
            assigned = {c for c, _a in self._live_map.values()}
            candidates = [u for u in self.rings.all("utterance") if u.phase == "onset"
                          and u.onset_at <= now < u.valid_until and now - self._ended.get(u.utterance, now) <= 4.0
                          and u.utterance not in assigned]
            if candidates:
                canonical = candidates[-1].utterance
                ambiguous = len(candidates) > 1
            else:
                self._transcript_count += 1
                canonical = f"{self._epoch}:t{self._transcript_count}"
                self.counts["unattached_transcripts"] += 1
            self._live_map[live] = (canonical, ambiguous)  # confidence travels with every revision
        # Both Play providers admit object searches through explicit tools.
        # A caption, including one addressed to somebody else, should not
        # independently send the transcript and a frame to Robotics ER.
        play = self.config.transcript_source in ("gpt_live", "gemini_live_1")
        if values.get("tool_routed") and play:
            # Keep the local onset association for a possible find_object call.
            self._bound_bookkeeping()
            return
        version = self._versions.get(canonical, 0) + 1
        self._versions[canonical] = version
        final = not values.get("provisional", False)
        if final and play and (
                values.get("status", "complete") != "complete" or values.get("body_claimed")):
            # A partial disconnect, guarded turn (including overlapping
            # speakers) or primary movement never authorizes a second action.
            self._bound_bookkeeping()
            return
        previous = self._requested.get(canonical)
        if final and previous is not None and previous != normalize_text(text):
            # Corrected words: whatever ER already admitted for the old words is revoked.
            for entry in self._ledger.values():
                if entry.request.utterance == canonical:
                    self._revoke_entry(entry)
                    self.trace.emit("request_uncertain", id=entry.request.id, reason="transcript_corrected")
        fact = self.rings.publish(Transcript(f"{canonical}:v{version}", self.config.transcript_source, None, now, now + 30,
                                             canonical, live, version, text, final, ambiguous))
        addressed, reason = addressedness(text)
        self.rings.publish(Addressed(f"{canonical}:a{version}", "name_rule", None, now, now + 30,
                                     canonical, addressed, reason))
        if final and (self.config.arm == "transcript" or echo_of(self.rings, canonical)
                      or canonical in self._fallback or canonical.split(":")[-1].startswith("t")):
            self._transcript_request(fact, now, settled_user=(
                play and values.get("status") == "complete"
                and values.get("body_claimed") is False))
        self._bound_bookkeeping()

    def _bound_bookkeeping(self, limit: int = 256) -> None:
        """Utterance maps live only as long as the rings that justify them, capped."""
        live = {u.utterance for u in self.rings.all("utterance")} | {
            t.utterance for t in self.rings.all("transcript")}
        for table in (self._versions, self._requested, self._live_map):
            keys = [k for k, v in table.items() if (v[0] if table is self._live_map else k) not in live]
            for key in keys[:max(0, len(table) - limit)]:
                del table[key]
        if len(self._fallback) > limit:
            self._fallback = {u for u in self._fallback if u in live}
        if len(self._fallback) > limit:
            self._fallback = set(sorted(self._fallback)[-limit:])

    def _ingest_frame(self, now: float) -> None:
        # The fixed webcam defines this trial's pointing coordinates. HUD labels and
        # status updates would also make a stationary scene appear to be changing.
        fixed_camera = self.config.fixed_camera
        video = (self.hub.video_snapshot(max_age=3) if fixed_camera or self.config.dashboard or self.config.find_again
                 else self.hub.model_video_snapshot(max_age=3))
        if video is None or video.sequence <= self._frame_seen:
            return
        dashboard = None
        if self.config.dashboard:
            dashboard = self.hub.hud_video
            if (dashboard is None or dashboard.sequence != video.sequence or dashboard.camera_rect is None
                    or dashboard.er_jpeg is None):
                return  # Preserve the prior grounded frame until the current dashboard is rendered.
        self._frame_seen = video.sequence
        size = jpeg_size(video.jpeg)
        if size is None:
            return
        pose = video.pose.values if video.pose is not None and len(video.pose.values) == 9 else None
        if fixed_camera:
            # The fixed webcam's optical origin stays aligned to simulator neutral.
            pose = (0.,) * 9
            self.calibration = Calibration.pinhole(*size)
        frame = Frame(f"f{video.sequence}", "camera", video.captured_at, video.received_at,
                      video.captured_at + 10, video.sequence, size[0], size[1], pose,
                      None if video.pose is None else video.pose.provenance, video.jpeg,
                      dashboard.er_context if dashboard else video.context,
                      dashboard.er_jpeg if dashboard else None, dashboard.camera_rect if dashboard else None)
        self.rings.publish(frame)
        if self._audio_request is not None and self.session is not None \
                and not (self._buffered_audio and self._buffered_audio.next_send is not None) \
                and self.session.outstanding is not None and self.session.outstanding.id == self._audio_request.id:
            request = replace(self._audio_request, frames=(*self._audio_request.frames, frame_ref(frame))[-4:])
            if self.session.add_context(request, frame_parts([frame])):
                self._audio_request = request
                self._remember(request)
                self.trace.emit("request_frames", id=request.id, frames=[f.tag for f in request.frames])

    # ----- views and requests ---------------------------------------------

    def _request(self, kind: str, *, utterance: str | None, version: int | None, addressed: bool | None,
                 bearing: float | None, frames: tuple[Frame, ...], depends: tuple[str, ...],
                 ttl: float, arm: str) -> ErRequest:
        self._count += 1
        now = self.clock()
        return ErRequest(f"r{self._count}", kind, arm, self.runtime.snapshot.scope,
                         self.session.generation if self.session else 0, now, now + ttl, utterance,
                         version, addressed, bearing, tuple(frame_ref(f) for f in frames), depends)

    def _body(self) -> str:
        pose = tuple(getattr(self.motion.pose, f) for f in ("roll", "pitch", "yaw", "body", "right",
                                                             "left", "x", "y", "z"))
        speed = self.poses.max_speed(self.clock() - .3, self.clock())
        note = body_note(pose, speed is not None and speed > self.policy.quiet_deg_s)
        if self.config.pose_goals:
            note += " " + " ".join(f"{name}={getattr(self.motion.pose, field) * factor:.2f}"
                                   for name, (field, _, factor) in AXES.items())
            note += " Absolute axis limits: " + ", ".join(f"{name}=±{limit:g}" for name, limit in AXIS_LIMITS.items()) + "."
            upward = suggested_upward_pitch(self.motion.pose, self.motion.reach.goal_clear)
            note += f" For an unspecified upward look, suggested absolute pitch_deg={upward:.2f}."
        if self.gestures:
            gesture = self.gestures.last_gesture or "unspecified"
            note += f"\n[LAST GESTURE] {gesture} ({self.gestures.last})\n[RECENT LOOPY DIALOGUE] {self.recent_reply}"
            if self.gestures.worker is None:
                note += "\nExpressive gesture playback is unavailable. Gaze is available."
        return note

    def find_object(self, live, subject, again=False, side=None, degrees=None):
        """Use the current tool target with the same frame, echo and ownership checks as ER."""
        if self.lookout is not None:
            return self._seek(live, subject, again, side, degrees)
        if (not self._engaged() or self.config.mode != "on" or not self.config.find_again
                or live not in self._live_map or not nameable(subject)):
            return dict(accepted=False, status="target_unavailable")
        canonical, ambiguous = self._live_map[live]
        now = self.clock()
        version = self._versions.get(canonical, 0) + 1
        self._versions[canonical] = version
        fact = self.rings.publish(Transcript(f"{canonical}:v{version}", self.config.transcript_source,
                                             None, now, now + 30, canonical, live, version, subject, True, ambiguous))
        accepted = self._transcript_request(fact, now, settled_user=True, target=(subject, again, side))
        return dict(accepted=bool(accepted), status="queued" if accepted else "target_unavailable")

    def _transcript_request(self, transcript: Transcript, now: float, *, settled_user=False, target=None):
        text = normalize_text(transcript.text)
        if self._requested.get(transcript.utterance, "\0") in (text, None):
            return  # already requested (a correction with new words gets a new request)
        obj = self._object
        if target:
            subject, again, side_hint = target
            wanted = obj and again and obj.subject(subject) & (obj.subject(obj.label) | obj.spoken_names)
            if not wanted and not RememberedObject.subject(subject) - {"it", "same", "one", "that", "this"}:
                return
        else:
            wanted = obj and obj.requested(text)
            subject = gaze_subject(transcript.text) if settled_user and self.config.find_again else None
        if not target and settled_user and self.config.find_again:
            # A greeting, filler or ordinary exchange used to make ER seed
            # a track on the speaker. That steals the local face/tilt loop.
            if not subject and not (wanted and re.search(r"\bwhere\b", text)):
                return
            if subject and (subject in {"me", "my face", "us", "you", "yourself"}
                            or not wanted and not RememberedObject.request_words(text)):
                return
        self._ingest_frame(now)  # a frame published since the last tick is evidence too
        onset = self.rings.latest("utterance", lambda u: u.utterance == transcript.utterance and u.phase == "onset")
        start = onset.onset_at if onset is not None else now - 3
        end = self._ended.get(transcript.utterance, now)
        echo = echo_of(self.rings, transcript.utterance)
        frames = eligible_frames(self.rings, start=start - .5, end=end + .3, now=now,
                                 limit=self.config.max_frames)
        addressed = self.rings.latest("addressed", lambda a: a.utterance == transcript.utterance)
        # An ambiguous attachment keeps its words but not another utterance's direction or frames.
        bearing = None if echo or onset is None or transcript.ambiguous else onset.bearing
        if transcript.ambiguous or subject:
            # A spoken target can move between the end of the sound and the
            # final caption. Give ER the latest view, as on a return search.
            frames = eligible_frames(self.rings, start=now - 1.5, end=now, now=now, limit=self.config.max_frames)
        request = self._request("utterance", utterance=transcript.utterance, version=transcript.version,
                                addressed=None if addressed is None else addressed.addressed,
                                bearing=bearing, frames=frames,
                                depends=(transcript.id, *(f.id for f in frames)),
                                ttl=self.config.pending_ttl, arm="transcript")
        parts = utterance_parts(request, frames, transcript=transcript.text, body=self._body(),
                                hfov=self.config.hfov, gestures=self.config.gestures,
                                pose_goals=self.config.pose_goals)
        self._search = None
        if subject and not echo and not wanted:
            # The transcript may include a hint such as "turn more".
            # Supply one visual target, never a second motion instruction.
            parts[-1] = {"text": f"[TARGET] Locate {subject} in the current tagged frames. "
                                 "Call look_at_point on the visible target, otherwise ack."}
        # Energy segmentation can split one "find that same ball again"
        # into two sounds. The Live turn can still identify the known object
        # without borrowing either sound's direction or frames. Keep ambiguous
        # pronouns, echo, incomplete speech and conflicting speakers excluded.
        named_repeat = (settled_user and wanted and transcript.ambiguous
                        and (target or (obj.direct_request(transcript.text)
                             and re.search(r"\b(?:same|again|that)\b", text)
                             and obj.request_words(text) & (obj.subject(obj.label) | obj.spoken_names)))
                        and not any(u.echo and now - u.received_at <= 4 for u in self.rings.all("utterance")))
        # Energy bursts can split a long caption, too. A new concrete target
        # can use the fresh, bearing-free frames above, never an ambiguous
        # pronoun, a reference to the wrong object or recent speaker echo.
        # "Find the laptop again" can outlive the reference image. A
        # concrete name can start a fresh search. "That same one" cannot.
        named_new = (subject and not wanted and nameable(subject)
                     and not re.search(r"\b(?:same|it|that|this|one)\b", subject)
                     and not any(u.echo and now - u.received_at <= 4 for u in self.rings.all("utterance")))
        blocked = ("echo" if echo else "ambiguous" if transcript.ambiguous and not (named_repeat or named_new) else
                   "superseded" if self._primary_since_utterance(request) else
                   "expired" if wanted and now - obj.seen >= 120 else None)
        if subject and blocked:
            self.trace.emit("object_unavailable", request=request.id, reason=blocked)
            return
        if subject and self.config.mode == 'on':
            if self._track:
                self._finish_track("new_target")
            self._release_held()
            body = getattr(self.motion, 'body_policy', None)
            if body:
                body.yield_completed_look(self._utterance_start(request))
            if named_new and self.tracker is not None:
                # First check the live view. If it misses, look across the
                # desk in a few distinct views, following any explicit hint.
                home = self.motion.pose.yaw
                if not target:
                    side = re.search(r"\bturn (?:to )?(?:your )?(left|right)\b", text)
                    side_hint = side[1] if side else None
                first = (1 if side_hint == 'left' else -1) if side_hint else (1 if home <= 0 else -1)
                views = deque(y for y in (first * 39., 0., -first * 39.) if abs(y - home) >= 15.)
                self._search = Search(request.scope, now, now + .6, views, owner_request=request.id,
                                      live_utterance=transcript.live_utterance, subject=subject)
                self.counts['object_requests'] += 1
                self.trace.emit('object_requested', request=request.id, label=subject, direct=True)
        if wanted and blocked:
            self.trace.emit("object_unavailable", request=request.id, reason=blocked)
        if wanted and not blocked:
            parts[0:0] = obj.reference()
            parts[-1] = {'text': 'Look for this same object in the current tagged frames. '
                                'Point at it if clearly visible, otherwise ack.'}
            # An explicit request for this known target assigns the gaze to ER.
            # A spoken answer can otherwise take longer than the entire search.
            direct = bool(target) or obj.direct_request(transcript.text)
            self._search = Search(request.scope, now, now + .6, deque([0, 20, -20, 0]),
                                  owner_request=request.id if direct else None,
                                  live_utterance=transcript.live_utterance if direct and settled_user else None)
            self.counts['object_requests'] += 1
            self.trace.emit('object_requested', request=request.id, label=obj.label, direct=direct)
            # A second direct instruction can replace a completed look.
            # Automatic recovery and questions cannot release a hold.
            body = getattr(self.motion, 'body_policy', None)
            if body and self.config.mode == 'on' and direct and not subject:
                body.yield_completed_look(self._utterance_start(request))
        self._requested[transcript.utterance] = text
        self._newest_spoken = request.created_at
        self._set_pending(request, parts)
        return True

    def operator_prompt(self, text: str) -> tuple[bool, str]:
        """Submit a typed user turn through the normal request ledger and tool gates."""
        if not self.config.standalone or not self._engaged() or self.session is None or not self.session.admitting:
            return False, self.fault or "er_not_ready"
        if self._pending is not None or self.segmenter.active is not None:
            return False, "er_busy"
        now = self.clock()
        ident = f"{self._epoch}:operator:{self._count + 1}"
        fact = self.rings.publish(Transcript(f"{ident}:v1", "operator", None, now, now + 30,
                                             ident, "", 1, text, True, False))
        self.rings.publish(Addressed(f"{ident}:addressed", "operator", None, now, now + 30,
                                     ident, True, "direct_request"))
        self._last_speech = now
        self._transcript_request(fact, now)
        self._bound_bookkeeping()
        return True, "er_prompt_queued"

    def _set_pending(self, request: ErRequest, parts: list[dict]) -> None:
        if self._pending is not None:
            self.counts["replaced"] += 1
            self.trace.emit("request_replaced", id=self._pending[0].id, by=request.id)
        self._pending = (request, parts)

    def _gesture_in_progress(self) -> bool:
        return self.gestures is not None and (self.gestures.effect is not None
                                              or (self._held is not None and self.runtime.permits(self._held)))

    def _dispatch(self, now: float) -> None:
        session = self.session
        if session is None:
            return
        if self._pending is not None:
            request, parts = self._pending
            if (now >= request.valid_until or not self.runtime.is_current(request.scope)
                    or self._newest_spoken > request.created_at or superseded(request, self.rings, now=now)):
                self._pending = None
                self.counts["expired_pending"] += 1
                self.trace.emit("request_dropped", id=request.id, reason="expired_stale_or_superseded")
            elif session.idle:
                if self._reground_due(now) == "timed" and self._last_reground_end < request.created_at:
                    # A live track's due check goes before a queued spoken request,
                    # or talk starves it (stage A). The request keeps its place and
                    # its wait restarts; its frames still cap it when it is sent.
                    # At most one re-ground turn goes ahead of it: once one has ended
                    # since it was asked (pre-empting it or already in flight), it
                    # goes next, or back-to-back checks (ER turns longer than
                    # reground_s) would age its frames out. An early "unsure" check
                    # never goes ahead of it.
                    if now - self._last_turn_end < .3:
                        return
                    if self._send_regrounding(session, now):
                        self._pending = (replace(request, valid_until=max(
                            request.valid_until, now + self.config.pending_ttl)), parts)
                        return
                # Frozen at send: generation and evidence lifetime start now, capped by its frames.
                frames_until = min((f.captured_at + 10 for f in request.frames), default=math.inf)
                request = replace(request, generation=session.generation,
                                  valid_until=min(now + self.config.request_ttl, frames_until))
                if session.submit(request, parts):
                    self._pending = None
                    self._sent(request)
            return
        if self._track is not None:
            self._dispatch_regrounding(session, now)
            return  # no ordinary heartbeats while a track holds the gaze
        if self._search:
            self._search_tick(session, now)
            return
        if self._gesture_in_progress():
            return  # A camera heartbeat cannot replace work already promised to the speaker.
        if (self.config.heartbeat_s and self.segmenter.active is None and self._audio_request is None
                and not self._awaiting_transcript(now)
                and now - self._last_speech >= self.config.speech_quiet_s
                and now - self._last_turn_end >= self.config.heartbeat_s):
            frame = self.rings.latest("frame", lambda f: now - (f.captured_at or f.received_at) <= 2.0)
            if frame is None or frame.sequence <= self._last_heartbeat_frame:
                return
            if self.config.gestures and self.last_scene is not None:
                current_scene = scene_thumbnail(frame.jpeg)
                if same_scene(current_scene, self.last_scene):
                    self._last_heartbeat_frame = frame.sequence
                    self.counts["suppressed"] += 1
                    return
            if not session.idle:
                self.counts["suppressed"] += 1
                self._last_turn_end = now  # suppressed locally, not sent; retry after an interval
                return
            request = self._request("heartbeat", utterance=None, version=None, addressed=None, bearing=None,
                                    frames=(frame,), depends=(frame.id,), ttl=self.config.heartbeat_ttl,
                                    arm="vision")
            if session.submit(request, heartbeat_parts((frame,), body=self._body(), gestures=self.config.gestures)):
                self._last_heartbeat_frame = frame.sequence
                self.counts["heartbeats"] += 1
                self._sent(request)

    def _search_tick(self, session, now):
        """Try the last bearing and adjacent views. Only a fresh match may start a track."""
        if self.seeking:
            return self._search.tick(now)
        search, obj = self._search, self._object
        if (not (obj or search.subject) or self.config.mode != 'on' or not self.runtime.is_current(search.scope) or now - search.started > 16
                or getattr(self.outputs, 'last_primary_motion_at', -math.inf) >= search.started
                or self._newest_onset > search.started or not session.admitting):
            self.trace.emit('search_end', reason='timeout' if now - search.started > 16 else 'superseded')
            self._search = None
            self._release_held()
            return
        if (now < search.due or not session.idle or self._deferred
                or (self.segmenter.active and not search.live_utterance)
                or not self._live_decided_for_search()):
            return
        if not search.looking:
            self._release_held()
            if not search.offsets:
                self.trace.emit('search_end', reason='no_match')
                self._search = None
                return
            yaw, pitch = ((search.offsets[0], -4.) if search.subject else
                          (obj.yaw + search.offsets[0], obj.pitch))
            if search.subject and not self._reachable(yaw, pitch):
                # A head-only configuration has a smaller usable scan.
                toward = self.motion._reachable_target(yaw, pitch, now)
                yaw, pitch = toward.yaw, toward.pitch
            if not self._reachable(yaw, pitch):
                search.offsets.popleft()
                return
            effect = Effect(f'find:{search.started}:{len(search.offsets)}', search.scope,
                            Source.EMBODIED, Channel.MOTION, 'look_at', now + 4, start_before=now + 1)
            result = self.outputs.look_at(effect, yaw, pitch, ttl=3.)
            if result.startswith(('Busy', 'Policy unavailable')):
                search.due = now + .3
                return
            if not result.startswith('Queued'):
                self.trace.emit('search_end', reason='look_rejected', detail=result[:100])
                self._search = None
                return
            search.offsets.popleft()
            self.trace.emit('search_look', yaw=round(yaw, 2), pitch=round(pitch, 2))
            self._held = effect
            # Returning to a remembered bearing can take as long as the
            # first sweep, especially after "turn all the way around".
            travel = abs(self.motion.pose.yaw - yaw) / 40
            search.looking, search.due = True, now + max(1.1, travel + .35)
            return
        frame = self.rings.latest('frame', lambda f: (f.captured_at or f.received_at) >= search.due)
        if not frame or frame.sequence <= self._last_heartbeat_frame:
            return
        request = self._request('regrounding', utterance=None, version=None, addressed=None, bearing=None,
                                frames=(frame,), depends=(frame.id,), ttl=self.config.request_ttl, arm='vision')
        label = search.subject or obj.label
        parts = regrounding_parts((frame,), body=self._body(), label=label)
        if search.subject:
            parts[-1] = {'text': f'[TARGET] Locate {label} in this current tagged frame. '
                                 'Call look_at_point if visible, otherwise ack.'}
        else:
            parts = obj.reference() + parts
            parts[-1] = {'text': '[TRACKING] Find only the same object in this current frame. '
                                 'Call look_at_point if clearly visible, otherwise ack. It may be hidden or moved.'}
        if session.submit(request, parts):
            self._last_heartbeat_frame = frame.sequence
            search.looking, search.due = False, now + 1.
            self._sent(request)
            self.trace.emit('find_again', request=request.id, label=label)

    # ----- a search that remembers -------------------------------------------

    def _seek(self, live, subject, again, side, degrees):
        """Look for a thing on request (``runtime.seek``), and tell System 2 how that ended."""
        from loopy.runtime.seek import Seek

        body, now = self.motion.body_policy, self.clock()
        if not self.running or self.budget.exhausted or self.glances is None:
            return dict(accepted=False, status="unavailable", result="Loopy cannot search for things now. Nothing was looked for.")
        noun, named = thing(subject)
        if other := bool(named & OTHER):
            subject = " ".join(w for w in subject.split() if w.casefold() not in OTHER)
            noun = thing(subject)[0]
        if (again or other) and not noun and self._sought:
            subject = self._sought
        if (not self._engaged() or self.config.mode != "on" or not self.config.find_again or live not in self._live_map
                or not nameable(subject) or not thing(subject)[0]):
            return dict(accepted=False, status="target_unavailable")
        if body.stream.overruled({}):
            return dict(accepted=False, status="told_to_stop")
        but = self._looked_at(subject) if other else None
        # A newer request ends a hold, a performance and whatever was followed or looked for before.
        if self.seeking:
            self._search.over("stopped")
        self._finish_track("new_target")
        self._release_held()
        body.hold_until, body.spoken_hold = 0., False
        body.resume_attention()
        self._sought = subject
        self.lookout.keepsake.unwanted.discard(subject.casefold())
        self._search = Seek(self, subject, self.runtime.snapshot.scope, live, now, 1 if side == "left" else -1 if side == "right" else 0, degrees, but)
        self._newest_spoken = now
        self.counts["object_requests"] += 1
        self.trace.emit("object_requested", label=subject, direct=True)
        self._search.begin(now)
        return dict(accepted=True, status="queued")

    def _looked_at(self, subject):
        """The direction and half the size of the one of that name that Loopy has pointed at last, or is on its way to."""
        noun, hit = thing(subject)[0], self._search.hit if self.seeking and self._search.told == "found" else None
        if hit is not None and noun == thing(self._search.subject)[0]:
            yaw, pitch, box = hit.yaw, hit.pitch, hit.spot.box
        else:
            last = max((t for t in self.lookout.keepsake.things if t.placed and t.called({noun})), key=lambda t: t.at, default=None)
            if last is None:
                return None
            yaw, pitch, box = last.yaw, last.pitch, last.sight and last.sight.box
        return yaw, pitch, box and (.6 * (box[2] - box[0]), .6 * (box[3] - box[1]))  # and a little more

    @property
    def _watch(self):
        """What her body goes on watching for somebody (``motion.keeps_looking.Watch``), or None, as ever without --keeps-looking."""
        return getattr(getattr(getattr(self.motion, "body_policy", None), "stream", None), "watch", None)

    def _look_again(self, now):
        """The tracker has let go of the thing that somebody wants her to watch, and she goes on looking at its place. Robotics ER is asked whether it sees it
        there. If so it is followed again, and if not she stays as she is."""
        watch = self._watch
        if watch is None or not watch.thing:
            return
        if self._track is not None:
            if now - self._track.admitted > 5.:
                watch.asks = 0
            return
        if (now < watch.ask_at or self._search is not None or self._deferred is not None or self.lookout is None or self.glances is None or self.budget.exhausted
                or self._glancing is not None and not self._glancing.done() or (view := self.lookout.latest()) is None or not view.shows(*watch.place, 8.)):
            return
        watch.asked(now)
        self._glancing = asyncio.get_running_loop().create_task(self._glance_again(watch, view))

    async def _glance_again(self, watch, view):
        try:
            spot = await self.glances.where(watch.thing, view.jpeg)
        except Unanswered:
            return
        if not self.running or self._track is not None or self._search is not None or self._watch is not watch:
            return
        near = False
        if spot is not None and spot.exact:
            yaw, pitch = self.calibration.settle(view.pose, *self.calibration.gaze(view.pose, 1000 * spot.y, 1000 * spot.x))
            near = max(abs(yaw - watch.place[0]), abs(pitch - watch.place[1])) < 25.  # another one like it is another thing
        self.trace.emit("watch_again", label=watch.thing, asks=watch.asks, found=near)
        if near:
            self.point_at(watch.thing, view, spot.x, spot.y)

    @property
    def seeking(self):
        return self._search is not None and not isinstance(self._search, Search)

    def point_at(self, name, view, x, y):
        """Take up the thing at this place, as shares of the picture of a ``views.View``, as if ER had just called ``look_at_point`` there."""
        ref = FrameRef(view.sequence, f"f{view.sequence}", view.received_at, *view.size, view.pose, "telemetry_sample", view.received_at)
        request = self._request("regrounding", utterance=None, version=None, addressed=None, bearing=None, frames=(), depends=(ref.fact_id,),
                                ttl=self.config.request_ttl, arm="vision")
        self._answered(replace(request, frames=(ref,)), dict(frame=ref.tag, x=1000 * x, y=1000 * y, label=name))

    def _answered(self, request, point):
        """The answer to a question that did not go through the session passes the same gates as one that did."""
        self._remember(request)
        self.on_calls(request, request.generation, [dict(id=f"glance:{request.id}", name="look_at_point" if point else "ack", args=point or {})])
        self.on_turn_end(request, "complete")

    def _live_decided_for_search(self):
        return (self.config.standalone
                or self._search.owner_request is not None
                or getattr(self.outputs, 'last_primary_release_at', -math.inf) >= self._search.started
                or self.live_decided(None))

    def _reground_due(self, now: float) -> str | None:
        """"timed" once reground_s has passed since ER last grounded the live
        track, "unsure" sooner while the tracker's score is low, else None."""
        track = self._track
        if track is None or now - track.last_request < 1.0:
            return None
        if self.config.reground_s and now - track.er_grounded >= self.config.reground_s and (self.lookout is None or track.strayed):
            return "timed"
        if track.low_since is not None and now - track.low_since >= .3 and now - track.er_grounded >= 1.0:
            return "unsure"
        return None

    def _dispatch_regrounding(self, session, now: float) -> None:
        """ER checks the tracked thing on a timer, or sooner when the tracker is unsure.

        A timed check does not wait for people to stop talking. ER takes one turn
        at a time, so conversation would otherwise hold the socket for the whole
        track. An early (unsure) check still yields to speech, like a heartbeat.
        """
        due = self._reground_due(now)
        if due is None or not session.idle or now - self._last_turn_end < .3:
            return
        if due == "unsure" and (self.segmenter.active is not None or self._audio_request is not None
                                or self._awaiting_transcript(now)):
            return
        self._send_regrounding(session, now)

    def _send_regrounding(self, session, now: float) -> bool:
        track = self._track
        frame = self.rings.latest("frame", lambda f: now - (f.captured_at or f.received_at) <= 1.5)
        if frame is None or frame.sequence <= self._last_heartbeat_frame:
            return False
        request = self._request("regrounding", utterance=None, version=None, addressed=None, bearing=None,
                                frames=(frame,), depends=(frame.id,), ttl=self.config.heartbeat_ttl, arm="vision")
        if self.lookout is not None:
            track.last_request = now
            if self.glances is not None and self.lookout.latest() is not None and (self._glancing is None or self._glancing.done()):
                self._last_heartbeat_frame = frame.sequence
                self.counts["regrounds"] += 1
                self._glancing = asyncio.get_running_loop().create_task(self._glance_back(track, request, frame))
            return True
        parts = regrounding_parts((frame,), body=self._body(), label=track.label)
        if self.config.find_again:
            parts[-1] = {'text': f'[TRACKING] Follow only {track.label} in this frame. '
                                     'If clearly visible call look_at_point on it, otherwise ack.'}
        if not session.submit(request, parts):
            return False
        self._last_heartbeat_frame = frame.sequence
        track.last_request = now
        self.counts["regrounds"] += 1
        self._sent(request)
        self._ledger[request.id].revision = track.revision  # ER's answer is about this target only
        return True

    async def _glance_back(self, track, request, frame):
        """Whether the thing that is followed is still the one, by a question of its own."""
        revision = track.revision
        try:
            spot = await self.glances.where(track.label, frame.jpeg)
        except Unanswered:
            return
        if spot is None and track.low_since is None and track.denied < 1:  # the tracker is sure of it, so ER is asked once more
            track.denied += 1
        elif self._track is track and self.running:
            self._remember(request)
            self._ledger[request.id].revision = revision  # ER's answer is about this target only
            self._answered(request, spot and dict(frame=frame.sequence, x=1000 * spot.x, y=1000 * spot.y, label=track.label))
            track.at, track.strayed, track.denied = None, False, 0

    def _newer_speech(self, request: ErRequest) -> bool:
        """Speech that began after this request's own utterance, or a newer spoken request."""
        own = self.rings.latest("utterance", lambda u: u.utterance == request.utterance and u.phase == "onset")
        baseline = max(request.created_at, own.onset_at if own is not None else -math.inf)
        return self._newest_spoken > request.created_at or self._newest_onset > baseline + .3

    def _utterance_start(self, request: ErRequest) -> float:
        # The final transcript/request can arrive after Live's motion call.
        # Use speech onset or the earliest transcript, not dispatch time.
        starts = [u.onset_at for u in self.rings.all("utterance") if u.utterance == request.utterance]
        starts += [t.received_at for t in self.rings.all("transcript") if t.utterance == request.utterance]
        return min(starts, default=request.created_at)

    def _primary_since_utterance(self, request: ErRequest) -> bool:
        return getattr(self.outputs, "last_primary_motion_at", -math.inf) >= self._utterance_start(request)

    def _live_decided(self, request: ErRequest, label: str) -> bool:
        # A release on these words hands the gaze back immediately, even
        # during a long spoken reply. A later instruction still supersedes it.
        if self.config.find_again:
            if self._search and self._search.owner_request == request.id:
                return True
            if request.kind == 'utterance' and label:
                # A new named object may leave the frame during a spoken reply.
                # Only accept an exact request/label overlap on this revision.
                fact = self.rings.latest('transcript', lambda t: t.id in request.depends)
                if (fact and fact.final and not fact.ambiguous and not echo_of(self.rings, fact.utterance)
                        and RememberedObject.direct_request(fact.text)
                        and RememberedObject.request_words(normalize_text(fact.text)) & RememberedObject.subject(label)):
                    return True
            if (request.kind == 'utterance' and request.utterance is not None
                    and getattr(self.outputs, 'last_primary_release_at', -math.inf) >= self._utterance_start(request)):
                return True
            if request.kind == 'regrounding' and self._search:
                return self._live_decided_for_search()
            if request.kind == 'regrounding' and self._watch is not None:
                return True  # it was asked for long ago, and her eyes are there already
        live = None if request.utterance is None else next(
            (ident for ident, (canonical, _) in self._live_map.items() if canonical == request.utterance), "")
        return self.config.standalone or self.live_decided(live)

    def _drain_deferred(self) -> None:
        if self._deferred is None:
            return
        owner, generation, args, ident = self._deferred
        entry = self._ledger.get(owner)
        if entry is None:
            self._deferred = None
            return
        outcome = self._decide(entry.request, generation, "look_at_point", args, ident, False, resuming=True)
        if outcome.status == "deferred":
            return
        self._deferred = None
        if self.tracker is not None:
            self._drop_seed(ident)  # no-op once promoted
        entry.outcomes[ident] = outcome
        self.counts[outcome.status if outcome.status in self.counts else "rejected"] += 1
        self.trace.emit("deferred_look", request=owner, call=_short(ident),
                        outcome=outcome.status, reason=outcome.reason, yaw=outcome.yaw, pitch=outcome.pitch)
        self._pointer_safe(self._pointer_rescue, entry.request, generation, ident, args, outcome)

    def _awaiting_transcript(self, now: float) -> bool:
        """A heartbeat must not take the socket just before a spoken request."""
        return not self.config.standalone and any(ident not in self._requested and now - ended <= self.config.transcript_wait_s
                   and not echo_of(self.rings, ident) for ident, ended in self._ended.items())

    def _remember(self, request: ErRequest) -> None:
        entry = self._ledger.get(request.id)
        if entry is None:
            self._ledger[request.id] = _Ledger(request, outcomes={}, effects={})
            self._order.append(request.id)
            while len(self._order) > 256:
                self._ledger.pop(self._order.popleft(), None)
        else:
            entry.request = request

    def _sent(self, request: ErRequest) -> None:
        self._remember(request)
        self._ledger[request.id].sent_at = self.clock()
        if self.config.gestures and request.frames:
            frame = self.rings.latest("frame", lambda f: f.sequence == request.frames[-1].tag)
            if frame is not None:
                self.last_scene = scene_thumbnail(frame.jpeg)
        if self.lookout is not None:
            for ref in request.frames:
                frame = ref.part is None and self.rings.latest("frame", lambda f, ref=ref: f.sequence == ref.tag)
                if frame:
                    self.lookout.asked(frame)
        self.counts["requests"] += 1
        self.trace.emit("request", id=request.id, request_kind=request.kind, arm=request.arm,
                        generation=request.generation, utterance=request.utterance,
                        transcript_version=request.transcript_version, addressed=request.addressed,
                        bearing=request.bearing, frames=[f.tag for f in request.frames],
                        dashboard_frames=[f.tag for f in request.frames if f.camera_rect is not None])

    # ----- audio arm -------------------------------------------------------

    def _audio_ingress(self, pcm: bytes, echo: bool) -> None:
        if echo:  # Loopy's own voice never enters pre-roll or a stream
            self._preroll.clear()
            self._preroll_bytes = 0
            if self._buffered_audio is not None and not self._buffered_audio.sealed:
                self._drop_buffered_audio("echo")
            if self._audio_request is not None and not (self._buffered_audio and self._buffered_audio.sealed):
                self._audio_end(self.clock())  # seal what the person said before Loopy spoke
            return
        self._preroll.append(pcm)
        self._preroll_bytes += len(pcm)
        while self._preroll_bytes > self.config.preroll_s * 32000 and len(self._preroll) > 1:
            self._preroll_bytes -= len(self._preroll.popleft())
        clip = self._buffered_audio
        if clip is not None:
            if not clip.sealed:
                if len(clip.pcm) + len(pcm) > (self.config.pending_ttl + self.config.preroll_s) * 32000:
                    self._drop_buffered_audio("too_long")
                else:
                    clip.pcm.extend(pcm)
                    clip.last_capture = self.clock()
            if clip.next_send is not None:
                return  # captured room audio belongs to a different turn
        request, session = self._audio_request, self.session
        if request is not None and session is not None and session.stream_audio(request.id, pcm):
            self._last_audio_at = self.clock()

    def _audio_fallback(self, ident: str, reason: str) -> None:
        """Live's transcript carries this utterance instead; never a late audio burst."""
        if self._audio_request is not None and self._audio_request.utterance == ident:
            self._audio_request = None
        if self.config.standalone:
            self.trace.emit("audio_dropped", utterance=ident, reason=reason)
            return
        self._fallback.add(ident)
        self._requested.pop(ident, None)
        self.counts["audio_fallbacks"] += 1
        self.trace.emit("audio_fallback", utterance=ident, reason=reason)
        final = self.rings.latest("transcript", lambda t: t.utterance == ident and t.final)
        if final is not None:  # Live's transcript already arrived
            self._transcript_request(final, self.clock())

    def _audio_onset(self, ident: str, at: float, bearing: float | None, now: float) -> None:
        self._ingest_frame(now)
        session = self.session
        if session is None or (not session.idle and not (self.config.standalone and session.admitting)):
            # Audio sent into another turn gets folded into it; bind via the transcript.
            self._audio_fallback(ident, "er_busy")
            return
        if self._buffered_audio is not None:
            self._audio_fallback(ident, "audio_buffer_full")
            return
        if not self.config.standalone and self._reground_due(now) == "timed":
            # The live track's due check takes the idle socket; the words follow by transcript.
            self._audio_fallback(ident, "regrounding_due")
            return
        if not self.config.standalone and self._track is not None and self.config.reground_s:
            # An audio turn holds ER's one socket for the whole utterance (up to the
            # segmenter's 20 s) plus ER's answer, and nothing can pre-empt it: a timed
            # [TRACKING] check falling due meanwhile would wait it out and the track give
            # up unconfirmed. While a track is live the words go by transcript instead:
            # one bounded turn, queued behind a due check (at most one ahead of it).
            self._audio_fallback(ident, "tracking")
            return
        frames = eligible_frames(self.rings, start=at - 1.0, end=now, now=now, limit=1)
        request = self._request(
            "utterance", utterance=ident, version=None, addressed=None, bearing=bearing, frames=frames,
            depends=tuple(f.id for f in frames), ttl=self.config.request_ttl + self.segmenter.max_s, arm="audio")
        if not session.idle:
            self._buffered_audio = _BufferedSpeech(request, bytearray(b"".join(self._preroll)), now)
            self.trace.emit("audio_buffered", utterance=ident, reason="er_busy")
            return
        if self._begin_audio(request, frames):
            for chunk in self._preroll:
                session.stream_audio(request.id, chunk)

    def _begin_audio(self, request: ErRequest, frames: tuple[Frame, ...]) -> bool:
        parts = utterance_parts(request, frames,
                                transcript=None, body=self._body(), hfov=self.config.hfov, gestures=self.config.gestures,
                                pose_goals=self.config.pose_goals)[:-1]
        if not self.session.begin_audio(request, parts):
            self._audio_fallback(request.utterance, "er_not_idle")
            return False
        self._audio_request = request
        self._requested[request.utterance] = None
        self._newest_spoken = request.created_at
        self._last_audio_at = self.clock()
        self._sent(request)
        return True

    def _drop_buffered_audio(self, reason: str) -> None:
        clip, self._buffered_audio = self._buffered_audio, None
        if clip is not None:
            self.trace.emit("audio_dropped", utterance=clip.request.utterance, reason=reason)
            if clip.next_send is not None:
                self._audio_end(self.clock())

    def _pump_buffered_audio(self, now: float) -> None:
        clip, session = self._buffered_audio, self.session
        if clip is None:
            return
        request = clip.request
        if clip.after_ack_loop and self.runtime.is_current(request.scope) and self._newest_spoken <= request.created_at:
            # Only an unsent follow-up may cross this intentional socket replacement.
            if now - request.created_at >= self.config.pending_ttl:
                self._drop_buffered_audio("expired")
                return
            if session.generation in (request.generation, request.generation + 1) and not session.idle:
                return
            if session.idle and session.generation == request.generation + 1:
                clip.request = request = replace(request, generation=session.generation)
            clip.after_ack_loop = False
        if (not session.admitting or session.generation != request.generation
                or not self.runtime.is_current(request.scope) or self._newest_spoken > request.created_at):
            self._drop_buffered_audio("stale")
            return
        if clip.next_send is None:
            if now - request.created_at >= self.config.pending_ttl or (not clip.sealed and now - clip.last_capture > 1):
                self._drop_buffered_audio("expired")
                return
            if not clip.sealed or not session.idle:
                return
            # Ground the words in the dashboard at capture, before subsequent motion.
            frame = self.rings.latest("frame", lambda f: f.captured_at is not None and now < f.valid_until
                                      and request.created_at - 1 <= f.captured_at <= clip.last_capture)
            frames = (frame,) if frame is not None else ()
            request = replace(request, frames=tuple(frame_ref(f) for f in frames), depends=tuple(f.id for f in frames))
            if not self._begin_audio(request, frames):
                self._buffered_audio = None
                return
            clip.next_send = now
        if now < clip.next_send:
            return
        # 40 ms of mono PCM16 per send. Never dump a backlogged utterance into
        # realtimeInput in a burst or interleave it with the current microphone.
        chunk = bytes(clip.pcm[clip.offset:clip.offset + 1280])
        if not session.stream_audio(request.id, chunk):
            self._drop_buffered_audio("stream_closed")
            return
        self._last_audio_at = now
        clip.offset += len(chunk)
        clip.next_send = now + len(chunk) / 32000
        if clip.offset >= len(clip.pcm):
            self._buffered_audio = None
            self._audio_end(now)

    def _audio_end(self, now: float) -> None:
        request, session = self._audio_request, self.session
        if request is None or session is None or session.outstanding is None \
                or session.outstanding.id != request.id:
            return  # not bound yet; _begin_audio ends it
        frames_until = min((f.captured_at + 10 for f in request.frames), default=math.inf)
        sealed = replace(request, valid_until=min(now + self.config.request_ttl, frames_until))
        if session.end_audio(sealed):
            self._remember(sealed)
            self.trace.emit("request_frames", id=sealed.id, frames=[f.tag for f in sealed.frames])
        self._audio_request = None

    # ----- tick ------------------------------------------------------------

    def _tick(self) -> None:
        now = self.clock()
        snapshot = self.runtime.snapshot
        pose = self.motion.pose
        self.poses.sample(now, pose.roll, pose.pitch, pose.yaw)
        if snapshot.state != State.ENGAGED:
            if self.running:
                self.stop(f"supervisor_{snapshot.state}")
            self._epoch = None
            return
        if self._epoch != snapshot.scope.epoch and self.running:
            self.stop("epoch_changed")
        if not self.running:
            if self.seeking:
                self._search.over("gave_up")
            # One session per awake epoch: a failed ER stays off until the next wake.
            if self._epoch != snapshot.scope.epoch and (self.config.standalone or self.live_ready()):
                if self.budget.exhausted:
                    self.fault = "er_budget_exhausted"
                    self._epoch = snapshot.scope.epoch
                else:
                    self.fault = None
                    self._start(snapshot.scope.epoch)
            return
        self._ingest_frame(now)
        for ident in [i for i, ended in self._ended.items() if now - ended > 60]:
            del self._ended[ident]
        self._bound_bookkeeping()
        if self._audio_request is not None and now - self._last_audio_at > 1.0:
            self._audio_end(now)  # capture stalled: never leave ER listening
        self.budget.save(now)
        if self.budget.integrity is not None and self.fault is None:
            self.fault = self.budget.integrity
            self.stop(self.budget.integrity)
            return
        self._track_tick(now)
        self._pointer_safe(self._pointer_tick, now)
        self._drain_deferred()
        self._pump_buffered_audio(now)
        self._dispatch(now)

    # ----- local object tracking -----------------------------------------------

    def _gaze(self, point) -> tuple[float, float] | None:
        """Absolute gaze of a tracked point, from the head pose when its frame was exposed.

        One convention with validate_look: the gaze comes from the head at exposure (its
        yaw is in the world frame, so the body yaw passed along does not enter it), and
        reach is judged separately, from the live body when admitted (``_reachable``).
        """
        if self.calibration is None:
            return None
        rpy = self.poses.at(point.at - self.tracker.lag.value)
        if rpy is None:
            return None
        p = self.motion.pose
        return self.calibration.gaze((rpy[0], rpy[1], rpy[2], p.body, p.right, p.left, p.x, p.y, p.z),
                                     float(point.y), float(point.x))

    def _live_body(self) -> float:
        return float(getattr(self.motion.pose, "body", 0.0))

    def _reachable(self, yaw: float, pitch: float) -> bool:
        """Inside the policy box and the head's reach from the live body (or anywhere the
        body assist can turn to: tracks and ER's pinned looks are sustained gaze)."""
        within = getattr(self.motion, "gaze_reachable", None)
        return (abs(yaw) <= self.policy.reach_yaw and abs(pitch) <= self.policy.reach_pitch
                and (within(yaw, pitch) if within is not None
                     else reachable(yaw, pitch, self._live_body())))

    def _tracking_gaze(self, yaw, pitch):
        """A visible target can sit past the centerable part of the image.

        Play turns toward the nearest usable bearing. Never treat that
        clamped command as fresh evidence about where the object is.
        """
        if (self.config.find_again and getattr(self.motion, 'body_policy', None) is not None
                and abs(yaw) <= self.policy.reach_yaw + 15 and abs(pitch) <= self.policy.reach_pitch):
            target = self.motion._reachable_target(yaw, pitch, self.clock())
            yaw, pitch = target.yaw, target.pitch
        return (yaw, pitch) if self._reachable(yaw, pitch) else None

    def _track_live(self, track: _Track | None, now: float) -> bool:
        if track is None:
            return False
        if track.effect is None:
            return True  # shadow: nothing leased, the track itself is the record
        if not self.runtime.permits(track.effect):
            return False
        # Queued intents apply on the writer's next tick, before start_before.
        return self.outputs.tracking_object(track.effect) or now - track.admitted < 1.0

    def _finish_track(self, reason: str, *, hold: bool = True) -> None:
        track, self._track = self._track, None
        if track is None:
            return
        if self._glancing is not None and not self._glancing.done():
            self._glancing.cancel()
        if (self._object and track.effect and self.runtime.permits(track.effect)
                and reason in ('lost', 'er_ack', 'reground_lost') and self._object.seen >= track.admitted
                and ((watch := self._watch) is None or watch.moves(self.clock()))):  # where it stood still she stays, see ``_look_again``
            now = self.clock()
            self._search = Search(track.effect.scope, now, now + .8, deque([0, 16, -16]))
        if hold and track.effect is not None:
            self.outputs.end_track(track.effect)  # a still frame, then face tracking resumes
            self._held = track.effect
        if self.tracker is not None:
            self.tracker.cancel(track.tid)
        self.counts["track_ends"] += 1
        self.trace.emit("track_end", reason=reason, seconds=round(self.clock() - track.admitted, 2),
                        points=track.points, regrounds=track.regrounds, confirmed=track.confirmed,
                        label=track.label)

    def _track_tick(self, now: float) -> None:
        if self.tracker is None:
            return
        for kind, tid, values in self.tracker.poll():
            call = self._seed_calls.get(tid)
            seed = None if call is None else self._seeds.get(call)
            if kind == "seeded" and seed is not None and seed.state == "pending":
                seed.state, seed.point = "seeded", values.get("point")
                self.trace.emit("track_seed", call=_short(call), catchup_frames=values.get("catchup_frames"),
                                catchup_ms=values.get("catchup_ms"))
            elif kind == "candidate" and seed is not None and seed.state == "seeded":
                seed.point = values["point"]
            elif kind == "failed" and seed is not None and seed.state in ("pending", "seeded"):
                seed.state, seed.reason = "failed", str(values.get("reason", ""))
                self.counts["seed_failures"] += 1
                self.trace.emit("track_seed_failed", call=_short(call), reason=seed.reason)
                if (seed.reason == "lost_in_catchup" and self._track is not None
                        and seed.checks is not None and seed.checks == self._track.revision):
                    # ER's answer to "still following it?" could not be followed from its
                    # frame to now: the thing moved away or left. Stop following.
                    # (Stage A r14: the old track had drifted onto the shirt.)
                    self._finish_track("reground_lost")
            elif kind == "point" and self._track is not None and self._track.tid == tid:
                self._on_point(values["point"], now)
            elif kind == "ended" and self._track is not None and self._track.tid == tid:
                self._finish_track(str(values.get("reason", "ended")))
        track, blind = self._track, False
        if self._watch is not None and (frame := self.rings.latest("frame")) is not None:
            if frame.received_at - self._pictured_at > BLIND_S:
                self._sees_since = frame.received_at
            self._pictured_at = frame.received_at
            blind = now - self._pictured_at > BLIND_S or now - self._sees_since < 1.
        if track is not None:
            if now - track.admitted >= self.config.track_cap_s:
                # The writer's lease ends even when every re-ground succeeds.
                # Don't diagnose a normal timeout as an unapplied command.
                self._finish_track("lease_expired", hold=False)
            elif not self._track_live(track, now):
                gone = track.effect is not None and not self.runtime.permits(track.effect)
                self._finish_track("revoked" if gone else "not_applied", hold=False)
            elif now - track.grounded > self.config.track_s and not self._asking(track, now):
                self._finish_track("unconfirmed")
            elif now - track.admitted > 1.5 and now - track.last_point > 1.0 and not blind:
                self._finish_track("stale")
        self._look_again(now)
        if now - self._lag_fit_at >= 5.0:
            self._lag_fit_at = now
            times, _roll, pitch, yaw = self.poses.arrays()
            self.tracker.lag.fit(times, yaw, pitch)
        while len(self._seeds) > 64:  # bounded: seeds only matter for a few seconds
            old = next(iter(self._seeds))
            self._seed_calls.pop(self._seeds.pop(old).tid, None)

    def _asking(self, track: _Track, now: float) -> bool:
        """A re-ground sent since ER last grounded the track still awaits ER's answer.

        The give-up window then waits for that answer, briefly: a check that ER
        is already answering must not lose its track by a fraction of a second.
        """
        session = self.session
        outstanding = None if session is None else session.outstanding
        return (outstanding is not None and outstanding.kind == "regrounding"
                and track.last_request > track.grounded and now - track.last_request < REGROUND_GRACE_S)

    def _on_point(self, point, now: float) -> None:
        track = self._track
        track.last_point = now
        track.points += 1
        if point.ok:
            track.history.append((point.at, float(point.y), float(point.x)))
        gaze = self._gaze(point)
        if gaze is None:
            return
        target = self._tracking_gaze(*gaze)
        if target is None:
            # Hold the last reachable target; the head never drives into its limit.
            track.out_since = now if track.out_since is None else track.out_since
            if now - track.out_since >= .5:
                self._finish_track("out_of_reach")
            return
        yaw, pitch = target
        track.out_since = None
        low = not point.ok or point.score < self.tracker.policy.low_score
        track.low_since = (now if track.low_since is None else track.low_since) if low else None
        if point.ok and not low and self._object is not None:
            self._object.yaw, self._object.pitch = yaw, pitch
        if self.lookout is not None and point.ok and not low:
            self._stands(track, point, now)
        if point.ok and track.effect is not None:
            self.outputs.update_track(track.effect, yaw, pitch, point.at)
        if now - track.last_sample >= .5:
            track.last_sample = now
            self.trace.emit("track_point", yaw=round(yaw, 2), pitch=round(pitch, 2), ok=point.ok,
                            clamped=target != gaze,
                            score=round(point.score, 3), lag=round(self.tracker.lag.value, 3),
                            shadow=track.effect is None)

    def _stands(self, track, point, now):
        """What the tracker still has where ER pointed at it needs nobody to confirm it, and has a place in the room. That is told from where
        the head really was, and only while it hardly turns."""
        speed, there = self.poses.max_speed(now - .6, now), self.lookout.policy.exposure(point.at)[1]
        if speed is None or speed > 15 or there is None:
            return
        place = self.calibration.settle(there, *self.calibration.gaze(there, float(point.y), float(point.x)))
        track.at = track.at or place
        if max(abs(track.at[0] - place[0]), abs(track.at[1] - place[1])) > STANDS_DEG:
            track.strayed = True
        if not track.strayed:
            track.grounded = now
        if self._kept is not None:
            self.lookout.keepsake.follow(now, self._kept, *place)

    def _release_held(self) -> None:
        """ER's own settling lease never makes ER's next look busy."""
        held, self._held = self._held, None
        if held is not None and self.runtime.permits(held):
            self.runtime.revoke_effect(held.id, scope=held.scope)

    def _seed(self, ident: str, request: ErRequest, args: dict) -> _Seed:
        seed = self._seeds.get(ident)
        if seed is None:
            ref = next(f for f in request.frames if f.tag == int(args["frame"]))
            # captured_at is the camera receipt of that exact frame: the ring's key.
            tid = self.tracker.seed(seed_at=ref.captured_at, y=float(args["y"]), x=float(args["x"]))
            entry = self._ledger.get(request.id)
            checks = entry.revision if request.kind == "regrounding" and entry is not None else None
            seed = self._seeds[ident] = _Seed(tid, checks=checks)
            self._seed_calls[tid] = ident
        return seed

    def _drop_seed(self, ident: str) -> None:
        seed = self._seeds.get(ident)
        if seed is not None and seed.state in ("pending", "seeded"):
            seed.state = "dropped"
            self.tracker.cancel(seed.tid)

    def object_evidence(self):
        """A last bearing is a search hint, never evidence of current visibility."""
        if self._search and self._search.subject:
            return {'label': self._search.subject, 'state': 'searching'}
        obj, track, now = self._object, self._track, self.clock()
        if obj is None or now - obj.seen >= 120:
            return None
        visible = (self._track_live(track, now) and track.effect is not None
                   and track.low_since is None and track.out_since is None
                   and now - track.grounded <= self.config.track_s and now - track.last_point <= 1.)
        state = 'tracking' if visible else 'searching' if self._search else 'unconfirmed'
        return {'label': obj.label, 'state': state}

    def object_bearing(self, name):
        """(yaw, pitch) where the named object was last seen, or None. A performance may look there."""
        if self.lookout is not None and (place := self.lookout.keepsake.place(name)):
            return place.yaw, place.pitch
        obj = self._object
        if (obj is None or self.clock() - obj.seen >= 120
                or not RememberedObject.subject(name) & (RememberedObject.subject(obj.label) | obj.spoken_names)):
            return None
        return obj.yaw, obj.pitch

    def _remember_target(self, request, label, args, geometry, now):
        if not self.config.find_again:
            return
        # ER may call a ball a circle. Remember the person's noun only when
        # the matched label and requested subject agree. Never learn the
        # surrounding location ("on the laptop") as another name for it.
        previous = self._object
        words = frozenset()
        if previous and label == previous.label:
            words = previous.spoken_names
        if request.kind == 'utterance':
            heard = self.rings.latest('transcript', lambda t: t.utterance == request.utterance and t.final)
            if heard and not heard.ambiguous:
                subject = RememberedObject.request_words(normalize_text(heard.text))
                if len(subject) <= 6 and subject & RememberedObject.subject(label):
                    words = frozenset(subject | words) if len(subject | words) <= 8 else frozenset(subject)
        # Replace the reference and bearing together. Otherwise a spoken
        # switch of target would update the old object's bearing on each tick.
        self._search = self._object = None
        if nameable(label):
            frame = self.rings.latest('frame', lambda f: f.sequence == args.get('frame'))
            if frame:
                self._object = RememberedObject(label, geometry.yaw, geometry.pitch, now,
                                                frame.jpeg, args['x'], args['y'], words)

    def _admit_track(self, request, generation, ident, args, seed: _Seed, geometry: Outcome, now: float,
                     *, source: str = "er") -> Outcome:
        entry = self._ledger[request.id]
        label = " ".join(str(args.get("label", "")).split())[:80]
        track = self._track
        if self._track_live(track, now):
            # Re-grounded in place: the same lease follows ER's newest point.
            self.tracker.promote(seed.tid)
            seed.state = "promoted"
            track.tid, track.label, track.request, track.grounded = seed.tid, label, request.id, now
            if source == "er":
                # ER picked the target again (same label or not): whatever was asked about the
                # old one, a pointer job or a [TRACKING] turn, no longer applies.
                track.er_grounded = now
                track.revision = self._next_revision()
                if track.effect:
                    self._remember_target(request, label, args, geometry, now)
            track.low_since = track.out_since = None
            track.last_point = now
            track.regrounds += 1
            self.counts["regrounded"] += 1
            if track.effect is not None:
                self.outputs.update_track(track.effect, geometry.yaw, geometry.pitch, seed.point.at)
            self.trace.emit("track_regrounded", request=request.id, call=_short(ident), label=label, source=source)
            return replace(geometry, status="shadow") if track.effect is None else geometry
        self._finish_track("replaced", hold=False)
        self._release_held()
        effect = Effect(_effect_id(generation, request.id, ident), request.scope, Source.EMBODIED,
                        Channel.MOTION, "look_at", now + self.config.track_cap_s + 1, start_before=now + 1.0)
        if self.config.mode == "shadow":
            if not self.outputs.would_look(effect):
                self._drop_seed(ident)
                return Outcome("rejected", "busy", geometry.yaw, geometry.pitch)
            effect = None
        else:
            result = self.outputs.track_at(effect, geometry.yaw, geometry.pitch, ttl=self.config.track_cap_s)
            if not result.startswith("Queued"):
                if (source == "er" and self.config.find_again and result.startswith("Policy unavailable")
                        and request.kind in ("utterance", "regrounding") and now + .3 < request.valid_until):
                    # No effect was claimed. During a short heartbeat gap the
                    # candidate can keep tracking locally. _decide rechecks the
                    # request, ownership, newer speech and geometry on retry.
                    if not seed.retry_at:
                        self.trace.emit("track_wait", request=request.id, reason="policy_unavailable")
                    seed.retry_at = now + .3
                    self._deferred = (request.id, generation, dict(args), ident)
                    return Outcome("deferred", "waiting_for_policy")
                self._drop_seed(ident)
                return Outcome("rejected", "busy" if result.startswith("Busy") else "unavailable",
                               geometry.yaw, geometry.pitch)
            entry.effects[ident] = effect
        self.tracker.promote(seed.tid)
        seed.state = "promoted"
        kept = self._search.found(now) if self.seeking else None
        self._track = _Track(seed.tid, effect, label, request.id, now, now, now, revision=self._next_revision(),
                             er_grounded=now)
        if effect and (stream := getattr(getattr(self.motion, "body_policy", None), "stream", None)) is not None:
            stream.follows = label
        if effect:
            self._remember_target(request, label, args, geometry, now)
            self._kept = kept
        self.counts["tracks"] += 1
        self.trace.emit("track_start", request=request.id, call=_short(ident), label=label,
                        yaw=round(geometry.yaw, 2), pitch=round(geometry.pitch, 2), shadow=effect is None)
        return replace(geometry, status="shadow") if effect is None else geometry

    def _next_revision(self) -> int:
        self._revisions += 1
        return self._revisions

    # ----- Perceptron pointer (--pointer) ------------------------------------------
    #
    # ER decides and names; Perceptron only finds the named thing in a frame
    # (loopy_pointer). Shadow asks for every labelled ER look on the frame ER saw,
    # and for timed re-grounds of a live track, and logs both answers with times and
    # the angular gap to the pointer trace. It never acts. "on" also lets an answer
    # (a) re-ground the live track in place by name, so re-grounds no longer wait for
    # ER's one socket, and (b) re-aim a look ER named whose own frame failed the
    # quiet-head gate, on a newer quiet frame. Either goes through the same gates as
    # an ER look; the pointer never starts a track or a look ER did not name.

    def _pointer_safe(self, handler, *args) -> None:
        """A pointer bug turns the pointer off; ER, Live and the tracker continue."""
        if self.pointer is None:
            return
        try:
            handler(*args)
        except Exception as exc:  # noqa: BLE001
            self.pointer_fault = f"pointer_local_failed:{type(exc).__name__}"
            LOG.error("Pointer stopped after a local error (%s); ER continues", type(exc).__name__)
            self.pointer_trace.emit("pointer_fault", error=type(exc).__name__)
            self._pointer_reset()
            self.pointer = None

    def _pointer_reset(self) -> None:
        self._pointer_jobs.clear()
        self._rescue_wait = None
        pending, self._pointer_seed = self._pointer_seed, None
        if pending is not None and self.tracker is not None:
            self._drop_seed(pending[2])

    def _pointer_submit(self, purpose: str, frame: Frame, label: str, **context) -> str | None:
        job = self.pointer.submit(frame.jpeg, label, width=frame.width, height=frame.height)
        if job is None:
            self.counts["pointer_refused"] += 1
            self.pointer_trace.emit("pointer_skipped", purpose=purpose, reason="busy", frame=frame.sequence,
                                    label=label, request=context.get("request"), call=context.get("call"))
            return None
        self._pointer_jobs[job] = {"purpose": purpose, "sent_at": self.clock(), "frame": frame_ref(frame),
                                   "label": label, **context}
        while len(self._pointer_jobs) > 64:
            self._pointer_jobs.pop(next(iter(self._pointer_jobs)))
        self.counts["pointer_requests"] += 1
        return job

    def _pointer_tick(self, now: float) -> None:
        for job, answer in self.pointer.poll():
            context = self._pointer_jobs.pop(job.ident, None)
            if context is None:
                continue  # asked before a stop or a new epoch
            self.counts["pointer_found" if answer.found else "pointer_missed"] += 1
            {"er_look": self._pointer_compared, "reground": self._pointer_regrounded,
             "rescue": self._pointer_reaimed}[context["purpose"]](job.ident, context, answer, now)
        self._pointer_rescue_tick(now)
        self._pointer_seed_tick(now)
        self._pointer_reground_tick(now)

    def _pointer_row(self, job: str, context: dict, answer, now: float) -> dict:
        ref = context["frame"]
        aim = None
        if answer.found and self.calibration is not None and ref.pose is not None:
            yaw, pitch = self.calibration.gaze(ref.pose, answer.y, answer.x)
            aim = {"yaw": round(yaw, 2), "pitch": round(pitch, 2)}  # the head target it would give
        return {"job": job, "purpose": context["purpose"], "mode": self.config.pointer, "label": context["label"],
                "nameable": nameable(context["label"]), "request": context.get("request"),
                "call": context.get("call"), "frame": ref.tag, "frame_at": round(ref.captured_at, 4),
                "sent_at": round(context["sent_at"], 4), "frame_age_s": round(now - ref.captured_at, 3),
                **answer.record(), "aim": aim}

    def _gap(self, ref: FrameRef, a: tuple[float, float], b: tuple[float, float]) -> float | None:
        """Degrees between the head aims two [y, x] points of one frame would give."""
        if self.calibration is None or ref.pose is None:
            return None
        yaw_a, pitch_a = self.calibration.gaze(ref.pose, *a)
        yaw_b, pitch_b = self.calibration.gaze(ref.pose, *b)
        return round(math.hypot(yaw_a - yaw_b, pitch_a - pitch_b), 2)

    # ER looks: ask for the same label on the same frame, and compare.

    def _pointer_after_look(self, request: ErRequest, generation: int, ident: str, args: dict,
                            outcome: Outcome) -> None:
        label = _label(args)
        if not label:
            self.counts["pointer_unlabelled"] += 1  # nothing to name: ER's own look stands as it is
            return
        try:
            tag, y, x = int(args["frame"]), float(args["y"]), float(args["x"])
        except (KeyError, TypeError, ValueError):
            return
        frame = self.rings.latest("frame", lambda f: f.sequence == tag)
        if frame is None or not any(f.tag == tag for f in request.frames):
            self.pointer_trace.emit("pointer_skipped", purpose="er_look", reason="frame_gone", request=request.id,
                                    call=_short(ident), frame=tag, label=label)
        else:
            entry = self._ledger.get(request.id)
            self._pointer_submit("er_look", frame, label, request=request.id, call=_short(ident), er={
                "request_kind": request.kind, "point": [y, x], "outcome": outcome.status, "reason": outcome.reason,
                "yaw": None if outcome.yaw is None else round(outcome.yaw, 2),
                "pitch": None if outcome.pitch is None else round(outcome.pitch, 2),
                "sent_at": None if entry is None or entry.sent_at is None else round(entry.sent_at, 4),
                "answered_at": round(self.clock(), 4)})
        self._pointer_rescue(request, generation, ident, args, outcome)

    def _pointer_compared(self, job: str, context: dict, answer, now: float) -> None:
        row, er = self._pointer_row(job, context, answer, now), dict(context["er"])
        er["latency_s"] = None if er["sent_at"] is None else round(er["answered_at"] - er["sent_at"], 3)
        row["er"] = er
        if answer.found:
            ref = context["frame"]
            row["gap_deg"] = self._gap(ref, tuple(er["point"]), (answer.y, answer.x))
            row["gap_norm"] = round(math.hypot(er["point"][0] - answer.y, er["point"][1] - answer.x), 1)
        self.pointer_trace.emit("pointer", **row)

    # Re-grounds: the live track's label on the newest frame, independent of ER's socket.

    def _pointer_reground_tick(self, now: float) -> None:
        track = self._track
        if track is None or self._pointer_seed is not None or (self.config.pointer == "on"
                                                                and not nameable(track.label)):
            return
        if any(c["purpose"] == "reground" for c in self._pointer_jobs.values()):
            return  # one re-ground in flight at a time
        unsure = track.low_since is not None and now - track.low_since >= .3 and now - track.pointer_asked >= 1.0
        if not unsure and now - max(track.grounded, track.pointer_asked) < self.config.pointer_reground_s:
            return
        frame = self.rings.latest("frame", lambda f: now - (f.captured_at or f.received_at) <= 1.5)
        if frame is None or frame.sequence <= track.pointer_frame:
            return
        # The job is bound to the target ER picked as of now (revision and name): an answer
        # arriving after ER re-picks it, even under the same label, is about the old one.
        if self._pointer_submit("reground", frame, track.label, revision=track.revision,
                                scope=self.runtime.snapshot.scope, why="unsure" if unsure else "timed"):
            track.pointer_asked, track.pointer_frame = now, frame.sequence

    def _same_target(self, track: _Track | None, revision: int, label: str) -> bool:
        return track is not None and track.revision == revision and track.label == label

    def _pointer_regrounded(self, job: str, context: dict, answer, now: float) -> None:
        track, ref = self._track, context["frame"]
        same = self._same_target(track, context["revision"], context["label"])
        row = {**self._pointer_row(job, context, answer, now), "why": context["why"]}
        agrees = None  # unknown: no tracker point in that frame
        if same and answer.found and track.history:
            at, cy, cx = min(track.history, key=lambda h: abs(h[0] - ref.captured_at))
            if abs(at - ref.captured_at) <= .1:  # where the tracker had the thing in that same frame
                inside = inside_box(cy, cx, answer.y, answer.x, aspect=ref.height / ref.width,
                                    box=getattr(self.tracker, "box", None))
                row["tracker"] = {"point": [round(cy, 1), round(cx, 1)], "at": round(at, 4), "inside_box": inside}
                row["gap_deg"] = gap = self._gap(ref, (cy, cx), (answer.y, answer.x))
                agrees = inside or (gap is not None and gap < POINTER_AGREE_DEG)
        if same and answer.found:
            row["agrees"] = agrees
        if self.config.pointer == "on":
            if not same:
                row["action"] = "track_changed"
            elif answer.found and not agrees:
                # Mk1.5 picks the person over a held toy: a name alone may be the wrong thing.
                # Only an answer that agrees with the tracker may move or promote the track.
                row["action"] = "disagrees" if agrees is False else "unverified"
            else:
                row["action"] = self._pointer_reground_start(job, context, answer, now)
        self.pointer_trace.emit("pointer", **row)

    def _pointer_gates(self, scope, since: float) -> str | None:
        """What a pointer answer must still pass before it may touch a lease."""
        if not self._engaged():
            return "not_engaged"
        if not self.runtime.is_current(scope):
            return "stale"
        if getattr(self.outputs, "last_primary_motion_at", -math.inf) >= since:
            return "superseded"  # one mover: Live moved after this was asked
        if self.session is None or not self.session.admitting:
            return "draining"
        return None

    def _pointer_reground_start(self, job: str, context: dict, answer, now: float) -> str:
        ref = context["frame"]
        if not answer.found:
            return answer.status
        if self.tracker is None:
            return "no_tracker"
        if self._deferred is not None or self._pointer_seed is not None:
            return "busy"  # ER's own look or seed goes first
        reason = self._pointer_gates(context["scope"], context["sent_at"])
        if reason is not None:
            return reason
        request = ErRequest(job, "regrounding", "vision", context["scope"], self.session.generation,
                            context["sent_at"], context["sent_at"] + self.config.heartbeat_ttl, None, None, None,
                            None, (ref,), (ref.fact_id,))
        args = {"frame": ref.tag, "y": answer.y, "x": answer.x, "label": context["label"]}
        geometry = validate_track(request, args, now=now, calibration=self.calibration, policy=self.policy)
        if geometry.status != "commanded":
            return f"{geometry.status}:{geometry.reason}"
        ident = f"ptr:{job}"
        tid = self.tracker.seed(seed_at=ref.captured_at, y=answer.y, x=answer.x)
        # No `checks`: a pointer seed that cannot be followed to now drops itself, not the track.
        self._seeds[ident] = _Seed(tid)
        self._seed_calls[tid] = ident
        self._remember(request)
        self._pointer_seed = (request, args, ident, geometry, context["revision"], job, now + 2.0)
        return "seeding"

    def _pointer_seed_tick(self, now: float) -> None:
        pending = self._pointer_seed
        if pending is None:
            return
        request, args, ident, geometry, revision, job, deadline = pending
        seed, track = self._seeds.get(ident), self._track
        if track is None or not self._track_live(track, now):
            outcome = Outcome("rejected", "track_ended")
        elif not self._same_target(track, revision, args["label"]):
            outcome = Outcome("rejected", "track_changed")  # ER re-picked the target while this caught up
        elif seed is None or seed.state not in ("pending", "seeded"):
            outcome = Outcome("rejected", f"seed_{seed.reason or seed.state}" if seed else "seed_gone")
        elif seed.state == "pending":
            if now < deadline:
                return
            outcome = Outcome("rejected", "seed_timeout")
        else:
            reason = self._pointer_gates(request.scope, request.created_at)
            if reason is None and (self._deferred is not None or seed.tid != max(self._seed_calls, default=seed.tid)):
                # An ER seed was asked for since: it took the tracker's one candidate slot.
                reason = "replaced"
            gaze = self._gaze(seed.point)
            if gaze is not None:
                geometry = Outcome("commanded", "", *gaze)
            if reason is not None:
                outcome = Outcome("rejected", reason)
            elif not self._reachable(geometry.yaw, geometry.pitch):
                outcome = Outcome("rejected", "out_of_reach", geometry.yaw, geometry.pitch)
            else:  # the same lease, re-grounded in place; never a new track
                outcome = self._admit_track(request, request.generation, ident, args, seed, geometry, now,
                                            source="perceptron")
                track.pointer_regrounds += 1
                self.counts["pointer_regrounds"] += 1
        self._pointer_seed = None
        self._drop_seed(ident)  # no-op once promoted
        entry = self._ledger.get(request.id)
        if entry is not None:
            entry.status, entry.outcomes[ident] = "complete", outcome
        self.pointer_trace.emit("pointer_action", job=job, purpose="reground", request=request.id,
                                label=args["label"], outcome=outcome.status, reason=outcome.reason,
                                yaw=None if outcome.yaw is None else round(outcome.yaw, 2),
                                pitch=None if outcome.pitch is None else round(outcome.pitch, 2))

    # Re-aims: ER named the thing but its frame was taken while the head moved.

    def _pointer_rescue(self, request: ErRequest, generation: int, ident: str, args: dict, outcome: Outcome) -> None:
        if (self.config.pointer != "on" or outcome.status != "rejected" or outcome.reason != "untrusted_geometry"
                or ident.endswith(RESCUE) or request.id in self._rescued or not nameable(_label(args))):
            return
        ref = next((f for f in request.frames if f.tag == _int(args.get("frame"))), None)
        self._rescued[request.id] = None
        while len(self._rescued) > 256:
            self._rescued.pop(next(iter(self._rescued)))
        now = self.clock()
        # One at a time: a newer refused look replaces an older one still waiting.
        self._rescue_wait = (request.id, generation, ident, _label(args),
                             -math.inf if ref is None else ref.captured_at, now + RESCUE_WAIT_S)
        self._pointer_rescue_tick(now)

    def _quiet_frame(self, now: float, after: float) -> Frame | None:
        """The newest fresh frame after ``after`` whose exposure the quiet-head gate would accept."""
        policy = self.policy
        for frame in reversed(self.rings.all("frame")):
            at = frame.captured_at if frame.captured_at is not None else frame.received_at
            if at <= after or now - at > 1.5:
                return None
            if frame.pose is None:
                continue
            speed = self.poses.max_speed(at - policy.before_s, max(at, frame.received_at) + policy.after_s)
            if speed is not None and speed <= policy.quiet_deg_s:
                return frame
        return None

    def _pointer_rescue_tick(self, now: float) -> None:
        wait = self._rescue_wait
        if wait is None:
            return
        owner, generation, ident, label, after, until = wait
        frame = self._quiet_frame(now, after)
        if frame is None:
            if now > until:
                self._rescue_wait = None
                self.pointer_trace.emit("pointer_skipped", purpose="rescue", reason="no_quiet_frame", request=owner,
                                        call=_short(ident), label=label)
            return
        self._rescue_wait = None
        self._pointer_submit("rescue", frame, label, request=owner, call=_short(ident), ident=ident,
                             generation=generation)

    def _pointer_reaimed(self, job: str, context: dict, answer, now: float) -> None:
        row = self._pointer_row(job, context, answer, now)
        entry = self._ledger.get(context["request"])
        if not answer.found:
            row["action"] = answer.status
        elif entry is None:
            row["action"] = "stale"
        elif self._deferred is not None:
            row["action"] = "busy"  # the one deferred slot is ER's own look's
        else:
            ref, request = context["frame"], entry.request
            if all(f.tag != ref.tag for f in request.frames):
                request = replace(request, frames=(*request.frames, ref))
                self._remember(request)  # a deferred re-aim resumes against this bundle
            ident = context["ident"] + RESCUE
            args = {"frame": ref.tag, "y": answer.y, "x": answer.x, "label": context["label"]}
            # Every gate of an ER look: evidence and generation, one action per request,
            # newer speech, Live's motion since (one mover), validate_look (quiet head and
            # reach) or the tracker seed, and the wait for Live's decision.
            outcome = self._decide(request, context["generation"], "look_at_point", args, ident, entry.acted,
                                   resuming=True)
            if self.tracker is not None and outcome.status != "deferred":
                self._drop_seed(ident)  # no-op once promoted
            entry.acted |= outcome.status in ("commanded", "shadow", "deferred")
            entry.outcomes[ident] = outcome
            self.counts[outcome.status if outcome.status in self.counts else "rejected"] += 1
            self.counts["pointer_looks"] += outcome.status in ("commanded", "shadow")
            self.trace.emit("pointer_look", request=request.id, call=_short(ident), label=context["label"],
                            frame=ref.tag, outcome=outcome.status, reason=outcome.reason,
                            yaw=None if outcome.yaw is None else round(outcome.yaw, 2),
                            pitch=None if outcome.pitch is None else round(outcome.pitch, 2))
            row["action"] = f"{outcome.status}:{outcome.reason}" if outcome.reason else outcome.status
        self.pointer_trace.emit("pointer", **row)

    def _pointer_cancel(self, owner: str | None, ident: str, entry) -> None:
        """ER withdrew a call: a re-aim of it goes too."""
        if self._rescue_wait is not None and self._rescue_wait[2] == ident:
            self._rescue_wait = None
        for job, context in tuple(self._pointer_jobs.items()):
            if context.get("ident") == ident:
                del self._pointer_jobs[job]
        effect = None if entry is None else entry.effects.pop(ident + RESCUE, None)
        if effect is not None:
            self.runtime.revoke_effect(effect.id, scope=effect.scope)
            self.counts["revoked"] += 1
        if self._deferred is not None and (self._deferred[0], self._deferred[3]) == (owner, ident + RESCUE):
            self._deferred = None

    # ----- ER replies ------------------------------------------------------

    def on_grounding(self, request: ErRequest, generation: int, text: str) -> None:
        """A text-only ER point can propose an already requested object look."""
        if not self.config.find_again or not self.tracker or not self.session or not self.session.admitting:
            return
        text = text.strip()
        if text.startswith("\x60\x60\x60json") and text.endswith("\x60\x60\x60"):
            text = text[7:-3].strip()
        try:
            pairs = json.loads(text, object_pairs_hook=list)
            if not isinstance(pairs, list) or not all(isinstance(pair, tuple) for pair in pairs):
                return
            point = dict(pairs)
        except (ValueError, RecursionError):
            return
        if len(point) != len(pairs) or set(point) != {"frame", "x", "y", "label"}:
            return
        label = point["label"]
        if (type(point["frame"]) is not int or not any(f.tag == point["frame"] for f in request.frames)
                or not all(type(point[k]) in (int, float) and 0 <= point[k] <= 1000 for k in ("x", "y"))
                or not isinstance(label, str) or not nameable(label)):
            return
        if request.kind == "utterance":
            fact = self.rings.latest("transcript", lambda t: t.id in request.depends)
            if (not fact or not fact.final or echo_of(self.rings, fact.utterance)
                    or not RememberedObject.direct_request(fact.text)):
                return
            named = RememberedObject.request_words(normalize_text(fact.text))
            if not (self._search and self._search.owner_request == request.id) and (
                    fact.ambiguous or not named & RememberedObject.subject(label)):
                return
        elif request.kind != "regrounding" or not (self._track or self._search):
            return
        self.trace.emit("text_point", request=request.id, frame=point["frame"])
        self.on_calls(request, generation, [{"id": f"point:{generation}:{request.id}",
                                             "name": "look_at_point", "args": point}])

    def on_calls(self, request: ErRequest | None, generation: int, calls: list[dict]) -> list[dict]:
        try:
            return self._on_calls(request, generation, calls)
        except Exception as exc:  # noqa: BLE001 - every BLOCKING call still gets a reply
            self._crash(exc)
            return [{"id": c.get("id"), "name": c.get("name"),
                     "response": {"status": "rejected", "reason": "unavailable"}} for c in calls]

    def _camera_point(self, request, args):
        point = camera_look_args(request, args)
        if point is None:
            return None, Outcome('rejected', 'outside_camera')
        if (not self.config.find_again or not self.tracker
                or not all(type(point.get(k)) in (int, float) and 0 <= point[k] <= 1000 for k in ('x', 'y'))):
            return point, None  # leave invalid arguments to the normal geometry checks
        label = _label(point)
        if not nameable(label):
            return None, Outcome('rejected', 'object_required')
        obj = self._object
        if self._search and self._search.subject:
            if not RememberedObject.subject(label) & RememberedObject.subject(self._search.subject):
                return None, Outcome('rejected', 'target_mismatch')
        elif obj and (self._search or request.kind == 'regrounding'):
            if not obj.subject(label) & (obj.subject(obj.label) | obj.spoken_names):
                return None, Outcome('rejected', 'target_mismatch')
            # Re-ground the requested subject, preserving its distinctive
            # attributes if the next label omits them.
            label = obj.label
            point = dict(point, label=label)
        ref = next((ref for ref in request.frames if ref.tag == point.get('frame')), None)
        if ref is None:
            return None, Outcome('rejected', 'unknown_frame')
        frame = self.rings.latest('frame', lambda f: f.sequence == ref.tag and f.id == ref.fact_id)
        if frame is None:
            # A retry after eviction must never bypass visual verification.
            return None, Outcome('rejected', 'expired_frame')
        xy = color_point(frame.jpeg, normalize_text(label), point['x'], point['y'], dim=self.lookout is not None)
        if xy is None:
            return None, Outcome('rejected', 'no_visual_match')
        if xy != (point['x'], point['y']):
            point = dict(point, x=xy[0], y=xy[1])
            self.trace.emit('seed_refined', request=request.id, x=round(xy[0]), y=round(xy[1]))
        return point, None

    def _on_calls(self, request: ErRequest | None, generation: int, calls: list[dict]) -> list[dict]:
        responses = []
        entry = None if request is None else self._ledger.get(request.id)
        for call in calls:
            ident = str(call.get("id", ""))
            name = call.get("name")
            args = call.get("args") if isinstance(call.get("args"), dict) else {}
            cached = None if entry is None else entry.outcomes.get(ident)
            if cached is not None:  # one local outcome per call id
                responses.append({"id": call.get("id"), "name": name, "response": _reply(cached)})
                continue
            camera_args, rejection = args, None
            if name == "look_at_point" and request:
                camera_args, rejection = self._camera_point(request, args)
                if self._track is not None and camera_args is not None:
                    self._confirm(request, camera_args, ident)
            outcome = rejection or self._decide(request, generation, name, camera_args, ident,
                                                entry is not None and entry.acted)
            if self.tracker is not None and outcome.status not in ("deferred",):
                self._drop_seed(ident)  # no-op once promoted
            if entry is not None:
                entry.acted |= (outcome.status in ("commanded", "shadow", "deferred", "queued")
                                or (self.config.gestures and outcome.status == "acknowledged"))
                entry.outcomes[ident] = outcome
                self._calls[ident] = request.id
                while len(self._calls) > 1024:
                    self._calls.pop(next(iter(self._calls)))
            self.counts[outcome.status if outcome.status in self.counts else "rejected"] += 1
            self.trace.emit("tool_call", request=None if request is None else request.id, call=_short(ident),
                            name=name, args={k: v for k, v in args.items() if k not in ("label", "instruction", "goals")},
                            label=str(args.get("label", ""))[:80], outcome=outcome.status, reason=outcome.reason,
                            yaw=None if outcome.yaw is None else round(outcome.yaw, 2),
                            pitch=None if outcome.pitch is None else round(outcome.pitch, 2))
            if name == "look_at_point" and request is not None and self.pointer is not None and camera_args is not None:
                self._pointer_safe(self._pointer_after_look, request, generation, ident, camera_args, outcome)
            responses.append({"id": call.get("id"), "name": name, "response": _reply(outcome)})
        return responses

    def _confirm(self, request: ErRequest | None, args: dict, ident: str) -> None:
        """Any ER look at the tracked thing confirms the track as of the frame ER saw.

        "The tracked thing" means ER's point lies inside the tracker's box where
        the track was in that same frame. Whatever the request (spoken,
        heartbeat or re-ground) and whatever becomes of the look itself, this only
        moves the give-up window. It never moves the head, seeds or admits anything.
        """
        track = self._track
        if request is None or not track.history:
            return
        try:
            tag, y, x = int(args["frame"]), float(args["y"]), float(args["x"])
        except (KeyError, TypeError, ValueError):
            return
        ref = next((f for f in request.frames if f.tag == tag), None)
        if ref is None or not (math.isfinite(y) and math.isfinite(x)) or ref.captured_at <= track.er_grounded:
            return
        at, cy, cx = min(track.history, key=lambda h: abs(h[0] - ref.captured_at))
        if abs(at - ref.captured_at) > .1 or not inside_box(cy, cx, y, x, aspect=ref.height / ref.width,
                                                             box=getattr(self.tracker, "box", None)):
            return
        track.grounded = max(track.grounded, ref.captured_at)
        track.er_grounded = ref.captured_at
        if entry := self._ledger.get(request.id):
            entry.confirmed = True
        track.confirmed += 1
        self.counts["confirmed"] += 1
        self.trace.emit("track_confirmed", request=request.id, request_kind=request.kind, call=_short(ident),
                        frame=tag, age=round(self.clock() - ref.captured_at, 2), label=track.label)

    def _decide(self, request, generation, name, args, ident, acted, *, resuming=False) -> Outcome:
        if self.gestures and acted:
            # ER sometimes acknowledges a queued gesture. Rejecting that no-op
            # makes it retry until timeout and occupies the audio socket.
            if self.config.standalone and name == "ack" and args in ({}, {"reason": "still"}):
                return Outcome("acknowledged", "turn_finished")
            return Outcome("rejected", "one_action_per_turn")
        unsupported = self.gestures and name == "ack" and args == {"reason": "unsupported"}
        if name == "ack" and not unsupported:
            if args and not (self.gestures and args == {"reason": "still"}):
                return Outcome("rejected", "invalid_arguments")
            track = self._track
            # Only an ack that answers a [TRACKING] turn ends the track. ER often
            # adds a trailing ack after its look; that is not "gone" (stage A r14).
            # It ends the track it was asked about: the same ER target revision. A
            # pointer refresh since does not change that; ER re-picking the target does.
            entry = None if request is None else self._ledger.get(request.id)
            if (not acted and request is not None and request.kind == "regrounding" and track is not None
                    and entry is not None and not entry.confirmed and entry.revision == track.revision):
                self._finish_track("er_ack")  # ER no longer sees it: stop following
            return Outcome("acknowledged", "")
        if not unsupported and name != "look_at_point" and not (self.gestures and name in ("perform_gesture", "center_pose")):
            return Outcome("rejected", "unknown_tool")
        if request is None:
            return Outcome("rejected", "no_request")
        entry = self._ledger.get(request.id)
        if entry is None or entry.status not in (("sent", "complete") if resuming else ("sent",)):
            return Outcome("rejected", "timed_out" if entry and entry.status == "timed_out" else "stale")
        if self.session is None or generation != self.session.generation or request.generation != generation:
            return Outcome("rejected", "wrong_generation")
        if not self.session.admitting:
            return Outcome("rejected", "draining")  # GoAway, stop or budget: no new effects
        if acted:
            return Outcome("rejected", "one_action_per_turn")
        if request.kind == "heartbeat" and self._gesture_in_progress():
            return Outcome("rejected", "body_busy")
        now = self.clock()
        reason = superseded(request, self.rings, now=now)
        if reason is not None or not self.runtime.is_current(request.scope):
            return Outcome("rejected", "stale")
        if self._newer_speech(request):
            return Outcome("rejected", "superseded")  # newer speech owns attention
        if self._primary_since_utterance(request):
            return Outcome("rejected", "superseded")  # Live moved since; do not regain gaze later
        if unsupported:
            if self.config.mode != "shadow":
                effect = Effect(_effect_id(generation, request.id, ident), request.scope, Source.EMBODIED,
                                Channel.MOTION, "perform_gesture", now + 1)
                self.gestures.report(effect, "unsupported", {})
                self.gestures.last = "unsupported"
                self.gestures.last_gesture = None
            return Outcome("acknowledged", "unsupported")
        if name == "center_pose":
            if self.config.pose_goals:
                return Outcome("rejected", "unknown_tool")
            if args or request.kind != "utterance":
                return Outcome("rejected", "invalid_arguments")
            if not self.outputs.motion_ready:
                return Outcome("rejected", "body_unavailable")
            if self.config.mode == "shadow":
                return Outcome("shadow", "")
            self.gestures.cancel("superseded")
            self._release_held()
            effect = Effect(_effect_id(generation, request.id, ident), request.scope, Source.EMBODIED,
                            Channel.MOTION, "center", now + 4, start_before=now + 1)
            if not self.outputs.motion(effect).startswith("Queued"):
                return Outcome("rejected", "body_busy")
            entry.effects[ident] = self._held = effect
            self.gestures.last_gesture, self.gestures.last = "center", "commanded"
            return Outcome("commanded", "")
        if name == "perform_gesture":
            if request.kind == "regrounding":
                return Outcome("rejected", "invalid_arguments")
            if self.config.pose_goals:
                try:
                    instruction = PoseGoals.parse(args)
                except ValueError:
                    return Outcome("rejected", "invalid_arguments")
                self.trace.emit("pose_goals", request=request.id, **instruction.trace_goals())
            else:
                instruction = args.get("instruction")
                if set(args) != {"instruction"} or not isinstance(instruction, str) or not 1 <= len(instruction.strip()) <= 256:
                    return Outcome("rejected", "invalid_arguments")
                instruction = instruction.strip()
            if not self.outputs.motion_ready:
                return Outcome("rejected", "body_unavailable")
            if self.config.mode == "shadow":
                return Outcome("shadow", "")
            if self.gestures.worker is None:
                return Outcome("rejected", "generator_unavailable")
            self.gestures.cancel("superseded")
            self._release_held()
            effect = Effect(_effect_id(generation, request.id, ident), request.scope, Source.EMBODIED,
                            Channel.MOTION, name, now + 60, start_before=now + self.config.turn_timeout)
            if not self.outputs.reserve_gesture(effect):
                return Outcome("rejected", "body_busy")
            entry.effects[ident] = effect
            transcript = self.rings.latest("transcript", lambda t: t.id in request.depends)
            self.gestures.submit(effect, instruction, user_words=transcript.text if transcript else "")
            return Outcome("queued", "", request_id=request.id)
        seed = None
        if self.tracker is not None:
            geometry = validate_track(request, args, now=now, calibration=self.calibration, policy=self.policy)
            if geometry.status != "commanded":
                return geometry
            # The tracker has one candidate slot. A refused periodic refresh
            # must not replace the candidate waiting on the spoken request.
            if self._deferred is not None and not resuming:
                return Outcome("rejected", "busy")
            seed = self._seed(ident, request, args)
            if seed.state == "pending":
                self._deferred = (request.id, generation, dict(args), ident)
                return Outcome("deferred", "seeding")
            if seed.state == "seeded":
                if seed.retry_at:
                    if now < seed.retry_at:
                        return Outcome("deferred", "waiting_for_policy")
                    if (not seed.point or not seed.point.ok or seed.point.score < self.tracker.policy.low_score
                            or now - seed.point.at > .5):
                        return Outcome("rejected", "lost_while_waiting")
                gaze = self._gaze(seed.point)
                if seed.retry_at and gaze is None:
                    return Outcome("rejected", "no_current_pose")
                if gaze is not None:
                    geometry = Outcome("commanded", "", *gaze)
                target = self._tracking_gaze(geometry.yaw, geometry.pitch)
                if target is None:
                    self._drop_seed(ident)
                    return Outcome("rejected", "out_of_reach", geometry.yaw, geometry.pitch)
                if target != (geometry.yaw, geometry.pitch):
                    geometry = Outcome("commanded", "clamped", *target)
            elif seed.retry_at:
                return Outcome("rejected", "lost_while_waiting")
            else:
                seed = None  # lost while catching up, or dropped: the one-shot look, quiet gate and all
                if request.kind == "regrounding" and self._watch is not None:
                    return Outcome("rejected", "looks_there_already")  # and lives there, which a one-shot look would end
        if seed is None:
            # ER's looks are admitted as pinned EMBODIED looks (Motion.look_at), a sustained
            # gaze the body assist turns for. Reach is from the live body at this admission
            # (a deferred look is judged again when it resumes), as for tracks and seeds.
            geometry = validate_look(request, args, now=now, poses=self.poses, calibration=self.calibration,
                                     policy=self.policy, sustained=True, body=self._live_body())
            if geometry.status != "commanded":
                return geometry
        # ER's own re-grounding of a live track keeps its lease at once; anything
        # spoken waits for the primary's decision on it (one mover per request).
        regrounding = seed is not None and request.kind == "regrounding" and self._track_live(self._track, now)
        if not self.gestures and not regrounding and not self._live_decided(request, _label(args) if seed else ''):
            if self._deferred is not None and not resuming:
                if seed is not None:
                    self._drop_seed(ident)
                return Outcome("rejected", "busy")
            self._deferred = (request.id, generation, dict(args), ident)
            return Outcome("deferred", "waiting_for_primary")
        if seed is not None:
            if self.config.find_again and self.config.mode == "on" and request.kind == "utterance":
                body = getattr(self.motion, "body_policy", None)
                fact = self.rings.latest("transcript", lambda t: t.id in request.depends)
                if (body and fact and fact.final and not fact.ambiguous
                        and RememberedObject.direct_request(fact.text)
                        and RememberedObject.request_words(normalize_text(fact.text)) & RememberedObject.subject(_label(args))):
                    body.yield_completed_look(self._utterance_start(request))
            return self._admit_track(request, generation, ident, args, seed, geometry, now)
        # The writer holds the look for look_ttl, then Motion.EMBODIED_SETTLE_S
        # (< 1 s) with face tracking paused; the extra second covers both.
        effect = Effect(_effect_id(generation, request.id, ident), request.scope, Source.EMBODIED,
                        Channel.MOTION, "look_at", now + self.config.look_ttl + 1, start_before=now + 1.0)
        if self.config.mode == "shadow":
            # Same admission checks as `on`, without claiming or moving.
            if not self.outputs.would_look(effect):
                return Outcome("rejected", "busy", geometry.yaw, geometry.pitch)
            return replace(geometry, status="shadow")
        if self.gestures:
            self.gestures.cancel("superseded")
        if self.tracker is not None or self.gestures:
            self._release_held()
        result = self.outputs.look_at(effect, geometry.yaw, geometry.pitch, ttl=self.config.look_ttl)
        if result.startswith("Queued"):
            entry.effects[ident] = effect
            if self.gestures:
                self._held = effect
            return geometry
        return Outcome("rejected", "busy" if result.startswith("Busy") else "unavailable",
                       geometry.yaw, geometry.pitch)

    def on_cancel(self, request: ErRequest | None, ids: list[str]) -> None:
        for ident in ids:
            owner = self._calls.get(ident, None if request is None else request.id)
            entry = None if owner is None else self._ledger.get(owner)
            if self._deferred is not None and (self._deferred[0], self._deferred[3]) == (owner, ident):
                self._deferred = None
            if self.tracker is not None:
                self._drop_seed(ident)
            effect = None if entry is None else entry.effects.pop(ident, None)
            if effect is not None:
                self.runtime.revoke_effect(effect.id, scope=effect.scope)
                self.counts["revoked"] += 1
            if self.gestures and effect is not None and effect == self.gestures.effect:
                self.gestures.cancel("cancelled")
            self._pointer_cancel(owner, ident, entry)
            if entry is not None:
                entry.outcomes[ident] = Outcome("cancelled", "server_cancelled")
            self.counts["cancelled"] += 1
            self.trace.emit("tool_cancel", request=owner, call=_short(ident), revoked=effect is not None)

    def on_turn_end(self, request: ErRequest, reason: str) -> None:
        self._last_turn_end = self.clock()
        if request.kind == "regrounding":
            self._last_reground_end = self._last_turn_end
        entry = self._ledger.get(request.id)
        if entry is not None and entry.status == "sent":
            entry.status = reason
            if reason in ("abandoned", "timed_out", "interrupted"):
                # The server discarded or lost this turn: revoke, never replay.
                self._revoke_entry(entry)
        if self._audio_request is not None and self._audio_request.id == request.id:
            self._audio_request = None
        if self._buffered_audio is not None and self._buffered_audio.request.id == request.id:
            self._buffered_audio = None
        elif reason == "ack_loop_ended" and self._buffered_audio is not None and self._buffered_audio.next_send is None:
            self._buffered_audio.after_ack_loop = True
        self.trace.emit("turn_end", id=request.id, reason=reason,
                        outcomes=sorted({o.status for o in (entry.outcomes.values() if entry else ())}))

    def on_uncertain(self, request: ErRequest, reason: str) -> None:
        entry = self._ledger.get(request.id)
        if entry is not None and entry.status == "sent":
            entry.status = reason
            self._revoke_entry(entry)
        self.trace.emit("request_uncertain", id=request.id, reason=reason)

    def on_usage(self, usage: dict) -> None:
        self.trace.emit("usage", prompt=usage.get("promptTokenCount"), response=usage.get("responseTokenCount"),
                        thoughts=usage.get("thoughtsTokenCount"), spent_today=round(self.budget.spent, 5))

    def on_event(self, kind: str, **values) -> None:
        self.trace.emit(f"session_{kind}", **values)

    # ----- status ----------------------------------------------------------

    def status(self) -> dict:
        session = self.session
        return {"mode": self.config.mode, "arm": self.config.arm, "running": self.running,
                "dashboard": self.config.dashboard,
                "fault": self.fault, "stopped": self._stopped_reason,
                "state": None if session is None else session.state,
                "generation": None if session is None else session.generation,
                "outstanding": None if session is None or session.outstanding is None else session.outstanding.id,
                "pending": None if self._pending is None else self._pending[0].id,
                "deferred": None if self._deferred is None else self._deferred[0],
                "counts": dict(self.counts),
                "speech_detection": {"rms": round(self.segmenter.last_rms, 5),
                                     "threshold": self.segmenter.threshold,
                                     "active": self.segmenter.active is not None},
                "session": None if session is None else dict(session.metrics),
                "tokens": dict(self.budget.tokens), "spent_today_usd": round(self.budget.spent, 4),
                "budget_usd": self.budget.limit, "facts": self.rings.sizes(),
                "calibration": None if self.calibration is None else self.calibration.source,
                "searching": self._search is not None,
                "track": None if self._track is None else {
                    "label": self._track.label, "regrounds": self._track.regrounds, "points": self._track.points,
                    "shadow": self._track.effect is None},
                "tracker": None if self.tracker is None else self.tracker.status(),
                "pointer": None if self._pointer_owned is None else {
                    **self._pointer_owned.status(), "mode": self.config.pointer, "fault": self.pointer_fault,
                    "enabled": self.pointer is not None},
                "recent": list(self.trace.events)[-12:]}


def scene_thumbnail(jpeg):
    """Small fixed-camera comparison to suppress repeat visual-only turns."""
    import cv2
    pixels = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_COLOR_8)
    if pixels is None:
        return None
    return cv2.resize(pixels, (32, 18), interpolation=cv2.INTER_AREA).astype(np.int16)


def same_scene(current, previous):
    if current is None or previous is None:
        return False
    difference = np.abs(current - previous).max(axis=2)
    return difference.mean() < 3 and np.count_nonzero(difference > 20) < 3


def echo_of(rings: FactRings, utterance: str) -> bool:
    return any(u.echo for u in rings.all("utterance") if u.utterance == utterance)


def _seconds(value) -> float:
    """GoAway timeLeft is a protobuf Duration string such as "4.5s"."""
    try:
        return max(0.0, float(str(value).rstrip("s")))
    except (TypeError, ValueError):
        return 5.0


def _short(ident: str) -> str:
    return ident if len(ident) <= 24 else hashlib.sha256(ident.encode()).hexdigest()[:16]


def _effect_id(generation: int, request: str, ident: str) -> str:
    return f"er:{generation}:{request}:{_short(ident)}"


def _reply(outcome: Outcome) -> dict:
    # Shadow tells ER what `on` would have said, so its behavior is comparable.
    return {"status": "commanded"} if outcome.status == "shadow" else outcome.response()


def _label(args: dict) -> str:
    """ER's own name for what it pointed at (look_at_point's required label)."""
    label = args.get("label")
    return " ".join(label.split())[:80] if isinstance(label, str) else ""


def _int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def pcm16(samples: np.ndarray) -> bytes:
    return (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()


__all__ = ["Budget", "Embodied", "ErConfig", "ErFault", "ErSession", "Trace", "setup_message"]
