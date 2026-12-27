"""Opt-in timestamp hooks for an attended Loopy run, without editing the app.

E00 asks for the missing timestamp hooks and nothing more. The app records
no playback schedule, no stop request and no motor-writer tick timing, so this
module wraps a handful of existing methods at class level for one process,
then runs the unchanged ``loopy_app.main``. Every wrapper calls the original
first and passes its result or exception through untouched; logging happens
after, and a logging failure is counted, never raised into the app.

What each row means (all host monotonic ms; nothing here is a physical time):
  sdk_enqueue       a speech buffer admitted to the SDK appsrc; ``predicted_audible_ms``
                    is push time + the scheduling lead (PTS minus pipeline running time).
                    Downstream WebRTC/robot latency is NOT included: E00 measures it.
  stop_requested    AudioBridge.request_interrupt (flush begins)
  interrupt_detected Supervisor.interrupt (Live's barge-in or an operator interrupt)
  motion_command    RuntimeOutputs.motion / look_at returned (a request, not a movement)
  receipt           a provider observation (PCM packet, transcript, turn end) at host receipt
                    and, of kind "direction", every fresh answer of the microphone array as the body took it:
                    ``off`` degrees from the head, ``heading`` in the room, positive left
  tick              a late motor-writer tick (set_target interval above the threshold),
                    plus a periodic summary row; full stats go to ticks.json
Transcript text is recorded when ``include_text`` is set (``e00 app-trace`` default: record-everything policy).
"""
from __future__ import annotations

import functools
import importlib
import inspect
import sys
import weakref
from collections.abc import Callable

import numpy as np

from .events import EventLog, monotonic_ms

# (module, class, method): the only places this tracer touches.
TARGETS = (
    ("loopy.devices.media", "BufferedPlayback", "push"),
    ("loopy.devices.audio", "AudioBridge", "__init__"),
    ("loopy.devices.audio", "AudioBridge", "request_interrupt"),
    ("loopy.runtime.runtime", "Supervisor", "interrupt"),
    ("loopy.motion.outputs", "RuntimeOutputs", "motion"),
    ("loopy.motion.outputs", "RuntimeOutputs", "look_at"),
    ("loopy.runtime.host", "LoopyHost", "observe_provider"),
    ("loopy.runtime.host", "LoopyHost", "command"),
    ("reachy_mini", "ReachyMini", "set_target"),
    ("loopy.judgment.live", "LiveScene", "toward"),
)
SILENT_PEAK = 0.002  # BufferedPlayback's own silence threshold
MODEL_RATE = 24000  # reachy_audio.RATE: the model PCM whose sample indices E06 anchors accents to


class TickStats:
    """Intervals between successive set_target calls on the one writer."""

    def __init__(self, late_ms: float = 30.0, stall_ms: float = 100.0, keep: int = 200_000):
        self.late_ms, self.stall_ms, self.keep = late_ms, stall_ms, keep
        self.previous: float | None = None
        self.intervals: list[float] = []
        self.call_ms: list[float] = []

    def add(self, start_ms: float, end_ms: float) -> float | None:
        interval = None if self.previous is None else start_ms - self.previous
        self.previous = start_ms
        if interval is not None and len(self.intervals) < self.keep:
            self.intervals.append(interval)
            self.call_ms.append(end_ms - start_ms)
        return interval

    def summary(self) -> dict:
        if not self.intervals:
            return {"ticks": 0}
        x, c = np.asarray(self.intervals), np.asarray(self.call_ms)
        return {"ticks": len(x) + 1, "interval_ms": {q: round(float(np.percentile(x, p)), 3) for q, p in
                                                    (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))},
                "set_target_call_ms": {q: round(float(np.percentile(c, p)), 3) for q, p in
                                       (("p50", 50), ("p95", 95), ("max", 100))},
                "late_ticks": int((x > self.late_ms).sum()), "stalls_over_ms": int((x > self.stall_ms).sum()),
                "late_threshold_ms": self.late_ms, "stall_threshold_ms": self.stall_ms,
                "nominal_interval_ms": 20.0}


class AppTracer:
    def __init__(self, log: EventLog, *, include_text: bool = False, late_tick_ms: float = 30.0,
                 summary_every_ms: float = 10_000.0, clock: Callable[[], float] = monotonic_ms):
        self.log, self.include_text, self.clock = log, include_text, clock
        self.ticks = TickStats(late_tick_ms)
        self.summary_every_ms = summary_every_ms
        self._last_summary: float | None = None
        self._patches: list[tuple[type, str, object]] = []
        self._bridge: weakref.ReferenceType | None = None
        self.log_failures = 0
        self.silent_pushes = 0
        self._push_key: tuple | None = None
        self._push_samples = 0

    # ----- install -----------------------------------------------------------

    @staticmethod
    def resolve(targets=TARGETS) -> tuple[list[tuple[type, str]], list[str]]:
        """Find every hook point; report the missing ones instead of tracing partially."""
        found, missing = [], []
        for module, cls, method in targets:
            try:
                owner = getattr(importlib.import_module(module), cls)
            except (ImportError, AttributeError) as exc:
                missing.append(f"{module}.{cls} ({type(exc).__name__})")
                continue
            if method not in vars(owner) and not hasattr(owner, method):
                missing.append(f"{module}.{cls}.{method}")
            else:
                found.append((owner, method))
        return found, missing

    def install(self, targets=TARGETS) -> None:
        found, missing = self.resolve(targets)
        if missing:
            raise RuntimeError("tracer hook points not found (app changed?): " + ", ".join(missing))
        handlers = {"push": self._after_push, "__init__": self._after_bridge, "request_interrupt": self._stop,
                    "interrupt": self._interrupt, "motion": self._motion, "look_at": self._motion,
                    "observe_provider": self._observe, "command": self._command, "set_target": self._tick, "toward": self._toward}
        for owner, method in found:
            self._wrap(owner, method, handlers[method])

    def uninstall(self) -> None:
        while self._patches:
            owner, method, original = self._patches.pop()
            setattr(owner, method, original)

    def _wrap(self, owner: type, method: str, after: Callable) -> None:
        original = owner.__dict__.get(method, getattr(owner, method))
        tracer = self
        if inspect.iscoroutinefunction(original):
            @functools.wraps(original)
            async def wrapper(*args, **kwargs):
                start = tracer.clock()
                result = await original(*args, **kwargs)
                tracer._safe(after, start, args, kwargs, result)
                return result
        else:
            @functools.wraps(original)
            def wrapper(*args, **kwargs):
                start = tracer.clock()
                result = original(*args, **kwargs)
                tracer._safe(after, start, args, kwargs, result)
                return result
        self._patches.append((owner, method, original))
        setattr(owner, method, wrapper)

    def _safe(self, handler, start, args, kwargs, result) -> None:
        try:
            handler(start, args, kwargs, result)
        except Exception:  # noqa: BLE001 - tracing must never change app behavior
            self.log_failures += 1

    # ----- handlers ------------------------------------------------------------

    def _bridge_state(self) -> tuple[str, int | None]:
        bridge = None if self._bridge is None else self._bridge()
        if bridge is None:
            return "none", None
        return (getattr(bridge, "_played_utterance", "") or "none"), getattr(bridge, "_generation", None)

    def _after_bridge(self, start, args, kwargs, result) -> None:
        self._bridge = weakref.ref(args[0])

    def _after_push(self, start, args, kwargs, lead_s) -> None:
        """Every admitted push advances its utterance's sample count; only sound is logged.

        ``start_sample``/``samples`` are in the model's 24 kHz PCM units (E06's accent
        indices), counted across silent pushes so indices stay exact after a pause.
        """
        playback, mono = args[0], args[1]
        rate = getattr(playback, "rate", None) or 48000
        utterance, generation = self._bridge_state()
        key = (utterance, generation)
        if key != self._push_key:
            self._push_key, self._push_samples = key, 0
        start_sample = self._push_samples
        samples = round(len(mono) * MODEL_RATE / rate)
        self._push_samples += samples
        peak = float(np.max(np.abs(mono))) if len(mono) else 0.0
        if peak < SILENT_PEAK:
            self.silent_pushes += 1
            return
        now = self.clock()
        self.log.emit("sdk_enqueue", episode_id=utterance, t_ms=now, generation=generation,
                      lead_ms=round(lead_s * 1000, 3), duration_ms=round(len(mono) / rate * 1000, 3),
                      predicted_audible_ms=round(now + lead_s * 1000, 3), peak=round(peak, 4),
                      utterance=utterance, start_sample=start_sample, samples=samples,
                      silent_pushes_before=self.silent_pushes, note="prediction excludes downstream latency")
        self.silent_pushes = 0

    def _stop(self, start, args, kwargs, result) -> None:
        bridge = args[0]
        self.log.emit("stop_requested", episode_id="speaker", t_ms=start,
                      generation=getattr(bridge, "_generation", None), caller=_caller())

    def _interrupt(self, start, args, kwargs, receipt) -> None:
        self.log.emit("interrupt_detected", episode_id="session", t_ms=start, caller=_caller(),
                      accepted=getattr(receipt, "accepted", None), reason=getattr(receipt, "reason", None))

    def _motion(self, start, args, kwargs, result) -> None:
        effect = args[1] if len(args) > 1 else kwargs.get("effect")
        self.log.emit("motion_command", episode_id=str(getattr(effect, "id", "unknown")),
                      proposal_id=str(getattr(effect, "id", "unknown")), t_ms=start,
                      source=str(getattr(effect, "source", "")), value=str(getattr(effect, "value", "")),
                      result=str(result)[:80], note="request returned; physical onset is measured on video")

    def _observe(self, start, args, kwargs, result) -> None:
        kind = args[1] if len(args) > 1 else kwargs.get("kind")
        payload = {"kind": kind, "provider_at_ms": round(float(kwargs["at"]) * 1000, 3)
                   if isinstance(kwargs.get("at"), (int, float)) else None}
        if "bytes" in kwargs:
            payload["bytes"] = kwargs["bytes"]
        if "text" in kwargs:
            payload["text_chars"] = len(kwargs["text"] or "")
            if self.include_text:
                payload["text"] = kwargs["text"]
        for key in ("provisional", "holding", "final"):
            if key in kwargs:
                payload[key] = kwargs[key]
        self.log.emit("receipt", episode_id=str(kwargs.get("utterance", "unknown")), t_ms=start, **payload)

    def _toward(self, start, args, kwargs, result) -> None:
        said = dict(zip(("at", "heading", "flag", "off"), args[1:], strict=False)) | kwargs
        self.log.emit("receipt", episode_id="array", t_ms=start, kind="direction", at_ms=round(said["at"] * 1000, 1),
                      heading=round(float(said["heading"]), 1), off=round(float(said["off"]), 1), flag=bool(said["flag"]))

    def _command(self, start, args, kwargs, result) -> None:
        request = args[1] if len(args) > 1 else kwargs.get("request", {})
        name = request.get("command") if isinstance(request, dict) else None
        accepted = result.get("accepted") if isinstance(result, dict) else None
        self.log.emit("note", episode_id="control", t_ms=start, command=name, accepted=accepted)

    def _tick(self, start, args, kwargs, result) -> None:
        end = self.clock()
        interval = self.ticks.add(start, end)
        if interval is not None and interval > self.ticks.late_ms:
            self.log.emit("tick", episode_id="motor_writer", t_ms=start, interval_ms=round(interval, 3),
                          call_ms=round(end - start, 3), late=True)
        if self._last_summary is None:
            self._last_summary = start
        elif start - self._last_summary >= self.summary_every_ms:
            self._last_summary = start
            self.log.emit("tick", episode_id="motor_writer", t_ms=start, summary=self.ticks.summary())


def _caller() -> str:
    """The app function that called the wrapped method: past handler, _safe and wrapper."""
    try:
        frame = sys._getframe(4)
        return f"{frame.f_globals.get('__name__', '?')}.{frame.f_code.co_name}"
    except ValueError:
        return "?"
