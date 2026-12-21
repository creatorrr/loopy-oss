"""Gemini transport, configuration, and immutable handoff contracts."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

from loopy.prompts.texts import MODEL

DUPLEX_MODEL = "gemini-live-duplex-1"
LIVE_MODELS = ("gemini-3.8-live", MODEL, DUPLEX_MODEL)


class Transport(Protocol):
    async def send(self, message: str) -> None: ...
    async def recv(self) -> str: ...
    async def close(self) -> None: ...


class ProviderFault(RuntimeError):
    pass


class SessionRollover(ProviderFault):
    """Host must close this owner before opening a fresh session epoch.

    No auto-replay or gesture resumption. The host chooses whether to resume
    context using resume_handle, which must never be logged.
    """


@dataclass(frozen=True, slots=True)
class GeminiConfig:
    model: str = MODEL
    voice: str = "Laomedeia"
    thinking_level: str = "LOW"
    audio_queue_seconds: float = 3.0
    input_queue_seconds: float = 2.0
    camera_max_age: float = 3.0
    video_interval: float = 1.0
    send_timeout: float = 5.0
    setup_timeout: float = 20.0
    quarantine_timeout: float = 10.0
    max_control: int = 32
    max_tools: int = 8
    max_call_ids: int = 1024
    max_context: int = 16
    max_context_bytes: int = 16000
    max_tool_bytes: int = 16384
    max_task_contexts: int = 1024
    motion_available: bool = True
    camera_enabled: bool = True
    tracking: bool = False
    recorded_moves: bool = False
    search: bool = True
    er_looks: bool = False  # ER + local tracker own object-directed looks (prompt only)
    resume_handle: str | None = None
    # Match the documented default 80% trigger / half-trigger target for
    # these 128k models, with an earlier best-effort continuity checkpoint.
    compression_trigger_tokens: int = 104857
    compression_target_tokens: int = 52428
    compression_checkpoint_tokens: int = 81920
    # Server end-of-speech silence (automaticActivityDetection.silenceDurationMs); None keeps the
    # server default (~800 ms per the Live guide). User-selected 500 ms on 2026-09-27 (the measured
    # last-voiced-audio to activityEnd gap was ~1.2 s median), raised to 600 ms on 2026-09-28
    # after 500 ms split more turns (research/measurements/live-mishearing-2026-09-27.md).
    vad_silence_ms: int | None = 600
    include_thoughts: bool = True
    media_resolution: str = "MEDIA_RESOLUTION_MEDIUM"
    video_mime: str = "image/png"
    er_gestures: bool = False
    gemma_body: bool = False
    conversational_body: bool = False

    def __post_init__(self):
        if self.resume_handle is not None:
            raise ValueError("Session resumption requires replay-ledger transfer; use a fresh session")
        if self.model not in LIVE_MODELS:
            raise ValueError("Unsupported live model")
        if self.thinking_level not in ("LOW", "MEDIUM", "HIGH"):
            raise ValueError("Unsupported thinking level")
        if self.media_resolution not in ("MEDIA_RESOLUTION_LOW", "MEDIA_RESOLUTION_MEDIUM", "MEDIA_RESOLUTION_HIGH"):
            raise ValueError("Unsupported media resolution")
        if self.video_mime not in ("image/jpeg", "image/png"):
            raise ValueError("Unsupported video MIME type")
        if self.vad_silence_ms is not None and (type(self.vad_silence_ms) is not int
                                                or not 100 <= self.vad_silence_ms <= 3000):
            raise ValueError("End-of-speech silence must be 100-3000 ms or the server default")
        thresholds = (self.compression_target_tokens, self.compression_checkpoint_tokens,
                      self.compression_trigger_tokens)
        if not all(type(value) is int for value in thresholds) or not 0 < thresholds[0] < thresholds[1] < thresholds[2] < 131072:
            raise ValueError("Compression target, checkpoint and trigger must increase within the context limit")
        for name in ("audio_queue_seconds", "input_queue_seconds", "camera_max_age",
                     "video_interval", "send_timeout", "setup_timeout", "quarantine_timeout"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Timeouts and duration bounds must be positive")
        if self.video_interval < 1.0:
            raise ValueError("Gemini video is limited to one frame per second")
        for name in ("max_control", "max_tools", "max_call_ids", "max_context", "max_context_bytes", "max_task_contexts", "max_tool_bytes"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError("Capacity bounds must be positive integers")


@dataclass(frozen=True, slots=True)
class GeminiContinuation:
    """Owned handoff for a quiet GoAway; never persist or log the handle."""

    handle: str = field(repr=False)
    captured_at: float
    model: str
    # JSON strings keep the cross-owner replay ledger immutable.
    ledger: tuple[tuple[str, str, str, str], ...] = field(repr=False)
    external_context: frozenset[str] = field(repr=False)
    context_sources: frozenset[str] = field(repr=False)
