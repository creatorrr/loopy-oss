"""Immutable sensor facts shared by one capture owner and multiple consumers.

All times are local monotonic seconds. A receipt-time estimate is explicitly
not a sensor exposure timestamp; a separately sampled pose is never upgraded
into capture-time pose by this module. Camera storage is latest-only.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, replace


def _time(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("Observation timestamps must be finite")
    return value


@dataclass(frozen=True, slots=True)
class PoseObservation:
    values: tuple[float, ...]
    sampled_at: float
    provenance: str = "telemetry_sample"

    def __post_init__(self):
        object.__setattr__(self, "values", tuple(self.values))
        if not self.values or not all(math.isfinite(v) for v in self.values):
            raise ValueError("Pose must contain finite values")
        _time(self.sampled_at)
        if self.provenance not in ("telemetry_sample", "commanded_target", "exposure_synchronized"):
            raise ValueError("Unknown pose provenance")


@dataclass(frozen=True, slots=True)
class AudioObservation:
    sequence: int
    pcm: bytes
    captured_at: float
    received_at: float
    capture_provenance: str
    sample_rate: int = 16000

    def __post_init__(self):
        object.__setattr__(self, "pcm", bytes(self.pcm))
        if type(self.sequence) is not int or self.sequence < 1:
            raise ValueError("Audio sequence must be a positive integer")
        if self.sample_rate != 16000 or not self.pcm or len(self.pcm) % 2:
            raise ValueError("Audio requires PCM16 mono at 16000 Hz")
        if _time(self.captured_at) > _time(self.received_at):
            raise ValueError("Capture cannot follow receipt")
        if self.capture_provenance not in ("receipt_estimate", "sensor_monotonic"):
            raise ValueError("Unknown capture provenance")

    @property
    def duration(self) -> float:
        return len(self.pcm) / (self.sample_rate * 2)


@dataclass(frozen=True, slots=True)
class VideoObservation:
    sequence: int
    jpeg: bytes
    captured_at: float
    received_at: float
    capture_provenance: str
    pose: PoseObservation | None = None
    source_sequence: int | None = None
    source_size: tuple[int, int] | None = None
    context: str = ''
    png: bytes | None = None
    live_jpeg: bytes | None = None
    live_context: str = ''
    camera_rect: tuple[int, int, int, int] | None = None
    dashboard: str = ''
    er_jpeg: bytes | None = None
    er_context: str = ''

    def __post_init__(self):
        object.__setattr__(self, "jpeg", bytes(self.jpeg))
        if self.live_jpeg is not None:
            object.__setattr__(self, "live_jpeg", bytes(self.live_jpeg))
            if not self.live_jpeg or len(self.live_jpeg) > 4 * 1024 * 1024:
                raise ValueError("Invalid or oversized Live JPEG")
        if self.er_jpeg is not None:
            object.__setattr__(self, "er_jpeg", bytes(self.er_jpeg))
            if not self.er_jpeg or len(self.er_jpeg) > 4 * 1024 * 1024 or self.camera_rect is None:
                raise ValueError("Invalid ER dashboard")
        if self.png is not None:
            object.__setattr__(self, "png", bytes(self.png))
            if not self.png.startswith(b"\x89PNG\r\n\x1a\n") or len(self.png) > 4 * 1024 * 1024:
                raise ValueError("Invalid or oversized PNG")
        if type(self.sequence) is not int or self.sequence < 1 or not self.jpeg:
            raise ValueError("Video requires a positive sequence and JPEG bytes")
        if _time(self.captured_at) > _time(self.received_at):
            raise ValueError("Capture cannot follow receipt")
        if self.capture_provenance not in ("receipt_estimate", "sensor_monotonic"):
            raise ValueError("Unknown capture provenance")
        if self.source_sequence is not None and (type(self.source_sequence) is not int or self.source_sequence < 1):
            raise ValueError("Invalid source sequence")
        if self.source_size is not None:
            object.__setattr__(self, 'source_size', tuple(self.source_size))
            if len(self.source_size) != 2 or any(type(v) is not int or v < 1 for v in self.source_size):
                raise ValueError("Invalid source dimensions")
        if self.camera_rect is not None:
            object.__setattr__(self, 'camera_rect', tuple(self.camera_rect))
            x, y, w, h = self.camera_rect
            if any(type(v) is not int for v in self.camera_rect) or min(x, y) < 0 or min(w, h) < 1 or x+w > 768 or y+h > 432:
                raise ValueError('Invalid dashboard camera rectangle')
        if any(not isinstance(v, str) or len(v) > 16000 for v in (self.context, self.live_context, self.er_context)):
            raise ValueError("Invalid frame context")
        if not isinstance(self.dashboard, str) or len(self.dashboard) > 8000:
            raise ValueError('Invalid operator dashboard')

    def age(self, now: float) -> float:
        return max(0.0, now - self.captured_at)

    def fresh(self, now: float, max_age: float) -> bool:
        return 0 <= now - self.captured_at <= max_age

    @property
    def pose_at_exposure(self) -> bool:
        return (self.capture_provenance == "sensor_monotonic"
                and self.pose is not None
                and self.pose.provenance == "exposure_synchronized"
                and self.pose.sampled_at == self.captured_at)


class ObservationHub:
    """Synchronous publication on the host asyncio loop; no device/network I/O.

    Audio is returned for explicit fanout (wake detector and provider); no hidden
    audio history is retained. Consumers independently read latest_video.
    """
    def __init__(self, *, clock: Callable[[], float] = time.monotonic,
                 max_jpeg_bytes: int = 4 * 1024 * 1024, max_audio_seconds: float = 2.0):
        if max_jpeg_bytes < 1 or not math.isfinite(max_audio_seconds) or max_audio_seconds <= 0:
            raise ValueError("Observation limits must be positive")
        self.clock = clock
        self.max_jpeg_bytes, self.max_audio_seconds = max_jpeg_bytes, max_audio_seconds
        self._audio_sequence = 0
        self._video_sequence = 0
        self.latest_video: VideoObservation | None = None
        self.camera_fault: str | None = None
        self.voice_view = None
        self.hud_mode = 'off'
        self.hud_video: VideoObservation | None = None
        self.diarization = None
        self.hud_aliases = None
        self.live_video_mime = 'image/jpeg'
        # A sharp picture for the voice model, with a strip that says where it was taken. It has this instead of the camera until then.
        self.shown: VideoObservation | None = None
        self.shown_until = math.inf

    def _stamp(self, captured_at, capture_provenance):
        received = _time(self.clock())
        captured = received if captured_at is None else _time(captured_at)
        if captured > received:
            raise ValueError("Capture timestamp cannot be later than receipt")
        if capture_provenance not in ("receipt_estimate", "sensor_monotonic"):
            raise ValueError("Unknown capture provenance")
        if captured_at is None and capture_provenance == "sensor_monotonic":
            raise ValueError("Sensor capture requires an explicit timestamp")
        return captured, received, capture_provenance

    def publish_audio(self, pcm: bytes, *, captured_at: float | None = None,
                      capture_provenance: str = "receipt_estimate",
                      sequence: int | None = None) -> AudioObservation:
        """Publish one ordered frame, preserving an ingress loss marker if given."""
        if not isinstance(pcm, (bytes, bytearray, memoryview)) or not pcm or len(pcm) % 2:
            raise ValueError("Audio must be nonempty PCM16 mono")
        if len(pcm) > self.max_audio_seconds * 32000:
            raise ValueError("Audio observation exceeds duration limit")
        if sequence is None:
            sequence = self._audio_sequence + 1
        elif type(sequence) is not int or sequence <= self._audio_sequence:
            raise ValueError("Audio ingress sequence must increase")
        captured, received, source = self._stamp(captured_at, capture_provenance)
        self._audio_sequence = sequence
        return AudioObservation(self._audio_sequence, bytes(pcm), captured, received, source)

    def publish_video(self, jpeg: bytes, *, captured_at: float | None = None,
                      pose: PoseObservation | None = None,
                      capture_provenance: str = "receipt_estimate",
                      source_sequence: int | None = None,
                      source_size: tuple[int, int] | None = None, png: bytes | None = None,
                      live_jpeg: bytes | None = None) -> VideoObservation:
        if not isinstance(jpeg, (bytes, bytearray, memoryview)) or not jpeg:
            raise ValueError("JPEG bytes required")
        if len(jpeg) > self.max_jpeg_bytes:
            raise ValueError("Camera observation exceeds size limit")
        captured, received, source = self._stamp(captured_at, capture_provenance)
        self._video_sequence += 1
        frame = VideoObservation(self._video_sequence, bytes(jpeg), captured, received, source, pose,
                                 source_sequence, source_size, png=png, live_jpeg=live_jpeg)
        # Late capture completions cannot replace a newer sensor observation.
        if self.latest_video is None or captured >= self.latest_video.captured_at:
            self.latest_video = frame
            self.camera_fault = None
        return frame

    def withdraw_camera(self, reason: str = "camera_unavailable") -> None:
        self.latest_video = self.shown = None
        self.hud_video = None
        self.camera_fault = reason

    def video_snapshot(self, *, max_age: float = 3.0) -> VideoObservation | None:
        frame = self.latest_video
        return frame if frame is not None and frame.fresh(self.clock(), max_age) else None

    def voice_snapshot(self, *, max_age: float = 3.0) -> VideoObservation | None:
        """What the voice model sees now: the camera, or the last sharp picture while Loopy looks around."""
        frame = self.video_snapshot(max_age=max_age)
        if self.shown is not None and self.clock() >= self.shown_until:
            self.shown = None
        return self.shown if frame is not None and self.shown is not None else frame

    def publish_hud(self, raw: VideoObservation, jpeg: bytes, context: str, *, png: bytes | None = None, live_jpeg: bytes | None = None,
                    live_context: str = '', camera_rect: tuple[int, int, int, int] | None = None,
                    dashboard: str = '', er_jpeg: bytes | None = None, er_context: str = '') -> bool:
        if (self.latest_video is not raw or not raw.fresh(self.clock(), .75)
                or not jpeg or len(jpeg) > self.max_jpeg_bytes or len(context) > 16000):
            return False
        self.hud_video = replace(raw, jpeg=bytes(jpeg), context=context, png=png, live_jpeg=live_jpeg,
                                 live_context=live_context, camera_rect=camera_rect, dashboard=dashboard,
                                 er_jpeg=er_jpeg, er_context=er_context)
        return True

    def model_video_snapshot(self, *, max_age: float = 3.0) -> VideoObservation | None:
        raw = self.video_snapshot(max_age=max_age)
        hud = self.hud_video
        if self.hud_mode == 'on' and raw is not None and hud is not None and raw.sequence == hud.sequence:
            return hud
        # Give the optional renderer one bounded opportunity; never wait on a model.
        if self.hud_mode == 'on' and raw is not None and self.clock() - raw.received_at < .15:
            return None
        return raw
