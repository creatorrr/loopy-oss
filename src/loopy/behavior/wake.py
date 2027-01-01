"""Local Hey Loopy inference from the host's sole microphone capture tap.

No SDK reader, cloud call, microphone device, or implicit model download lives
here. Missing phrase-specific weights leave manual wake available. Each real
80ms hop scores the latest complete 2s window with the pinned upstream math.
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import inspect
import json
import logging
import math
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, Protocol

import numpy as np

SAMPLE_RATE = 16_000
HOP = 1280
WINDOW = 32_000
READY_SAMPLES = WINDOW
MAX_QUEUED_SAMPLES = 10_240  # 640ms, independent of the producer's packet size.
PHRASE = "Hey Loopy"
REVIVE_S = 1.  # before a detector that stopped is started again. Twice as long after each time that fails, up to half a minute
LOG = logging.getLogger("loopy.wake")


@dataclass(frozen=True)
class WakeEvent:
    phrase: str
    score: float
    captured_at: float
    sequence: int


@dataclass(frozen=True)
class WakeAudio:
    sequence: int
    captured_at: float
    pcm: bytes  # signed little-endian PCM16, mono, 16 kHz


@dataclass(frozen=True)
class ScoreFrame:
    """One real 80ms hop; end_sample is relative to the latest reset.

    A missing score means cold-start warmup, never an inferred negative.
    """
    end_sample: int
    score: float | None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inference_identity() -> dict:
    """Local installed artifacts only; this function never downloads models."""
    from livekit.wakeword.resources import get_embedding_model_path, get_mel_model_path
    return {
        "packages": {name: importlib.metadata.version(name)
                     for name in ("livekit-wakeword", "onnxruntime", "numpy")},
        "frontends": {name: file_sha256(Path(path)) for name, path in
                      (("mel", get_mel_model_path()), ("embedding", get_embedding_model_path()))},
        "provider": "CPUExecutionProvider", "intra_op_threads": 1, "inter_op_threads": 1,
        "algorithm": "full_window_predict_v1", "window_samples": WINDOW, "hop_samples": HOP,
    }


class Detector(Protocol):
    def feed(self, samples: np.ndarray) -> float | None: ...
    def reset(self) -> None: ...


def validate_manifest(model_path: Path, manifest_path: Path, *, candidate: bool = False) -> dict:
    """Require threshold/evaluation tied to these exact phrase-specific weights."""
    if not model_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Hey Loopy weights and evaluation manifest are required")
    if manifest_path.stat().st_size > 16_384 or model_path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("Wake model or manifest exceeds size limit")
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, dict) or manifest.get("schema_version", 1) not in (1, 2):
        raise ValueError("Unsupported wake manifest version")
    if manifest.get("phrase", "").strip().casefold() != PHRASE.casefold():
        raise ValueError("Wake model must be evaluated for Hey Loopy")
    if manifest.get("sha256") != file_sha256(model_path):
        raise ValueError("Wake evaluation does not match these model weights")
    for key in ("threshold", "recall", "fpph"):
        value = manifest.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("Wake evaluation metrics are missing or non-finite")
    if not 0 < manifest["threshold"] < 1 or not 0 <= manifest["recall"] <= 1 or manifest["fpph"] < 0:
        raise ValueError("Invalid wake operating point")
    if "evaluation_only" in manifest and type(manifest["evaluation_only"]) is not bool:
        raise ValueError("Wake evaluation_only must be a boolean")
    if not candidate and (manifest.get("evaluation_only") is True or manifest.get("stage") == "candidate"):
        raise ValueError("Wake candidate requires explicit --wake-trial; acoustic acceptance remains pending")
    if not candidate and (manifest["threshold"] <= 0.01 or manifest["recall"] < 0.8 or manifest["fpph"] > 0.5):
        raise ValueError("Wake evaluation must meet recall >= 0.8 and false positives <= 0.5/hour")
    if manifest.get("schema_version") == 2:
        if not isinstance(manifest.get("inference"), dict) or not isinstance(manifest.get("selection"), dict):
            raise ValueError("Version 2 manifests require inference and selection provenance")
    return manifest


class LivekitDetector:
    """Single-threaded local ONNX streaming adapter. Construct off the event loop.

    Install optional livekit-wakeword==0.2.1 separately. Classifier and evaluation
    are explicit local paths. Bundled mel/embedding files are required locally.
    Deployment still requires the documented real-room acoustic acceptance.
    """

    def __init__(self, model_path: str | Path, manifest_path: str | Path, *, evaluation: bool = False):
        model_path, manifest_path = Path(model_path), Path(manifest_path)
        self.manifest = validate_manifest(model_path, manifest_path, candidate=evaluation)
        self.evaluation = bool(evaluation)
        self.threshold = self.manifest["threshold"]
        import onnxruntime as ort
        from livekit.wakeword import WakeWordModel
        from livekit.wakeword.resources import (
            get_embedding_model_path,
            get_mel_model_path,
        )

        if not get_mel_model_path().is_file() or not get_embedding_model_path().is_file():
            raise FileNotFoundError("Install the bundled local LiveKit front-end models")
        self.identity = inference_identity()
        if self.manifest.get("schema_version") == 2 and self.manifest["inference"] != self.identity:
            raise ValueError("Installed wake frontends or inference versions differ from the evaluated manifest")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        if "sess_options" in inspect.signature(WakeWordModel).parameters:
            self.model = WakeWordModel(models=[str(model_path)], sess_options=options)
        else:
            self.model = WakeWordModel(models=[str(model_path)])
            for obj, name in ((self.model._mel_frontend, "_onnx_session"),
                              (self.model._speech_embedding, "_session")):
                old = getattr(obj, name)
                setattr(obj, name, ort.InferenceSession(old._model_path, options, providers=["CPUExecutionProvider"]))
            for name, (old, input_name) in self.model._classifiers.items():
                self.model._classifiers[name] = (
                    ort.InferenceSession(old._model_path, options, providers=["CPUExecutionProvider"]), input_name)
        self.reset()

    def reset(self) -> None:
        self.pending = np.zeros(0, np.float32)
        self.raw = np.zeros(WINDOW, np.float32)
        self.filled = 0
        self.last_score = 0.0
        self.consumed_samples = 0

    @property
    def ready(self) -> bool:
        return self.filled >= WINDOW

    @property
    def warmup_remaining_samples(self) -> int:
        return max(0, READY_SAMPLES - self.consumed_samples)

    def feed(self, samples: np.ndarray) -> float | None:
        scores = [frame.score for frame in self.feed_scores(samples)
                  if frame.score is not None and frame.score >= self.threshold]
        return max(scores, default=None)

    def feed_scores(self, samples: np.ndarray) -> tuple[ScoreFrame, ...]:
        """Score unpadded input with the exact production math, including warmup."""
        samples = np.asarray(samples)
        if samples.ndim != 1:
            raise ValueError("Wake inference expects mono audio")
        samples = samples.astype(np.float32) / 32768 if samples.dtype == np.int16 else samples.astype(np.float32)
        if not np.all(np.isfinite(samples)) or (samples.size and np.max(np.abs(samples)) > 1.01):
            raise ValueError("Wake inference expects finite normalized audio")
        self.pending = np.concatenate((self.pending, samples))
        scores = []
        while self.pending.size >= HOP:
            frame, self.pending = self.pending[:HOP], self.pending[HOP:]
            self.raw = np.concatenate((self.raw[HOP:], frame))
            self.filled = min(WINDOW, self.filled + HOP)
            self.consumed_samples += HOP
            if self.filled < WINDOW:
                scores.append(ScoreFrame(self.consumed_samples, None))
                continue
            # The bundled mel ONNX applies a top-dB floor derived from the
            # maximum over its ENTIRE input. Embeddings from shorter windows
            # cannot be cached: later loud speech changes earlier quiet bins.
            # Score the complete causal window, matching training/reference.
            predictions = self.model.predict(self.raw)
            if len(predictions) != 1:
                raise ValueError("Expected exactly one wake classifier")
            self.last_score = float(next(iter(predictions.values())))
            if not math.isfinite(self.last_score) or not 0 <= self.last_score <= 1:
                raise ValueError("Wake classifier produced an invalid score")
            scores.append(ScoreFrame(self.consumed_samples, self.last_score))
        return tuple(scores)


class WakeService:
    """Bounded producer; host decides whether a wake opens a cloud session.

    start()/close() are async. offer() is nonblocking, event-loop-only, accepting
    at most 200 ms of mono PCM per frame with monotonic capture time/sequence.
    Pending inference is bounded by both 32 frames by default and 640 ms of
    samples. Overflow revokes the old window and is reported; packet splitting
    alone must not exhaust the queue on ordinary 200 ms SDK bursts.
    set_listening(True) arms detection only in host ASLEEP/resource-closed state.
    retain() starts buffering during manual wake; automatic hits do this before
    calling on_wake(event). take_audio() drains ordered PCM16 startup audio once.
    Retention includes 0.8 s before detection and at most 8 s total. On overflow
    take_audio() returns no audio (status reports overflow), avoiding a partial
    first request. No audio is saved. Never replay this on a reconnect.
    """

    def __init__(self, detector: Detector | None, on_wake: Callable[[WakeEvent], Awaitable[None]],
                 *, queue_frames: int = 32, debounce_s: float = 2.0, echo_tail_s: float = 0.5,
                 pre_roll_s: float = 0.8, retention_s: float = 8.0,
                 clock: Callable[[], float] = time.monotonic, close_timeout: float = 1.0):
        if not 1 <= queue_frames <= 64 or not 0 <= pre_roll_s <= retention_s <= 15:
            raise ValueError("Invalid wake buffer bounds")
        if not 0 <= debounce_s <= 30 or not 0 <= echo_tail_s <= 5 or not 0 < close_timeout <= 10:
            raise ValueError("Invalid wake timing bounds")
        self.detector, self.on_wake, self.clock = detector, on_wake, clock
        self.debounce_s, self.echo_tail_s, self.close_timeout = debounce_s, echo_tail_s, close_timeout
        self.pre_samples, self.max_samples = int(pre_roll_s * SAMPLE_RATE), int(retention_s * SAMPLE_RATE)
        self.queue: asyncio.Queue = asyncio.Queue(queue_frames)
        self._queued_samples = 0
        self._executor: ThreadPoolExecutor | None = None
        self._task: asyncio.Task | None = None
        self._future: Future | None = None
        self._closed = True
        self._listening = False
        self._wanted = False  # the host wants to hear the phrase, whether or not the detector works just now
        self._generation = 0
        self._worker_generation = -1
        self._echo_until = self._debounce_until = -math.inf
        self._last: tuple[int, float, float] | None = None
        self._audio: deque[WakeAudio] = deque()
        self._audio_samples = 0
        self._retaining = False
        self.retention_overflow = False
        self.overruns = self.discontinuities = self.hits = 0
        self.error: str | None = None
        self.revivals = 0
        self._reviving = False

    async def start(self) -> None:
        if not self._closed:
            return
        if self._future is not None and not self._future.done():
            raise RuntimeError("Previous wake inference is still running")
        self._closed = False
        if self.detector is not None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="loopy-wake")
            self._task = asyncio.create_task(self._run(), name="loopy-wake")

    def _invalidate(self) -> None:
        self._generation += 1
        while not self.queue.empty():
            self.queue.get_nowait()
        self._queued_samples = 0

    def set_listening(self, enabled: bool) -> None:
        self._wanted = bool(enabled and not self._closed and self.detector is not None)
        self._listening = self._wanted and self.error is None
        self._invalidate()
        self._last = None
        if enabled:
            self._audio.clear()
            self._audio_samples = 0
            self._retaining = False
            self.retention_overflow = False

    def retain(self) -> None:
        self._retaining = True
        self._wanted = self._listening = False
        self._invalidate()

    def take_audio(self) -> tuple[WakeAudio, ...]:
        result = () if self.retention_overflow else tuple(self._audio)
        self._audio.clear()
        self._audio_samples = 0
        self._retaining = False
        return result

    def offer(self, samples: np.ndarray, captured_at: float, sequence: int, *, speaking: bool = False) -> bool:
        if self._closed:
            return False
        data = np.asarray(samples)
        if data.ndim != 1 or not 0 < data.size <= 3200 or not math.isfinite(captured_at):
            raise ValueError("Expected <=200ms mono audio and monotonic timestamp")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            raise ValueError("Sequence must be a nonnegative integer")
        data = data.astype(np.float32) / 32768.0 if data.dtype == np.int16 else data.astype(np.float32)
        if not np.all(np.isfinite(data)) or np.max(np.abs(data)) > 1.01:
            raise ValueError("Audio must be normalized float or PCM16")
        now = self.clock()
        if speaking:
            self._echo_until = now + self.echo_tail_s
        if now < self._echo_until:
            self._invalidate()
            self._last = None
            if self._retaining and self._audio:
                self.retention_overflow = True
            self._audio.clear()
            self._audio_samples = 0
            return False
        duration = len(data) / SAMPLE_RATE
        if self._last is not None:
            prev_seq, prev_time, prev_duration = self._last
            if sequence != prev_seq + 1 or abs(captured_at - prev_time - prev_duration) > 0.08:
                self.discontinuities += 1
                self._invalidate()
                self._audio.clear()
                self._audio_samples = 0
                if self._retaining:
                    self.retention_overflow = True
        self._last = sequence, captured_at, duration
        if self._listening or self._retaining:
            # Keep native PCM16 bit-exact through first-request retention.
            pcm = (np.asarray(samples).astype("<i2", copy=False).tobytes()
                   if np.asarray(samples).dtype == np.int16 else
                   (np.clip(data, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
            limit = self.max_samples if self._retaining else self.pre_samples
            if self._retaining and self._audio_samples + len(data) > limit:
                self.retention_overflow = True
            elif not self.retention_overflow:
                self._audio.append(WakeAudio(sequence, captured_at, pcm))
                self._audio_samples += len(data)
            if not self._retaining:
                while self._audio and self._audio_samples > limit:
                    self._audio_samples -= len(self._audio.popleft().pcm) // 2
        if not self._listening or now < self._debounce_until:
            return False
        if self.queue.full() or self._queued_samples + data.size > MAX_QUEUED_SAMPLES:
            self.overruns += 1
            self._invalidate()  # Never stitch a detector window across lost frames.
        self.queue.put_nowait((self._generation, data.copy(), captured_at, sequence))
        self._queued_samples += data.size
        return True

    def _score(self, generation: int, data: np.ndarray) -> float | None:
        if self._worker_generation != generation:
            self.detector.reset()
            self._worker_generation = generation
        return self.detector.feed(data)

    async def _run(self) -> None:
        try:
            while True:
                generation, data, captured_at, sequence = await self.queue.get()
                self._queued_samples -= data.size
                self._future = self._executor.submit(self._score, generation, data)
                try:
                    score = await asyncio.shield(asyncio.wrap_future(self._future))
                except Exception as exc:
                    if not await self._revive(exc):
                        raise
                    continue
                if self._closed or not self._listening or generation != self._generation:
                    continue
                if score is not None and math.isfinite(score) and 0 <= score <= 1 and self.clock() >= self._debounce_until:
                    self._debounce_until = self.clock() + self.debounce_s
                    self.hits += 1
                    self.retain()
                    await self.on_wake(WakeEvent(PHRASE, float(score), captured_at, sequence))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            LOG.error("Hey Loopy is no longer heard until the app is started again (%s: %s)", type(exc).__name__, exc)
            self.error = type(exc).__name__
            self._listening = False
            self._invalidate()

    async def _revive(self, exc: Exception) -> bool:
        """Start a detector again that runs in a process of its own. She may be asleep, and nothing else would tell anybody."""
        revive = getattr(getattr(self.detector, "model", None), "revive", None)
        if revive is None:
            return False
        wait, self.error, self._listening = REVIVE_S, type(exc).__name__, False
        self._invalidate()
        while True:
            LOG.warning("The ears for Hey Loopy stopped (%s). Starting them again in %.1f s", self.error, wait)
            await asyncio.sleep(wait)
            self._future, self._reviving = self._executor.submit(revive), True
            try:
                await asyncio.shield(asyncio.wrap_future(self._future))
                break
            except Exception as again:
                self.error, wait = type(again).__name__, min(30., 2 * wait)
        self._reviving = False
        self.error, self._last = None, None
        self.revivals += 1
        self._invalidate()
        self._listening = self._wanted and not self._closed
        LOG.warning("Hey Loopy is heard again")
        return True

    def status(self) -> dict:
        trial = bool(getattr(self.detector, "evaluation", False))
        return {"phrase": PHRASE, "available": self.detector is not None and self.error is None,
                "listening": self._listening, "error": self.error,
                "ready": bool(self._listening and self._worker_generation == self._generation
                              and getattr(self.detector, "ready", False)),
                "warmup_seconds": READY_SAMPLES / SAMPLE_RATE,
                "model_status": ("candidate_trial" if trial else
                                 "operator_accepted" if getattr(self.detector, "manifest", {}).get("stage") == "operator_accepted"
                                 else "configured")
                                if self.detector is not None else "weights_unavailable_manual_wake",
                "trial": trial,
                "threshold": getattr(self.detector, "threshold", None),
                "model_sha256": getattr(self.detector, "manifest", {}).get("sha256"),
                "retained_seconds": self._audio_samples / SAMPLE_RATE,
                "retention_overflow": self.retention_overflow, "overruns": self.overruns,
                "queued_ms": self._queued_samples / SAMPLE_RATE * 1000,
                "max_queued_ms": MAX_QUEUED_SAMPLES / SAMPLE_RATE * 1000,
                "discontinuities": self.discontinuities, "hits": self.hits, "revivals": self.revivals,
                "worker_pending": self._future is not None and not self._future.done()}

    async def close(self) -> None:
        self._closed = True
        self._listening = False
        self._invalidate()
        self.take_audio()
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        if self._future is not None and not self._future.done():
            if self._reviving:  # the end of the app, and with it her way to bed, does not wait for this
                self.detector.model.give_up()
            try:
                await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(self._future)), self.close_timeout)
            except Exception:
                # Native inference cannot be force-killed safely. No new work
                # is submitted; report worker_pending rather than claim closure.
                pass
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
        close = getattr(getattr(self.detector, 'model', None), 'close', None)
        if close is not None:
            await asyncio.to_thread(close)
