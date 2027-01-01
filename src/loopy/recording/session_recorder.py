"""Record every stream of one attended Loopy run to a local session folder.

User policy (2026-09-27, agents.local.md): every robot/app session records and keeps
all streams on this machine for debugging and future training. Media and transcripts
live under ``~/loopy-data/sessions/<UTC stamp>-<label>/`` and never go into git.

Like ``app_trace``, this wraps existing methods at class level for one process and
runs the unchanged app. Each wrapper calls the original first, then only enqueues a
reference or a copy; a single background thread does all encoding and file I/O, so
the event loop and the 50 Hz writer never wait on disk. A full queue drops the item
and counts it in ``summary.json`` instead of blocking the app.

Streams (all times host ``time.monotonic()`` seconds unless named ``*_ms``):
  mic_raw.wav + mic_raw.jsonl        SDK microphone samples as delivered (native rate/channels)
  mic_16k.wav + mic_16k.jsonl        the canonical 20 ms frames the app used (wake, Gemini, ER)
  speaker.wav + speaker.jsonl        every buffer pushed to the SDK speaker, silence included
  camera/NNNNNN.jpg + camera.jsonl   every full-resolution frame offered to face tracking (FaceTracker.FPS)
  voice_frames/NNNNNN.jpg + .jsonl   GPT-Live's video with marks as submitted, before H.264. Without marks it is cloud_frames
  cloud_frames/NNNNNN.jpg + .jsonl   the 1 fps 640 px frames published to cloud consumers, with pose
  ws/<conn>.jsonl (+ .wav, images)   every Gemini Live / Robotics ER websocket message, both ways;
                                     audio and images are extracted and replaced by file pointers
  targets.jsonl                      every set_target call (head 4x4, antennas, body yaw)
  directions.jsonl                   every answer of the microphone array that reached the body, old ones too:
                                     degrees from the head, positive left, and its flag
  motion_sensor.jsonl                every reading of the sensor in the head that the app took, about 33 a second: gyroscope in rad/s, accelerometer
                                     in m/s2, quaternion (w, x, y, z), and where the encoders had the head: yaw, height in metres, body
  wake_scores.jsonl                  every 80 ms wake score (None during warm-up)
  er_gate.jsonl                      ER pose-history speed checks (window, coverage, result) and any
                                     pose sample the history refused, with the value types
The websocket URL carries the API key in its query string and is never recorded.
"""
from __future__ import annotations

import base64
import functools
import importlib
import inspect
import json
import queue
import threading
import time
import wave
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path.home() / "loopy-data" / "sessions"
CLOUD_HOSTS = ("googleapis.com",)

# (module, class, method, handler name): the places the recorder touches.
TARGETS = (
    ("loopy.devices.audio", "MicrophoneIngress", "feed", "_mic"),
    ("loopy.devices.media", "BufferedPlayback", "push", "_speaker"),
    ("loopy.motion.motion", "FaceTracker", "offer_frame", "_camera"),  # the camera reader's full-rate consumer
    ("loopy.contracts.observations", "ObservationHub", "publish_video", "_cloud_frame"),
    ("loopy.contracts.observations", "ObservationHub", "publish_hud", "_hud_frame"),
    ("loopy.providers.gpt_media", "CameraTrack", "submitted", "_voice_frame"),
    ("loopy.perception.diarization", "Diarization", "accept", "_diarization"),
    ("websockets.asyncio.connection", "Connection", "send", "_ws_out"),
    ("websockets.asyncio.connection", "Connection", "recv", "_ws_in"),
    ("reachy_mini", "ReachyMini", "set_target", "_target"),
    ("loopy.motion.body_policy", "BodyPolicy", "offer_direction", "_direction"),
    ("loopy.runtime.lookout", "Lookout", "feel", "_feel"),
    ("loopy.behavior.wake", "LivekitDetector", "feed_scores", "_wake"),
    # ER's quiet-head gate inputs: why looks become untrusted_geometry (2026-09-27: 7/8 with a still head)
    ("loopy.perception.fusion", "PoseHistory", "sample", "_pose_sample"),
    ("loopy.perception.fusion", "PoseHistory", "max_speed", "_pose_speed"),
)


def session_dir(label: str, root: Path | None = None) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = (root or ROOT) / f"{stamp}-{label}"
    out.mkdir(parents=True, exist_ok=False)
    return out


def _pcm16(samples: np.ndarray) -> bytes:
    data = np.asarray(samples)
    if data.dtype == np.int16:
        return data.astype("<i2").tobytes()
    return (np.clip(data.astype(np.float32), -1, 1) * 32767).astype("<i2").tobytes()


class _Wav:
    """An append-only PCM16 WAV; a new segment file whenever rate or channels change."""

    def __init__(self, base: Path):
        self.base, self.segment, self.handle, self.format, self.samples = base, 0, None, None, 0

    def write(self, pcm: bytes, rate: int, channels: int) -> tuple[str, int]:
        if self.handle is None or self.format != (rate, channels):
            self.close()
            self.segment += 1
            suffix = "" if self.segment == 1 else f".{self.segment}"
            path = self.base.with_name(self.base.name + suffix + ".wav")
            self.handle = wave.open(str(path), "wb")
            self.handle.setnchannels(channels)
            self.handle.setsampwidth(2)
            self.handle.setframerate(rate)
            self.format, self.samples, self.path = (rate, channels), 0, path
        offset = self.samples
        self.handle.writeframesraw(pcm)
        self.samples += len(pcm) // (2 * channels)
        return self.path.name, offset

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()  # patches the header with the final length
            self.handle = None


class SessionRecorder:
    def __init__(self, out: Path, *, camera_quality: int = 90, max_queue: int = 4000,
                 camera_backlog: int = 60):
        self.out = out
        for sub in ("camera", "cloud_frames", "ws"):
            (out / sub).mkdir(parents=True, exist_ok=True)
        self.camera_quality, self.camera_backlog = camera_quality, camera_backlog
        self._queue: queue.Queue = queue.Queue(maxsize=max_queue)
        self._files: dict[str, object] = {}
        self._wavs: dict[str, _Wav] = {}
        self._conns: dict[int, dict] = {}
        self._ws_meta: dict[int, dict] = {}
        self._pose_refused = 0
        self._patches: list[tuple[type, str, object]] = []
        self.counts: dict[str, int] = {}
        self.dropped: dict[str, int] = {}
        self.failures: dict[str, int] = {}
        self.started_wall = datetime.now(UTC).isoformat()
        self.started_monotonic = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="session-recorder", daemon=True)
        self._thread.start()

    # ----- install -------------------------------------------------------------

    @staticmethod
    def resolve(targets=TARGETS) -> tuple[list[tuple[type, str, str]], list[str]]:
        found, missing = [], []
        for module, cls, method, handler in targets:
            try:
                owner = getattr(importlib.import_module(module), cls)
            except (ImportError, AttributeError) as exc:
                missing.append(f"{module}.{cls} ({type(exc).__name__})")
                continue
            if not hasattr(owner, method):
                missing.append(f"{module}.{cls}.{method}")
            else:
                found.append((owner, method, handler))
        return found, missing

    def install(self, targets=TARGETS) -> list[str]:
        """Wrap what exists; a missing stream is reported, not fatal (the app still runs)."""
        found, missing = self.resolve(targets)
        for owner, method, handler in found:
            self._wrap(owner, method, getattr(self, handler))
        self._note("streams", {"installed": [f"{o.__module__}.{o.__name__}.{m}" for o, m, _ in found],
                               "missing": missing})
        return missing

    def uninstall(self) -> None:
        while self._patches:
            owner, method, original = self._patches.pop()
            setattr(owner, method, original)

    def _wrap(self, owner: type, method: str, after: Callable) -> None:
        original = owner.__dict__.get(method, getattr(owner, method))
        recorder = self
        if inspect.iscoroutinefunction(original):
            @functools.wraps(original)
            async def wrapper(*args, **kwargs):
                result = await original(*args, **kwargs)
                recorder._safe(after, args, kwargs, result)
                return result
        else:
            @functools.wraps(original)
            def wrapper(*args, **kwargs):
                result = original(*args, **kwargs)
                recorder._safe(after, args, kwargs, result)
                return result
        self._patches.append((owner, method, original))
        setattr(owner, method, wrapper)

    def _safe(self, handler, args, kwargs, result) -> None:
        try:
            handler(args, kwargs, result)
        except Exception:  # noqa: BLE001 - recording must never change app behavior
            name = getattr(handler, "__name__", "handler")
            self.failures[name] = self.failures.get(name, 0) + 1

    def _put(self, kind: str, *payload) -> None:
        if kind in ("camera", "voice_frame") and self._queue.qsize() > self.camera_backlog:
            self.dropped[kind] = self.dropped.get(kind, 0) + 1  # never let frames starve audio
            return
        try:
            self._queue.put_nowait((time.monotonic(), kind, payload))
        except queue.Full:
            self.dropped[kind] = self.dropped.get(kind, 0) + 1

    def _note(self, kind: str, value: dict) -> None:
        self._put("note", kind, value)

    # ----- hooks: enqueue only (event loop / device threads) --------------------

    def _mic(self, args, kwargs, result) -> None:
        ingress = args[0]
        sample = args[1] if len(args) > 1 else kwargs["sample"]
        received = args[2] if len(args) > 2 else kwargs["received_at"]
        self._put("mic", np.array(sample, copy=True), float(received), int(ingress.input_rate),
                  int(ingress.output_rate), tuple((f.pcm, f.captured_at, f.sequence) for f in result or ()),
                  {"source_at": kwargs.get("source_at"),
                   "discontinuity": kwargs.get("discontinuity", False)})

    def _speaker(self, args, kwargs, lead) -> None:
        playback, mono = args[0], args[1] if len(args) > 1 else kwargs["mono"]
        self._put("speaker", np.array(mono, copy=True), int(getattr(playback, "rate", 48000)),
                  None if lead is None else float(lead))

    def _camera(self, args, kwargs, result) -> None:
        frame = args[1] if len(args) > 1 else kwargs.get("value", kwargs.get("frame"))
        # The reader marks each frame read-only and never reuses it: a reference is safe.
        self._put("camera", frame, kwargs.get("received_at"), kwargs.get("sequence"))

    def _voice_frame(self, args, kwargs, result):
        track, frame, pixels, view = args
        if view is not None and frame.context != "card":  # without marks it is the picture in cloud_frames, and the room of another day is in no recording
            self._put("voice_frame", frame, pixels, view, track.sent_at)

    def _cloud_frame(self, args, kwargs, frame) -> None:
        self._put("cloud_frame", frame)

    def _hud_frame(self, args, kwargs, accepted) -> None:
        if accepted:
            frame = args[0].hud_video
            self._note('hud', {'frame': frame.sequence, 'source_sequence': frame.source_sequence,
                              'captured_at': frame.captured_at, 'source_size': frame.source_size,
                              'camera_rect': frame.camera_rect, 'context': frame.context,
                              'live_context': frame.live_context})

    def _diarization(self, args, kwargs, result) -> None:
        values = dict(zip(('reply', 'generation', 'origin', 'total_samples'), args[1:], strict=False)) | kwargs
        self._note('diarization_raw', {**values, 'current_generation': args[0].generation})

    def _ws_out(self, args, kwargs, result) -> None:
        self._ws(args[0], "out", args[1] if len(args) > 1 else kwargs.get("message"))

    def _ws_in(self, args, kwargs, message) -> None:
        self._ws(args[0], "in", message)

    def _ws(self, conn, direction: str, message) -> None:
        info = self._conns.get(id(conn))
        if info is None:
            request = getattr(conn, "request", None)
            headers = getattr(request, "headers", None)
            host = headers.get("Host", "") if headers is not None else ""
            info = {"host": host, "record": any(h in host for h in CLOUD_HOSTS),
                    "n": len(self._conns) + 1}
            self._conns[id(conn)] = info
        if info["record"] and isinstance(message, (str, bytes, bytearray)):
            self._put("ws", info["n"], info["host"], direction, message)

    def _target(self, args, kwargs, result) -> None:
        names = ("head", "antennas", "body_yaw")
        values = dict(zip(names, args[1:], strict=False)) | {k: kwargs[k] for k in names if k in kwargs}
        self._put("target", {k: (np.asarray(v).tolist() if v is not None and not isinstance(v, float) else v)
                             for k, v in values.items()})

    def _direction(self, args, kwargs, result) -> None:
        self._put("direction", dict(zip(("bearing", "speech"), args[1:], strict=False)) | kwargs)

    def _feel(self, args, kwargs, result) -> None:
        lookout, now, reading = args[:3]
        if reading is not None:
            self._put("feel", now, reading, getattr(getattr(lookout, "balance", None), "last", None))

    def _wake(self, args, kwargs, frames) -> None:
        self._put("wake", tuple((f.end_sample, f.score) for f in frames or ()))

    def _pose_sample(self, args, kwargs, result) -> None:
        history, at = args[0], args[1]
        samples = getattr(history, "_samples", None)
        if samples and samples[-1][0] == at:
            return  # accepted: 100 Hz, not worth a row
        self._pose_refused += 1
        if self._pose_refused <= 20 or self._pose_refused % 500 == 0:
            self._put("gate", {"kind": "pose_sample_refused", "n": self._pose_refused, "at": at,
                               "types": [type(v).__name__ for v in args[1:5]],
                               "last_kept": samples[-1][0] if samples else None})

    def _pose_speed(self, args, kwargs, result) -> None:
        history, start, end = args[0], args[1], args[2]
        samples = list(getattr(history, "_samples", ()))
        window = [t for t, *_ in samples if start - .1 <= t <= end + .1]
        gaps = [b - a for a, b in zip(window, window[1:], strict=False)]
        self._put("gate", {"kind": "max_speed", "start": start, "end": end, "result": result,
                           "kept": len(samples), "first_kept": samples[0][0] if samples else None,
                           "last_kept": samples[-1][0] if samples else None, "in_window": len(window),
                           "window_first": window[0] if window else None, "window_last": window[-1] if window else None,
                           "max_gap": max(gaps) if gaps else None})

    # ----- writer thread ------------------------------------------------------

    def _jsonl(self, name: str, row: dict) -> None:
        handle = self._files.get(name)
        if handle is None:
            path = self.out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = self._files[name] = path.open("a", encoding="utf-8")
        handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    def _wav(self, name: str) -> _Wav:
        wav = self._wavs.get(name)
        if wav is None:
            wav = self._wavs[name] = _Wav(self.out / name)
        return wav

    def _run(self) -> None:
        last_flush = time.monotonic()
        while True:
            item = self._queue.get()
            if item is None:
                break
            t, kind, payload = item
            try:
                getattr(self, "_write_" + kind)(t, *payload)
                self.counts[kind] = self.counts.get(kind, 0) + 1
            except Exception as exc:  # noqa: BLE001 - one bad item never stops recording
                key = f"write_{kind}:{type(exc).__name__}"
                self.failures[key] = self.failures.get(key, 0) + 1
            if time.monotonic() - last_flush > 2:
                for handle in self._files.values():
                    handle.flush()
                last_flush = time.monotonic()

    def _write_note(self, t, kind, value) -> None:
        self._jsonl("notes.jsonl", {"t": t, "kind": kind, **value})

    def _write_mic(self, t, sample, received, input_rate, output_rate, frames, metadata=None) -> None:
        data = sample if sample.ndim == 2 else sample.reshape(-1, 1)
        name, offset = self._wav("mic_raw").write(_pcm16(data), input_rate, data.shape[1])
        self._jsonl("mic_raw.jsonl", {"t": t, "received_at": received, "file": name, "offset": offset,
                                      "samples": data.shape[0], "channels": data.shape[1], "rate": input_rate,
                                      "dtype": str(sample.dtype), **(metadata or {})})
        for pcm, captured_at, sequence in frames:
            name, offset = self._wav("mic_16k").write(pcm, output_rate, 1)
            self._jsonl("mic_16k.jsonl", {"t": t, "captured_at": captured_at, "sequence": sequence,
                                          "file": name, "offset": offset, "samples": len(pcm) // 2})

    def _write_speaker(self, t, mono, rate, lead) -> None:
        name, offset = self._wav("speaker").write(_pcm16(mono.reshape(-1)), rate, 1)
        self._jsonl("speaker.jsonl", {"t": t, "file": name, "offset": offset, "samples": int(mono.size),
                                      "rate": rate, "lead_s": lead,
                                      "peak": float(np.max(np.abs(mono))) if mono.size else 0.0})

    def _write_camera(self, t, frame, received, sequence) -> None:
        import cv2
        ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.camera_quality])
        if not ok:
            raise RuntimeError("jpeg encode failed")
        index = self.counts.get("camera", 0) + 1
        name = f"camera/{index:06d}.jpg"
        (self.out / name).write_bytes(data.tobytes())
        self._jsonl("camera.jsonl", {"t": t, "received_at": received, "sequence": sequence, "file": name,
                                     "shape": list(frame.shape)})

    def _write_voice_frame(self, t, frame, pixels, view, sent_at):
        import cv2
        name = f"voice_frames/{self.counts.get('voice_frame', 0) + 1:06d}.jpg"
        (self.out / "voice_frames").mkdir(exist_ok=True)
        if not cv2.imwrite(str(self.out / name), pixels, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise RuntimeError("Voice JPEG encoding failed")
        self._jsonl("voice_frames.jsonl", dict(t=t, submitted=sent_at, file=name, sequence=frame.sequence,
                    source_sequence=frame.source_sequence, captured_at=frame.captured_at, size=list(pixels.shape[1::-1]),
                    view=view))

    def _write_cloud_frame(self, t, frame) -> None:
        name = f"cloud_frames/{frame.sequence:06d}.jpg"
        (self.out / name).write_bytes(frame.jpeg)
        pose = frame.pose
        self._jsonl("cloud_frames.jsonl", {
            "t": t, "sequence": frame.sequence, "file": name, "captured_at": frame.captured_at,
            "received_at": frame.received_at, "provenance": frame.capture_provenance,
            "pose": None if pose is None else {"values": list(pose.values), "sampled_at": pose.sampled_at,
                                               "provenance": pose.provenance}})

    def _write_target(self, t, values) -> None:
        self._jsonl("targets.jsonl", {"t": t, **values})

    def _write_direction(self, t, row) -> None:
        self._jsonl("directions.jsonl", {"t": t, **row})

    def _write_feel(self, t, now, reading, last) -> None:
        """Every threshold of ``perception.held`` and ``footing.Balance`` can only be checked against these."""
        row = {k: [round(float(x), 6) for x in v] for k, v in reading.items() if k in ("gyroscope", "accelerometer", "quaternion")}
        self._jsonl("motion_sensor.jsonl", {"t": now, **row, "head": last and [round(float(x), 5) for x in last[1:]]})

    def _write_gate(self, t, row) -> None:
        self._jsonl("er_gate.jsonl", {"t": t, **row})

    def _write_wake(self, t, frames) -> None:
        for end_sample, score in frames:
            self._jsonl("wake_scores.jsonl", {"t": t, "end_sample": end_sample, "score": score})

    def _write_ws(self, t, n, host, direction, message) -> None:
        text = message.decode("utf-8", "replace") if isinstance(message, (bytes, bytearray)) else message
        conn = self._conns_meta(n, host)
        try:
            event = json.loads(text)
        except ValueError:
            self._jsonl(f"ws/{conn['label']}.jsonl", {"t": t, "dir": direction, "raw": text})
            return
        if direction == "out" and isinstance(event, dict) and isinstance(event.get("setup"), dict):
            model = str(event["setup"].get("model", ""))
            conn["model"] = model
            kind = "er" if "robotics" in model else "live" if "live" in model else "ws"
            conn["label"] = f"{n:02d}-{kind}"
            self._jsonl("ws/connections.jsonl", {"t": t, "conn": n, "host": host, "model": model,
                                                 "label": conn["label"]})
        event = self._extract(event, conn, direction, t)
        self._jsonl(f"ws/{conn['label']}.jsonl", {"t": t, "dir": direction, "msg": event})

    def _conns_meta(self, n, host) -> dict:
        return self._ws_meta.setdefault(n, {"label": f"{n:02d}-ws", "host": host, "images": 0})

    def _extract(self, node, conn, direction, t):
        """Replace base64 media with pointers to the WAV/JPEG files they were written to."""
        if isinstance(node, list):
            return [self._extract(v, conn, direction, t) for v in node]
        if not isinstance(node, dict):
            return node
        mime = node.get("mimeType") or node.get("mime_type")
        data = node.get("data")
        if isinstance(mime, str) and isinstance(data, str):
            raw = base64.b64decode(data)
            if mime.startswith("audio/pcm"):
                rate = 16000
                for part in mime.split(";"):
                    if part.strip().startswith("rate="):
                        rate = int(part.split("=", 1)[1])
                name, offset = self._wav(f"ws/{conn['label']}.{direction}").write(raw, rate, 1)
                return {"mimeType": mime, "wav": f"ws/{name}", "offset": offset, "samples": len(raw) // 2}
            if mime.startswith("image/"):
                conn["images"] += 1
                ext = mime.split("/", 1)[1].split(";")[0]
                name = f"ws/{conn['label']}/{direction}-{conn['images']:06d}.{ext}"
                (self.out / name).parent.mkdir(parents=True, exist_ok=True)
                (self.out / name).write_bytes(raw)
                return {"mimeType": mime, "file": name, "bytes": len(raw)}
        return {k: self._extract(v, conn, direction, t) for k, v in node.items()}

    # ----- close ----------------------------------------------------------------

    def close(self, extra: dict | None = None) -> dict:
        self.uninstall()
        self._queue.put(None)
        self._thread.join(timeout=60)
        for wav in self._wavs.values():
            wav.close()
        for handle in self._files.values():
            handle.close()
        summary = {"started_utc": self.started_wall, "started_monotonic": self.started_monotonic,
                   "ended_utc": datetime.now(UTC).isoformat(), "ended_monotonic": time.monotonic(),
                   "counts": self.counts, "dropped": self.dropped, "failures": self.failures,
                   "writer_alive_after_close": self._thread.is_alive(), **(extra or {})}
        (self.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n",
                                               encoding="utf-8")
        return summary
