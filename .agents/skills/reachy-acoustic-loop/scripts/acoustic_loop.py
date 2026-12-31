"""Bounded local acoustic check. Captured PCM is held only in memory."""

import argparse
import asyncio
import contextlib
import hashlib
import io
import json
import select
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from signal_analysis import RATE, analyze, analyze_speech, tone


def report(**values):
    print(json.dumps(values), flush=True)


def load_reference(path):
    """Validate before any hardware access; caller supplies local synthetic speech."""
    with wave.open(str(path), "rb") as stream:
        if (
            stream.getframerate(),
            stream.getnchannels(),
            stream.getsampwidth(),
            stream.getcomptype(),
        ) != (RATE, 1, 2, "NONE"):
            raise ValueError(
                "Synthetic reference must be uncompressed 24 kHz mono PCM16 WAV"
            )
        count = stream.getnframes()
        if not 3 * RATE <= count <= 20 * RATE:
            raise ValueError("Synthetic reference must be 3–20 seconds long")
        raw = stream.readframes(count)
    if len(raw) != count * 2:
        raise ValueError("Synthetic reference is truncated")
    pcm = np.frombuffer(raw, dtype="<i2")
    peak = float(np.max(np.abs(pcm.astype(float)))) / 32768
    if not 0.001 <= peak <= 0.3:
        raise ValueError("Synthetic reference peak must be between 0.001 and 0.3")
    return pcm


def stimulus_pcm(args):
    reference = getattr(args, "reference_pcm", None)
    if reference is not None:
        return reference
    return (tone(args.seconds, args.frequency, args.amplitude) * 32767).astype("<i2")


class Capture:
    """Two seconds of real PCM opens the playback gate; spawn alone does not."""

    def __init__(self, maximum_seconds):
        self.maximum_seconds = maximum_seconds
        self.ready = threading.Event()
        self.stop = threading.Event()
        self.chunks = []
        self.byte_count = 0
        self.error = None

    def __enter__(self):
        self.process = subprocess.Popen(
            [
                "parec",
                "--device=RDPSource",
                "--format=s16le",
                "--rate=24000",
                "--channels=1",
                "--raw",
                "--latency-msec=20",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self.thread = threading.Thread(target=self.read, name="acoustic-capture")
        self.thread.start()
        if not self.ready.wait(8) or self.error:
            self.__exit__(None, None, None)
            raise RuntimeError(
                self.error or "Pulse capture did not provide baseline PCM"
            )
        report(event="capture_ready", source="RDPSource", baseline_seconds=self.seconds)
        return self

    @property
    def seconds(self):
        return self.byte_count / (2 * RATE)

    def read(self):
        deadline = time.monotonic() + self.maximum_seconds + 5
        try:
            while not self.stop.is_set() and time.monotonic() < deadline:
                if self.byte_count >= int(self.maximum_seconds * RATE) * 2:
                    break
                if not select.select([self.process.stdout], [], [], 0.1)[0]:
                    continue
                data = self.process.stdout.read1(8192)
                if not data:
                    raise RuntimeError("Pulse capture ended early")
                self.chunks.append(data)
                self.byte_count += len(data)
                if self.seconds >= 2:
                    self.ready.set()
            if not self.stop.is_set() and time.monotonic() >= deadline:
                self.error = "Pulse capture exceeded its wall-time bound"
        except Exception as exc:
            self.error = str(exc)
            self.ready.set()

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=1)
        self.process.terminate()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=2)
        self.thread.join(timeout=2)
        self.process.stdout.close()

    def result(self, start, args):
        raw = b"".join(self.chunks)
        samples = np.frombuffer(raw[: len(raw) // 2 * 2], dtype="<i2") / 32768
        result = (
            analyze_speech(samples, args.reference_pcm / 32768, start)
            if getattr(args, "reference_pcm", None) is not None
            else analyze(samples, start, args.seconds, args.frequency)
        )
        if self.error:
            result.update(status="inconclusive", capture_error=self.error)
        return result


class Robot:
    def __init__(self, args):
        self.base = f"http://{args.host}:8000"
        self.expected_id = args.expected_id
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(self, path, data=None, method="GET", headers=None):
        request = urllib.request.Request(
            self.base + path, data=data, method=method, headers=headers or {}
        )
        with self.http.open(request, timeout=8) as response:
            return json.load(response)

    def preflight(self):
        status = self.call("/api/daemon/status")
        if status.get("hardware_id") != self.expected_id:
            raise RuntimeError("Unexpected robot hardware identity")
        backend = status.get("backend_status") or {}
        if (
            status.get("state") != "running"
            or not backend.get("ready")
            or backend.get("error")
        ):
            raise RuntimeError("Robot daemon is not ready")
        if self.call("/api/apps/current-app-status") is not None:
            raise RuntimeError(
                "Another robot app is active; coordinate its owner first"
            )
        report(event="identity_verified", hardware_id=self.expected_id)


def daemon_test(robot, args):
    # Only generated WAV bytes leave the laptop. No captured audio is uploaded.
    name = "acoustic-test-" + uuid.uuid4().hex + ".wav"
    pcm = stimulus_pcm(args)
    wav = io.BytesIO()
    with wave.open(wav, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(RATE)
        stream.writeframes(pcm.tobytes())
    boundary = "reachy" + uuid.uuid4().hex
    body = (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode()
        + wav.getvalue()
        + f"\r\n--{boundary}--\r\n".encode()
    )
    upload_attempted = False
    try:
        upload_attempted = True
        robot.call(
            "/api/media/sounds/upload",
            body,
            "POST",
            {
                "Content-Type": "multipart/form-data; boundary=" + boundary,
            },
        )
        report(event="sender_ready", transport="daemon", owned_upload=name)
        with Capture(args.seconds + 8) as capture:
            start = capture.seconds
            report(event="playback_requested", capture_seconds=start, wall=time.time())
            robot.call(
                "/api/media/play_sound",
                json.dumps({"file": name}).encode(),
                "POST",
                {
                    "Content-Type": "application/json",
                },
            )
            time.sleep(args.seconds + 2)
        return capture.result(start, args)
    finally:
        if upload_attempted:
            try:
                # Unique filename is the only deletion target, even on partial failure.
                robot.call("/api/media/sounds/" + name, method="DELETE")
                report(event="owned_upload_deleted", filename=name)
            except Exception as exc:
                report(event="cleanup_unconfirmed", filename=name, error=str(exc))


async def webrtc_test(args):
    # Reuse this checkout's audio timing and bridge, without starting its voice
    # session or motion loop. SimpleNamespace only accepts audio energy metadata.
    sys.path.insert(0, str(args.repo / "src"))
    from reachy_mini import ReachyMini

    from loopy.devices.devices import prepare_media
    from loopy.devices.audio import AudioBridge

    class MediaOnlyReachyMini(ReachyMini):
        def set_automatic_body_yaw(self, enabled):
            # SDK construction normally sends this policy command. This probe
            # has no motion owner and must preserve the robot's existing policy.
            pass

    with MediaOnlyReachyMini(
        host=args.host,
        connection_mode="network",
        spawn_daemon=False,
        media_backend="webrtc",
        log_level="WARNING",
    ) as mini:
        await prepare_media(mini.media)
        bridge = AudioBridge(mini.media, SimpleNamespace())
        playback = asyncio.create_task(bridge.playback())
        try:
            report(event="sender_ready", transport="webrtc")
            with Capture(args.seconds + 8) as capture:
                start = capture.seconds
                report(
                    event="playback_requested", capture_seconds=start, wall=time.time()
                )
                # 100 ms source packets exercise the current app queue/resampler.
                pcm = stimulus_pcm(args)
                # Flush AudioBridge's final partial 20 ms frame using silence.
                pcm = np.pad(pcm, (0, -len(pcm) % 480))
                origin = time.monotonic()
                for offset in range(0, len(pcm), 2400):
                    if playback.done():
                        await (
                            playback
                        )  # Propagate a failed sender, never claim success.
                        raise RuntimeError("Playback stopped unexpectedly")
                    bridge.output(pcm[offset : offset + 2400].tobytes())
                    await asyncio.sleep(
                        max(0, origin + (offset + 2400) / RATE - time.monotonic())
                    )
                await asyncio.sleep(2)
            report(
                event="local_queue_counters",
                counters=bridge.stats(),
                acoustic_evidence=False,
            )
            return capture.result(start, args)
        finally:
            playback.cancel()
            try:
                with contextlib.suppress(asyncio.CancelledError):
                    await playback
            finally:
                bridge.close()
                await asyncio.to_thread(mini.media.audio.clear_player)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", choices=("daemon", "webrtc"), required=True)
    parser.add_argument(
        "--host", required=True, help="Previously verified robot IP or hostname"
    )
    parser.add_argument("--expected-id", required=True)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--seconds", type=float, help="Tone duration; default 10")
    parser.add_argument("--frequency", type=float, help="Tone frequency; default 660")
    parser.add_argument("--amplitude", type=float, help="Tone amplitude; default 0.06")
    parser.add_argument(
        "--reference-wav",
        type=Path,
        help="Locally synthesized speech only: 24 kHz mono PCM16, 3–20 s, peak <=0.3",
    )
    parser.add_argument(
        "--exclusive-audio",
        action="store_true",
        help="Operator verified other audio owners stopped",
    )
    parser.add_argument(
        "--mic-confirmed",
        action="store_true",
        help="Operator verified actual laptop input and placement",
    )
    args = parser.parse_args()
    if not args.exclusive_audio or not args.mic_confirmed:
        parser.error(
            "Verify audio ownership and microphone, then supply both confirmation flags"
        )
    args.reference_pcm = None
    if args.reference_wav:
        if any(
            value is not None
            for value in (args.seconds, args.frequency, args.amplitude)
        ):
            parser.error("--reference-wav cannot be combined with tone parameters")
        try:
            args.reference_pcm = load_reference(args.reference_wav)
        except (ValueError, OSError, EOFError, wave.Error) as exc:
            parser.error(str(exc))
        args.seconds = len(args.reference_pcm) / RATE
    else:
        args.seconds = args.seconds if args.seconds is not None else 10
        args.frequency = args.frequency if args.frequency is not None else 660
        args.amplitude = args.amplitude if args.amplitude is not None else 0.06
    if args.reference_pcm is None and not (
        3 <= args.seconds <= 20
        and 200 <= args.frequency <= 2000
        and 0 < args.amplitude <= 0.1
    ):
        parser.error(
            "Use duration 3–20 s, frequency 200–2000 Hz, amplitude >0 and <=0.1"
        )
    args.repo = args.repo.resolve()
    if not (args.repo / "reachy_audio.py").is_file():
        parser.error("--repo must point to this Reachy project")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    sys.path.insert(0, str(args.repo / "src"))
    from loopy.devices.devices import RobotTaken, robot_locks, robot_owner

    with contextlib.ExitStack() as held:
        try:
            held.enter_context(robot_owner(*robot_locks(args.repo, args.expected_id)))
        except RobotTaken:
            parser.error("Reachy app or another acoustic test owns the project's or the robot's lock")
        robot = Robot(args)
        robot.preflight()
        report(
            event="stimulus",
            kind="synthetic_speech" if args.reference_pcm is not None else "tone",
            pcm_sha256=hashlib.sha256(stimulus_pcm(args).tobytes()).hexdigest(),
            duration=args.seconds,
        )
        result = (
            daemon_test(robot, args)
            if args.transport == "daemon"
            else asyncio.run(webrtc_test(args))
        )
        report(
            transport=args.transport,
            frequency=args.frequency,
            duration=args.seconds,
            amplitude=args.amplitude,
            analysis=result,
        )
        return 2 if result["status"] == "inconclusive" else 0


if __name__ == "__main__":
    raise SystemExit(main())
