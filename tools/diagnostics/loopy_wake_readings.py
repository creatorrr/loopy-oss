"""Keyboard-guided local PCM recording. No model, uploads, or robot connection.

Run from the repo root: .venv/bin/python -m tools.diagnostics.loopy_wake_readings
The microphone opens only after typing RECORD. Enter brackets each reading;
r discards/retries, s skips, q stops. Partial sessions are preserved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import selectors
import signal
import subprocess
import sys
import time
import uuid
import wave
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RATE = 16000
ROUNDS = {
    "pairs": [
        ("Hey Loopy.", True), ("Hey Ruby.", False),
        ("Hey Loopy.", True), ("Hey look here.", False),
        ("Hey Loopy.", True), ("Hey Lucy.", False),
        ("Hey Loopy.", True), ("Loopy.", False),
    ],
    "requests": [
        ("Hey Loopy, what time is it?", True),
        ("Hey Ruby, what time is it?", False),
        ("Hey Loopy, look over here.", True),
        ("Hey, look over here.", False),
        ("Hey Loopy, tell me something.", True),
        ("Could you turn the light on?", False),
    ],
    "ordinary": [
        ("I left my keys on the table beside the window.", False),
        ("Ruby and Lucy are coming over later this evening.", False),
        ("Look here, there is a little blue cup behind the book.", False),
        ("The television is a little loud. Could you turn it down?", False),
    ],
}


def private_open(path, mode):
    stream = path.open(mode)
    os.chmod(path, 0o600)
    return stream


class Guide:
    """PCM-relative operator markers; not acoustic word-boundary annotations."""

    def __init__(self, prompts, emit, display=print):
        self.prompts, self.emit, self.display = prompts, emit, display
        self.index, self.samples = 0, 0
        self.state, self.ready_at = "pause", int(2.5 * RATE)
        self.active, self.attempts = None, []
        self.tail_until = None
        self.display("Recording locally. Keep quiet for the initial 2.5 seconds...")

    def advance_audio(self, samples):
        self.samples = samples
        if self.state == "pause" and samples >= self.ready_at:
            self.state = "ready"
            text, _ = self.prompts[self.index]
            self.display(f'\n[{self.index + 1}/{len(self.prompts)}]  {text}\n'
                         "Enter = begin reading | s = skip | q = stop")
        if self.state == "tail" and samples >= self.tail_until:
            self.state = "done"

    def marker(self, event, now, **extra):
        value = dict(event=event, received_sample=self.samples,
                     pcm_seconds=self.samples / RATE, monotonic_seconds=now, **extra)
        self.emit(value)
        return value

    def finish_active(self, outcome, now):
        if self.active is None:
            return
        self.active.update(end=self.marker("reading_end", now, outcome=outcome,
                                          prompt_index=self.index), outcome=outcome)
        self.attempts.append(self.active)
        self.active = None

    def stop(self, now):
        self.finish_active("incomplete", now)
        self.marker("stop", now)
        self.state = "stopped"

    def key(self, key, now):
        key = key.strip().lower()
        if key == "q":
            self.stop(now)
            return
        if self.state not in {"ready", "reading"}:
            self.display("Please wait for the next prompt.")
            return
        if key not in {"", "r", "s"}:
            self.display("Use Enter, r + Enter, s + Enter, or q + Enter.")
            return
        if self.state == "ready" and key == "":
            text, target = self.prompts[self.index]
            start = self.marker("reading_start", now, prompt_index=self.index,
                                text=text, contains_target=target)
            self.active = dict(prompt_index=self.index, text=text,
                               contains_target=target, start=start)
            self.state = "reading"
            self.display(f'SPEAK: {text}\nEnter = finished | r = discard and retry | s = skip')
            return
        if key == "r":
            self.finish_active("retry", now)
        elif key == "s":
            self.finish_active("skipped", now)
            self.marker("skip", now, prompt_index=self.index)
            self.index += 1
        else:
            if self.samples <= self.active["start"]["received_sample"]:
                self.display("No audio received since the start marker yet; read, then press Enter.")
                return
            self.finish_active("accepted", now)
            self.index += 1
        if self.index == len(self.prompts):
            self.state, self.tail_until = "tail", self.samples + RATE
            self.display("All readings marked. Saving one second of trailing audio...")
        else:
            self.state, self.ready_at = "pause", self.samples + int(2.5 * RATE)
            self.display("Saved. Brief quiet pause before the next prompt...")


def record(output, prompts, *, source, seconds, input_fd, stop,
           command=None, display=print):
    """Capture and keyboard processing share a selector; drain PCM before keys."""
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    raw = private_open(output / "audio.wav", "xb")
    wav = wave.open(raw, "wb")
    wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
    events = private_open(output / "markers.jsonl", "x")

    def emit(value):
        events.write(json.dumps(value) + "\n")
        events.flush()
        os.fsync(events.fileno())

    guide = Guide(prompts, emit, display)
    start = last_audio = time.monotonic()
    process, pending, keyboard, samples = None, b"", b"", 0
    selector = selectors.DefaultSelector()
    status, reason = "failed", "capture_start_failed"
    try:
        process = subprocess.Popen(command or [
            "parec", "--device=" + source, "--raw", "--format=s16le",
            "--rate=16000", "--channels=1", "--latency-msec=80"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        selector.register(process.stdout, selectors.EVENT_READ, "audio")
        selector.register(input_fd, selectors.EVENT_READ, "keyboard")
        guide.marker("recording_started", start)
        while True:
            now = time.monotonic()
            if stop():
                status, reason = "stopped", "signal"
                break
            if samples >= seconds * RATE or now - start >= seconds + 5:
                status, reason = "stopped", "duration_limit"
                break
            if now - last_audio > 3:
                reason = "capture_stalled"
                break
            ready = sorted(selector.select(.1), key=lambda item: item[0].data != "audio")
            for key, _ in ready:
                now = time.monotonic()
                if key.data == "audio":
                    chunk = os.read(process.stdout.fileno(), min(8192, (seconds * RATE - samples) * 2 - len(pending)))
                    if not chunk:
                        reason = "source_ended_early"
                        return status
                    last_audio = now
                    pending += chunk
                    count = len(pending) // 2 * 2
                    wav.writeframesraw(pending[:count])
                    raw.flush()
                    samples += count // 2
                    pending = pending[count:]
                    guide.advance_audio(samples)
                else:
                    chunk = os.read(input_fd, 256)
                    if not chunk:
                        status, reason = "stopped", "keyboard_closed"
                        return status
                    keyboard += chunk
                    if len(keyboard) > 4096:
                        keyboard = b""
                        display("Input too long; use Enter, r, s, or q.")
                    while b"\n" in keyboard:
                        line, keyboard = keyboard.split(b"\n", 1)
                        guide.key(line.decode(errors="replace"), now)
                        if guide.state == "stopped":
                            status, reason = "stopped", "requested"
                            return status
            if guide.state == "done":
                status, reason = "complete", "all_prompts_processed"
                return status
        return status
    except BaseException:
        reason = "capture_exception"
        raise
    finally:
        selector.close()
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2)
            process.stdout.close()
        guide.finish_active("incomplete", time.monotonic())
        wav.close()
        raw.close()
        events.close()
        report = dict(schema=1, status=status, reason=reason, source=source,
                      origin="local_microphone", sample_rate=RATE,
                      num_samples=samples, audio_seconds=samples / RATE,
                      wall_seconds=time.monotonic() - start, limit_seconds=seconds,
                      audio_sha256=hashlib.sha256((output / "audio.wav").read_bytes()).hexdigest(),
                      dropped_partial_sample_bytes=len(pending), prompts=prompts,
                      attempts=guide.attempts, accepted=sum(a["outcome"] == "accepted" for a in guide.attempts),
                      label_source="prompted_text_with_operator_reading_markers_not_transcribed",
                      timestamp_semantics="received PCM offsets and monotonic key times; device buffering and human key timing are uncalibrated",
                      script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      purpose="local_development", uploaded=False, physical_acceptance=False)
        with private_open(output / "report.json", "x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
        display(f"\nRecording stopped. {report['accepted']} accepted readings saved to {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="RDPSource")
    parser.add_argument("--round", choices=ROUNDS, default="pairs")
    parser.add_argument("--seconds", type=int, default=180, help="Hard recording limit (default 180)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = (args.output or ROOT / "wake/local" / f"readings-{stamp}-{uuid.uuid4().hex[:6]}").resolve()
    if not 10 <= args.seconds <= 600 or not args.source or output.exists() or not output.is_relative_to(ROOT / "wake/local"):
        parser.error("Use a fresh directory under wake/local, explicit source and a 10–600 second limit")
    if not sys.stdin.isatty():
        parser.error("Run in your interactive terminal; no piped confirmation")
    print("Local microphone readings — nothing is recording yet.")
    print("Read normally. Enter begins/ends each phrase. r + Enter retries; s skips; q stops.")
    print("Brief quiet pauses are automatic. Ctrl-C saves and stops. No uploads or robot actions.")
    for n, (text, _) in enumerate(ROUNDS[args.round], 1):
        print(f"  {n}. {text}")
    try:
        if input("\nType RECORD and press Enter when ready: ").strip() != "RECORD":
            print("Cancelled; microphone was not opened.")
            return 0
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled; microphone was not opened.")
        return 0
    requested = []
    old = {s: signal.signal(s, lambda *_: requested.append(True))
           for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        status = record(output, ROUNDS[args.round], source=args.source, seconds=args.seconds,
                        input_fd=sys.stdin.fileno(), stop=lambda: bool(requested))
        return int(status == "failed")
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
