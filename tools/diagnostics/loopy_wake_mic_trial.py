"""Bounded, deliberate Pulse microphone trial; saves local WAV and score timeline.

Invoke only with participants present and consenting. No uploads or robot calls.
Output must be a fresh directory under ignored wake/local/. SIGINT/SIGTERM keep
the captured audio and mark the trial stopped, rather than losing the evidence.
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
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RATE, HOP = 16000, 1280


class Trial:
    """Preserve exact input PCM independently of whether detector scoring fails."""

    def __init__(self, output, detector, source, seconds):
        self.output, self.detector = output, detector
        output.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.raw = (output / "audio.wav").open("xb")
        os.chmod(output / "audio.wav", 0o600)
        self.wav = wave.open(self.raw, "wb")
        self.wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        self.buffer = b""
        self.samples = 0
        self.frames, self.hits = [], []
        self.next_hit = 0
        self.report = {
            "source": source, "origin": "local_microphone", "limit_seconds": seconds,
            "threshold": detector.threshold, "inference": detector.identity,
            "audio_saved": True, "audio_path": "audio.wav", "uploaded": False,
            "diagnostic_only": True, "physical_acceptance": False,
            "policy": "continuous scores; 2s hit debounce without reset; not WakeService",
            "phrase_annotations": "absent; annotate audio before assigning utterance labels",
        }

    def feed(self, pcm):
        if len(pcm) % 2:
            raise ValueError("PCM must contain complete int16 samples")
        self.wav.writeframesraw(pcm)
        self.samples += len(pcm) // 2
        self.buffer += pcm
        while len(self.buffer) >= HOP * 2:
            chunk, self.buffer = self.buffer[:HOP * 2], self.buffer[HOP * 2:]
            samples = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768
            for frame in self.detector.feed_scores(samples):
                row = {"end_sample": frame.end_sample, "score": frame.score,
                       "rms": float(np.sqrt(np.mean(samples * samples))),
                       "peak": float(np.max(np.abs(samples)))}
                self.frames.append(row)
                if (frame.score is not None and frame.score >= self.detector.threshold
                        and frame.end_sample >= self.next_hit):
                    self.hits.append(row)
                    self.next_hit = frame.end_sample + 2 * RATE
                    print(json.dumps({"event": "wake_detected", **row}), flush=True)

    def close(self, status, reason, elapsed):
        self.wav.close()
        self.raw.close()
        self.report.update(status=status, reason=reason, wall_seconds=elapsed,
                           num_samples=self.samples, audio_seconds=self.samples / RATE,
                           unscored_tail_samples=len(self.buffer) // 2,
                           frames=self.frames, hits=self.hits,
                           audio_sha256=hashlib.sha256(
                               (self.output / "audio.wav").read_bytes()).hexdigest())
        with (self.output / "report.json").open("x") as out:
            os.chmod(self.output / "report.json", 0o600)
            json.dump(self.report, out, indent=2, allow_nan=False)
            out.write("\n")


def capture(trial, command, seconds, stop):
    """Own only this recorder child. Fail stalled input; finalize on every exit."""
    started = last = time.monotonic()
    status, reason = "failed", "capture_start_failed"
    process = None
    selector = selectors.DefaultSelector()
    pending = b""
    target = seconds * RATE * 2
    received = 0
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, bufsize=0)
        selector.register(process.stdout, selectors.EVENT_READ)
        print(json.dumps({"event": "recording", "seconds": seconds,
                          "instruction": "Wait 2.5 seconds, then speak; recording audio locally."}),
              flush=True)
        while received < target:
            now = time.monotonic()
            if stop():
                status, reason = "stopped", "requested"
                break
            if now - last > 3 or now - started > seconds + 5:
                reason = "capture_stalled_or_deadline"
                break
            if not selector.select(.1):
                continue
            raw = os.read(process.stdout.fileno(), min(8192, target - received))
            if not raw:
                reason = "source_ended_early"
                break
            last = now
            received += len(raw)
            pending += raw
            even = len(pending) // 2 * 2
            chunk, pending = pending[:even], pending[even:]
            reason = "scoring_failed"
            trial.feed(chunk)
        else:
            status, reason = "complete", "duration_reached"
        return status
    finally:
        selector.close()
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
            process.stdout.close()
        trial.report["discarded_partial_sample_bytes"] = len(pending)
        trial.close(status, reason, time.monotonic() - started)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source", required=True, help="Explicit Pulse source, e.g. RDPSource")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=60)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if (not 3 <= args.seconds <= 120 or not args.source
            or not output.is_relative_to(ROOT / "wake/local") or output.exists()):
        parser.error("Use 3–120 seconds, explicit source, and a fresh directory under wake/local")
    sys.path.insert(0, str(ROOT / "src"))
    from loopy.behavior.wake import LivekitDetector

    detector = LivekitDetector(args.model, args.manifest, evaluation=True)
    trial = Trial(output, detector, args.source, args.seconds)
    trial.report.update(model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest())
    requested = []
    old = {s: signal.signal(s, lambda *_: requested.append(True))
           for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        status = capture(trial, ["parec", "--device=" + args.source, "--raw",
                                "--format=s16le", "--rate=16000", "--channels=1",
                                "--latency-msec=80"], args.seconds, lambda: bool(requested))
        print(json.dumps({"status": status, "output": str(output)}), flush=True)
        return 1 if status == "failed" else 0
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
