"""Host-clocked microphone recording: a PCM16 WAV plus a sidecar mapping samples to host time.

``parec`` (PulseAudio; WSLg's ``RDPSource``, see research/wsl-microphone.md)
writes raw s16le to a pipe. A reader thread stamps every chunk's arrival with
``time.monotonic_ns()``, the clock events.monotonic_ms() uses, and a least
squares line through (index of the chunk's last sample, arrival ms) maps any
sample to host time. The residual says how well that line holds; its slope
against the nominal rate exposes a slewing host clock (reachy_media's
install_steady_clock explains why this WSL host can drift).

Arrival is always later than the sound: chunks wait in the driver, Pulse and,
on WSLg, the RDP audio channel before the pipe delivers them. The fitted time
is therefore when a sample became *available on the host*, not when it reached
the microphone. ``capture_latency_bound_ms`` covers only the buffering this
recorder asked Pulse for; measure the rest with an E00 audible marker and
store it with ``with_calibration`` so ``sample_to_host_ms`` returns acoustic
time. Until then ``timing_uncertainty_ms`` is None.

No PCM leaves this machine: the WAV stays in the run folder. Tests inject a
fake process (``spawn``) and clock; no real parec is needed offline.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import manifest, paths

BACKENDS = ("parec", "sounddevice")
READ_BYTES = 4096


def _with(stem: Path, suffix: str) -> Path:
    """``stem`` + suffix, appended (a dot inside the stem is not an extension; matches e00's stems)."""
    return Path(str(stem) + suffix)


def _popen(argv: list[str]):
    if shutil.which(argv[0]) is None:
        raise RuntimeError(f"{argv[0]} not found; see research/wsl-microphone.md for Pulse capture on WSL")
    return subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


class HostClockedRecorder:
    """Record one mono stream to ``<stem>.wav`` and describe its host clock in ``<stem>.json``."""

    def __init__(self, source: str | None = None, *, rate: int = 24000, latency_ms: float = 10,
                 backend: str = "parec", max_seconds: float = 1800.0,
                 spawn: Callable[[list[str]], object] | None = None,
                 clock_ns: Callable[[], int] = time.monotonic_ns):
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")
        if not 8000 <= rate <= 192000 or not 1 <= latency_ms <= 1000:
            raise ValueError("rate 8000-192000 Hz and latency 1-1000 ms")
        self.source, self.rate, self.latency_ms, self.backend = source, int(rate), latency_ms, backend
        self.max_samples = int(max_seconds * rate)
        self._spawn, self._clock_ns = spawn or _popen, clock_ns
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._arrivals: list[tuple[int, int]] = []  # (index of last sample in chunk, arrival ns)
        self._samples = 0
        self._carry = b""
        self._wav = self._proc = self._thread = self._stream = None
        self._started_ns = self._stopped_ns = None
        self.stem: Path | None = None
        self.error: str | None = None

    def command(self) -> list[str]:
        argv = ["parec", "--raw", "--format=s16le", f"--rate={self.rate}", "--channels=1",
                f"--latency-msec={int(self.latency_ms)}"]
        return argv + (["-d", self.source] if self.source else [])

    def start(self, path_stem: Path) -> None:
        if self._wav is not None:
            raise RuntimeError("recorder already started")
        self.stem = Path(path_stem)
        self.stem.parent.mkdir(parents=True, exist_ok=True)
        self._wav = wave.open(str(_with(self.stem, ".wav")), "wb")
        self._wav.setnchannels(1)
        self._wav.setsampwidth(2)
        self._wav.setframerate(self.rate)
        self._started_ns = self._clock_ns()
        try:
            if self.backend == "parec":
                self._proc = self._spawn(self.command())
            else:
                self._open_sounddevice()
        except Exception:
            self._wav.close()
            self._wav = None
            raise
        if self._proc is not None:
            self._thread = threading.Thread(target=self._read_pipe, name="host-clocked-capture", daemon=True)
            self._thread.start()

    def _open_sounddevice(self) -> None:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError("sounddevice is not installed; use the parec backend") from exc

        def callback(indata, _frames, _time, _status):
            self._on_chunk(bytes(indata), self._clock_ns())
        self._stream = sd.RawInputStream(samplerate=self.rate, channels=1, dtype="int16", device=self.source,
                                         latency=self.latency_ms / 1000, callback=callback)
        self._stream.start()

    def _on_chunk(self, data: bytes, arrival_ns: int) -> None:
        with self._lock:
            if self._wav is None or self._samples >= self.max_samples:
                return
            data = self._carry + data
            usable = len(data) // 2 * 2
            self._carry = data[usable:]
            n = min(usable // 2, self.max_samples - self._samples)
            if n <= 0:
                return
            self._wav.writeframes(data[:n * 2])
            self._samples += n
            self._arrivals.append((self._samples - 1, arrival_ns))
            if self._samples >= self.max_samples:
                self._stop.set()

    def _read_pipe(self) -> None:
        stream = self._proc.stdout
        read = stream.read1 if hasattr(stream, "read1") else stream.read
        try:
            while not self._stop.is_set():
                data = read(READ_BYTES)
                arrival = self._clock_ns()  # the chunk's last sample is available now
                if not data:
                    break
                self._on_chunk(data, arrival)
        except (OSError, ValueError) as exc:
            if not self._stop.is_set():
                self.error = f"{type(exc).__name__}: {exc}"

    @property
    def samples(self) -> int:
        return self._samples

    def stop(self) -> dict:
        """Stop, close the WAV and write the sidecar. Returns the sidecar dict."""
        if self._wav is None:
            raise RuntimeError("recorder was not started")
        self._stop.set()
        self._stopped_ns = self._clock_ns()
        notes = []
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except (OSError, subprocess.SubprocessError):
                self._proc.kill()
                try:
                    self._proc.wait(timeout=2)
                except (OSError, subprocess.SubprocessError):
                    notes.append("capture process did not exit after kill")
            if self._thread is not None:
                self._thread.join(timeout=3)
            stderr = getattr(self._proc, "stderr", None)
            if stderr is not None:
                try:
                    text = stderr.read().decode("utf-8", "replace").strip()
                except (OSError, ValueError):
                    text = ""
                if text:
                    notes.append(f"parec stderr: {text[:300]}")
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
        with self._lock:
            self._wav.close()
            self._wav = None
        if self.error:
            notes.append(f"capture error: {self.error}")
        sidecar = self.sidecar(notes)
        _with(self.stem, ".json").write_text(json.dumps(sidecar, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
        return sidecar

    def sidecar(self, notes: list[str] | None = None) -> dict:
        fit = fit_clock(self._arrivals, self.rate)
        notes = list(notes or [])
        notes.append("host times are sample availability on the host (after Pulse/driver/RDP buffering), "
                     "not acoustic arrival; apply an E00 marker calibration (with_calibration) for acoustic time")
        if fit["slope_ppm_vs_nominal"] is not None and abs(fit["slope_ppm_vs_nominal"]) > 1000:
            notes.append(f"host monotonic vs audio clock differ by {fit['slope_ppm_vs_nominal']:.0f} ppm: "
                         "host clock slewing or device rate off; keep recordings short or calibrate at both ends")
        if self._samples == 0:
            notes.append("no samples captured")
        wav = _with(self.stem, ".wav")
        return {
            "rate": self.rate, "backend": self.backend, "source": self.source, "latency_ms": self.latency_ms,
            "samples": self._samples, "seconds": round(self._samples / self.rate, 3),
            "clock_id": "host_monotonic", "wav": wav.name,
            "wav_sha256": manifest.sha256_file(wav) if wav.exists() else None,
            "command": self.command() if self.backend == "parec" else None,
            "started_host_ms": None if self._started_ns is None else self._started_ns / 1e6,
            "stopped_host_ms": None if self._stopped_ns is None else self._stopped_ns / 1e6,
            **fit,
            "capture_latency_bound_ms": None if fit["fit_residual_p95_ms"] is None
            else round(self.latency_ms + fit["fit_residual_p95_ms"], 3),
            "acoustic_offset_ms": None, "acoustic_offset_uncertainty_ms": None, "calibration_source": None,
            "notes": notes,
        }


def fit_clock(arrivals: list[tuple[int, int]], rate: int) -> dict:
    """Least squares host_ms = first_sample_host_ms + slope * sample_index over chunk arrivals."""
    nominal = 1000.0 / rate
    if not arrivals:
        return {"first_sample_host_ms": None, "fit_slope_ms_per_sample": None, "fit_residual_p95_ms": None,
                "fit_residual_min_ms": None, "fit_points": 0, "slope_ppm_vs_nominal": None}
    idx = np.array([a[0] for a in arrivals], dtype=np.float64)
    t = np.array([a[1] for a in arrivals], dtype=np.float64) / 1e6
    i0, t0 = idx.mean(), t.mean()
    di, dt = idx - i0, t - t0
    slope = float(np.dot(di, dt) / np.dot(di, di)) if len(arrivals) >= 2 and np.dot(di, di) > 0 else nominal
    intercept = t0 - slope * i0
    resid = t - (intercept + slope * idx)
    return {"first_sample_host_ms": round(float(intercept), 4), "fit_slope_ms_per_sample": slope,
            "fit_residual_p95_ms": round(float(np.percentile(np.abs(resid), 95)), 4),
            "fit_residual_min_ms": round(float(resid.min()), 4), "fit_points": len(arrivals),
            "slope_ppm_vs_nominal": round((slope / nominal - 1) * 1e6, 1)}


def sample_to_host_ms(sidecar: dict, seconds_into_file: float) -> float:
    """Host monotonic ms of a position in the WAV (acoustic time once calibrated)."""
    index = seconds_into_file * sidecar["rate"]
    return (sidecar["first_sample_host_ms"] + sidecar["fit_slope_ms_per_sample"] * index
            - (sidecar.get("acoustic_offset_ms") or 0.0))


def host_ms_to_seconds(sidecar: dict, host_ms: float) -> float:
    """Inverse of sample_to_host_ms: seconds into the WAV for a host monotonic time."""
    index = (host_ms + (sidecar.get("acoustic_offset_ms") or 0.0) - sidecar["first_sample_host_ms"]) \
        / sidecar["fit_slope_ms_per_sample"]
    return index / sidecar["rate"]


def with_calibration(sidecar: dict, offset_ms: float, uncertainty_ms: float, source: str) -> dict:
    """A copy whose host times are acoustic: availability minus a measured capture offset."""
    return {**sidecar, "acoustic_offset_ms": float(offset_ms), "acoustic_offset_uncertainty_ms": float(uncertainty_ms),
            "calibration_source": source}


def timing_uncertainty_ms(sidecar: dict) -> float | None:
    """Fit residual plus calibration uncertainty; None until an acoustic calibration exists."""
    if sidecar.get("acoustic_offset_uncertainty_ms") is None or sidecar.get("fit_residual_p95_ms") is None:
        return None
    return float(sidecar["fit_residual_p95_ms"]) + float(sidecar["acoustic_offset_uncertainty_ms"])


def read_sidecar(path: Path) -> dict:
    """Sidecar for a recording given as ``x.wav``, ``x.json`` or the stem ``x``."""
    path = Path(path)
    side = path.with_suffix(".json") if path.suffix in (".wav", ".json") else _with(path, ".json")
    return json.loads(side.read_text(encoding="utf-8"))


# -- attended `record` step shared by E04/E06 -------------------------------------------------------------

def add_record_step(steps, experiment: str) -> None:
    s = steps.add_parser("record", help="ATTENDED: host-clocked mic capture (prints the plan unless --apply)")
    s.add_argument("--apply", action="store_true", help="actually open the microphone and record")
    s.add_argument("--source", default="RDPSource", help="Pulse source (default RDPSource on WSLg); '' = default")
    s.add_argument("--backend", choices=BACKENDS, default="parec")
    s.add_argument("--rate", type=int, default=24000)
    s.add_argument("--latency-ms", type=float, default=10)
    s.add_argument("--seconds", type=float, default=0, help="stop after N seconds (0 = until Ctrl-C)")
    s.add_argument("--label", default="record")
    s.add_argument("--runs-root", type=Path, default=None)
    s.set_defaults(func=lambda args: cmd_record(args, experiment))


def cmd_record(args, experiment: str) -> int:
    recorder = HostClockedRecorder(args.source or None, rate=args.rate, latency_ms=args.latency_ms,
                                   backend=args.backend)
    if not args.apply:
        print(f"[plan] {experiment} record (ATTENDED; nothing opened). With --apply this would run:\n"
              f"  {' '.join(recorder.command()) if args.backend == 'parec' else 'sounddevice RawInputStream'}\n"
              f"  into {(args.runs_root or paths.RUNS)}/<stamp>-{experiment}-{args.label}/capture.wav + capture.json\n"
              "  Check `pactl info` (Default Source), place the mic by the robot speaker, keep gain fixed.")
        return 0
    out = paths.run_dir(experiment, args.label, args.runs_root)
    run_id = out.name
    man = out / "manifest.json"
    manifest.write(man, manifest.build(experiment, run_id, attended=True, modality="audio capture",
                                       input_data_scope="local microphone WAV kept in this run folder only"))
    recorder.start(out / "capture")
    print(f"recording {out / 'capture.wav'} (Ctrl-C to stop)", flush=True)
    try:
        deadline = time.monotonic() + args.seconds if args.seconds > 0 else None
        while deadline is None or time.monotonic() < deadline:
            time.sleep(0.2)
            if recorder.error:
                break
    except KeyboardInterrupt:
        pass
    side = recorder.stop()
    status = "COMPLETED" if side["samples"] and not recorder.error else "FAILED"
    manifest.finish(man, status, evidence_paths=["capture.wav", "capture.json"],
                    hashes={"capture.wav": side["wav_sha256"]}, notes=side["notes"],
                    execution_minutes=round(side["seconds"] / 60, 2))
    print(json.dumps({k: side[k] for k in ("samples", "seconds", "fit_residual_p95_ms", "slope_ppm_vs_nominal")}))
    return 0 if status == "COMPLETED" else 1
