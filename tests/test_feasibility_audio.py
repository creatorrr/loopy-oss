"""Offline tests for the feasibility kit's audio timing helpers: no microphone, no parec, no robot."""
import io
import json
import sys
import threading
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/feasibility"))
from loopy_feasibility import audio_analysis as aa  # noqa: E402
from loopy_feasibility import capture  # noqa: E402

RATE = 24000


def bursts(spans, *, rate=RATE, total=4.0, freq=700.0, amp=0.3, noise=0.001, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(int(total * rate)) * noise
    t = np.arange(x.size) / rate
    for a, b in spans:
        i, j = int(a * rate), int(b * rate)
        x[i:j] += amp * np.sin(2 * np.pi * freq * t[i:j])
    return x.astype(np.float32)


def write_pcm16(path, x, rate=RATE, channels=1):
    data = (np.clip(x, -1, 1) * 32767).astype("<i2")
    if channels == 2:
        data = np.stack([data, data], axis=1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.tobytes())


def test_load_wav_pcm16_stereo_and_float(tmp_path):
    x = bursts([(0.5, 1.0)], total=1.5)
    write_pcm16(tmp_path / "s.wav", x, channels=2)
    y, rate = aa.load_wav(tmp_path / "s.wav")
    assert rate == RATE and y.dtype == np.float32 and y.ndim == 1 and y.size == x.size
    assert np.max(np.abs(y - x)) < 1e-3
    from scipy.io import wavfile
    wavfile.write(tmp_path / "f.wav", 16000, (x[:16000] * 0.5).astype(np.float32))
    z, rate = aa.load_wav(tmp_path / "f.wav")
    assert rate == 16000 and np.allclose(z, x[:16000] * 0.5, atol=1e-6)


def test_envelope_levels_and_times():
    x = bursts([(1.0, 2.0)], amp=0.5, noise=0.0)
    times, level = aa.envelope_db(x, RATE)
    assert np.allclose(np.diff(times), 0.005)
    loud = level[(times > 1.1) & (times < 1.9)]
    assert np.allclose(loud, 20 * np.log10(0.5 / np.sqrt(2)), atol=0.5)  # sine RMS in dBFS
    assert level[times < 0.9].max() == aa.SILENT_DB


@pytest.mark.parametrize("amp", [0.02, 0.3])
def test_onsets_and_offsets_within_claimed_uncertainty(amp):
    spans = [(0.5, 1.1), (1.8, 2.3), (3.0, 3.6)]
    x = bursts(spans, amp=amp)
    tol = aa.ONSET_UNCERTAINTY_MS / 1000
    found = aa.onsets(x, RATE)
    assert len(found) == 3
    for (a, _), t in zip(spans, found, strict=True):
        assert abs(t - a) <= tol
    ends = aa.offsets(x, RATE)
    assert len(ends) == 3
    for (_, b), t in zip(spans, ends, strict=True):
        assert abs(t - b) <= tol
    assert aa.offsets(x, RATE, after_s=2.0) == ends[1:]
    assert aa.onset_uncertainty_ms(5, 10) == 12.5


def test_short_dip_is_not_a_new_onset_or_offset():
    x = bursts([(0.5, 1.0), (1.05, 1.5)])  # 50 ms gap inside one sound
    assert len(aa.onsets(x, RATE, min_gap_s=0.25)) == 1
    assert len(aa.offsets(x, RATE, hold_s=0.15)) == 1
    assert len(aa.onsets(x, RATE, min_gap_s=0.02)) == 2


def test_sound_running_off_the_end_has_no_offset():
    x = bursts([(1.0, 4.0)], total=4.0)
    assert aa.offsets(x, RATE) == []
    assert len(aa.onsets(x, RATE)) == 1


def test_read_audacity_labels(tmp_path):
    path = tmp_path / "labels.txt"
    path.write_text("1.250000\t1.250000\tinterrupt_onset T01\n"
                    "\\\t100.0\t4000.0\n"
                    "1,500000\t1,900000\trobot_last_audible T01\n"
                    "2.0\t2.0\n\n", encoding="utf-8")
    labels = aa.read_audacity_labels(path)
    assert labels == [(1.25, 1.25, "interrupt_onset T01"), (1.5, 1.9, "robot_last_audible T01"), (2.0, 2.0, "")]
    kinds = {"interrupt_onset", "robot_last_audible"}
    assert aa.split_label("T07:interrupt_onset", kinds) == ("interrupt_onset", "T07")
    assert aa.split_label("robot_last_audible", kinds) == ("robot_last_audible", None)
    path.write_text("2.0\t1.0\tbad\n", encoding="utf-8")
    with pytest.raises(ValueError):
        aa.read_audacity_labels(path)


class FakeProcess:
    """parec stand-in: yields scripted chunks; each read advances a fake clock by the chunk's audio time."""

    def __init__(self, chunks, clock, jitter_ns):
        self.stdout = self
        self.stderr = io.BytesIO(b"")
        self.chunks, self.clock, self.jitter = list(chunks), clock, list(jitter_ns)
        self.done = threading.Event()
        self.terminated = False

    def read1(self, _n):
        if not self.chunks:
            self.done.set()
            return b""
        data = self.chunks.pop(0)
        self.clock.t += len(data) / 2 * 1e9 / RATE
        self.clock.extra = self.jitter.pop(0) if self.jitter else 0
        return data

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass


class FakeClock:
    def __init__(self, t0):
        self.t, self.extra = t0, 0

    def __call__(self):
        return int(self.t + self.extra)


def test_recorder_fits_host_clock_from_injected_stream(tmp_path):
    clock = FakeClock(5_000_000_000)  # 5 s on the host monotonic clock
    samples = 240  # 10 ms chunks
    chunks = [np.full(samples, i, dtype="<i2").tobytes() for i in range(200)]
    jitter = [int(j) for j in np.random.default_rng(3).integers(0, 2_000_000, 200)]  # 0-2 ms scheduling delay
    proc = FakeProcess(chunks, clock, jitter)
    seen = []
    rec = capture.HostClockedRecorder("RDPSource", rate=RATE, latency_ms=10,
                                      spawn=lambda argv: seen.append(argv) or proc, clock_ns=clock)
    rec.start(tmp_path / "capture")
    assert proc.done.wait(5)
    side = rec.stop()
    assert seen[0][:2] == ["parec", "--raw"] and seen[0][-2:] == ["-d", "RDPSource"]
    assert side["samples"] == 200 * samples and side["fit_points"] == 200
    assert abs(side["fit_slope_ms_per_sample"] - 1000 / RATE) < 1e-4
    # the first sample became available one chunk before the first arrival, plus ~1 ms mean jitter
    assert abs(side["first_sample_host_ms"] - (5000 + 1000 / RATE)) < 2.5
    assert side["fit_residual_p95_ms"] < 1.5
    on_disk = json.loads((tmp_path / "capture.json").read_text())
    assert on_disk["samples"] == side["samples"] and on_disk["acoustic_offset_ms"] is None
    y, rate = aa.load_wav(tmp_path / "capture.wav")
    assert rate == RATE and y.size == side["samples"]
    # host mapping round-trips; calibration shifts to acoustic time and enables an uncertainty
    t = capture.sample_to_host_ms(side, 1.0)
    assert abs(capture.host_ms_to_seconds(side, t) - 1.0) < 1e-9
    assert capture.timing_uncertainty_ms(side) is None
    cal = capture.with_calibration(side, 42.0, 5.0, "test")
    assert abs(capture.sample_to_host_ms(cal, 1.0) - (t - 42.0)) < 1e-9
    assert abs(capture.host_ms_to_seconds(cal, t - 42.0) - 1.0) < 1e-9
    assert capture.timing_uncertainty_ms(cal) == pytest.approx(side["fit_residual_p95_ms"] + 5.0)


def test_recorder_keeps_odd_bytes_and_reports_clock_slew(tmp_path):
    clock = FakeClock(0)
    data = np.arange(480, dtype="<i2").tobytes()
    chunks = [data[:301], data[301:]] * 50  # odd split: a byte carries over
    proc = FakeProcess(chunks, clock, [])
    rec = capture.HostClockedRecorder(None, rate=RATE, spawn=lambda argv: proc, clock_ns=lambda: int(clock() * 1.01))
    rec.start(tmp_path / "c")
    assert proc.done.wait(5)
    side = rec.stop()
    assert side["samples"] == 50 * 480
    assert "-d" not in side["command"]
    assert side["slope_ppm_vs_nominal"] == pytest.approx(10000, rel=0.05)
    assert any("ppm" in n for n in side["notes"])


def test_fit_clock_single_point_uses_nominal_rate():
    fit = capture.fit_clock([(239, 1_010_000_000)], RATE)
    assert fit["fit_slope_ms_per_sample"] == 1000 / RATE
    assert fit["first_sample_host_ms"] == pytest.approx(1010 - 239 * 1000 / RATE)


def test_recorder_start_failure_leaves_nothing_open(tmp_path):
    def missing(argv):
        raise RuntimeError("parec not found")
    rec = capture.HostClockedRecorder(spawn=missing)
    with pytest.raises(RuntimeError):
        rec.start(tmp_path / "x")
    with pytest.raises(RuntimeError, match="not started"):
        rec.stop()
    sd = capture.HostClockedRecorder(backend="sounddevice")
    try:
        import sounddevice  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="sounddevice"):
            sd.start(tmp_path / "y")
