import json
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.diagnostics.loopy_wake_mic_trial import HOP, RATE, Trial, capture


class Detector:
    threshold = .5
    identity = {"test": True}

    def __init__(self):
        self.end = 0

    def feed_scores(self, samples):
        self.end += len(samples)
        return [SimpleNamespace(end_sample=self.end, score=.8)]


def read(output):
    report = json.loads((output / "report.json").read_text())
    with wave.open(str(output / "audio.wav")) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, RATE)
        pcm = wav.readframes(wav.getnframes())
    return report, pcm


def test_early_stop_preserves_pcm_timeline_and_tail(tmp_path):
    output = tmp_path / "trial"
    trial = Trial(output, Detector(), "fake", 60)
    pcm = b"\x11\x22" * (HOP * 2 + 23)
    trial.feed(pcm[:80])
    trial.feed(pcm[80:])
    trial.close("stopped", "requested", .2)
    report, saved = read(output)
    assert saved == pcm
    assert report["unscored_tail_samples"] == 23
    assert len(report["hits"]) == 1
    assert [r["end_sample"] for r in report["frames"]] == [HOP, HOP * 2]
    assert (output / "audio.wav").stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        Trial(output, Detector(), "fake", 60)


def test_source_eof_keeps_partial_audio_and_failure_reason(tmp_path):
    output = tmp_path / "trial"
    trial = Trial(output, Detector(), "fake", 3)
    command = [sys.executable, "-c", "import os; os.write(1, b'\\x01\\x02' * 1400 + b'x')"]
    assert capture(trial, command, 3, lambda: False) == "failed"
    report, pcm = read(output)
    assert pcm == b"\x01\x02" * 1400
    assert report["reason"] == "source_ended_early"
    assert report["discarded_partial_sample_bytes"] == 1


def test_scoring_failure_still_finalizes_recording(tmp_path):
    class Broken(Detector):
        def feed_scores(self, samples):
            raise RuntimeError("test failure")

    output = tmp_path / "trial"
    trial = Trial(output, Broken(), "fake", 3)
    command = [sys.executable, "-c", "import os; os.write(1, b'\\0' * 2560)"]
    with pytest.raises(RuntimeError, match="test failure"):
        capture(trial, command, 3, lambda: False)
    report, pcm = read(output)
    assert len(pcm) == 2560
    assert report["status"] == "failed"
    assert report["reason"] == "scoring_failed"


def test_requested_stop_terminates_owned_recorder(tmp_path):
    output = tmp_path / "trial"
    marker = tmp_path / "pid"
    trial = Trial(output, Detector(), "fake", 60)
    command = [sys.executable, "-c",
               "import os,time; from pathlib import Path; "
               "Path(__import__('sys').argv[1]).write_text(str(os.getpid())); time.sleep(60)",
               str(marker)]
    assert capture(trial, command, 60, marker.exists) == "stopped"
    assert not Path('/proc', marker.read_text()).exists()
    assert read(output)[0]["reason"] == "requested"


def test_capture_never_saves_beyond_sample_budget(tmp_path):
    output = tmp_path / "trial"
    trial = Trial(output, Detector(), "fake", 3)
    command = [sys.executable, "-c", "import os; os.write(1, b'\\0' * 200000)"]
    assert capture(trial, command, 3, lambda: False) == "complete"
    report, pcm = read(output)
    assert len(pcm) == 3 * RATE * 2
    assert report["audio_seconds"] == 3
    assert report["reason"] == "duration_reached"
