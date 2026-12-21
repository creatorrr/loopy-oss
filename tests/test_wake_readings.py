import json
import os
import sys
import wave

import pytest

from tools.diagnostics import loopy_wake_readings as readings


def guide(prompts=None):
    events, messages = [], []
    g = readings.Guide(prompts or [("Hey Loopy", True), ("Hey Ruby", False)], events.append, messages.append)
    return g, events, messages


def test_enter_brackets_readings_in_pcm_and_monotonic_time():
    g, events, _ = guide()
    g.key("", 10)
    assert g.active is None  # Genuine recorded warmup, not fabricated padding.
    g.advance_audio(40000)
    g.key("", 11)
    g.advance_audio(56000)
    g.key("", 12)
    row = g.attempts[0]
    assert row["start"]["received_sample"] == 40000
    assert row["end"]["received_sample"] == 56000
    assert row["start"]["monotonic_seconds"] == 11
    assert row["end"]["monotonic_seconds"] == 12
    assert row["outcome"] == "accepted" and row["contains_target"]
    assert g.index == 1 and g.state == "pause"
    g.advance_audio(96000)
    g.key("", 15)
    g.advance_audio(112000)
    g.key("", 16)
    assert g.state == "tail"
    g.advance_audio(128000)
    assert g.state == "done"
    assert [e["event"] for e in events] == ["reading_start", "reading_end"] * 2


def test_retry_retains_rejected_attempt_and_same_phrase():
    g, _, _ = guide()
    g.advance_audio(40000)
    g.key("", 1)
    g.advance_audio(48000)
    g.key("r", 2)
    assert g.index == 0
    assert g.attempts[0]["outcome"] == "retry"
    g.advance_audio(88000)
    g.key("", 3)
    g.advance_audio(104000)
    g.key("", 4)
    assert [x["outcome"] for x in g.attempts] == ["retry", "accepted"]
    assert g.index == 1


def test_skip_is_not_an_accepted_recording_and_stop_marks_partial():
    g, events, _ = guide()
    g.advance_audio(40000)
    g.key("s", 1)
    assert not g.attempts and g.index == 1
    assert events[-1]["event"] == "skip"
    g.advance_audio(80000)
    g.key("", 2)
    g.advance_audio(84000)
    g.key("q", 3)
    assert g.attempts[0]["outcome"] == "incomplete"
    assert g.state == "stopped"


def test_accidental_double_enter_cannot_accept_zero_audio():
    g, _, _ = guide()
    g.advance_audio(40000)
    g.key("", 1)
    g.key("", 1)
    assert not g.attempts and g.state == "reading"


def read_report(path):
    report = json.loads((path / "report.json").read_text())
    with wave.open(str(path / "audio.wav")) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
        pcm = wav.readframes(wav.getnframes())
    return report, pcm


def test_eof_finalizes_partial_pcm_and_marker_journal(tmp_path):
    read_fd, write_fd = os.pipe()
    out = tmp_path / "capture"
    try:
        status = readings.record(out, [("Hey Loopy", True)], source="synthetic", seconds=10,
            input_fd=read_fd, stop=lambda: False, display=lambda _: None,
            command=[sys.executable, "-c", "import os; os.write(1, b'\\x01\\x02'*1400+b'x')"])
    finally:
        os.close(read_fd)
        os.close(write_fd)
    report, pcm = read_report(out)
    assert status == "failed" and report["reason"] == "source_ended_early"
    assert pcm == b"\x01\x02" * 1400
    assert report["dropped_partial_sample_bytes"] == 1
    assert not report["uploaded"]
    assert (out / "markers.jsonl").read_text()
    for name in ("audio.wav", "report.json", "markers.jsonl"):
        assert (out / name).stat().st_mode & 0o777 == 0o600


def test_hard_limit_never_saves_excess_samples(tmp_path):
    read_fd, write_fd = os.pipe()
    out = tmp_path / "bounded"
    try:
        status = readings.record(out, [("Hey Loopy", True)], source="synthetic", seconds=1,
            input_fd=read_fd, stop=lambda: False, display=lambda _: None,
            command=[sys.executable, "-c", "import os; os.write(1, b'\\0'*200000)"])
    finally:
        os.close(read_fd)
        os.close(write_fd)
    report, pcm = read_report(out)
    assert status == "stopped" and report["reason"] == "duration_limit"
    assert len(pcm) == 32000 and report["audio_seconds"] == 1


def test_signal_style_stop_preserves_empty_recording_and_reaps_child(tmp_path):
    read_fd, write_fd = os.pipe()
    out = tmp_path / "stopped"
    try:
        status = readings.record(out, [("Hey Loopy", True)], source="synthetic", seconds=10,
            input_fd=read_fd, stop=lambda: True, display=lambda _: None,
            command=[sys.executable, "-c", "import time; time.sleep(60)"])
    finally:
        os.close(read_fd)
        os.close(write_fd)
    report, pcm = read_report(out)
    assert status == "stopped" and report["reason"] == "signal"
    assert pcm == b""


def test_existing_output_is_not_overwritten(tmp_path):
    with pytest.raises(FileExistsError):
        readings.record(tmp_path, [("Hey Loopy", True)], source="synthetic", seconds=10,
                        input_fd=0, stop=lambda: True)


def test_declining_confirmation_never_calls_capture(monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "no")

    def forbidden(*args, **kwargs):
        pytest.fail("Capture opened before RECORD confirmation")

    monkeypatch.setattr(readings, "record", forbidden)
    assert readings.main([]) == 0
