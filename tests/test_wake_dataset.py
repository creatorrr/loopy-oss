"""Local dataset provenance, annotated events, and held-out separation."""
import json
import subprocess
import sys
import wave
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from tools.calibration.loopy_wake_dataset import (
    annotate,
    annotation_template,
    freeze_dataset,
    load_frozen,
    main,
    plan_recordings,
    read_json,
    wav_facts,
    write_new,
)


def wav(path, seed=1, rate=16000, channels=1):
    rng = np.random.default_rng(seed)
    pcm = rng.integers(-500, 500, 64000 * channels, dtype=np.int16).tobytes()
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(channels)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(pcm)
    return path


def clip(path, split="calibration", **updates):
    value = {"clip_id": f"{split}-1", "path": str(path), "speaker_id": "person-a",
             "session_id": f"{split}-session", "source_id": f"{split}-recording",
             "split": split, "kind": "positive", "origin": "robot_microphone",
             "scenario": "steady_state", "events": [{"start_sample": 40000, "end_sample": 60000}]}
    value.update(updates)
    return value


def catalog(path, clips):
    write_new(path, {"schema_version": 1, "sample_rate": 16000, "dataset_id": "room-v1",
                     "frozen": False, "clips": clips})
    return path


def frozen_calibration(tmp_path):
    raw = wav(tmp_path / "calibration.wav")
    source = catalog(tmp_path / "calibration.json", [clip(raw)])
    return freeze_dataset(source, "calibration", tmp_path / "calibration-v1")


def test_plan_balances_conditions_and_separates_sessions_without_claiming_recordings():
    plan = plan_recordings(["person-a", "volunteer-b"])
    assert plan == plan_recordings(["person-a", "volunteer-b"])
    assert plan != plan_recordings(["person-a", "volunteer-b"], 3)
    for split, count in (("calibration", 60), ("test", 120)):
        prompts = [p for p in plan["prompts"] if p["split"] == split]
        assert len(prompts) == count
        conditions = Counter(tuple(p["conditions"].values()) for p in prompts)
        assert len(conditions) == 12 and set(conditions.values()) == {count // 12}
        assert all(p["lead_in_seconds"] >= 2 for p in prompts)
    sessions = [{p["session_id"] for p in plan["prompts"] if p["split"] == split}
                for split in ("calibration", "test")]
    assert not sessions[0] & sessions[1]
    assert "recordings" not in plan


def test_frozen_copy_survives_source_edit_and_refuses_overwrite(tmp_path):
    manifest_path = frozen_calibration(tmp_path)
    before = load_frozen(manifest_path)
    wav(tmp_path / "calibration.wav", seed=5)
    assert load_frozen(manifest_path) == before
    with pytest.raises(ValueError, match="Output exists"):
        freeze_dataset(tmp_path / "calibration.json", "calibration", manifest_path.parent)
    manifest_path.chmod(0o644)
    value = read_json(manifest_path)
    value["clips"][0]["speaker_id"] = "changed"
    manifest_path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="changed frozen"):
        load_frozen(manifest_path)


@pytest.mark.parametrize("overlap", ["source_id", "session_id", "pcm"])
def test_test_freeze_rejects_leakage_including_new_wav_header(tmp_path, overlap):
    calibration = frozen_calibration(tmp_path)
    raw = wav(tmp_path / "test.wav", seed=1 if overlap == "pcm" else 2)
    if overlap == "pcm":
        with raw.open("ab") as stream:
            stream.write(b"another WAV container")
    updates = {overlap: f"calibration-{'recording' if overlap == 'source_id' else 'session'}"}
    test = clip(raw, "test", **(updates if overlap != "pcm" else {}))
    source = catalog(tmp_path / "test.json", [test])
    with pytest.raises(ValueError, match="overlapping"):
        freeze_dataset(source, "test", tmp_path / "test-v1", [calibration])
    assert not (tmp_path / "test-v1").exists()


def test_fresh_same_person_is_valid_but_test_requires_frozen_calibration(tmp_path):
    calibration = frozen_calibration(tmp_path)
    source = catalog(tmp_path / "test.json", [clip(wav(tmp_path / "test.wav", seed=2), "test")])
    with pytest.raises(ValueError, match="requires --against"):
        freeze_dataset(source, "test", tmp_path / "test-v1")
    result = load_frozen(freeze_dataset(source, "test", tmp_path / "test-v1", [calibration]))
    assert result["clips"][0]["speaker_id"] == "person-a"
    assert result["disjoint_from"] == [load_frozen(calibration)["manifest_sha256"]]


@pytest.mark.parametrize("updates", [
    {"events": []},
    {"events": [{"start_sample": 100, "end_sample": 10000}]},
    {"events": [{"start_sample": 40000, "end_sample": 70000}]},
    {"kind": "negative"},
    {"origin": "inferred_from_filename"},
])
def test_annotations_reject_missing_early_outside_and_wrong_class(tmp_path, updates):
    source = catalog(tmp_path / "input.json", [clip(wav(tmp_path / "clip.wav"), **updates)])
    with pytest.raises(ValueError):
        freeze_dataset(source, "calibration", tmp_path / "dataset")
    assert not (tmp_path / "dataset").exists()


def test_cold_start_is_explicit_and_separate(tmp_path):
    source = catalog(tmp_path / "input.json", [clip(wav(tmp_path / "clip.wav"), scenario="cold_start",
                     events=[{"start_sample": 100, "end_sample": 10000}])])
    result = load_frozen(freeze_dataset(source, "calibration", tmp_path / "dataset"))
    assert result["clips"][0]["scenario"] == "cold_start"


@pytest.mark.parametrize("rate,channels", [(24000, 1), (16000, 2)])
def test_import_rejects_audio_shape_instead_of_silently_resampling(tmp_path, rate, channels):
    with pytest.raises(ValueError, match="PCM16 mono"):
        wav_facts(wav(tmp_path / "clip.wav", rate=rate, channels=channels))


def test_mutable_annotation_then_frozen_annotation_refused(tmp_path):
    plan = plan_recordings(["person-a"])
    value = annotation_template(plan, tmp_path, "room-v1", "robot_microphone")
    wav(tmp_path / "calibration-001.wav")
    write_new(tmp_path / "catalog.json", value)
    events = [{"start_sample": 40000, "end_sample": 60000}]
    reserved = tmp_path / "catalog.json.tmp"
    reserved.write_text("owned by another writer")
    annotate(tmp_path / "catalog.json", "calibration-001", events)
    assert reserved.read_text() == "owned by another writer"
    assert not list(tmp_path.glob(".catalog.json.*.tmp"))
    assert read_json(tmp_path / "catalog.json")["clips"][0]["events"] == events
    frozen = frozen_calibration(tmp_path)
    with pytest.raises(ValueError, match="unfrozen"):
        annotate(frozen, "calibration-1", events)


def test_explicit_stdin_capture_bounded_and_short_input_leaves_no_wav(tmp_path):
    script = Path(__file__).resolve().parents[1] / "tools/calibration/loopy_wake_dataset.py"
    command = [sys.executable, str(script), "record-stdin", "--seconds", "0.1", "--output"]
    enough = subprocess.run([*command, str(tmp_path / "capture.wav")], input=b"\x01\x00" * 2000,
                            capture_output=True, timeout=3)
    assert enough.returncode == 0
    assert wav_facts(tmp_path / "capture.wav")["num_samples"] == 1600
    short = subprocess.run([*command, str(tmp_path / "short.wav")], input=b"\x01\x00",
                           capture_output=True, timeout=3)
    assert short.returncode != 0 and not (tmp_path / "short.wav").exists()


def test_offline_plan_cli_and_duplicate_json_keys(tmp_path):
    assert main(["plan", "--speakers", "person-a", "--output", str(tmp_path / "plan.json")]) == 0
    assert len(read_json(tmp_path / "plan.json")["prompts"]) == 180
    (tmp_path / "bad.json").write_text('{"frozen":true,"frozen":false}')
    with pytest.raises(ValueError, match="Duplicate JSON"):
        read_json(tmp_path / "bad.json")


def negative_provenance(*, start=0, end=64000, audited=True, original="recording-original"):
    return {"kind": "source_excerpt", "original_source_id": original,
            "start_sample": start, "end_sample": end, "sample_rate": 16000,
            "audited": audited, "auditor_id": "reviewer", "audit_note": "Original unassembled source inspected."}


def test_negative_provenance_is_required_and_audited_explicitly(tmp_path):
    from tools.calibration.loopy_wake_dataset import negative_source_status

    negative = clip(wav(tmp_path / "room.wav"), kind="negative", events=[])
    source = catalog(tmp_path / "room.json", [negative])
    with pytest.raises(ValueError, match="source_provenance"):
        freeze_dataset(source, "calibration", tmp_path / "dataset")
    negative.update(num_samples=64000, source_provenance=negative_provenance())
    assert negative_source_status(negative)["eligible"]
    negative["source_provenance"]["audited"] = False
    assert negative_source_status(negative)["reason"] == "original_source_not_audited"
    negative["source_provenance"]["end_sample"] = 32000
    assert negative_source_status(negative)["reason"] == "original_source_duration_mismatch"
    negative["source_provenance"]["kind"] = "assembled_loop"
    assert not negative_source_status(negative)["eligible"]


def test_original_negative_intervals_cannot_overlap_or_cross_splits():
    from tools.calibration.loopy_wake_dataset import validate_negative_intervals

    first = {"kind": "negative", "num_samples": 64000, "source_provenance": negative_provenance()}
    second = {"kind": "negative", "num_samples": 64000,
              "source_provenance": negative_provenance(start=64000, end=128000)}
    validate_negative_intervals([first, second])
    with pytest.raises(ValueError, match="crosses"):
        validate_negative_intervals([second], against=[first])
    second["source_provenance"].update(start_sample=60000, end_sample=124000)
    with pytest.raises(ValueError, match="Overlapping"):
        validate_negative_intervals([first, second])


def test_exact_window_repetition_is_diagnostic_not_silence_or_music_rejection(tmp_path):
    from tools.calibration.loopy_wake_dataset import negative_repeat_diagnostic

    path = tmp_path / "repetition.wav"
    tone = (np.sin(np.arange(16000) * .03) * 100).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(tone * 4)
    diagnostic = negative_repeat_diagnostic(path)
    assert diagnostic["windows"] == 4 and diagnostic["duplicate_windows"] == 3
    negative = clip(path, kind="negative", events=[], source_provenance=negative_provenance(audited=False))
    source = catalog(tmp_path / "room.json", [negative])
    result = load_frozen(freeze_dataset(source, "calibration", tmp_path / "dataset"))
    assert not result["clips"][0]["source_eligibility"]["eligible"]
    assert result["clips"][0]["repeat_window_diagnostic"]["duplicate_windows"] == 3
