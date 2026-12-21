"""Wake evidence contracts; no model download, provider or robot needed."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.behavior.wake import (
    HOP,
    READY_SAMPLES,
    SAMPLE_RATE,
    LivekitDetector,
    ScoreFrame,
    validate_manifest,
)
from tests.test_wake import manifest_files
from tools.diagnostics import loopy_wake_assets as assets


def stub_detector():
    """The real streaming adapter with tiny deterministic frontend sessions."""
    detector = LivekitDetector.__new__(LivekitDetector)
    class Classifier:
        def run(self, _outputs, inputs):
            assert inputs["input"].shape == (1, 16, 96)
            return [np.array([[.75]], np.float32)]
    detector.model = SimpleNamespace(
        _mel_frontend=lambda raw: np.full((76, 32), np.mean(raw), np.float32),
        _speech_embedding=lambda mel: np.full((1, 96), np.mean(mel), np.float32),
        _classifiers={"hey_loopy": (Classifier(), "input")},
        predict=lambda raw: {"hey_loopy": .75},
    )
    detector.threshold = .65
    detector.reset()
    return detector


def test_production_adapter_exposes_real_two_second_warmup_and_chunk_independent_scores():
    detector = stub_detector()
    first = detector.feed_scores(np.zeros(READY_SAMPLES - HOP, np.float32))
    assert len(first) == 24 and all(frame.score is None for frame in first)
    assert not detector.ready and detector.warmup_remaining_samples == HOP
    assert detector.feed_scores(np.zeros(HOP)) == (ScoreFrame(32000, .75),)
    assert detector.ready and detector.warmup_remaining_samples == 0
    detector.reset()
    assert not detector.ready
    split = []
    samples = np.zeros(4 * SAMPLE_RATE, np.float32)
    for start in range(0, len(samples), 317):
        split.extend(detector.feed_scores(samples[start:start + 317]))
    detector.reset()
    assert tuple(split) == detector.feed_scores(samples)
    assert detector.feed(np.zeros(HOP)) == .75  # Runtime interface remains compatible.


def test_parity_exercises_production_scoring_not_a_second_implementation():
    report = assets.production_parity(stub_detector(), np.zeros(4 * SAMPLE_RATE, np.float32))
    assert report["passed"] and report["compared_hops"] == 26
    assert report["maximum_score_difference"] == 0


def test_production_scores_complete_causal_context_when_loud_speech_changes_mel_floor():
    detector = stub_detector()
    seen = []
    def predict(samples):
        assert len(samples) == READY_SAMPLES
        seen.append(samples.copy())
        # A deterministic context-sensitive frontend analogue. A shorter
        # cached embedding window cannot reproduce the complete-window floor.
        return {"hey_loopy": float(np.maximum(np.abs(samples), np.max(np.abs(samples)) / 100).mean())}
    detector.model.predict = predict
    samples = np.zeros(6 * SAMPLE_RATE, np.float32)
    samples[40000:48000] = .8
    actual = []
    for start in range(0, len(samples), 317):
        actual.extend(detector.feed_scores(samples[start:start + 317]))
    scores = [frame for frame in actual if frame.score is not None]
    assert len(seen) == len(scores)
    for frame, window in zip(scores, seen, strict=True):
        expected_window = samples[frame.end_sample - READY_SAMPLES:frame.end_sample]
        np.testing.assert_array_equal(window, expected_window)
        expected = float(np.maximum(np.abs(expected_window), np.max(np.abs(expected_window)) / 100).mean())
        assert frame.score == expected


def test_021_manifest_selects_whole_optimal_trio_and_preserves_fixed_comparison(tmp_path, monkeypatch):
    model, manifest, _ = manifest_files(tmp_path)
    upstream = {"threshold": .5, "recall": .99, "fpph": 12.,
                "optimal_threshold": .71, "optimal_recall": .87, "optimal_fpph": .09}
    evaluation = tmp_path / "eval.json"
    evaluation.write_text(json.dumps(upstream))
    monkeypatch.setattr(assets, "inference_identity", lambda: {"packages": {"livekit-wakeword": "0.2.1"}})
    prepared = assets.prepare_manifest(model, evaluation)
    assert prepared["threshold"] == .71 and prepared["recall"] == .87 and prepared["fpph"] == .09
    assert prepared["selection"]["fixed_comparison"]["fpph"] == 12.
    assert prepared["stage"] == "candidate" and prepared["physical_acceptance"] is False
    manifest.write_text(json.dumps(prepared))
    assert validate_manifest(model, manifest, candidate=True)["runtime_minimums_met"]
    with pytest.raises(ValueError, match="--wake-trial"):
        validate_manifest(model, manifest)
    del upstream["optimal_recall"]
    with pytest.raises(ValueError, match="complete optimal"):
        assets.selected_metrics(upstream)
    assert assets.selected_metrics(upstream, fixed=True)[0]["fpph"] == 12.


def test_unready_candidate_can_be_measured_but_not_armed(tmp_path):
    model, manifest, data = manifest_files(tmp_path)
    data.update(recall=.4, fpph=8.)
    manifest.write_text(json.dumps(data))
    assert validate_manifest(model, manifest, candidate=True)["recall"] == .4
    with pytest.raises(ValueError, match="recall"):
        validate_manifest(model, manifest)


def test_event_matching_rejects_early_false_hit_counts_late_and_duplicates():
    events = [{"start_sample": 40000, "end_sample": 48000},
              {"start_sample": 96000, "end_sample": 104000}]
    matches = assets.match_events(events, [
        {"sample": 35000, "score": .8},  # Background false hit cannot count as recall.
        {"sample": 51000, "score": .8},
        {"sample": 120000, "score": .8},
    ])
    assert [event["outcome"] for event in matches["events"]] == ["early", "late"]
    assert matches["events"][0]["duplicate_hits"] == 1
    assert matches["latencies_ms"] == [1000.]


def test_latency_boundary_and_poisson_exposure_guard():
    event = [{"start_sample": 32000, "end_sample": 40000}]
    assert assets.match_events(event, [{"sample": 48000, "score": .8}])["events"][0]["outcome"] == "timely"
    assert assets.match_events(event, [{"sample": 48001, "score": .8}])["events"][0]["outcome"] == "late"
    assert assets.poisson_upper95(0, 6) == pytest.approx(.4992887)
    assert assets.poisson_upper95(1, 12) == pytest.approx(.395322, rel=1e-5)
    assert assets.poisson_upper95(2, 12) > .5
    assert assets.poisson_upper95(0, 1) > .5  # Zero false wakes in a short clip proves little.
    low, high = assets.wilson_interval(108, 120)
    assert low < .9 < high


def test_evaluator_reads_frozen_recording_schema_and_rejects_audio_tampering(tmp_path):
    from tests.test_wake_dataset import frozen_calibration
    path = frozen_calibration(tmp_path)
    dataset = assets.load_dataset(path)
    assert dataset["clips"][0]["origin"] == "robot_microphone"
    audio_path = path.parent / dataset["clips"][0]["path"]
    audio_path.chmod(0o644)
    content = bytearray(audio_path.read_bytes())
    content[-1] ^= 1
    audio_path.write_bytes(content)
    with pytest.raises(ValueError, match="digest"):
        assets.load_dataset(path)


def test_streaming_replay_reports_blind_time_instead_of_padding_short_clips(tmp_path):
    from tests.test_wake_dataset import wav
    path = wav(tmp_path / "room.wav")
    detector = stub_detector()
    detector.threshold = .99
    result = assets.score_stream(detector, path)
    assert result["num_samples"] == 64000
    assert result["scored_samples"] == 26 * HOP
    assert not result["detections"]


def fake_frozen_dataset(count=120, origin="robot_microphone", split="test"):
    clips = []
    for index in range(count):
        clips.append({"path": f"{index}.wav", "sha256": f"hash-{index}", "pcm_sha256": f"pcm-{index}",
                      "source_id": f"source-{index}", "session_id": "fresh-session", "speaker_id": "user",
                      "kind": "positive", "origin": origin, "split": split,
                      "events": [{"start_sample": 40000, "end_sample": 48000}]})
    clips.append({"path": "negative.wav", "sha256": "negative", "pcm_sha256": "negative-pcm",
                  "source_id": "fresh-negative", "session_id": "fresh-negative-session", "speaker_id": "mixed",
                  "kind": "negative", "origin": "playback", "split": split, "events": [],
                  "num_samples": (12 * 3600 + 4) * SAMPLE_RATE,
                  "source_provenance": {"kind": "source_excerpt", "original_source_id": "original-negative",
                                        "start_sample": 0, "end_sample": (12 * 3600 + 4) * SAMPLE_RATE,
                                        "sample_rate": SAMPLE_RATE, "audited": True,
                                        "auditor_id": "tester", "audit_note": "Fresh contiguous source; no looping or assembly."}})
    return {"clips": clips, "manifest_sha256": "frozen-test"}


def calibration_report(inference=None):
    return {"split": "calibration", "sha256": "model", "threshold": .65,
            "inference": inference or {},
            "dataset_identities": {name: [] for name in ("sha256", "pcm_sha256", "source_id", "session_id")},
            "report_sha256": "frozen-calibration"}


def test_heldout_gate_uses_events_frozen_threshold_unique_hours_and_real_origin(monkeypatch):
    detector = SimpleNamespace(threshold=.65, manifest={"sha256": "model"}, identity={})
    dataset = fake_frozen_dataset()
    for index, clip in enumerate(dataset["clips"]):
        clip["conditions"] = {"distance_m": 1 if index < 60 else 3}
    monkeypatch.setattr(assets, "load_dataset", lambda _: dataset)
    def replay(_detector, path):
        if path.name == "negative.wav":
            return {"num_samples": (12 * 3600 + 4) * SAMPLE_RATE,
                    "scored_samples": 12 * 3600 * SAMPLE_RATE,
                    "detections": [{"sample": 40000, "score": .7}]}
        return {"num_samples": 4 * SAMPLE_RATE, "detections": [{"sample": 51200, "score": .8}]}
    monkeypatch.setattr(assets, "score_stream", replay)
    report = assets.evaluate_dataset(detector, Path("manifest.json"), calibration=calibration_report())
    assert report["heldout_acceptance"] and report["physical_acceptance"] is False
    assert report["positive_events"] == 120 and report["recall"] == 1
    assert report["latency_p95_ms"] == 200 and report["fpph_upper95"] < .5
    assert report["robot_recall"] == 1 and report["robot_latency_p95_ms"] == 200
    speaker = next(row for row in report["breakdowns"]["speakers"] if row["speaker_id"] == "user")
    assert speaker["positive_events"] == 120 and speaker["recall"] == 1
    assert {row["value"]: row["positive_events"] for row in report["breakdowns"]["conditions"]} == {1: 60, 3: 60}
    assert report["report_sha256"] == assets.digest_json(report, "report_sha256")
    dataset["clips"][0]["origin"] = "synthetic"
    assert not assets.evaluate_dataset(detector, Path("manifest.json"), calibration=calibration_report())["heldout_acceptance"]
    calibration = calibration_report()
    calibration["threshold"] = .5
    with pytest.raises(ValueError, match="threshold"):
        assets.evaluate_dataset(detector, Path("manifest.json"), calibration=calibration)
    calibration = calibration_report()
    calibration["dataset_identities"]["session_id"] = ["fresh-session"]
    with pytest.raises(ValueError, match="overlaps"):
        assets.evaluate_dataset(detector, Path("manifest.json"), calibration=calibration)


def test_test_run_rejects_calibration_from_another_inference_environment(monkeypatch):
    detector = SimpleNamespace(threshold=.65, manifest={"sha256": "model"}, identity={"onnxruntime": "1.27"})
    monkeypatch.setattr(assets, "load_dataset", lambda _: fake_frozen_dataset())
    with pytest.raises(ValueError, match="Inference environment"):
        assets.evaluate_dataset(detector, Path("manifest.json"), calibration=calibration_report({"onnxruntime": "1.30"}))


def test_promotion_checks_both_environments_and_records_robot_recall(tmp_path):
    model, manifest_path, manifest = manifest_files(tmp_path)
    identity = {"packages": {"onnxruntime": "1.27"}}
    manifest.update(schema_version=2, inference=identity, selection={"source": "test"},
                    stage="candidate", evaluation_only=True, household_acceptance="pending")
    manifest_path.write_text(json.dumps(manifest))
    calibration_path, test_path = tmp_path / "calibration.json", tmp_path / "test.json"
    output = tmp_path / "promoted.json"
    def reports(calibration_identity):
        calibration = {**calibration_report(calibration_identity), "sha256": manifest["sha256"]}
        calibration["report_sha256"] = assets.digest_json(calibration, "report_sha256")
        test = {"sha256": manifest["sha256"], "threshold": .65, "inference": identity,
                "calibration_report_sha256": calibration["report_sha256"], "heldout_acceptance": True,
                "recall": .999, "robot_recall": .95, "fpph": .08}
        test["report_sha256"] = assets.digest_json(test, "report_sha256")
        calibration_path.write_text(json.dumps(calibration))
        test_path.write_text(json.dumps(test))
    args = ["promote", "--model", str(model), "--manifest", str(manifest_path),
            "--calibration-report", str(calibration_path), "--test-report", str(test_path), "--output", str(output)]
    reports({"packages": {"onnxruntime": "1.30"}})
    with pytest.raises(ValueError, match="matching frozen"):
        assets.main(args)
    assert not output.exists()
    reports(identity)
    assert assets.main(args) == 0
    result = json.loads(output.read_text())
    assert result["recall"] == .95 and result["physical_acceptance"] is False
    assert result["evaluation_only"] is False and result["household_acceptance"] == "heldout_evaluated"
    assert validate_manifest(model, output)["stage"] == "heldout_evaluated"


@pytest.mark.parametrize("real_detection", [None, 64000])
def test_synthetic_successes_cannot_mask_real_robot_misses_or_latency(monkeypatch, real_detection):
    detector = SimpleNamespace(threshold=.65, manifest={"sha256": "model"}, identity={})
    dataset = fake_frozen_dataset(count=2400)
    for clip in dataset["clips"][120:-1]:
        clip["origin"] = "synthetic"
    monkeypatch.setattr(assets, "load_dataset", lambda _: dataset)
    def replay(_detector, path):
        if path.name == "negative.wav":
            return {"num_samples": (12 * 3600 + 4) * SAMPLE_RATE,
                    "scored_samples": 12 * 3600 * SAMPLE_RATE, "detections": []}
        hit = 51200 if int(path.stem) >= 120 else real_detection
        return {"num_samples": 5 * SAMPLE_RATE,
                "detections": [] if hit is None else [{"sample": hit, "score": .8}]}
    monkeypatch.setattr(assets, "score_stream", replay)
    report = assets.evaluate_dataset(detector, Path("manifest.json"), calibration=calibration_report())
    assert report["robot_positive_events"] == 120 and report["recall"] == .95
    assert report["robot_recall"] == 0 and report["gates"]["recall"] is False
    assert report["gates"]["latency"] is False and report["heldout_acceptance"] is False


def test_long_negative_runs_still_require_point_one_empirical_fpph(monkeypatch):
    detector = SimpleNamespace(threshold=.65, manifest={"sha256": "model"})
    dataset = fake_frozen_dataset()
    dataset["clips"][-1]["num_samples"] = 100 * 3600 * SAMPLE_RATE
    dataset["clips"][-1]["source_provenance"]["end_sample"] = 100 * 3600 * SAMPLE_RATE
    monkeypatch.setattr(assets, "load_dataset", lambda _: dataset)
    def replay(_detector, path):
        if path.name == "negative.wav":
            return {"num_samples": 100 * 3600 * SAMPLE_RATE, "scored_samples": 100 * 3600 * SAMPLE_RATE,
                    "detections": [{"sample": i * SAMPLE_RATE * 60, "score": .7} for i in range(20)]}
        return {"num_samples": 4 * SAMPLE_RATE, "detections": [{"sample": 51200, "score": .8}]}
    monkeypatch.setattr(assets, "score_stream", replay)
    report = assets.evaluate_dataset(detector, Path("manifest.json"), calibration=calibration_report())
    assert report["fpph"] == .2 and report["fpph_upper95"] < .5
    assert report["gates"]["fpph"] is False and report["heldout_acceptance"] is False


@pytest.mark.parametrize("provenance", [None, {"kind": "looped"}, {"kind": "assembled"}])
def test_unsupported_negative_sources_are_diagnostics_not_statistical_exposure(monkeypatch, provenance):
    detector = SimpleNamespace(threshold=.65, manifest={"sha256": "model"})
    dataset = fake_frozen_dataset()
    dataset["clips"][-1]["source_provenance"] = provenance
    monkeypatch.setattr(assets, "load_dataset", lambda _: dataset)
    def replay(_detector, path):
        if path.name == "negative.wav":
            return {"num_samples": (12 * 3600 + 4) * SAMPLE_RATE,
                    "scored_samples": 12 * 3600 * SAMPLE_RATE, "detections": []}
        return {"num_samples": 4 * SAMPLE_RATE, "detections": [{"sample": 51200, "score": .8}]}
    monkeypatch.setattr(assets, "score_stream", replay)
    report = assets.evaluate_dataset(detector, Path("manifest.json"), calibration=calibration_report())
    assert report["negative_recorded_hours"] > 12 and report["negative_hours"] == 0
    assert report["fpph"] is None and report["fpph_upper95"] is None
    assert report["gates"]["negative_source_audit"] is False and not report["heldout_acceptance"]
    assert report["excluded_negatives"][0]["path"] == "negative.wav"


def test_original_source_cannot_leak_from_calibration_under_renamed_clip_ids(monkeypatch):
    detector = SimpleNamespace(threshold=.65, manifest={"sha256": "model"})
    dataset = fake_frozen_dataset()
    calibration = calibration_report()
    calibration["negative_sources"] = [{key: dataset["clips"][-1][key]
                                        for key in ("kind", "num_samples", "source_provenance")}]
    monkeypatch.setattr(assets, "load_dataset", lambda _: dataset)
    with pytest.raises(ValueError):
        assets.evaluate_dataset(detector, Path("manifest.json"), calibration=calibration)


@pytest.mark.asyncio
async def test_real_wake_service_and_host_keep_no_pause_command_once_during_slow_open():
    from loopy.runtime.runtime import State
    from tests.test_loopy_host import frame, rig, sleep, until
    class PhraseDetector:
        frames = 0
        def reset(self):
            self.frames = 0
        def feed(self, samples):
            self.frames += 1
            return .95 if self.frames == 5 else None
    now = [100.]
    async with rig(detector=PhraseDetector(), clock=lambda: now[0],
                   provider_options={"blocked_open": True}) as (host, _audio, _motion, created):
        await until(lambda: host._last_state == State.ASLEEP)
        for index in range(5):
            host.ingest_audio(frame(1000 + index), captured_at=now[0])
            now[0] += .02
            await until(lambda target=index + 1: host.wake.detector.frames >= target)
        await until(lambda: len(created) == 1)
        await created[0].open_started.wait()
        # These immediately follow the name. Cloud startup is still blocked.
        for index in range(30):
            host.ingest_audio(frame(2000 + index), captured_at=now[0])
            now[0] += .02
        assert not created[0].audio and host.wake.hits == 1
        created[0].open_gate.set()
        await host.runtime.wait_for(lambda s: s.state == State.ENGAGED)
        await until(lambda: len(created[0].audio) == 35)
        assert [ob.sequence for ob in created[0].audio] == list(range(1, 36))
        expected = list(range(1000, 1005)) + list(range(2000, 2030))
        assert [int(np.frombuffer(ob.pcm, dtype="<i2")[0]) for ob in created[0].audio] == expected
        assert created[0].greetings == 0
        await asyncio.sleep(.04)
        assert len(created) == 1 and len(created[0].audio) == 35
        await sleep(host)
        assert not host.wake.take_audio()  # An old first request never survives closing.


def test_operator_acceptance_preserves_metrics_and_source(tmp_path, monkeypatch):
    model, manifest, original = manifest_files(tmp_path)
    original.update(stage='candidate', evaluation_only=True, physical_acceptance=False,
                    household_acceptance='pending', synthetic={'scope': 'synthetic only'})
    manifest.write_text(json.dumps(original))
    before = manifest.read_bytes()
    monkeypatch.setattr(assets, 'LivekitDetector', lambda m, p, evaluation: SimpleNamespace(
        manifest=validate_manifest(m, p, candidate=evaluation)))
    output = tmp_path / 'accepted.json'
    accepted = assets.accept_for_operator(model, manifest, output, 'User confirmed attended wake')
    assert manifest.read_bytes() == before
    assert accepted['stage'] == 'operator_accepted'
    assert accepted['household_acceptance'] != 'heldout_evaluated'
    assert accepted['physical_acceptance'] and not accepted['evaluation_only']
    for key in ('threshold', 'recall', 'fpph', 'synthetic'):
        assert accepted[key] == original[key]
    assert validate_manifest(model, output)['stage'] == 'operator_accepted'
    with pytest.raises(ValueError, match='evidence'):
        assets.accept_for_operator(model, manifest, tmp_path / 'bad.json', ' ')
