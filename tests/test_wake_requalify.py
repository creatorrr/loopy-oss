import json
from types import SimpleNamespace

import pytest

from tests.test_wake import manifest_files
from tools.evaluation import loopy_wake_requalify as q


def frames(a=.2, b=.9):
    return [{"end_sample": 1280, "score": None}, {"end_sample": 2560, "score": a}, {"end_sample": 3840, "score": b}]


def test_parity_compares_warmup_and_threshold_crossings():
    assert q.compare_frames(frames(), frames(), .8)["bit_exact"]
    for actual in [frames()[1:], frames(.3), frames(None), frames(float("nan"))]:
        with pytest.raises(ValueError):
            q.compare_frames(frames(), actual, .8)
    with pytest.raises(ValueError, match="Threshold"):
        q.compare_frames(frames(b=.8), frames(b=.8 - 1e-8), .8)


def test_cross_runtime_float_rounding_bound_does_not_allow_changed_decisions():
    result = q.compare_frames(frames(), frames(a=.2 + 5e-6), .8)
    assert result["maximum_score_difference"] < q.RUNTIME_ATOL
    assert not result["bit_exact"]
    with pytest.raises(ValueError, match="score parity"):
        q.compare_frames(frames(), frames(a=.2 + 2e-5), .8)


def setup(tmp_path, monkeypatch):
    model, manifest, original = manifest_files(tmp_path)
    before = {"frontends": {"mel": "frozen"}, "algorithm": "full_window", "packages": {"livekit-wakeword": "0.2.1", "onnxruntime": "1.30"}}
    after = {**before, "packages": {**before["packages"], "onnxruntime": "1.27"}}
    original.update(schema_version=2, inference=before, selection={}, stage="candidate", evaluation_only=True)
    manifest.write_text(json.dumps(original))
    wav = tmp_path / "audio.wav"
    wav.write_bytes(b"test-only-placeholder")
    ref = tmp_path / "reference.json"
    replay = {"detections": [{"sample": 3840, "score": .9}], "scored_samples": 2560, "num_samples": 3840}
    reference = dict(model_sha256=original["sha256"], manifest_sha256=q.file_sha256(manifest),
                     inference=before, threshold=.65, audio_sha256=q.file_sha256(wav),
                     continuous_frames=frames(), production_replay=replay)
    ref.write_text(json.dumps(reference))
    monkeypatch.setattr(q, "inference_identity", lambda: after)
    monkeypatch.setattr(q, "wav_chunks", lambda _: [None])
    monkeypatch.setattr(q, "wav_metadata", lambda _: 3840)
    monkeypatch.setattr(q, "score_stream", lambda *args: replay)
    monkeypatch.setattr(q, "LivekitDetector", lambda *args, **kwargs: SimpleNamespace(
        threshold=.65, reset=lambda: None,
        feed_scores=lambda _: [SimpleNamespace(**f) for f in frames()]))
    return model, manifest, ref, before, after


def test_publishes_trial_only_after_parity_and_preserves_original(tmp_path, monkeypatch):
    model, manifest, ref, _, after = setup(tmp_path, monkeypatch)
    original = manifest.read_bytes()
    out = tmp_path / "qualified"
    result = q.requalify(model, manifest, [ref], out)
    assert result["scored_windows"] == 2 and result["maximum_score_difference"] == 0
    new = json.loads((out / "hey_loopy.manifest.json").read_text())
    assert new["inference"] == after and new["evaluation_only"] is True
    assert new["physical_acceptance"] is False and new["threshold"] == .65
    assert manifest.read_bytes() == original
    with pytest.raises(ValueError, match="--wake-trial"):
        q.validate_manifest(model, out / "hey_loopy.manifest.json")


@pytest.mark.parametrize("change", ["threshold", "model_sha256", "audio_sha256", "manifest_sha256"])
def test_bad_reference_never_publishes(tmp_path, monkeypatch, change):
    model, manifest, ref, _, _ = setup(tmp_path, monkeypatch)
    data = json.loads(ref.read_text())
    data[change] = 0 if change == "threshold" else "wrong"
    ref.write_text(json.dumps(data))
    out = tmp_path / "rejected"
    with pytest.raises(ValueError, match="Reference identity"):
        q.requalify(model, manifest, [ref], out)
    assert not out.exists()


def test_changed_frontend_and_duplicate_audio_are_refused(tmp_path, monkeypatch):
    model, manifest, ref, _, after = setup(tmp_path, monkeypatch)
    out = tmp_path / "rejected"
    with pytest.raises(ValueError, match="duplicate"):
        q.requalify(model, manifest, [ref, ref], out)
    monkeypatch.setattr(q, "inference_identity", lambda: {**after, "frontends": {"mel": "changed"}})
    with pytest.raises(ValueError, match="frontend"):
        q.requalify(model, manifest, [ref], out)
    assert not out.exists()
