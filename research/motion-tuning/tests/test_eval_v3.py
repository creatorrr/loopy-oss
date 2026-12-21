import copy
import json

import pytest
from motion_tuning.eval_v3 import (
    aggregate,
    case_metrics,
    model_identity,
    prompt_variants,
    validate_manifests,
    verify_identity,
)


def record(seeds=(1, 2, 3, 4), valid=True):
    draws = []
    for seed in seeds if valid else ():
        raw = dict(safe=True, min_gap_mm=4., min_lagged_gap_mm=3.5, severity=0.)
        draws.append(dict(seed=seed, joint_success=True, robust_success=True, raw=raw, played=dict(raw),
            eval_raw=dict(success=True), eval_played=dict(success=True), useful_safe=True, semantic_played=True,
            correction_fraction_proxy=0., head_distortion_deg=0., pitch_excess_deg=0.))
    return dict(task_id="task", group_id="group", terminated_with_eos=valid,
                result=dict(valid=valid, expected_seeds=list(seeds), rows=draws))


def test_four_draw_metrics_and_invalid_denominator():
    row = record()
    row["result"]["rows"][0]["joint_success"] = False
    assert case_metrics(row)["joint_success"] == .75
    assert case_metrics(row)["all_draw_joint"] == 0
    invalid = record(valid=False)
    metrics = aggregate([row, invalid])
    assert metrics["joint_success"] == .375
    assert metrics["expected_draws"] == 8 and metrics["invalid_tasks"] == 1
    assert metrics["raw_severity"] == 0.
    assert case_metrics(invalid)["raw_severity"] is None


@pytest.mark.parametrize("seeds", [[1, 2, 3], [1, 2, 3, 3], [4, 3, 2, 1]])
def test_valid_results_cannot_silently_drop_or_change_seeds(seeds):
    row = record()
    row["result"]["rows"] = [dict(row["result"]["rows"][0], seed=s) for s in seeds]
    with pytest.raises(ValueError, match="draws"):
        case_metrics(row)


def test_permutation_preserves_track_and_scoring_metadata():
    tasks = [dict(id=f"{s}/{t}", group_id="group", track=t, state=s, origin=dict(pitch=p), instruction=t)
             for s, p in [("a", -10), ("b", 2)] for t in ("natural", "explicit")]
    before = copy.deepcopy(tasks)
    mapped = prompt_variants(tasks, "permuted")
    assert tasks == before
    assert mapped["a/natural"]["origin"] == dict(pitch=2)
    assert mapped["a/natural"]["instruction"] == "natural"
    assert mapped["b/explicit"]["origin"] == dict(pitch=-10)


def test_mixed_policy_rank_manifests_rejected(tmp_path):
    for rank in range(2):
        data = dict(rank=rank, world_size=2, policy_sha256=f"policy{rank}", tasks_sha256="tasks")
        (tmp_path / f"manifest-rank{rank}.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Mixed"):
        validate_manifests(tmp_path)


def test_added_weight_or_tokenizer_file_invalidates_identity(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "model-0001.safetensors").write_bytes(b"fingerprint fixture")
    identity = tmp_path / "identity.json"
    model_identity(model, identity)
    verify_identity(model, identity)
    (model / "tokenizer.model").write_bytes(b"new loader input")
    with pytest.raises(ValueError, match="file set changed"):
        verify_identity(model, identity)


def test_valid_unterminated_record_cannot_score_success():
    row = record()
    row["terminated_with_eos"] = False
    with pytest.raises(ValueError, match="EOS"):
        case_metrics(row)
