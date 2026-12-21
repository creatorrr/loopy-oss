import copy
import hashlib
import json

import pytest
from analyze_eval_merge_v3 import (
    audit_dev_choice,
    audit_evaluation,
    audit_selection,
    audit_sweep,
    compare_records,
    paired_group_difference,
    state_comparison,
)
from motion_tuning.core import digest, write_json
from motion_tuning.eval_v3 import aggregate


def record(task_id, group="g", success=True, valid=True, state="a", track="explicit"):
    seeds = [1, 2, 3, 4]
    draws = []
    for seed in seeds if valid else ():
        safety = dict(safe=success, min_gap_mm=4., min_lagged_gap_mm=3.5, severity=0.)
        draws.append(dict(seed=seed, joint_success=success, robust_success=success,
            raw=safety, played=dict(safety), eval_raw=dict(success=success), eval_played=dict(success=success),
            useful_safe=success, semantic_played=success, correction_fraction_proxy=0.,
            head_distortion_deg=0., pitch_excess_deg=0.))
    return dict(task_id=task_id, group_id=group, family="look_left", state=state, track=track,
        state_required=track == "explicit", scoring_origin=dict(yaw=0.), prompt_origin=dict(yaw=0.),
        terminated_with_eos=valid, result=dict(valid=valid, expected_seeds=seeds, rows=draws,
        recipe="hold 1" if valid else None, rubric_version="test-rubric"))


def test_bootstrap_resamples_groups_and_retains_invalid_output_denominators():
    # Unequal group sizes deliberately distinguish group from task weighting.
    left = [record(str(i), group="large", success=True) for i in range(4)]
    left += [record("4", group="small", success=False, valid=False)]
    right = [record(str(i), group="large" if i < 4 else "small", success=False) for i in range(5)]
    result = paired_group_difference(left, right, resamples=1000)
    joint = result["metrics"]["joint_success"]
    assert joint["difference"] == .5
    assert joint["cluster_bootstrap_95_ci"] == [0., 1.]
    assert joint["groups"] == 2 and joint["paired_tasks"] == 5
    assert result["metrics"]["raw_severity"]["paired_tasks"] == 4
    assert result["metrics"]["raw_severity"]["groups"] == 1
    assert result == paired_group_difference(left, right, resamples=1000)
    assert compare_records(left, right, resamples=1000)["by_track"]["explicit"]["groups"] == 2


def test_pairing_rejects_missing_tasks_and_mismatched_groups():
    left = [record("a"), record("b")]
    with pytest.raises(ValueError, match="matching task"):
        paired_group_difference(left, left[:1], resamples=100)
    right = copy.deepcopy(left)
    right[0]["group_id"] = "wrong"
    with pytest.raises(ValueError, match="metadata"):
        paired_group_difference(left, right, resamples=100)


def test_state_ablation_excludes_invariant_natural_track():
    actual = [record("explicit"), record("natural", track="natural")]
    permuted = [record("explicit", success=False)]
    result = state_comparison(actual, permuted, resamples=100)
    assert result["tasks"] == 1
    assert result["metrics"]["joint_success"]["difference"] == 1.
    assert result["correct_state_better_tasks"] == 1
    with pytest.raises(ValueError, match="state-required"):
        state_comparison(actual, actual, resamples=100)


@pytest.fixture
def evaluation(tmp_path):
    directory = tmp_path / "evaluation"
    directory.mkdir()
    records = [record("a"), record("b", state="b")]
    tasks = [dict(id=r["task_id"], **{key: r[key] for key in
             ("group_id", "family", "state", "track", "state_required")},
             split="test", origin=r["scoring_origin"], generator_seeds=r["result"]["expected_seeds"])
             for r in records]
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text("".join(json.dumps(t) + "\n" for t in tasks))
    files = {"model.safetensors": "a" * 64}
    identity = dict(files=files, policy_sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest())
    identity_path = tmp_path / "identity.json"
    write_json(identity_path, identity)
    manifest = dict(policy_sha256=identity["policy_sha256"], identity_sha256=digest(identity_path),
        tasks_sha256=digest(tasks_path), source_sha256={"scorer.py": "b" * 64}, prepared_sha256="c" * 64,
        split="test", task_scope="all", prompt_state="actual", generator_draws=4, do_sample=False, world_size=2)
    for rank, row in enumerate(records):
        write_json(directory / f"manifest-rank{rank}.json", dict(manifest, rank=rank))
        (directory / f"eval-rank{rank}.jsonl").write_text(json.dumps(row) + "\n")
    summary = aggregate(records)
    summary.update(rubric_version="test-rubric", split="test", task_scope="all", prompt_state="actual")
    summary["provenance"] = manifest
    for field, label in (("family", "family"), ("track", "track"), ("group_id", "group")):
        summary["by_" + label] = {value: aggregate([r for r in records if r[field] == value])
                                  for value in {r[field] for r in records}}
    write_json(directory / "summary.json", summary)
    return directory, tasks_path, identity_path


def test_rank_audit_recomputes_summary_and_keeps_four_draws(evaluation):
    result = audit_evaluation(*evaluation, split="test")
    assert result["summary"]["expected_draws"] == 8
    assert result["summary"]["joint_success"] == 1.


@pytest.mark.parametrize("corruption", ["seed", "rank", "summary", "metadata", "source"])
def test_rank_audit_rejects_changed_inputs(evaluation, corruption):
    directory, *_ = evaluation
    if corruption == "seed":
        path = directory / "eval-rank0.jsonl"
        row = json.loads(path.read_text())
        row["result"]["rows"].pop()
        path.write_text(json.dumps(row) + "\n")
    elif corruption == "rank":
        (directory / "manifest-rank1.json").unlink()
    elif corruption == "summary":
        write_json(directory / "summary.json", dict(joint_success=0.))
    else:
        path = directory / "manifest-rank1.json"
        manifest = json.loads(path.read_text())
        manifest["generator_draws" if corruption == "metadata" else "source_sha256"] = 2
        write_json(path, manifest)
    with pytest.raises(ValueError):
        audit_evaluation(*evaluation, split="test")


@pytest.fixture
def selection_inputs(tmp_path):
    run, control = tmp_path / "run", tmp_path / "control"
    (run / "suite").mkdir(parents=True)
    control.mkdir()
    for path in (run / "config.json", run / "suite/tasks-test.jsonl", run / "suite/manifest.json"):
        path.write_text("{}\n")
    candidates = [dict(name="linear-0", policy_sha256="sft"), dict(name="linear-1", policy_sha256="rl")]
    selection = dict(candidates=candidates, selected=candidates[0], selected_at="2026-11-16T10:00:00+00:00",
        config_sha256=digest(run / "config.json"), test_tasks_sha256=digest(run / "suite/tasks-test.jsonl"),
        suite_manifest_sha256=digest(run / "suite/manifest.json"))
    plan = dict(policies=candidates, roles=dict(selected="linear-0", sft="linear-0", rl="linear-1"))
    events = [dict(stage="test-" + c["name"] + suffix, status=status, time=f"2026-11-16T10:0{minute}:00+00:00")
              for c in candidates for suffix in ("", "-permuted") for minute, status in ((1, "running"), (2, "complete"))]
    (control / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return run, control, selection, plan


def test_selection_can_equal_endpoint_and_is_sealed_before_test(selection_inputs):
    result = audit_selection(*selection_inputs)
    assert not result["test_used_for_selection"]


def test_selection_audit_rejects_test_opened_before_selection(selection_inputs):
    selection_inputs[2]["selected_at"] = "2026-11-16T10:03:00+00:00"
    with pytest.raises(ValueError, match="before sealed"):
        audit_selection(*selection_inputs)


def test_selection_audit_rejects_extra_test_policy(selection_inputs):
    selection_inputs[3]["policies"].append(dict(name="test-tuned", policy_sha256="other"))
    with pytest.raises(ValueError, match="deduplicated"):
        audit_selection(*selection_inputs)


def test_dev_selection_gates_family_regression_and_prefers_smaller_tied_weight():
    def candidate(name, weight, joint=.5, safe=.9, family=.5):
        return dict(name=name, weight=weight, metrics=dict(joint_success=joint, robust_success=.4,
            raw_safe=safe, by_family=dict(nod=dict(joint_success=family))))
    baseline = candidate("linear-0", 0.)
    improved = candidate("linear-0.1", .1, joint=.6)
    candidates = [baseline, improved, candidate("linear-0.5", .5, joint=.6),
                  candidate("unsafe", .7, joint=.8, safe=.89), candidate("family-regression", .8, joint=.9, family=.39)]
    config = dict(selection=dict(split="dev", baseline="linear-0", fallback="linear-0",
        require_joint_success_at_least_baseline=True, require_raw_safety_at_least_baseline=True,
        max_family_joint_success_regression=.1, order=["joint_success", "robust_success", "raw_safe", "smallest_weight"]))
    selection = dict(candidates=candidates, selected=improved)
    result = audit_dev_choice(selection, config)
    assert result["eligible"] == ["linear-0.1", "linear-0.5", "linear-0"]
    selection["selected"] = candidates[-1]
    with pytest.raises(ValueError, match="preregistered"):
        audit_dev_choice(selection, config)


def test_slerp_omission_requires_fingerprinted_all_tensor_linear_equivalence(tmp_path):
    config = dict(linear_weights=[0., .5, 1.], slerp_weights=[.5], skip_identical_slerp=True)
    planned = [dict(name=f"linear-{weight:g}", method="linear", weight=weight) for weight in config["linear_weights"]]
    skipped = [dict(name="slerp-0.5", method="slerp", weight=.5,
                   reason="all_adapted_tensors_use_linear_fallback", equivalent_to="linear-0.5")]
    analysis_path = tmp_path / "merge-analysis/merge-analysis.json"
    write_json(analysis_path, dict(summary=dict(linear_fallback_tensors=8, adapted_tensors=8, nonlinear_slerp_tensors=0)))
    sweep = dict(candidates=planned, skipped=skipped, merge_analysis_sha256=digest(analysis_path))
    write_json(tmp_path / "sweep-plan.json", sweep)
    assert len(audit_sweep(tmp_path, config, dict(candidates=planned))["skipped"]) == 1
    # Even a correctly fingerprinted changed analysis cannot justify omission.
    write_json(analysis_path, dict(summary=dict(linear_fallback_tensors=7, adapted_tensors=8, nonlinear_slerp_tensors=1)))
    sweep["merge_analysis_sha256"] = digest(analysis_path)
    write_json(tmp_path / "sweep-plan.json", sweep)
    with pytest.raises(ValueError, match="fallback proof"):
        audit_sweep(tmp_path, config, dict(candidates=planned))
