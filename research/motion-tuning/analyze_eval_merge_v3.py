"""Audit frozen v3 evaluations and compare policies with paired group bootstrap.

Test outcomes are descriptive: selection must already be sealed using dev data.
No model, teacher, generator, training, or robot calls are made by this analyzer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from motion_tuning.core import digest, read_rows, write_json
from motion_tuning.eval_v3 import aggregate, case_metrics, prompt_variants, task_subset


def _index(records):
    indexed = {row["task_id"]: row for row in records}
    if not indexed or len(indexed) != len(records):
        raise ValueError("Empty or duplicate evaluation task IDs")
    return indexed


def paired_group_difference(left, right, *, resamples=20000, seed=19461):
    """Pair tasks first, then resample independent groups with equal group weight.

    Continuous safety diagnostics are available only for valid trajectories.
    Their comparisons explicitly report the number of complete paired tasks;
    invalid output still contributes a zero to every binary success measure.
    """
    if type(resamples) is not int or resamples < 100:
        raise ValueError("Use at least 100 bootstrap resamples")
    a, b = _index(left), _index(right)
    if a.keys() != b.keys():
        raise ValueError("Paired comparison needs exactly matching task IDs")
    grouped = defaultdict(list)
    for task_id in sorted(a):
        for name in ("group_id", "family", "track", "state"):
            if a[task_id][name] != b[task_id][name]:
                raise ValueError(f"Paired task metadata differs: {name}")
        ma, mb = case_metrics(a[task_id]), case_metrics(b[task_id])
        grouped[a[task_id]["group_id"]].append((ma, mb))
    result, sampled_indices = {}, {}
    for metric in next(iter(grouped.values()))[0][0]:
        means, complete_tasks = {}, 0
        for group, pairs in sorted(grouped.items()):
            differences = [ma[metric] - mb[metric] for ma, mb in pairs
                           if ma[metric] is not None and mb[metric] is not None]
            if differences:
                means[group] = float(np.mean(differences))
                complete_tasks += len(differences)
        if not means:
            result[metric] = dict(difference=None, cluster_bootstrap_95_ci=None,
                                  groups=0, paired_tasks=0, group_differences={})
            continue
        # Shared draws preserve pairing across metrics with the same groups.
        key = tuple(means)
        if key not in sampled_indices:
            sampled_indices[key] = np.random.default_rng(seed).integers(0, len(key), (resamples, len(key)))
        values = np.asarray(list(means.values()))
        bootstrapped = values[sampled_indices[key]].mean(axis=1)
        result[metric] = dict(difference=float(values.mean()),
            cluster_bootstrap_95_ci=np.quantile(bootstrapped, [.025, .975]).tolist(),
            groups=len(means), paired_tasks=complete_tasks, group_differences=means)
    return dict(tasks=len(a), groups=len(grouped), resamples=resamples, bootstrap_seed=seed,
                estimand="Mean of within-group paired task differences; equal group weight",
                diagnostic_missingness="Continuous diagnostics use only pairs with valid trajectories in both arms",
                metrics=result)


def compare_records(left, right, **kwargs):
    result = paired_group_difference(left, right, **kwargs)
    for field in ("track", "family"):
        result["by_" + field] = {
            value: paired_group_difference([r for r in left if r[field] == value],
                                          [r for r in right if r[field] == value], **kwargs)
            for value in sorted({r[field] for r in left})
        }
    return result


def state_comparison(actual, permuted, **kwargs):
    """The ablation is restricted to tasks with nonoverlapping state targets."""
    a, p = _index(actual), _index(permuted)
    if not p.keys() <= a.keys() or any(not r["state_required"] for r in p.values()):
        raise ValueError("State ablation must contain only matched state-required tasks")
    actual_subset = [a[key] for key in sorted(p)]
    result = compare_records(actual_subset, list(p.values()), **kwargs)
    result["changed_recipe_tasks"] = sum(a[key]["result"].get("recipe") != p[key]["result"].get("recipe")
                                         for key in p)
    result["correct_state_better_tasks"] = sum(case_metrics(a[key])["joint_success"] > case_metrics(p[key])["joint_success"]
                                               for key in p)
    result["correct_state_worse_tasks"] = sum(case_metrics(a[key])["joint_success"] < case_metrics(p[key])["joint_success"]
                                              for key in p)
    return result


def audit_evaluation(directory, tasks_path, identity_path, *, split, scope="all", prompt_state="actual"):
    """Validate all rank metadata and all task draws before aggregating outcomes."""
    directory, tasks_path, identity_path = map(Path, (directory, tasks_path, identity_path))
    tasks = task_subset(read_rows(tasks_path), split, scope)
    expected = {t["id"]: t for t in tasks}
    prompts = prompt_variants(tasks, prompt_state)
    identity = json.loads(identity_path.read_text())
    if hashlib.sha256(json.dumps(identity["files"], sort_keys=True).encode()).hexdigest() != identity["policy_sha256"]:
        raise ValueError("Invalid policy identity digest")
    manifests = [json.loads(p.read_text()) for p in sorted(directory.glob("manifest-rank*.json"))]
    if not manifests:
        raise ValueError("Missing rank manifests")
    baseline = {k: v for k, v in manifests[0].items() if k != "rank"}
    world = baseline["world_size"]
    if (type(world) is not int or world < 1 or len(manifests) != world
            or sorted(m["rank"] for m in manifests) != list(range(world))):
        raise ValueError("Incomplete or duplicate rank manifests")
    if any({k: v for k, v in m.items() if k != "rank"} != baseline for m in manifests):
        raise ValueError("Rank metadata are inconsistent")
    required = dict(policy_sha256=identity["policy_sha256"], identity_sha256=digest(identity_path),
                    tasks_sha256=digest(tasks_path), split=split, task_scope=scope,
                    prompt_state=prompt_state, generator_draws=4, do_sample=False)
    if any(baseline.get(k) != v for k, v in required.items()):
        raise ValueError("Evaluation metadata do not match frozen inputs")
    if not baseline.get("source_sha256") or not baseline.get("prepared_sha256"):
        raise ValueError("Missing source or generator provenance")
    expected_files = {f"eval-rank{rank}.jsonl" for rank in range(world)}
    if {p.name for p in directory.glob("eval-rank*.jsonl")} != expected_files:
        raise ValueError("Unexpected or missing rank evaluation files")
    records = []
    for rank in range(world):
        if json.loads((directory / f"manifest-rank{rank}.json").read_text())["rank"] != rank:
            raise ValueError("Rank manifest filename does not match its content")
        shard = read_rows(directory / f"eval-rank{rank}.jsonl")
        if [r["task_id"] for r in shard] != [t["id"] for t in tasks[rank::world]]:
            raise ValueError("Rank task assignment is incomplete or changed")
        records.extend(shard)
    indexed = _index(records)
    if indexed.keys() != expected.keys():
        raise ValueError("Evaluation task coverage is incomplete")
    versions = {r["result"]["rubric_version"] for r in records}
    if len(versions) != 1:
        raise ValueError("Mixed evaluation rubrics")
    for row in records:
        task = expected[row["task_id"]]
        if len(task["generator_seeds"]) != 4 or row["result"]["expected_seeds"] != task["generator_seeds"]:
            raise ValueError("Evaluation needs exactly the four frozen generator seeds")
        for field in ("group_id", "family", "track", "state", "state_required"):
            if row[field] != task[field]:
                raise ValueError(f"Task metadata changed: {field}")
        if row["scoring_origin"] != task["origin"] or row["prompt_origin"] != prompts[task["id"]]["origin"]:
            raise ValueError("Evaluation scoring or prompt origin changed")
        case_metrics(row)
    summary = aggregate(records)
    summary.update(rubric_version=next(iter(versions)), split=split, task_scope=scope, prompt_state=prompt_state)
    summary["provenance"] = baseline
    for field in ("family", "track", "group_id"):
        label = "group" if field == "group_id" else field
        summary["by_" + label] = {value: aggregate([r for r in records if r[field] == value])
                                  for value in sorted({r[field] for r in records})}
    if summary != json.loads((directory / "summary.json").read_text()):
        raise ValueError("Saved summary differs from audited task results")
    return dict(records=records, summary=summary, manifest=baseline)


def _inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Artifact path escapes the frozen run")
    return path


def audit_selection(run, control, selection, plan):
    """Bind the dev selection receipt to the frozen suite and chronology."""
    run, control = Path(run), Path(control)
    for key, path in (("config_sha256", run / "config.json"),
                      ("test_tasks_sha256", run / "suite/tasks-test.jsonl"),
                      ("suite_manifest_sha256", run / "suite/manifest.json")):
        if selection[key] != digest(path):
            raise ValueError(f"Selection receipt mismatch: {key}")
    candidates = {c["name"]: c for c in selection["candidates"]}
    if len(candidates) != len(selection["candidates"]) or selection["selected"] != candidates.get(selection["selected"]["name"]):
        raise ValueError("Selected policy is not an exact dev candidate")
    roles = plan["roles"]
    if roles != dict(selected=selection["selected"]["name"], sft="linear-0", rl="linear-1"):
        raise ValueError("Test plan roles disagree with selection or endpoints")
    expected_policies = {candidates[name]["policy_sha256"] for name in roles.values()}
    if (len(plan["policies"]) != len(expected_policies)
            or {c["policy_sha256"] for c in plan["policies"]} != expected_policies
            or any(c != candidates.get(c["name"]) for c in plan["policies"])):
        raise ValueError("Test plan must contain only deduplicated endpoints and dev selection")
    events = read_rows(control / "events.jsonl")
    selected_at = datetime.fromisoformat(selection["selected_at"])
    if selected_at.tzinfo is None:
        raise ValueError("Selection timestamp needs a timezone")
    test_events = [event for event in events if event["stage"].startswith("test-")]
    if not test_events or any(datetime.fromisoformat(event["time"]) <= selected_at for event in test_events):
        raise ValueError("Test evaluation started before sealed dev selection")
    expected_stages = {f"test-{c['name']}{suffix}" for c in plan["policies"] for suffix in ("", "-permuted")}
    if {e["stage"] for e in test_events} != expected_stages:
        raise ValueError("Unexpected or missing test stage")
    for stage in expected_stages:
        stage_events = [e for e in test_events if e["stage"] == stage]
        if ({e["status"] for e in stage_events} != {"running", "complete"}
                or len(stage_events) != 2
                or [e["status"] for e in sorted(stage_events, key=lambda e: e["time"])] != ["running", "complete"]):
            raise ValueError("Test stage lacks a clean running/completed receipt")
    return dict(selected_at=selection["selected_at"], first_test_event=min(e["time"] for e in test_events),
                config_sha256=selection["config_sha256"], test_tasks_sha256=selection["test_tasks_sha256"],
                suite_manifest_sha256=selection["suite_manifest_sha256"], test_used_for_selection=False)


def audit_sweep(run, config, selection):
    run = Path(run)
    sweep = json.loads((run / "sweep-plan.json").read_text())
    analysis_path = run / "merge-analysis/merge-analysis.json"
    if digest(analysis_path) != sweep["merge_analysis_sha256"]:
        raise ValueError("Merge analysis receipt changed")
    merge = json.loads(analysis_path.read_text())["summary"]
    expected = {f"{method}-{weight:g}": dict(name=f"{method}-{weight:g}", method=method, weight=weight)
                for method in ("linear", "slerp") for weight in config[method + "_weights"]}
    planned, skipped = sweep["candidates"], sweep["skipped"]
    names = [c["name"] for c in planned + skipped]
    if len(names) != len(expected) or set(names) != expected.keys():
        raise ValueError("Sweep omits or duplicates a preregistered candidate")
    for candidate in planned + skipped:
        if {key: candidate[key] for key in ("name", "method", "weight")} != expected[candidate["name"]]:
            raise ValueError("Sweep candidate differs from configuration")
    if {c["name"] for c in selection["candidates"]} != {c["name"] for c in planned}:
        raise ValueError("Selection does not include all evaluated sweep candidates")
    for candidate in selection["candidates"]:
        if {key: candidate[key] for key in ("name", "method", "weight")} != expected[candidate["name"]]:
            raise ValueError("Selected candidate metadata differ from sweep")
    if skipped:
        if (not config["skip_identical_slerp"] or merge["linear_fallback_tensors"] != merge["adapted_tensors"]
                or merge["nonlinear_slerp_tensors"] != 0):
            raise ValueError("Omitted SLERP candidates lack identical-linear fallback proof")
        for candidate in skipped:
            if (candidate["method"] != "slerp" or candidate["reason"] != "all_adapted_tensors_use_linear_fallback"
                    or candidate["equivalent_to"] != f"linear-{candidate['weight']:g}"):
                raise ValueError("Invalid SLERP skip receipt")
    return dict(planned=[c["name"] for c in planned], skipped=skipped,
                merge_analysis_sha256=sweep["merge_analysis_sha256"])


def audit_dev_choice(selection, config):
    """Recompute the predeclared gates and ranking without consulting test data."""
    rules = config["selection"]
    if (rules["split"] != "dev" or rules["baseline"] != "linear-0" or rules["fallback"] != "linear-0"
            or not rules["require_joint_success_at_least_baseline"]
            or not rules["require_raw_safety_at_least_baseline"]
            or rules["order"] != ["joint_success", "robust_success", "raw_safe", "smallest_weight"]):
        raise ValueError("Unsupported selection rule")
    candidates = selection["candidates"]
    baseline = next(c["metrics"] for c in candidates if c["name"] == rules["baseline"])
    eligible = []
    for candidate in candidates:
        metrics = candidate["metrics"]
        if metrics["by_family"].keys() != baseline["by_family"].keys():
            raise ValueError("Candidate lacks baseline family coverage")
        numbers = [metrics[k] for k in ("joint_success", "robust_success", "raw_safe")]
        numbers += [f["joint_success"] for f in metrics["by_family"].values()]
        if any(not np.isfinite(value) for value in numbers):
            raise ValueError("Nonfinite dev selection metric")
        if (metrics["joint_success"] >= baseline["joint_success"] - 1e-12
                and metrics["raw_safe"] >= baseline["raw_safe"] - 1e-12
                and all(metrics["by_family"][family]["joint_success"] >= values["joint_success"]
                        - rules["max_family_joint_success_regression"] - 1e-12
                        for family, values in baseline["by_family"].items())):
            eligible.append(candidate)
    ranked = sorted(eligible, key=lambda c: (-c["metrics"]["joint_success"], -c["metrics"]["robust_success"],
                    -c["metrics"]["raw_safe"], c["weight"], c["name"]))
    chosen = ranked[0] if ranked else next(c for c in candidates if c["name"] == rules["fallback"])
    if selection["selected"] != chosen:
        raise ValueError("Selected policy violates preregistered dev gates or ordering")
    return dict(eligible=[c["name"] for c in ranked], selected=chosen["name"],
                max_family_joint_success_regression=rules["max_family_joint_success_regression"])


def analyze(run, control, *, resamples=20000, bootstrap_seed=19461):
    run, control = Path(run).resolve(), Path(control).resolve()
    selection = json.loads((run / "selection.json").read_text())
    plan = json.loads((run / "test-plan.json").read_text())
    config = json.loads((run / "config.json").read_text())
    chronology = audit_selection(run, control, selection, plan)
    sweep = audit_sweep(run, config, selection)
    dev_choice = audit_dev_choice(selection, config)
    suite = json.loads((run / "suite/manifest.json").read_text())
    for name, expected_hash in suite["files"].items():
        if digest(_inside(run / "suite", name)) != expected_hash:
            raise ValueError("Frozen suite file changed")
    all_tasks = [t for split in ("dev", "test") for t in read_rows(run / f"suite/tasks-{split}.jsonl")]
    from motion_tuning.eval_suite_v3 import validate_suite
    validate_suite(all_tasks, separation_margin=suite["separation_margin_deg"])
    for split in ("dev", "test"):
        tasks = [t for t in all_tasks if t["split"] == split]
        if (len(tasks) != 200 or len({t["group_id"] for t in tasks}) != 50
                or sum(t["state_required"] for t in tasks) != 70):
            raise ValueError("V3 requires 200 tasks / 50 groups and 70 state-required tasks per split")
    source_receipt = json.loads((control / "source.json").read_text())
    source_root = Path(source_receipt["root"])
    evaluations, common_manifest = {}, None

    def load(candidate, stage, split, *, permuted=False):
        nonlocal common_manifest
        directory = _inside(run, candidate["dev_directory"]) if split == "dev" else run / "evaluations" / stage
        result = audit_evaluation(directory, run / f"suite/tasks-{split}.jsonl",
            _inside(run, candidate["identity"]), split=split,
            scope="state-required" if permuted else "all", prompt_state="permuted" if permuted else "actual")
        manifest = result["manifest"]
        if manifest["policy_sha256"] != candidate["policy_sha256"]:
            raise ValueError("Candidate identity disagrees with its evaluation")
        stable = {key: manifest[key] for key in ("source_sha256", "prepared_sha256", "eos_token_id", "max_new_tokens", "do_sample")}
        if common_manifest is None:
            common_manifest = stable
            for name, expected_hash in manifest["source_sha256"].items():
                if digest(_inside(source_root, name)) != expected_hash:
                    raise ValueError("Evaluation source differs from frozen source package")
        elif stable != common_manifest:
            raise ValueError("Source, generator, or decoding configuration changed across comparisons")
        evaluations[stage] = result
        return result

    for candidate in selection["candidates"]:
        evaluated = load(candidate, "dev-" + candidate["name"], "dev")
        if evaluated["summary"] != candidate["metrics"]:
            raise ValueError("Selection dev metrics differ from audited evaluation")
    by_policy = {}
    for candidate in plan["policies"]:
        by_policy[candidate["policy_sha256"]] = candidate["name"]
        load(candidate, "test-" + candidate["name"], "test")
        load(candidate, "test-" + candidate["name"] + "-permuted", "test", permuted=True)
    candidates = {c["name"]: c for c in selection["candidates"]}
    role_policy = {role: by_policy[candidates[name]["policy_sha256"]] for role, name in plan["roles"].items()}
    kwargs = dict(resamples=resamples, seed=bootstrap_seed)
    comparisons = {}
    for left, right in (("selected", "sft"), ("rl", "sft")):
        comparisons[left + "_minus_" + right] = compare_records(
            evaluations["test-" + role_policy[left]]["records"],
            evaluations["test-" + role_policy[right]]["records"], **kwargs)
    for role, name in role_policy.items():
        comparisons[role + "_actual_minus_permuted"] = state_comparison(
            evaluations["test-" + name]["records"], evaluations["test-" + name + "-permuted"]["records"], **kwargs)
    regressions = {p.parent.name: json.loads(p.read_text()) for p in sorted((run / "evaluations").glob("v2-*/summary.json"))}
    result = dict(audit_passed=True, version="v3-eval-merge-analysis", chronology=chronology,
        sweep=sweep, dev_selection_audit=dev_choice,
        source_archive_sha256=source_receipt["archive_sha256"], prepared_sha256=common_manifest["prepared_sha256"],
        source_sha256=common_manifest["source_sha256"], selected=selection["selected"]["name"],
        selected_policy_sha256=selection["selected"]["policy_sha256"], selection_split="dev", roles=role_policy,
        evaluations={name: value["summary"] for name, value in evaluations.items()}, comparisons=comparisons,
        v2_regression_only=dict(summaries=regressions, included_in_v3_selection_or_confidence_intervals=False,
                               audit="Historical summary format; not audited by the v3 four-draw auditor"),
        limitations=["Intervals resample independent task groups; they do not establish hardware safety.",
            "Four fixed generator draws and one greedy policy completion do not cover all stochastic outcomes.",
            "State ablation applies only to explicit directional tasks with disjoint accepted offsets.",
            "Fixed family wording does not measure linguistic generalization or human-perceived naturalness.",
            "Nominal and fixed 250ms body-lag results are numerical replay evidence; no physical robot was used."])
    write_json(run / "analysis.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=20000)
    parser.add_argument("--bootstrap-seed", type=int, default=19461)
    args = parser.parse_args()
    result = analyze(args.run, args.control, resamples=args.resamples, bootstrap_seed=args.bootstrap_seed)
    print(json.dumps({key: result[key] for key in ("audit_passed", "selected", "selected_policy_sha256")}, indent=2))


if __name__ == "__main__":
    main()
