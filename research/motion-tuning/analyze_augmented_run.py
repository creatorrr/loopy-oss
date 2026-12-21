"""Audit the frozen v2 experiment and bootstrap paired differences by task group."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def metrics(record):
    result = record.get("result", record)
    draws = result["rows"]
    assert len(draws) in (0, 2)
    return dict(
        v2_eligible=sum(d.get("v2_eligible", False) for d in draws) / 2,
        useful_safe=sum(d["useful_safe"] for d in draws) / 2,
        raw_safe=sum(d["raw"]["safe"] for d in draws) / 2,
        semantic_played=sum(d["semantic_played"] for d in draws) / 2,
        gesture_fidelity=sum(min(d["gesture_raw"]["score"], d["gesture_played"]["score"])
                             for d in draws) / 2,
        reward=result["reward"],
    )


def analyze(run, control, source):
    status = json.loads((control / "training-status.json").read_text())
    assert status["stage"] == "numeric-experiment" and status["status"] == "complete"
    tasks = {t["id"]: t for t in rows(run / "export-numeric/tasks.jsonl")}
    assert len(tasks) == 240
    split_counts = Counter(t["split"] for t in tasks.values())
    assert split_counts == dict(train=160, dev=40, test=40)
    groups = defaultdict(set)
    for task in tasks.values():
        groups[task["split"]].add(task["group_id"])
    assert not (groups["train"] & groups["dev"] or groups["train"] & groups["test"]
                or groups["dev"] & groups["test"])
    manifest = json.loads((run / "manifest.json").read_text())
    assert all(sha(source / path) == digest for path, digest in manifest["source"].items())
    selection = json.loads((run / "selection.json").read_text())
    assert sha(Path(selection["selected"]["adapter"]) / "adapter_model.safetensors") == selection["adapter_sha256"]
    assert sha(control / "evaluation-tasks.jsonl") == selection["evaluation_tasks_sha256"]
    events = rows(control / "training-events.jsonl")
    selected_at = next(e["time"] for e in events if e["stage"] == "selection" and e["status"] == "complete")
    assert all(e["time"] > selected_at for e in events if "test" in e["stage"])
    sft = rows(run / "export-numeric/sft-rank0.jsonl")
    assert all(t["task"]["split"] == "train" for t in sft)
    rollout_paths = sorted((run / "grpo-numeric").glob("rewards-rank*.jsonl"))
    assert len(rollout_paths) == 8
    rollouts = [row for path in rollout_paths for row in rows(path)]
    assert len(rollouts) == 1600
    assert Counter(r["step"] for r in rollouts) == dict.fromkeys(range(50), 32)
    assert all(tasks[r["task_id"]]["split"] == "train" for r in rollouts)
    training_audit = json.loads((control / "training-audit.json").read_text())
    assert training_audit["updates"] == 50 and training_audit["all_logged_metrics_finite"]
    assert training_audit["max_truncated_fraction"] == 0
    assert json.loads((run / "sft-numeric/finished.json").read_text())["global_step"] == 20
    for r in rollouts:
        assert r["version"] == "raw-clearance-gesture-v2"
        assert np.isfinite(r["reward"])
        assert [d["seed"] for d in r["rows"]] in (
            [], [1_000_003 + r["step"] * 104729, 1_000_033 + r["step"] * 104729])
    evaluations, summaries, by_family, completions = {}, {}, {}, {}
    for directory in sorted(run.iterdir()):
        if not directory.is_dir() or not (directory / "summary.json").exists():
            continue
        paths = sorted(directory.glob("eval-rank*.jsonl"))
        if not paths:
            continue
        records = [row for path in paths for row in rows(path)]
        assert len(records) == len({r["task_id"] for r in records}) == 40
        split = "test" if "test" in directory.name else "dev"
        assert {r["task_id"] for r in records} == {t["id"] for t in tasks.values() if t["split"] == split}
        for r in records:
            task = tasks[r["task_id"]]
            assert r["scoring_origin"] == task["origin"]
            assert [d["seed"] for d in r["result"]["rows"]] in ([], task["generator_seeds"])
            if "permuted" in directory.name:
                paired = next(t for t in tasks.values() if t["group_id"] == task["group_id"] and t["state"] != task["state"])
                assert r["prompt_origin"] == paired["origin"] != task["origin"]
            else:
                assert r["prompt_origin"] == task["origin"]
        evaluations[directory.name] = {r["task_id"]: metrics(r) for r in records}
        completions[directory.name] = {r["task_id"]: r["result"].get("recipe") for r in records}
        summaries[directory.name] = json.loads((directory / "summary.json").read_text())
        for key in metrics(records[0]):
            assert np.isclose(np.mean([metrics(r)[key] for r in records]), summaries[directory.name][key])
        by_family[directory.name] = {}
        for family in sorted({t["family"] for t in tasks.values()}):
            selected = [metrics(r) for r in records if r["family"] == family]
            by_family[directory.name][family] = {k: float(np.mean([m[k] for m in selected])) for k in selected[0]}

    def compare(left, right):
        a, b = evaluations[left], evaluations[right]
        assert a.keys() == b.keys()
        grouped = defaultdict(list)
        for tid in sorted(a):
            grouped[tasks[tid]["group_id"]].append({k: a[tid][k] - b[tid][k] for k in a[tid]})
        rng = np.random.default_rng(19461)
        indices = rng.integers(0, len(grouped), (20000, len(grouped)))
        result = {}
        for metric in next(iter(a.values())):
            values = np.array([np.mean([v[metric] for v in group]) for group in grouped.values()])
            draws = values[indices].mean(axis=1)
            result[metric] = dict(difference=float(values.mean()),
                cluster_bootstrap_95_ci=np.quantile(draws, [.025, .975]).tolist(),
                group_differences=dict(zip(grouped, values.tolist(), strict=True)))
        return result

    comparisons = {
        "selected_minus_previous": compare("selected-test", "previous-grpo-test"),
        "selected_actual_minus_permuted": compare("selected-test", "selected-test-permuted"),
        "previous_actual_minus_permuted": compare("previous-grpo-test", "previous-grpo-test-permuted"),
    }
    if "sft-test" in evaluations:
        comparisons["selected_minus_sft"] = compare("selected-test", "sft-test")
    if "merged-test" in evaluations:
        comparisons["merged_minus_adapter"] = compare("merged-test", "selected-test")
    if "merged-test-permuted" in evaluations:
        comparisons["merged_actual_minus_permuted"] = compare("merged-test", "merged-test-permuted")
    state_changes = {}
    for name in ("selected", "previous-grpo", "merged"):
        actual, permuted = name + "-test", name + "-test-permuted"
        if actual not in evaluations or permuted not in evaluations:
            continue
        state_changes[name] = dict(
            tasks=len(evaluations[actual]),
            changed_recipe_tasks=sum(completions[actual][tid] != completions[permuted][tid]
                                     for tid in evaluations[actual]),
            correct_state_better_tasks=sum(evaluations[actual][tid]["v2_eligible"] > evaluations[permuted][tid]["v2_eligible"]
                                          for tid in evaluations[actual]),
            correct_state_worse_tasks=sum(evaluations[actual][tid]["v2_eligible"] < evaluations[permuted][tid]["v2_eligible"]
                                         for tid in evaluations[actual]),
        )
    report = dict(
        audit_passed=True, split_counts=dict(split_counts), groups={s: len(g) for s, g in groups.items()},
        sft_rows=len(sft), accepted_state_cases=len({(t["task"]["group_id"], t["task"]["state"]) for t in sft}),
        rollout_rows=len(rollouts), rollout_counts_by_family=dict(Counter(tasks[r["task_id"]]["family"] for r in rollouts)),
        selected=selection["selected"]["name"], selection_split="dev", test_used_for_selection=False,
        selected_adapter_sha256=selection["adapter_sha256"], evaluation_tasks_sha256=selection["evaluation_tasks_sha256"],
        summaries=summaries, by_family=by_family, comparisons=comparisons, state_changes=state_changes,
        judge=json.loads((control / "judge-audit.json").read_text()), training_audit=training_audit,
        analysis_script_sha256=sha(Path(__file__)), frozen_source_sha256=manifest["source"],
        uncertainty="Paired cluster bootstrap, 20000 draws, seed 19461. Resample ten held-out task groups "
                    "(one per family), keeping both states, both paraphrases and both generator draws together. "
                    "Exploratory interval across these groups; no within-family replication or multiple training seeds. "
                    "Does not measure physical safety or general state reasoning.")
    (run / "analysis.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: report[k] for k in ("audit_passed", "selected", "sft_rows", "rollout_rows", "summaries")}, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("run", "control", "source"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    analyze(args.run, args.control, args.source)
