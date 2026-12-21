"""Stage the audited v2 pilot explicitly; preserve the earlier public v1 repositories."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path

import yaml
from datasets import Dataset
from motion_tuning.core import (
    CONTRACT,
    MODEL,
    REVISION,
    UPSTREAM,
    attach_upstream,
    messages,
    read_rows,
    write_json,
)
from publish import safe_text as base_safe_text
from publish import sha, upload
from safetensors import safe_open


def safe_text(value):
    base_safe_text(value)
    if re.search(r"sk[-_][A-Za-z0-9_-]{16,}", json.dumps(value)):
        raise ValueError("Credential-like value reached the staging area")


def prepare(run, base, source, namespace):
    analysis = json.loads((run / "analysis.json").read_text())
    selection = json.loads((run / "selection.json").read_text())
    smoke = json.loads((run / "export-smoke.json").read_text())
    assert analysis["audit_passed"] and not analysis["test_used_for_selection"]
    assert smoke["valid_recipe"] and smoke["terminated_with_eos"]
    assert "merged-test" in analysis["summaries"] and "merged-test-permuted" in analysis["summaries"]
    adapter = Path(selection["selected"]["adapter"])
    assert sha(adapter / "adapter_model.safetensors") == analysis["selected_adapter_sha256"]
    out = run / "publication"
    if out.exists():
        raise FileExistsError("Keep the frozen staging directory; use upload to resume")
    repos = dict(
        model=f"{namespace}/reachy-mini-motion-planner-4b-gesture-v2-20261116",
        adapters=f"{namespace}/reachy-mini-motion-planner-4b-gesture-lora-v2-20261116",
        dataset=f"{namespace}/reachy-mini-motion-augmentation-v2-20261116",
    )
    for kind in repos:
        (out / kind).mkdir(parents=True)
    attach_upstream(base / "upstream")
    tasks = {t["id"]: t for t in read_rows(run / "export-numeric/tasks.jsonl")}
    contract = dict(name=CONTRACT, system_message=messages(next(iter(tasks.values())))[0]["content"],
        user_format="<instruction>\\ncurrent_pose=<JSON with sorted keys>",
        current_pose_fields=list(next(iter(tasks.values()))["origin"]), angles="degrees", translation="metres",
        enable_thinking=False, eos_token_id=[248046, 248044], max_new_tokens=512, do_sample=False)
    public_selection = dict(selected=selection["selected"]["name"], selection_order=selection["selection_order"],
        candidates=[dict(name=o["name"], metrics=o["metrics"]) for o in selection["candidates"]],
        selected_adapter_sha256=selection["adapter_sha256"])
    results = dict(analysis=analysis, selection=public_selection, export_smoke=smoke,
        base_model=MODEL, base_revision=REVISION, upstream_revision=UPSTREAM,
        generator_sha256=sha(base / "bundle/generator.pt"), reward_version="raw-clearance-gesture-v2",
        tasks_sha256=sha(run / "export-numeric/tasks.jsonl"), judge_used_for_training=False)
    counts, configs = {}, []

    def dataset_config(name, splits, default=False):
        counts[name] = {}
        files = []
        for split, records in splits.items():
            safe_text(records)
            path = out / "dataset/data" / name / (split + ".parquet")
            path.parent.mkdir(parents=True, exist_ok=True)
            Dataset.from_list(records).to_parquet(str(path))
            assert len(Dataset.from_parquet(str(path))) == len(records)
            counts[name][split] = len(records)
            files.append(dict(split=split, path=str(path.relative_to(out / "dataset"))))
        configs.append(dict(config_name=name, data_files=files, **({"default": True} if default else {})))

    dataset_config("tasks", {s: [t for t in tasks.values() if t["split"] == internal]
        for s, internal in (("train", "train"), ("validation", "dev"), ("test", "test"))}, True)
    targets = read_rows(run / "export-numeric/sft-rank0.jsonl")
    dataset_config("sft", {"train": [dict(task_id=r["task"]["id"], group_id=r["task"]["group_id"],
        family=r["task"]["family"], current_pose=r["task"]["origin"], gesture_spec=r["task"]["gesture_spec"],
        messages=messages(r["task"]) + [dict(role="assistant", content=r["completion"])],
        reward=r["reward"], selection="numeric") for r in targets]})

    def flatten(row, task, index, model="", state="actual"):
        result = row.get("result", row)
        draws = result["rows"]
        return dict(record_id=index, task_id=task["id"], group_id=task["group_id"], family=task["family"],
            instruction=task["instruction"], current_pose=task["origin"],
            prompt_pose=row.get("prompt_origin", task["origin"]), model=model, prompt_state=state,
            step=row.get("step", -1), completion=row["completion"], valid=result["valid"],
            recipe=result.get("recipe", ""), error=result.get("error", ""), reward=result["reward"],
            v2_eligible=sum(d.get("v2_eligible", False) for d in draws) / 2,
            raw_safe=sum(d["raw"]["safe"] for d in draws) / 2,
            useful_safe=sum(d["useful_safe"] for d in draws) / 2,
            semantic_played=sum(d["semantic_played"] for d in draws) / 2,
            replay_metrics_json=json.dumps(draws, sort_keys=True))

    candidates = read_rows(run / "export-numeric/sft-candidates-rank0.jsonl")
    candidate_rows = []
    for i, row in enumerate(candidates):
        task = tasks[row["group_id"] + "/" + row["state"] + "/0"]
        public = flatten(row, task, i, model="teacher")
        public["candidate_id"] = row["id"]
        public["cross_state_result_json"] = json.dumps(row.get("cross_state_result"), sort_keys=True)
        candidate_rows.append(public)
    dataset_config("candidate_screening", {"train": candidate_rows})
    rollouts = [r for p in sorted((run / "grpo-numeric").glob("rewards-rank*.jsonl")) for r in read_rows(p)]
    dataset_config("grpo_rollouts", {"train": [flatten(r, tasks[r["task_id"]], i, model="grpo-training")
                                                  for i, r in enumerate(rollouts)]})
    evaluations = dict(validation=[], test=[])
    for name in sorted(analysis["summaries"]):
        split = "test" if "test" in name else "validation"
        for path in sorted((run / name).glob("eval-rank*.jsonl")):
            for r in read_rows(path):
                evaluations[split].append(flatten(r, tasks[r["task_id"]], len(evaluations[split]),
                    model=name, state="permuted" if "permuted" in name else "actual"))
    dataset_config("evaluations", evaluations)
    judged = []
    for path in sorted((run / "judged").glob("*.json")):
        value = json.loads(path.read_text())
        for state, pair in value["verdicts"].items():
            result = pair["result"]
            judged.append(dict(group_id=value["group_id"], state=state, candidate_a=pair["a"], candidate_b=pair["b"],
                winner=result["winner"], order_consistent=result["order_consistent"], confidence=result["confidence"],
                used_for_training=False, human_calibrated=False,
                forward_json=json.dumps(result["forward"]["result"], sort_keys=True),
                reverse_json=json.dumps(result["reverse"]["result"], sort_keys=True)))
    dataset_config("judge_diagnostics", {"train": judged})
    assert counts["sft"]["train"] == analysis["sft_rows"] == 80
    assert counts["candidate_screening"]["train"] == 310
    assert counts["grpo_rollouts"]["train"] == analysis["rollout_rows"] == 1600
    assert counts["judge_diagnostics"]["train"] == 23

    for path in (run / "exported-text-planner").iterdir():
        if path.is_file() and path.suffix in (".safetensors", ".json", ".jinja", ".model", ".txt"):
            target = out / "model" / path.name
            if path.suffix == ".json":
                value = json.loads(path.read_text())
                if isinstance(value, dict):
                    value.pop("_name_or_path", None)
                    if "adapter" in value:
                        value["adapter"] = repos["adapters"]
                safe_text(value)
                write_json(target, value)
            else:
                os.link(path, target)
    for folder, checkpoint in (("", adapter), ("sft-baseline", run / "sft-numeric/final")):
        target = out / "adapters" / folder
        target.mkdir(exist_ok=True)
        os.link(checkpoint / "adapter_model.safetensors", target / "adapter_model.safetensors")
        value = json.loads((checkpoint / "adapter_config.json").read_text())
        value["base_model_name_or_path"], value["revision"] = MODEL, REVISION
        safe_text(value)
        write_json(target / "adapter_config.json", value)
    shutil.copyfile(source / "research/motion-tuning/motion_tuning/model.py", out / "adapters/text_decoder.py")
    manifests = {stage: json.loads((run / (stage + "-numeric") / "manifest.json").read_text())
                 for stage in ("sft", "grpo")}
    configuration = {stage: m["config"] for stage, m in manifests.items()}
    configuration.update(world_size=8, packages=manifests["grpo"]["packages"],
        augmentation=json.loads((run / "manifest.json").read_text())["config"], judge_used_for_training=False)
    table = "| Held-out metric | Previous v1 RL | New SFT | Selected v2 adapter | Merged v2 |\n|---|---:|---:|---:|---:|\n"
    sft_name = "sft-test" if "sft-test" in analysis["summaries"] else "selected-test"
    for label, metric in (("Full v2 task and safety success", "v2_eligible"), ("Original useful/safe predicate", "useful_safe"),
                          ("Raw path safe", "raw_safe"), ("Played gesture predicate", "semantic_played")):
        values = [analysis["summaries"][n][metric] for n in ("previous-grpo-test", sft_name, "selected-test", "merged-test")]
        table += "| " + label + " | " + " | ".join(f"{v:.2%}" for v in values) + " |\n"
    state = analysis["comparisons"]["selected_actual_minus_permuted"]["v2_eligible"]
    delta = analysis["comparisons"]["selected_minus_previous"]["v2_eligible"]
    sft_success = analysis["summaries"][sft_name]["v2_eligible"]
    rl_success = analysis["summaries"]["selected-test"]["v2_eligible"]
    sft_finding = (f"Augmented SFT achieved higher held-out full task/safety success ({sft_success:.2%}) "
        f"than the development-selected RL adapter ({rl_success:.2%}). RL increased raw safety while "
        "reducing gesture recognition. The published root preserves the original development selection; "
        f"the SFT comparison adapter is available in the [adapters repository](https://huggingface.co/{repos['adapters']}/tree/main/sft-baseline). "
        "No checkpoint was reselected using test results."
        if sft_success > rl_success else "The supervised comparison is retained in sft-baseline/.")
    common = f"""
**Main finding:** {sft_finding}

This is a numerical research pilot using a frozen motion generator, kinematics, chronological replay,
clearance and controller checks. No physical robot was tested. Runtime motion guards remain necessary.

GPT-6.1 Terra (low) generated paired-state recipes and paraphrases, with one repair round using numerical
feedback: 115 calls, 310 candidates, 40 accepted state cases from 80 attempted. SFT uses 80 rows
(two paraphrases per accepted state), across ten families. Coverage is uneven and only three paired
groups pass their own origin while mutually failing at the other origin. Training started from the
original pinned planner: 20 SFT updates followed by 50 GRPO updates, BF16, rank-16 LoRA, eight A100s.
The 22M flow generator remains frozen. This is a single training seed and a small controlled pilot.

The reward retains bounded numerical violation penalties. Only when raw and played paths are safe,
it adds twice the minimum raw/played gesture fidelity plus twice full task success. Fidelity includes
amplitude, direction or reversals, duration and endpoint. Invalid outputs score -10. Two generator
draws are combined as half their mean plus half their minimum; training uses fresh paired step seeds.

**The qualitative judge was excluded.** Luna (medium), checked in both presentation orders, yielded
17 unscorable results out of 23 pairs; only 14/23 were order-consistent. Six usable pairs fall short of
the 25-covered-pair minimum. No human calibration or judge reward training took place.

Selected checkpoint: **{analysis['selected']}**, chosen using development results before opening test.
The merged BF16 export was reloaded and evaluated separately; rounding can change greedy output.

{table}

Test contains 40 prompts but only ten independent task groups, one per family. Each group has two
starting poses and two paraphrases; each prompt has two paired generator draws. The exploratory
bootstrap keeps each entire group together (20,000 draws). Selected-minus-previous full success:
{delta['difference'] * 100:.2f} percentage points, 95% interval
{[round(x * 100, 2) for x in delta['cluster_bootstrap_95_ci']]}.
Correct-minus-swapped starting-pose full success for the adapter:
{state['difference'] * 100:.2f} points, interval
{[round(x * 100, 2) for x in state['cluster_bootstrap_95_ci']]}.
These narrow comparisons do not establish general state reasoning or physical safety.

All tasks use settled poses, without velocity or interruption handling. Known gesture families are
shared across splits, while task groups, poses and generator seeds are separated. There is no
within-family test-group replication, second training seed, human-rated naturalness result or
physical jam-rate measurement. Once public, these splits are reproduction benchmarks rather than
unseen tests for subsequent development. Per-family breakdowns and paired intervals are in results.json.
"""
    for kind in repos:
        target = out / kind
        shutil.copyfile(base / "upstream/LICENSE", target / "LICENSE")
        (target / "NOTICE").write_text(f"Derived from {MODEL} ({REVISION}), based on Qwen/Qwen3.5-4B.\n"
            f"Generator/DSL: pham-tuan-binh/reachy-motion-generator ({UPSTREAM}), Apache-2.0.\n"
            "Changes: state-conditioned prompt, synthetic task specs and data, planner LoRA SFT/GRPO, text-only extraction.\n"
            "Synthetic teacher/judge responses are retained as research data, not human annotations.\n")
        write_json(target / "prompt_contract.json", contract)
        write_json(target / "results.json", results)
        write_json(target / "training-config.json", configuration)
    for kind in ("model", "adapters"):
        meta = dict(license="apache-2.0", language=["en"], base_model=MODEL,
            library_name="transformers" if kind == "model" else "peft", pipeline_tag="text-generation",
            datasets=[repos["dataset"]], tags=["robotics", "reachy-mini", "grpo", "synthetic", "research-pilot"])
        intro = ("Standalone merged BF16 text-only Qwen3_5ForCausalLM; vision and MTP are excluded.\n"
                 if kind == "model" else "LoRA for the extracted text decoder. Root is the dev-selected adapter; "
                 "sft-baseline/ contains its supervised baseline. Not a drop-in adapter for the multimodal wrapper.\n")
        usage = (f"""
## Input and output

Use the exact system message in prompt_contract.json, then instruction + `\\ncurrent_pose=` + sorted-key
pose JSON. Apply the tokenizer chat template with enable_thinking=False and add_generation_prompt=True.
Generate greedily, at most 512 new tokens, with both EOS IDs [248046, 248044]. Pose angles are degrees,
translations metres; recipe height is millimetres. Recipe angles are relative to the settled initial
pose after downstream anchoring. Output JSON has idea and recipe fields. This model emits recipes,
not motor commands. Tested versions are in training-config.json.

Model: https://huggingface.co/{repos['model']}

Adapters: https://huggingface.co/{repos['adapters']}

Dataset: https://huggingface.co/datasets/{repos['dataset']}

Original planner: https://huggingface.co/{MODEL}/tree/{REVISION}

Generator/DSL: https://github.com/pham-tuan-binh/reachy-motion-generator/tree/{UPSTREAM}
""")
        if kind == "adapters":
            usage += f"""
## Load adapter

```python
import sys
from huggingface_hub import snapshot_download
from peft import PeftModel
adapter = snapshot_download({repos['adapters']!r})
sys.path.insert(0, adapter)
from text_decoder import load_text_model, load_tokenizer
base = snapshot_download({MODEL!r}, revision={REVISION!r})
model = PeftModel.from_pretrained(load_text_model(base), adapter).to('cuda').eval()
tokenizer = load_tokenizer(base)
```

To load the supervised comparison, pass `adapter + '/sft-baseline'` instead of `adapter`
to PeftModel.from_pretrained, starting with a fresh load_text_model(base).
"""
        else:
            usage += f"""
## Load model

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained({repos['model']!r}, dtype=torch.bfloat16, device_map='auto')
tokenizer = AutoTokenizer.from_pretrained({repos['model']!r})
```
"""
        (out / kind / "README.md").write_text("---\n" + yaml.safe_dump(meta, sort_keys=False)
            + "---\n\n# Reachy Mini augmented gesture pilot v2\n\n" + intro + common + usage)
    meta = dict(license="apache-2.0", language=["en"], tags=["synthetic", "robotics", "reinforcement-learning"], configs=configs)
    (out / "dataset/README.md").write_text("---\n" + yaml.safe_dump(meta, sort_keys=False)
        + "---\n\n# Reachy Mini synthetic motion augmentation v2\n\n"
        + "| Configuration | Splits and counts |\n|---|---|\n"
        + "".join(f"| {name} | {', '.join(f'{s}: {n}' for s, n in splits.items())} |\n" for name, splits in counts.items())
        + "\nOnly sft contains accepted targets. Candidate and rollout rows include unsafe failures. "
        "Judge diagnostics are uncalibrated, excluded from training, and are not preference labels. "
        "Evaluation prompt_pose may be deliberately swapped; current_pose remains the true scoring pose. "
        "Full trajectories are omitted; replay_metrics_json contains per-draw numerical diagnostics.\n"
        + common + f"\nSelected model: https://huggingface.co/{repos['model']}\n")
    for kind in repos:
        for path in (out / kind).rglob("*"):
            if path.is_file() and path.suffix in (".json", ".md", ".py", ".txt", ".jinja"):
                safe_text(path.read_text())
            elif path.is_file() and path.suffix == ".safetensors":
                with safe_open(str(path), framework="pt", device="cpu") as tensors:
                    safe_text(tensors.metadata())
    write_json(run / "publication-plan.json", dict(repos=repos, counts=counts,
        files={kind: {str(p.relative_to(out / kind)): sha(p) for p in sorted((out / kind).rglob("*")) if p.is_file()}
               for kind in repos}))
    print(json.dumps(dict(repos=repos, counts=counts), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "upload"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--namespace", default="diwank")
    parser.add_argument("--token-file", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        if args.base is None or args.source is None:
            parser.error("prepare needs --base and --source")
        prepare(args.run, args.base, args.source, args.namespace)
    else:
        if args.token_file is None:
            parser.error("upload needs --token-file")
        upload(args.run, args.token_file)
