"""Prepare and explicitly publish this synthetic pilot; never upload the trial tree."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
from pathlib import Path

from datasets import Dataset
from huggingface_hub import HfApi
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
from safetensors import safe_open


def token_from_file(path):
    values = [m.group(1) for line in path.read_text().splitlines()
              if (m := re.match(r"^\s*(?:export\s+)?HF_TOKEN\s*=\s*(.*)$", line))]
    if len(values) != 1:
        raise ValueError("Expected exactly one HF_TOKEN assignment")
    parts = shlex.split(values[0], comments=True)
    if len(parts) != 1 or not parts[0].startswith("hf_"):
        raise ValueError("Invalid HF_TOKEN assignment")
    return parts[0]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_text(value):
    text = json.dumps(value)
    if any(x in text for x in ("/lambda/", "/home/ubuntu/", "/home/diwank/", "130.61.109.117")):
        raise ValueError("Private machine metadata reached the public staging area")
    if re.search(r"hf_[A-Za-z0-9]{16,}", text):
        raise ValueError("Credential-like value reached the public staging area")


def prepare(root, namespace):
    out = root / "publication"
    if out.exists():
        raise FileExistsError("Use a fresh publication directory; inspect existing staging first")
    final = json.loads((root / "final-evaluation.json").read_text())
    final["summaries"]["eval-test-merged"] = json.loads((root / "eval-test-merged/summary.json").read_text())
    analysis = json.loads((root / "paired-analysis.json").read_text())
    smoke = json.loads((root / "export-smoke.json").read_text())
    assert smoke["valid_recipe"] and smoke["terminated_with_eos"]
    smoke.pop("note", None)  # The release also includes the later full merged-model test.
    assert final["selection"]["overall_best"]["name"] == "grpo-final"
    repos = {"model": f"{namespace}/reachy-mini-motion-planner-4b-safety-grpo-20261116",
             "adapters": f"{namespace}/reachy-mini-motion-planner-4b-safety-lora-20261116",
             "dataset": f"{namespace}/reachy-mini-motion-safety-20261116"}
    for kind in repos:
        (out / kind).mkdir(parents=True)
    attach_upstream(root / "upstream")
    tasks = {t["id"]: t for t in read_rows(root / "tasks.jsonl")}
    sample = next(iter(tasks.values()))
    contract = dict(name=CONTRACT, system_message=messages(sample)[0]["content"],
                    user_format="<instruction>\\ncurrent_pose=<JSON with sorted keys>",
                    current_pose_fields=list(sample["origin"]), angles="degrees", translation="metres",
                    enable_thinking=False, eos_token_id=[248046, 248044],
                    max_new_tokens=384, do_sample=False)
    public_result = dict(selected="grpo-final", selection_split="dev", test_used_for_selection=False,
                         summaries=final["summaries"], paired_analysis=analysis,
                         base_model=MODEL, base_revision=REVISION, upstream_revision=UPSTREAM,
                         generator_sha256=sha(root / "bundle/generator.pt"), reward_version="raw-clearance-task-v1",
                         adapter_sha256=sha(root / "grpo/final/adapter_model.safetensors"),
                         task_sha256=sha(root / "tasks.jsonl"), export_smoke=smoke)
    safe_text(public_result)
    configs = []
    counts = {}

    def dataset_config(name, splits, default=False):
        data_files = []
        counts[name] = {}
        for split, rows in splits.items():
            safe_text(rows)
            path = out / "dataset" / "data" / name / f"{split}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            Dataset.from_list(rows).to_parquet(str(path))
            assert len(Dataset.from_parquet(str(path))) == len(rows)
            counts[name][split] = len(rows)
            data_files.append(dict(split=split, path=f"data/{name}/{split}.parquet"))
        configs.append(dict(config_name=name, data_files=data_files, **({"default": True} if default else {})))

    dataset_config("tasks", {s: [t for t in tasks.values() if t["split"] == internal]
                             for s, internal in [("train", "train"), ("validation", "dev"), ("test", "test")]}, True)
    targets = [x for p in sorted((root / "targets").glob("sft-rank*.jsonl")) for x in read_rows(p)]
    dataset_config("sft", {"train": [dict(task_id=x["task"]["id"], family=x["task"]["family"],
        messages=messages(x["task"]) + [dict(role="assistant", content=x["completion"])],
        current_pose=x["task"]["origin"], reward=x["reward"]) for x in targets]})

    def flatten(row, index, model="", state="actual"):
        task = tasks[row["task_id"]]
        result = row.get("result", row)
        draws = result["rows"]
        return dict(record_id=index, task_id=task["id"], family=task["family"],
                    instruction=task["instruction"], current_pose=task["origin"],
                    prompt_pose=row.get("prompt_origin", task["origin"]),
                    model=model, prompt_state=state, step=row.get("step", -1),
                    completion=row["completion"], valid=result["valid"], recipe=result.get("recipe", ""),
                    error=result.get("error", ""), reward=result["reward"],
                    useful_safe=sum(x["useful_safe"] for x in draws)/2,
                    raw_safe=sum(x["raw"]["safe"] for x in draws)/2,
                    semantic_played=sum(x["semantic_played"] for x in draws)/2,
                    replay_metrics_json=json.dumps(draws, sort_keys=True))

    for name, paths in [("candidate_screening", (root / "targets").glob("sft-candidates-rank*.jsonl")),
                        ("grpo_rollouts", (root / "grpo").glob("rewards-rank*.jsonl"))]:
        rows = [x for p in sorted(paths) for x in read_rows(p)]
        dataset_config(name, {"train": [flatten(x, i) for i, x in enumerate(rows)]})
    evaluations = {"validation": [], "test": []}
    for folder in sorted(root.glob("eval-*")):
        if not (folder / "summary.json").exists():
            continue
        for path in sorted(folder.glob("eval-rank*.jsonl")):
            for row in read_rows(path):
                split = "test" if row["task_id"].startswith("test/") else "validation"
                evaluations[split].append(flatten(row, len(evaluations[split]), folder.name,
                                                   "permuted" if "permuted" in folder.name else "actual"))
    dataset_config("evaluations", evaluations)
    assert counts["sft"]["train"] == 39 and counts["grpo_rollouts"]["train"] == 3200

    # Copy only the explicitly selected model/export files; no trial logs or environment.
    for path in (root / "exported-best-text-planner").iterdir():
        if path.is_file() and path.suffix in (".safetensors", ".json", ".jinja", ".model", ".txt"):
            destination = out / "model" / path.name
            if path.suffix == ".json":
                value = json.loads(path.read_text())
                if isinstance(value, dict):
                    value.pop("_name_or_path", None)
                    if "adapter" in value:
                        value["adapter"] = repos["adapters"]
                safe_text(value)
                write_json(destination, value)
            else:
                os.link(path, destination)
    for folder, source in [("", root / "grpo/final"), ("sft-baseline", root / "sft/final"),
                           ("grpo-step010", root / "milestones/grpo-step010"),
                           ("grpo-step050", root / "milestones/grpo-step050")]:
        target = out / "adapters" / folder
        target.mkdir(exist_ok=True)
        os.link(source / "adapter_model.safetensors", target / "adapter_model.safetensors")
        value = json.loads((source / "adapter_config.json").read_text())
        value["base_model_name_or_path"] = MODEL
        value["revision"] = REVISION
        safe_text(value)
        write_json(target / "adapter_config.json", value)
    shutil.copyfile(Path(__file__).parent / "motion_tuning/model.py", out / "adapters/text_decoder.py")
    for kind in repos:
        target = out / kind
        shutil.copyfile(root / "upstream/LICENSE", target / "LICENSE")
        (target / "NOTICE").write_text(f"Derived from {MODEL} ({REVISION}), based on Qwen/Qwen3.5-4B.\n"
            f"Motion generator and prompt: pham-tuan-binh/reachy-motion-generator ({UPSTREAM}), Apache-2.0.\n"
            "Modified in this release: state-conditioned prompt, synthetic task splits, planner LoRA SFT/GRPO,\n"
            "text-only model extraction and merge. No upstream affiliation or physical safety certification.\n")
        write_json(target / "prompt_contract.json", contract)
        write_json(target / "results.json", public_result)
        write_json(target / "training-config.json", dict(
            sft=json.loads((root / "sft-pilot-config.json").read_text()),
            grpo=json.loads((root / "grpo/manifest.json").read_text())["config"], world_size=8,
            torch="2.15.0", transformers="5.23.0", trl="1.18.0", peft="0.21.3"))
    import yaml
    table = "| Frozen test metric | Base | SFT | GRPO adapter | Merged BF16 model |\n|---|---:|---:|---:|---:|\n"
    for label, key in [("Useful and safe before correction", "useful_safe"), ("Raw path safe", "raw_safe"),
                       ("Played gesture predicate", "semantic_played")]:
        values = [final["summaries"][f"eval-test-{x}"][key] * 100 for x in ("base", "sft", "grpo", "merged")]
        table += f"| {label} | " + " | ".join(f"{v:.2f}%" for v in values) + " |\n"
    state = analysis["comparisons"]["best_actual_minus_permuted"]["useful_safe"]
    delta = analysis["comparisons"]["grpo_minus_sft"]["useful_safe"]
    evidence = (table + f"\n80 held-out tasks, two paired generator draws each. RL-minus-SFT joint success: "
        f"{delta['difference']*100:.2f} percentage points; paired, family-stratified bootstrap 95% interval "
        f"{[round(v*100, 2) for v in delta['percentile_95_ci']]}. Correct-minus-permuted starting pose for the RL adapter: "
        f"{state['difference']*100:.2f} points, interval {[round(v*100, 2) for v in state['percentile_95_ci']]}.\n")
    if state["percentile_95_ci"][0] <= 0 <= state["percentile_95_ci"][1]:
        evidence += "\nThis ablation does **not establish a benefit from the correct starting pose** in this pilot.\n"
    elif state["difference"] < 0:
        evidence += "\nCorrect starting poses underperformed permuted poses; this is not evidence of useful state reasoning.\n"
    else:
        evidence += "\nCorrect starting poses helped in this narrow test; this does not establish general state awareness.\n"
    limitations = """
This is a numerical research pilot, not a robot-ready safety guarantee. Runtime guards remain required.
The safety gain comes with lower gesture success. Metrics use the frozen flow generator, kinematics,
clearance/rate checks and numerical playback; no physical robot was tested. The useful-and-safe metric
requires the gesture before and after playback, duration <=8 seconds, and both raw and played safety.
Primary played-path safety is 100% in all arms because existing guards correct trajectories.

Starting states are settled and mild: roll +/-4 degrees, pitch -7 to +2, body +/-10, head/body yaw
offset +/-3, and zero translations. No velocity, interruption, arbitrary reachable-state coverage,
human-rated naturalness or unseen gesture-family evaluation is included. Ten known gesture families
have separate train/dev/test wording and poses. Confidence intervals condition on one training seed,
the fixed policies, this state distribution and two fixed test generator seeds. Once public, these
splits should be treated as a reproduction benchmark, not an unseen test for further development.
"""
    common = ("\nA 10-step supervised warm-up on 39 accepted recipes (nod, left tilt, upward look), followed by "
        "100 GRPO updates across 320 tasks / ten families. Eight A100 40 GB GPUs, BF16, rank-16 LoRA, "
        "four candidates per group, two paired generator seeds, 3,200 sampled RL completions. "
        "The flow generator is frozen. Checkpoints at steps 10/50/100 were selected on dev joint success; "
        "the final checkpoint won before the test was opened. SFT screening considered 3,840 candidates "
        "from bounded seed recipes and an earlier base-planner candidate pool.\n\n"
        "Reward adds 2 for useful motion and 2 more for useful motion whose raw and played paths pass safety. "
        "Bounded penalties cover clearance, pose/rate limits, IK, downward pitch, delay stress, controller "
        "distortion and duration. Invalid recipes score -10. Two generator draws are aggregated as half "
        "their mean plus half their minimum. Upstream IK projection is omitted before scoring.\n\n" + evidence + limitations)
    for kind in ("model", "adapters"):
        meta = dict(license="apache-2.0", language=["en"], base_model=MODEL,
                    library_name="transformers" if kind == "model" else "peft",
                    pipeline_tag="text-generation", datasets=[repos["dataset"]],
                    tags=["robotics", "reachy-mini", "motion-planning", "grpo", "research-pilot"])
        intro = ("Standalone merged BF16 **text-only** `Qwen3_5ForCausalLM`. Vision and MTP are excluded. "
                 "The merged file was evaluated separately after its reload smoke produced a different recipe "
                 "from the adapter; both results are shown below.\n"
                 if kind == "model" else "LoRA adapters for the extracted text decoder. Root is selected RL step 100; "
                 "`sft-baseline/`, `grpo-step010/`, and `grpo-step050/` preserve comparison checkpoints. "
                 "These are not drop-in adapters for the upstream multimodal wrapper. Use the included "
                 "`text_decoder.load_text_model` on a pinned upstream snapshot before `PeftModel.from_pretrained`.\n")
        (out / kind / "README.md").write_text("---\n" + yaml.safe_dump(meta, sort_keys=False) + "---\n\n"
            "# Reachy Mini motion safety pilot\n\n" + intro + common +
            f"\nModel: https://huggingface.co/{repos['model']}\n\nAdapters: https://huggingface.co/{repos['adapters']}\n\n"
            f"Dataset: https://huggingface.co/datasets/{repos['dataset']}\n\n"
            "## Input and output\n\nUse the exact `system_message` in `prompt_contract.json`; append "
            "`\\ncurrent_pose=` plus sorted-key pose JSON to the instruction. Apply the tokenizer's chat "
            "template with `enable_thinking=False`, `add_generation_prompt=True`. Generate greedily, "
            "max 384 new tokens, with both EOS IDs in the contract. Output is JSON containing `idea` "
            "and `recipe`. Recipe angles are relative to the settled starting pose after anchoring; "
            "pose angles are degrees and translations are metres. The downstream generator's recipe "
            "height channel remains millimetres. This model alone does not produce motor commands.\n\n"
            f"Base: https://huggingface.co/{MODEL}/tree/{REVISION}\n\n"
            f"Generator/DSL: https://github.com/pham-tuan-binh/reachy-motion-generator/tree/{UPSTREAM}\n")
    example = '''"""Generate a recipe only; this does not connect to a robot."""
import json
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = REPO_PLACEHOLDER
contract = json.load(open(hf_hub_download(REPO, "prompt_contract.json")))
tokenizer = AutoTokenizer.from_pretrained(REPO)
model = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.bfloat16, device_map="auto")
pose = dict(roll=0., pitch=-2., yaw=0., body=0., right=-12., left=12., x=0., y=0., z=0.)
messages = [{"role": "system", "content": contract["system_message"]},
            {"role": "user", "content": "Acknowledge with two clear nods.\\ncurrent_pose=" + json.dumps(pose, sort_keys=True)}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=384, do_sample=False,
                            eos_token_id=contract["eos_token_id"], pad_token_id=tokenizer.pad_token_id)
print(tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))
'''.replace("REPO_PLACEHOLDER", repr(repos["model"]))
    compile(example, "example.py", "exec")
    (out / "model/example.py").write_text(example)
    with (out / "model/README.md").open("a") as stream:
        stream.write("\n## Load and generate\n\nThe included `example.py` downloads this model and generates "
                     "one recipe. Tested package versions: torch 2.15.0, transformers 5.23.0, "
                     "accelerate 1.15.0. It never connects to a robot.\n")
    with (out / "adapters/README.md").open("a") as stream:
        stream.write("\n## Load the selected adapter\n\n```python\nimport sys\n"
            "from huggingface_hub import snapshot_download\nfrom peft import PeftModel\n"
            f"adapter = snapshot_download({repos['adapters']!r})\n"
            "sys.path.insert(0, adapter)\nfrom text_decoder import load_text_model, load_tokenizer\n"
            f"base = snapshot_download({MODEL!r}, revision={REVISION!r})\n"
            "model = PeftModel.from_pretrained(load_text_model(base), adapter).to('cuda').eval()\n"
            "tokenizer = load_tokenizer(base)\n```\n\nFor another included checkpoint, pass its "
            "subdirectory to `PeftModel.from_pretrained`. Use the prompt contract and EOS settings above.\n")
    meta = dict(license="apache-2.0", language=["en"], tags=["synthetic", "robotics", "reinforcement-learning"], configs=configs)
    (out / "dataset/README.md").write_text("---\n" + yaml.safe_dump(meta, sort_keys=False) + "---\n\n"
        "# Reachy Mini synthetic motion safety pilot\n\n"
        "Synthetic state-conditioned tasks, verified SFT recipes, candidate screening, GRPO rollouts and "
        "frozen evaluations. No human recordings or physical robot data.\n\n"
        "| Configuration | Splits and counts |\n|---|---|\n" +
        "".join(f"| `{name}` | {', '.join(f'{s}: {n}' for s, n in splits.items())} |\n" for name, splits in counts.items()) +
        "\n`tasks` is the default config. `sft` includes chat messages and accepted completion. "
        "The screening/rollout/evaluation configs include recipes, scalar rewards and `replay_metrics_json` "
        "with per-draw diagnostics. They do not include full per-frame trajectory arrays. "
        "Failed candidates are retained; candidate and rollout rows are not all safe training targets. "
        "Evaluation rows include deliberately permuted prompt poses; `current_pose` remains the true scoring pose.\n" +
        common + f"\nSelected model: https://huggingface.co/{repos['model']}\n\n"
        f"Original planner: https://huggingface.co/{MODEL}\n\n"
        f"Generator/DSL: https://github.com/pham-tuan-binh/reachy-motion-generator/tree/{UPSTREAM}\n")
    for kind in repos:
        for path in (out / kind).rglob("*"):
            if path.is_file() and path.suffix in (".json", ".md", ".py", ".txt", ".jinja"):
                safe_text(path.read_text())
            elif path.is_file() and path.suffix == ".safetensors":
                with safe_open(str(path), framework="pt", device="cpu") as tensors:
                    safe_text(tensors.metadata())
    write_json(root / "publication-plan.json", dict(repos=repos, counts=counts,
        files={kind: {str(p.relative_to(out/kind)): sha(p) for p in sorted((out/kind).rglob('*')) if p.is_file()} for kind in repos}))
    print(json.dumps(dict(repos=repos, counts=counts), indent=2))


def upload(root, token_file):
    plan = json.loads((root / "publication-plan.json").read_text())
    api = HfApi(token=token_from_file(token_file))
    account = api.whoami()["name"]
    assert all(repo.split('/')[0] == account for repo in plan["repos"].values())
    receipt = root / "publication-receipt.json"
    state = json.loads(receipt.read_text()) if receipt.exists() else {}
    for kind in ("dataset", "adapters", "model"):
        repo = plan["repos"][kind]
        repo_type = "dataset" if kind == "dataset" else "model"
        if kind not in state:
            if api.repo_exists(repo, repo_type=repo_type):
                raise RuntimeError(f"Refusing to overwrite an existing repo: {repo}")
            api.create_repo(repo, repo_type=repo_type, private=False)
            state[kind] = dict(repo=repo, repo_type=repo_type, created=True)
            write_json(receipt, state)
        if not state[kind].get("commit"):
            folder = root / "publication" / kind
            actual = {str(p.relative_to(folder)): sha(p) for p in sorted(folder.rglob('*')) if p.is_file()}
            assert actual == plan["files"][kind], "Staged publication changed after review"
            commit = api.upload_folder(repo_id=repo, repo_type=repo_type, folder_path=str(folder),
                                       commit_message="Publish frozen 2026-11-16 motion safety pilot")
            state[kind]["commit"] = commit.oid
            write_json(receipt, state)
            print(json.dumps(state[kind]), flush=True)
    public = HfApi(token=False)
    for kind, item in state.items():
        info = public.repo_info(item["repo"], repo_type=item["repo_type"], revision=item["commit"])
        assert not info.private
        found = {x.rfilename for x in info.siblings}
        assert set(plan["files"][kind]).issubset(found)
        item["public_files_verified"] = True
    write_json(receipt, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "upload"))
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--namespace", default="diwank")
    parser.add_argument("--token-file", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.trial, args.namespace)
    else:
        if args.token_file is None:
            parser.error("--token-file is required for upload")
        upload(args.trial, args.token_file)
