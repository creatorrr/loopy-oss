"""Stage audited v3 evaluation artifacts; upload only with explicit --upload.

This standalone tool stays outside the frozen evaluation package. It never
trains, evaluates a model, opens a robot connection, or copies the run tree.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import yaml
from analyze_eval_merge_v3 import audit_evaluation
from datasets import Dataset
from huggingface_hub import HfApi, hf_hub_download
from motion_tuning.core import (
    CONTRACT,
    MODEL,
    REVISION,
    UPSTREAM,
    attach_upstream,
    messages,
    read_rows,
    require_prepared,
    write_json,
)
from motion_tuning.eval_v3 import artifact_paths, case_metrics, verify_identity
from publish import safe_text as base_safe_text
from publish import sha, token_from_file
from safetensors import safe_open

VERSION = "motion-eval-merge-v3-publication"
SOURCE_FILES = (
    "motion_tuning/core.py", "motion_tuning/eval_suite_v3.py", "motion_tuning/eval_scoring_v3.py",
    "motion_tuning/eval_v3.py", "motion_tuning/merge_weights.py", "analyze_eval_merge_v3.py",
)
LOCAL_PATH = re.compile(r"(?<![:/<\w])/(?:[A-Za-z0-9_~.][A-Za-z0-9_~.-]*)(?:/[^\s\"'<>;,\]\)}]*)*")
WINDOWS_PATH = re.compile(r"(?<!\w)[A-Za-z]:[\\/](?!/)[^\s\"'<>;,\]\)}]+")
IP_ADDRESS = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def safe_text(value):
    base_safe_text(value)
    text = json.dumps(value, allow_nan=False)
    if re.search(r"sk[-_][A-Za-z0-9_-]{16,}", text):
        raise ValueError("Credential-like value reached the public staging area")


def redact(value):
    """Remove absolute machine paths recursively, including object keys."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            public_key = redact(key)
            if public_key in result:
                raise ValueError("Path redaction would collapse distinct report keys")
            result[public_key] = redact(item)
        return result
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    if isinstance(value, str):
        return IP_ADDRESS.sub("[IP_REDACTED]", WINDOWS_PATH.sub("[PATH_REDACTED]",
            LOCAL_PATH.sub("[PATH_REDACTED]", value)))
    return value


def public_json(path, value):
    value = redact(value)
    safe_text(value)
    write_json(path, value)


def inside(root, relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Publication inputs must use contained relative paths")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("Publication input escapes its root")
    return resolved


def repository_names(namespace):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", namespace):
        raise ValueError("Invalid Hugging Face namespace")
    return dict(dataset=f"{namespace}/reachy-mini-motion-eval-v3-20261116",
                model=f"{namespace}/reachy-mini-motion-planner-4b-merge-v3-20261116")


def file_manifest(folder):
    return {str(p.relative_to(folder)): sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def save_parquet(path, records):
    records = redact(records)
    safe_text(records)
    if not records:
        raise ValueError("Cannot publish an empty dataset split")
    # Dataset.from_list takes top-level keys from the first row. Directional
    # fields must survive even when the first task is a cyclic gesture.
    keys = sorted({key for row in records for key in row})
    normalized = [{key: row.get(key) for key in keys} for row in records]
    path.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(normalized).to_parquet(str(path))
    restored = Dataset.from_parquet(str(path)).to_list()
    if restored != normalized:
        raise ValueError("Parquet round-trip changed task or evaluation fields")


def exact_model(model, identity_path, expected_policy):
    identity = verify_identity(model, identity_path)
    if identity["policy_sha256"] != expected_policy:
        raise ValueError("Selected model identity differs from audited policy")
    actual = {p.name: sha(p) for p in artifact_paths(model)}
    if actual != identity["files"]:
        raise ValueError("Selected model content changed since evaluation")
    if "config.json" not in actual or not {"tokenizer.json", "tokenizer.model"}.intersection(actual):
        raise ValueError("Selected artifact lacks standalone model/tokenizer files")
    for name in actual:
        path = inside(model, name)
        if path.suffix == ".safetensors":
            with safe_open(str(path), framework="pt", device="cpu") as tensors:
                metadata = tensors.metadata()
                safe_text(metadata)
                if redact(metadata) != metadata:
                    raise ValueError("Selected weights contain private machine metadata")
        elif path.suffix in (".json", ".txt", ".jinja"):
            text = path.read_text()
            safe_text(text)
            # Loader files define policy identity and must not be silently redacted.
            # Tokenizer vocabularies legitimately contain absolute-path-looking
            # tokens. Check metadata-bearing loader files, not vocabulary text.
            if name in ("config.json", "generation_config.json", "tokenizer_config.json") and redact(text) != text:
                raise ValueError("Selected loader file contains private machine metadata")
    return identity


def flatten(record, task, stage, policy, roles, prompt_state, index):
    result = record["result"]
    draws = [{k: v for k, v in draw.items() if k != "trajectory"} for draw in result["rows"]]
    value = dict(record_id=index, task_id=task["id"], group_id=task["group_id"],
        family=task["family"], split=task["split"], track=task["track"], state=task["state"],
        state_required=task["state_required"], instruction=task["instruction"], current_pose=task["origin"],
        prompt_pose=record["prompt_origin"], stage=stage, policy=policy["name"],
        policy_sha256=policy["policy_sha256"], roles=roles, prompt_state=prompt_state,
        completion=record["completion"], recipe=result.get("recipe"), error=result.get("error"),
        expected_generator_seeds=result["expected_seeds"], generated_tokens=record.get("generated_tokens"),
        rubric_version=result["rubric_version"], **case_metrics(record))
    value = redact(value)
    value["eval_spec_json"] = json.dumps(redact(task["eval_spec"]), sort_keys=True, allow_nan=False)
    value["replay_metrics_json"] = json.dumps(redact(draws), sort_keys=True, allow_nan=False)
    safe_text(value)
    return value


def prepare(run, base, source, namespace="diwank", review_html=None):
    run, base, source = (Path(p).resolve() for p in (run, base, source))
    out = run / "publication-v3"
    if out.exists():
        raise FileExistsError("Keep existing publication staging; use --upload to resume")
    analysis = json.loads((run / "analysis.json").read_text())
    selection = json.loads((run / "selection.json").read_text())
    test_plan = json.loads((run / "test-plan.json").read_text())
    chosen = selection["selected"]
    candidates = {c["name"]: c for c in selection["candidates"]}
    if (analysis.get("audit_passed") is not True or analysis.get("selection_split") != "dev"
            or analysis["chronology"].get("test_used_for_selection") is not False
            or analysis["selected"] != chosen["name"] or candidates.get(chosen["name"]) != chosen
            or analysis["selected_policy_sha256"] != chosen["policy_sha256"]):
        raise ValueError("Publication requires the audited dev-selected policy")
    if test_plan["roles"] != dict(selected=chosen["name"], sft="linear-0", rl="linear-1"):
        raise ValueError("Test roles differ from selected policy and endpoints")
    test_policies = {c["name"]: c for c in test_plan["policies"]}
    for role, name in analysis["roles"].items():
        if test_policies[name]["policy_sha256"] != candidates[test_plan["roles"][role]]["policy_sha256"]:
            raise ValueError("Canonical test role has a different policy identity")
    if set(analysis["roles"]) != {"selected", "sft", "rl"}:
        raise ValueError("Missing comparison role")
    for name, expected in analysis["source_sha256"].items():
        if sha(inside(source, name)) != expected:
            raise ValueError("Frozen evaluation source changed")
    if require_prepared(base / "upstream", base / "bundle") != analysis["prepared_sha256"]:
        raise ValueError("Prepared generator receipt differs from evaluation")
    prepared = json.loads((base / "prepared.json").read_text())
    generator_sha = sha(base / "bundle/generator.pt")
    if (prepared["revision"] != REVISION or prepared["upstream"] != UPSTREAM
            or prepared["weights"]["generator.pt"] != generator_sha):
        raise ValueError("Pinned generator differs from its verified preparation receipt")
    suite = json.loads((run / "suite/manifest.json").read_text())
    for name, expected in suite["files"].items():
        if sha(inside(run / "suite", name)) != expected:
            raise ValueError("Frozen suite changed since evaluation")
    for key, path in (("config_sha256", run / "config.json"),
                      ("test_tasks_sha256", run / "suite/tasks-test.jsonl"),
                      ("suite_manifest_sha256", run / "suite/manifest.json")):
        if selection[key] != sha(path):
            raise ValueError("Selection inputs changed since audit")
    model = inside(run, chosen["model"])
    identity = exact_model(model, inside(run, chosen["identity"]), chosen["policy_sha256"])
    tasks = {split: read_rows(run / f"suite/tasks-{split}.jsonl") for split in ("dev", "test")}
    indexed = {t["id"]: t for split in tasks.values() for t in split}
    if len(indexed) != sum(map(len, tasks.values())):
        raise ValueError("Duplicate published task IDs")
    evaluations = dict(dev=[], test=[])
    expected_stages = {"dev-" + name for name in candidates}
    expected_stages |= {"test-" + name + suffix for name in test_policies for suffix in ("", "-permuted")}
    if set(analysis["evaluations"]) != expected_stages:
        raise ValueError("Audited evaluations omit an expected comparison")
    for stage in sorted(expected_stages):
        split = "dev" if stage.startswith("dev-") else "test"
        permuted = stage.endswith("-permuted")
        name = stage.removeprefix(split + "-").removesuffix("-permuted")
        candidate = candidates[name]
        directory = inside(run, candidate["dev_directory"] if split == "dev" else "evaluations/" + stage)
        audited = audit_evaluation(directory, run / f"suite/tasks-{split}.jsonl",
            inside(run, candidate["identity"]), split=split,
            scope="state-required" if permuted else "all", prompt_state="permuted" if permuted else "actual")
        if audited["summary"] != analysis["evaluations"][stage]:
            raise ValueError("Evaluation changed after final analysis")
        if (audited["manifest"]["policy_sha256"] != candidate["policy_sha256"]
                or split == "dev" and candidate["metrics"] != audited["summary"]):
            raise ValueError("Candidate identity or dev metrics differ from audited evaluation")
        roles = [role for role, policy in analysis["roles"].items()
                 if candidates[policy]["policy_sha256"] == candidate["policy_sha256"]]
        evaluations[split] += [flatten(row, indexed[row["task_id"]], stage, candidate, roles,
            "permuted" if permuted else "actual", len(evaluations[split]) + i)
            for i, row in enumerate(audited["records"])]

    repos = repository_names(namespace)
    for kind in repos:
        (out / kind).mkdir(parents=True)
    counts, configs = {}, []
    for name, splits in (("tasks", tasks), ("evaluations", evaluations)):
        counts[name], files = {}, []
        for split, records in splits.items():
            public_split = "validation" if split == "dev" else split
            path = out / "dataset/data" / name / f"{public_split}.parquet"
            save_parquet(path, records)
            counts[name][public_split] = len(records)
            files.append(dict(split=public_split, path=str(path.relative_to(out / "dataset"))))
        configs.append(dict(config_name=name, data_files=files, **({"default": True} if name == "tasks" else {})))
    reports = ["analysis.json", "selection.json", "config.json", "test-plan.json", "sweep-plan.json",
               "suite/manifest.json", "merge-analysis/merge-analysis.json"]
    for name in reports:
        public_json(out / "dataset/reports" / name, json.loads(inside(run, name).read_text()))
    if "groups.jsonl" in suite["files"]:
        groups = redact(read_rows(run / "suite/groups.jsonl"))
        safe_text(groups)
        (out / "dataset/reports/suite/groups.jsonl").write_text(
            "".join(json.dumps(group, sort_keys=True, allow_nan=False) + "\n" for group in groups))
    for relative in SOURCE_FILES:
        src = inside(source, "research/motion-tuning/" + relative)
        if src.stat().st_size > 1_000_000:
            raise ValueError("Unexpectedly large publication source file")
        safe_text(src.read_text())
        target = out / "dataset/source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
    if review_html is not None:
        path = Path(review_html).resolve()
        if not path.is_relative_to(run) or path.name != "review.html":
            raise ValueError("Blind review must be the run's review.html file")
        text = path.read_text()
        safe_text(text)
        metadata = re.sub(r"data:image/[^\s\"'<>]+", "[IMAGE]", text)
        if redact(metadata) != metadata or any(key in text for key in ("policy_sha256", "dev_directory", "private/mapping")):
            raise ValueError("Blind review HTML contains private metadata")
        shutil.copyfile(path, out / "dataset/review.html")
    for name in identity["files"]:
        original, target = inside(model, name), out / "model" / name
        try:
            os.link(original, target)
        except OSError:
            shutil.copyfile(original, target)
        if sha(target) != identity["files"][name]:
            raise ValueError("Copied loader file differs from evaluated policy")
    model_manifest = dict(version=VERSION, policy_sha256=identity["policy_sha256"], files=identity["files"],
        selected={key: chosen[key] for key in ("name", "method", "weight")}, exact_evaluated_loader_files=True)
    attach_upstream(base / "upstream")
    sample = next(iter(indexed.values()))
    provenance = analysis["evaluations"]["dev-" + chosen["name"]]["provenance"]
    contract = dict(name=CONTRACT, system_message=messages(sample)[0]["content"],
        user_format="<instruction>\ncurrent_pose=<JSON with sorted keys>",
        current_pose_fields=list(sample["origin"]), angles="degrees", translation="metres",
        enable_thinking=False, eos_token_id=provenance["eos_token_id"],
        max_new_tokens=provenance["max_new_tokens"], do_sample=False)
    results = dict(analysis=analysis, selected_model=model_manifest, base_model=MODEL, base_revision=REVISION,
        upstream_revision=UPSTREAM, generator_sha256=generator_sha,
        endpoint_adapters=dict(repository=f"{namespace}/reachy-mini-motion-planner-4b-gesture-lora-v2-20261116",
                               sft_subfolder="sft-baseline", rl_subfolder="", rl_training_checkpoint=30),
        training_dataset=f"{namespace}/reachy-mini-motion-augmentation-v2-20261116",
        new_training_steps=0, teacher_api_calls=0, judge_api_calls=0, human_ratings_included=False)
    for kind in repos:
        target = out / kind
        shutil.copyfile(base / "upstream/LICENSE", target / "LICENSE")
        (target / "NOTICE").write_text(f"Derived from {MODEL} ({REVISION}), based on Qwen/Qwen3.5-4B.\n"
            f"Motion generator/DSL: pham-tuan-binh/reachy-motion-generator ({UPSTREAM}), Apache-2.0.\n"
            "V3 adds independent evaluation tasks, audited parameter merging and dev selection; no new training.\n")
        public_json(target / "selected-model-manifest.json", model_manifest)
        public_json(target / "prompt_contract.json", contract)
        public_json(target / "results.json", results)
    endpoint = ("The selected artifact is the unchanged augmented SFT endpoint (weight 0). A blend did not win."
                if chosen["weight"] == 0 else "The selected artifact is the unchanged RL endpoint (weight 1)."
                if chosen["weight"] == 1 else f"The selected artifact is a {chosen['method']} parameter blend at weight {chosen['weight']:g} toward RL.")
    table = ""
    for track, label in ((None, "Pooled test: natural + explicit"),
                         ("natural", "Natural instruction test"),
                         ("explicit", "Explicit specification test")):
        table += f"**{label}**\n\n| Frozen test metric | Selected | SFT endpoint | RL endpoint |\n|---|---:|---:|---:|\n"
        summaries = [analysis["evaluations"]["test-" + analysis["roles"][role]]
                     for role in ("selected", "sft", "rl")]
        if track is not None:
            summaries = [summary["by_track"][track] for summary in summaries]
        for metric_label, metric in (("Joint task and safety success", "joint_success"),
                                     ("Raw safety", "raw_safe"), ("Fixed-lag robust success", "robust_success")):
            table += f"| {metric_label} | " + " | ".join(f"{100 * summary[metric]:.2f}%" for summary in summaries) + " |\n"
        table += "\n"
    description = (f"Selected on dev: `{chosen['name']}`. {endpoint}\n\n"
        f"Endpoint adapters: [{namespace}/reachy-mini-motion-planner-4b-gesture-lora-v2-20261116]"
        f"(https://huggingface.co/{namespace}/reachy-mini-motion-planner-4b-gesture-lora-v2-20261116), "
        "using `sft-baseline/` for SFT and the repository root for RL checkpoint 30. "
        f"The earlier training dataset is [{namespace}/reachy-mini-motion-augmentation-v2-20261116]"
        f"(https://huggingface.co/datasets/{namespace}/reachy-mini-motion-augmentation-v2-20261116).\n\n" + table + "\n"
        "This is a numerical research pilot with settled starting poses, four fixed generator draws, and one greedy completion per task. "
        "No physical robot validation, human ratings, or LLM judge scores were used in this evaluation or selection. "
        "The frozen independent rubric is separate from the training reward. Joint success requires raw and played safety plus task success on both traces. "
        "Fixed 250 ms body-lag stress is reported separately. Natural instructions request broad directional holds or explicitly counted cycles; "
        "the explicit track adds numerical constraints and absolute endpoints. Only explicit directional cases support the paired state ablation. "
        "Natural and explicit tracks have distinct requirements and should be reported separately. Fixed wording does not establish linguistic generalization. "
        "Witness trajectories establish numerical feasibility, not realization by the flow generator. V2 results remain historical regression diagnostics.\n\n"
        "No training was performed for v3; previously trained SFT/RL endpoints and parameter blends were evaluated. "
        "Dev selection preceded the held-out test. Intervals resample independent task groups and condition on these fixed policies and generator draws. "
        "After publication these tasks are a reproduction benchmark, not an unseen test for future tuning. Runtime motion guards remain necessary.\n\n"
        "See `results.json` for the audited comparisons and group bootstrap intervals, and `selected-model-manifest.json` for exact loader-file hashes.\n")
    model_meta = dict(license="apache-2.0", language=["en"], base_model=MODEL, library_name="transformers",
        pipeline_tag="text-generation", datasets=[repos["dataset"]], tags=["robotics", "reachy-mini", "model-merging", "research-pilot"])
    (out / "model/README.md").write_text("---\n" + yaml.safe_dump(model_meta, sort_keys=False) + "---\n\n"
        "# Reachy Mini evaluation and merge pilot v3\n\nStandalone BF16 text planner. Loader files are byte-identical to the dev-selected, test-evaluated export.\n\n"
        + description + "\nLoad with `AutoTokenizer.from_pretrained` and `AutoModelForCausalLM.from_pretrained`. "
        "Use the exact system message in `prompt_contract.json`; append a newline followed by `current_pose=` and sorted-key pose JSON to the instruction. "
        "Apply the chat template with `enable_thinking=False` and `add_generation_prompt=True`; use greedy generation and the contract's EOS IDs/token limit. "
        "Output is JSON containing `idea` and `recipe`. Angles are relative offsets after anchoring to current_pose; pose translations are metres and DSL height remains millimetres. "
        "This planner produces recipes, not motor commands.\n")
    dataset_meta = dict(license="apache-2.0", language=["en"], tags=["synthetic", "robotics", "evaluation"], configs=configs)
    (out / "dataset/README.md").write_text("---\n" + yaml.safe_dump(dataset_meta, sort_keys=False) + "---\n\n"
        "# Reachy Mini motion evaluation v3\n\nDeterministic tasks and audited evaluation completions; no training targets or physical recordings.\n\n"
        + "| Configuration | Splits and counts |\n|---|---|\n"
        + "".join(f"| {name} | {', '.join(f'{split}: {count}' for split, count in splits.items())} |\n" for name, splits in counts.items())
        + "\n`validation` corresponds to internal dev. Evaluation rows contain `case_metrics`, flattened into columns, "
        "and per-draw `replay_metrics_json`; captured trajectories are omitted. Invalid completions remain in denominators. "
        "`prompt_pose` can be deliberately permuted; `current_pose` remains the true scoring pose. Completions include failures, not validated motion instructions. "
        "The optional review.html is a blind schematic playback review with no supplied human ratings; its identity mapping is excluded.\n\n"
        + description + f"\nSelected model: https://huggingface.co/{repos['model']}\n")
    for kind in repos:
        for path in (out / kind).rglob("*"):
            if path.is_file() and path.suffix in (".json", ".md", ".py", ".txt", ".jinja", ".html"):
                safe_text(path.read_text())
    files = {kind: file_manifest(out / kind) for kind in repos}
    # Every report and Parquet, plus the exact selected loader artifacts, is verified remotely.
    critical = {kind: [name for name in files[kind] if not name.startswith("source/")]
                for kind in repos}
    plan = dict(version=VERSION, repos=repos, counts=counts, files=files, critical_files=critical,
                selected_policy_sha256=chosen["policy_sha256"], analysis_sha256=sha(run / "analysis.json"))
    write_json(run / "publication-v3-plan.json", plan)
    return plan


def upload(run, env):
    """Publish only staged files and verify their immutable public commit contents."""
    run = Path(run).resolve()
    plan_path, receipt_path = run / "publication-v3-plan.json", run / "publication-v3-receipt.json"
    plan = json.loads(plan_path.read_text())
    namespace = plan["repos"]["model"].split("/")[0]
    if plan["version"] != VERSION or plan["repos"] != repository_names(namespace):
        raise ValueError("Unexpected v3 publication repositories")
    for kind in plan["repos"]:
        if file_manifest(run / "publication-v3" / kind) != plan["files"][kind]:
            raise ValueError("Staged publication changed after preparation")
    state = json.loads(receipt_path.read_text()) if receipt_path.exists() else dict(plan_sha256=sha(plan_path), repositories={})
    if state["plan_sha256"] != sha(plan_path):
        raise ValueError("Publication plan changed since upload began")
    api = HfApi(token=token_from_file(Path(env)))
    if api.whoami()["name"] != namespace:
        raise ValueError("HF token account differs from publication namespace")
    for kind, repo in plan["repos"].items():
        repo_type = "dataset" if kind == "dataset" else "model"
        item = state["repositories"].get(kind)
        if item is None:
            if api.repo_exists(repo, repo_type=repo_type):
                raise RuntimeError("Refusing to overwrite an existing Hugging Face repository")
            api.create_repo(repo, repo_type=repo_type, private=False)
            item = state["repositories"][kind] = dict(repo=repo, repo_type=repo_type, created=True)
            write_json(receipt_path, state)
        if item["repo"] != repo or item["repo_type"] != repo_type:
            raise ValueError("Upload receipt points at a different repository")
        if not item.get("commit"):
            commit = api.upload_folder(repo_id=repo, repo_type=repo_type,
                folder_path=str(run / "publication-v3" / kind),
                commit_message="Publish audited Reachy Mini evaluation and merge pilot v3")
            item["commit"] = commit.oid
            write_json(receipt_path, state)
    public = HfApi(token=False)
    for kind, item in state["repositories"].items():
        info = public.repo_info(item["repo"], repo_type=item["repo_type"], revision=item["commit"], files_metadata=True)
        remote = {file.rfilename: file for file in info.siblings}
        if info.private or not set(plan["files"][kind]).issubset(remote):
            raise ValueError("Published repository is private or missing staged files")
        verified = {}
        for name in plan["critical_files"][kind]:
            expected = plan["files"][kind][name]
            lfs = getattr(remote[name], "lfs", None)
            remote_sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
            if name.endswith((".safetensors", ".bin", ".model")) and remote_sha is not None:
                if remote_sha != expected:
                    raise ValueError("Public model weight hash differs from evaluated artifact")
                verified[name] = dict(sha256=expected, method="public_lfs_sha256")
            else:
                downloaded = Path(hf_hub_download(item["repo"], name, repo_type=item["repo_type"],
                    revision=item["commit"], token=False, force_download=True))
                if sha(downloaded) != expected:
                    raise ValueError("Downloaded publication file hash differs from staged artifact")
                verified[name] = dict(sha256=expected, method="public_download_sha256")
        item.update(public_files_verified=True, verified=verified,
                    verified_at=datetime.now(timezone.utc).isoformat())
        write_json(receipt_path, state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--namespace", default="diwank")
    parser.add_argument("--review-html", type=Path)
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--env", type=Path)
    args = parser.parse_args()
    if args.upload:
        if args.env is None:
            parser.error("--upload requires --env containing HF_TOKEN")
        result = upload(args.run, args.env)
        print(json.dumps({kind: {key: item[key] for key in ("repo", "commit", "public_files_verified")}
                          for kind, item in result["repositories"].items()}, indent=2))
    else:
        if args.base is None or args.source is None:
            parser.error("Preparation requires --base and --source")
        result = prepare(args.run, args.base, args.source, args.namespace, args.review_html)
        print(json.dumps({key: result[key] for key in ("repos", "counts", "selected_policy_sha256")}, indent=2))


if __name__ == "__main__":
    main()
