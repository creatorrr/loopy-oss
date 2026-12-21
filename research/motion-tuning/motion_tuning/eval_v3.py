"""Frozen v3 policy evaluation: independent rubrics, explicit denominators, no training."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from .core import digest, read_rows, write_json


def artifact_paths(model):
    model = Path(model)
    names = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
             "special_tokens_map.json", "chat_template.jinja", "added_tokens.json", "model.safetensors.index.json",
             "vocab.json", "vocab.txt", "merges.txt", "pytorch_model.bin.index.json"}
    return sorted(p for p in model.iterdir() if p.is_file()
                  and (p.name in names or p.suffix in (".safetensors", ".bin", ".model")))


def model_identity(model, destination):
    model = Path(model).resolve()
    paths = artifact_paths(model)
    if not any(p.suffix == ".safetensors" for p in paths):
        raise ValueError("No model weights")
    before = {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in paths}
    hashes = {p.name: digest(p) for p in paths}
    after = {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in artifact_paths(model)}
    if before != after:
        raise ValueError("Model changed during fingerprint")
    result = dict(model=str(model), files=hashes,
        policy_sha256=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        file_stats=after)
    write_json(destination, result)
    return result


def verify_identity(model, path):
    identity = json.loads(Path(path).read_text())
    if str(Path(model).resolve()) != identity["model"]:
        raise ValueError("Model identity belongs to another directory")
    if {p.name for p in artifact_paths(model)} != set(identity["files"]):
        raise ValueError("Model artifact file set changed")
    for name, stats in identity["file_stats"].items():
        p = Path(model) / name
        if [p.stat().st_size, p.stat().st_mtime_ns] != stats:
            raise ValueError(f"Model changed since fingerprint: {name}")
    expected = hashlib.sha256(json.dumps(identity["files"], sort_keys=True).encode()).hexdigest()
    if expected != identity["policy_sha256"]:
        raise ValueError("Invalid policy identity")
    return identity


def task_subset(tasks, split, scope="all"):
    selected = [t for t in tasks if t["split"] == split and (scope == "all" or t["state_required"])]
    if not selected or len({t["id"] for t in selected}) != len(selected):
        raise ValueError("Empty or duplicate evaluation task IDs")
    return selected


def prompt_variants(tasks, mode):
    if mode == "actual":
        return {t["id"]: t for t in tasks}
    mapped = {}
    for task in tasks:
        peers = [t for t in tasks if t["group_id"] == task["group_id"] and t["track"] == task["track"]
                 and t["state"] != task["state"]]
        if len(peers) != 1 or peers[0]["origin"] == task["origin"]:
            raise ValueError("State ablation needs exactly one distinct matched peer")
        mapped[task["id"]] = {**task, "origin": peers[0]["origin"]}
    return mapped


def case_metrics(record):
    result = record["result"]
    seeds = result["expected_seeds"]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Missing or duplicate declared generator seeds")
    draws = result["rows"]
    if result["valid"]:
        if not record.get("terminated_with_eos", False):
            raise ValueError("Valid completion did not terminate with EOS")
        if [r["seed"] for r in draws] != seeds:
            raise ValueError("Valid result has missing, duplicate or reordered draws")
    elif draws:
        raise ValueError("Invalid result must not contain partial draws")
    n = len(seeds)
    m = dict(valid=float(result["valid"]),
             terminated=float(record.get("terminated_with_eos", False)),
             all_draw_joint=float(bool(draws) and all(d["joint_success"] for d in draws)),
             all_draw_robust=float(bool(draws) and all(d["robust_success"] for d in draws)),
             all_draw_raw_safe=float(bool(draws) and all(d["raw"]["safe"] for d in draws)))
    for name, get in {
        "joint_success": lambda d: d["joint_success"],
        "robust_success": lambda d: d["robust_success"],
        "raw_safe": lambda d: d["raw"]["safe"],
        "played_safe": lambda d: d["played"]["safe"],
        "task_raw": lambda d: d["eval_raw"]["success"],
        "task_played": lambda d: d["eval_played"]["success"],
        "raw_lag_clear": lambda d: d["raw"]["min_lagged_gap_mm"] >= 3 - 1e-6,
        "played_lag_clear": lambda d: d["played"]["min_lagged_gap_mm"] >= 3 - 1e-6,
        "legacy_useful_safe": lambda d: d["useful_safe"],
        "legacy_semantic_played": lambda d: d["semantic_played"],
    }.items():
        m[name] = sum(float(get(d)) for d in draws) / n
    # Diagnostics are absent on invalid paths rather than inventing zero severity.
    for name, get in {
        "raw_severity": lambda d: d["raw"]["severity"],
        "played_severity": lambda d: d["played"]["severity"],
        "correction_fraction_proxy": lambda d: d["correction_fraction_proxy"],
        "head_distortion_deg": lambda d: d["head_distortion_deg"],
        "pitch_excess_deg": lambda d: d["pitch_excess_deg"],
    }.items():
        m[name] = sum(float(get(d)) for d in draws) / n if draws else None
    m["worst_raw_gap_mm"] = min(d["raw"]["min_gap_mm"] for d in draws) if draws else None
    m["worst_raw_lag_gap_mm"] = min(d["raw"]["min_lagged_gap_mm"] for d in draws) if draws else None
    m["worst_raw_severity"] = max(d["raw"]["severity"] for d in draws) if draws else None
    return m


def aggregate(records):
    if not records:
        raise ValueError("No records to aggregate")
    values = [case_metrics(r) for r in records]
    output = dict(tasks=len(records), groups=len({r["group_id"] for r in records}),
                  expected_draws=sum(len(r["result"]["expected_seeds"]) for r in records),
                  invalid_tasks=sum(not r["result"]["valid"] for r in records))
    for key in values[0]:
        available = [m[key] for m in values if m[key] is not None]
        if key.startswith("worst_"):
            output[key] = (max(available) if "severity" in key else min(available)) if available else None
        else:
            output[key] = sum(available) / len(available) if available else None
    return output


def validate_manifests(directory, task_file=None):
    paths = sorted(Path(directory).glob("manifest-rank*.json"))
    manifests = [json.loads(p.read_text()) for p in paths]
    if not manifests:
        raise ValueError("Missing rank manifests")
    first = manifests[0]
    size = first["world_size"]
    if len(manifests) != size or {m["rank"] for m in manifests} != set(range(size)):
        raise ValueError("Incomplete or duplicate rank manifests")
    common = {k: v for k, v in first.items() if k != "rank"}
    if any({k: v for k, v in m.items() if k != "rank"} != common for m in manifests):
        raise ValueError("Mixed policy, source, tasks or evaluation settings across ranks")
    for path, manifest in zip(paths, manifests, strict=True):
        if path.name != f"manifest-rank{manifest['rank']}.json":
            raise ValueError("Rank manifest filename mismatch")
    if task_file is not None and common["tasks_sha256"] != digest(task_file):
        raise ValueError("Task file differs from frozen rank manifest")
    return common


def summarize(directory, tasks, split, scope="all", draws=0, prompt_state="actual", task_file=None):
    directory = Path(directory)
    selected = task_subset(tasks, split, scope)
    expected = {t["id"]: t for t in selected}
    manifest = validate_manifests(directory, task_file)
    expected_draws = draws or len(selected[0]["generator_seeds"])
    for key, value in dict(split=split, task_scope=scope, prompt_state=prompt_state, generator_draws=expected_draws).items():
        if manifest[key] != value:
            raise ValueError(f"Summary settings differ from rank manifest: {key}")
    files = sorted(directory.glob("eval-rank*.jsonl"))
    if {p.name for p in files} != {f"eval-rank{r}.jsonl" for r in range(manifest["world_size"])}:
        raise ValueError("Missing or extra evaluation rank files")
    for rank in range(manifest["world_size"]):
        rank_rows = read_rows(directory / f"eval-rank{rank}.jsonl")
        if [r["task_id"] for r in rank_rows] != [t["id"] for t in selected[rank::manifest["world_size"]]]:
            raise ValueError("Evaluation rank does not match its frozen task assignment")
    records = [r for p in sorted(directory.glob("eval-rank*.jsonl")) for r in read_rows(p)]
    if len(records) != len(expected) or {r["task_id"] for r in records} != expected.keys():
        raise ValueError("Incomplete or duplicate evaluation tasks")
    prompts = prompt_variants(list(expected.values()), prompt_state)
    versions = {r["result"]["rubric_version"] for r in records}
    if len(versions) != 1:
        raise ValueError("Mixed rubrics")
    for row in records:
        task = expected[row["task_id"]]
        seeds = task["generator_seeds"][:draws] if draws else task["generator_seeds"]
        if row["result"]["expected_seeds"] != seeds:
            raise ValueError("Evaluation generator seed mismatch")
        for field in ("group_id", "family", "track", "state", "state_required"):
            if row[field] != task[field]:
                raise ValueError(f"Task metadata changed: {field}")
        if row["scoring_origin"] != task["origin"] or row["prompt_origin"] != prompts[task["id"]]["origin"]:
            raise ValueError("Scoring or prompt pose changed")
    result = aggregate(records)
    result.update(rubric_version=next(iter(versions)), split=split, task_scope=scope, prompt_state=prompt_state)
    result["provenance"] = manifest
    for field in ("family", "track"):
        result["by_" + field] = {value: aggregate([r for r in records if r[field] == value])
                                 for value in sorted({r[field] for r in records})}
    grouped = defaultdict(list)
    for row in records:
        grouped[row["group_id"]].append(row)
    result["by_group"] = {g: aggregate(group) for g, group in sorted(grouped.items())}
    write_json(directory / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text-model", type=Path)
    parser.add_argument("--identity", type=Path)
    parser.add_argument("--fingerprint-only", action="store_true")
    for name in ("upstream", "bundle", "tasks"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--task-scope", choices=("all", "state-required"), default="all")
    parser.add_argument("--prompt-state", choices=("actual", "permuted"), default="actual")
    parser.add_argument("--draws", type=int, default=0, help="0 uses all declared seeds; positive uses a fixed prefix")
    parser.add_argument("--replay-workers", type=int, default=2)
    parser.add_argument("--capture-natural", action="store_true", help="Keep traces for first state-a natural task per family")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.fingerprint_only:
        if args.text_model is None:
            parser.error("--text-model required for fingerprint")
        print(json.dumps(model_identity(args.text_model, args.out), indent=2))
        return
    if args.tasks is None or args.draws < 0:
        parser.error("Provide tasks and a nonnegative draw count")
    tasks = read_rows(args.tasks)
    selected = task_subset(tasks, args.split, args.task_scope)
    if any(args.draws > len(t["generator_seeds"]) for t in selected):
        parser.error("Requested more draws than frozen seeds")
    if args.summarize:
        summary = summarize(args.out, tasks, args.split, args.task_scope, args.draws, args.prompt_state, task_file=args.tasks)
        print(json.dumps({k: v for k, v in summary.items() if not k.startswith("by_")}, indent=2))
        return
    if any(x is None for x in (args.upstream, args.bundle, args.text_model, args.identity)):
        parser.error("Evaluation requires upstream, bundle, text model and verified identity")
    import torch

    from .augmentation import source_hashes
    from .core import attach_upstream, require_prepared
    from .eval_scoring_v3 import V3Scorer
    from .model import generation_stop_ids, load_text_model, load_tokenizer
    from .train import render

    prepared_sha = require_prepared(args.upstream, args.bundle)
    attach_upstream(args.upstream)
    identity = verify_identity(args.text_model, args.identity)
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}" if args.device == "cuda" else args.device
    if args.device == "cuda":
        torch.cuda.set_device(device)
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / f"eval-rank{rank}.jsonl"
    if output.exists():
        raise FileExistsError("Use a fresh evaluation directory")
    prompts = prompt_variants(selected, args.prompt_state)
    capture_ids = set()
    if args.capture_natural:
        for family in sorted({t["family"] for t in selected}):
            candidates = sorted(t["id"] for t in selected if t["family"] == family and t["track"] == "natural" and t["state"] == "a")
            if candidates:
                capture_ids.add(candidates[0])
    tokenizer = load_tokenizer(args.text_model)
    model = load_text_model(args.text_model, torch.bfloat16 if args.device == "cuda" else torch.float32).to(device).eval()
    stop_ids = generation_stop_ids(model, tokenizer)
    write_json(args.out / f"manifest-rank{rank}.json", dict(
        policy_sha256=identity["policy_sha256"], identity_sha256=digest(args.identity),
        tasks_sha256=digest(args.tasks), prepared_sha256=prepared_sha, source_sha256=source_hashes(),
        split=args.split, task_scope=args.task_scope, prompt_state=args.prompt_state,
        generator_draws=args.draws or len(selected[0]["generator_seeds"]),
        eos_token_id=stop_ids, max_new_tokens=args.max_new_tokens, do_sample=False,
        max_prompt_tokens=1536, capture_natural=args.capture_natural,
        rank=rank, world_size=world, replay_workers=args.replay_workers))
    scorer = V3Scorer(args.upstream, args.bundle, device=device, replay_workers=args.replay_workers)
    try:
        with output.open("w") as stream, torch.inference_mode():
            for task in selected[rank::world]:
                start = time.monotonic()
                encoded = tokenizer(render(prompts[task["id"]], tokenizer, 1536), return_tensors="pt", add_special_tokens=False).to(device)
                generated = model.generate(**encoded, max_new_tokens=args.max_new_tokens, do_sample=False,
                    eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id, use_cache=True)
                tokens = generated[0, encoded.input_ids.shape[1]:]
                text = tokenizer.decode(tokens, skip_special_tokens=True)
                terminated = bool(len(tokens) and int(tokens[-1]) in stop_ids)
                generation_seconds = time.monotonic() - start
                seeds = task["generator_seeds"][:args.draws] if args.draws else task["generator_seeds"]
                start = time.monotonic()
                result = scorer.score(text, task, seeds=seeds, capture=task["id"] in capture_ids)
                if not terminated:
                    result = {**result, "valid": False, "error": "completion_not_terminated", "rows": []}
                row = dict(task_id=task["id"], **{k: task[k] for k in ("group_id", "family", "track", "state", "state_required")},
                    prompt_origin=prompts[task["id"]]["origin"], scoring_origin=task["origin"],
                    completion=text, generated_tokens=len(tokens), terminated_with_eos=terminated,
                    generation_seconds=generation_seconds, scoring_seconds=time.monotonic() - start, result=result)
                measured = case_metrics(row)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                print(f"rank={rank} {task['id']} joint={measured['joint_success']:.3f} raw_safe={measured['raw_safe']:.3f}", flush=True)
    finally:
        scorer.close()


if __name__ == "__main__":
    main()
