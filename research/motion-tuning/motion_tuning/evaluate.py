"""Independent greedy evaluation, shared tasks/seeds for base and tuned policies."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from peft import PeftModel

from .core import (
    REVISION,
    attach_upstream,
    digest,
    read_rows,
    require_prepared,
    write_json,
)
from .model import generation_stop_ids, load_text_model, load_tokenizer
from .reward import REWARD_VERSION, TrajectoryScorer
from .train import render


def summarize(paths):
    rows = [r for path in paths for r in read_rows(path)]
    if len({r["task_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate evaluation tasks")
    den = len(rows)
    if not den:
        raise ValueError("No evaluation rows")
    versions = {r["result"].get("reward_version", REWARD_VERSION) for r in rows}
    if len(versions) != 1:
        raise ValueError("Mixed reward versions in evaluation")
    metrics = {"tasks": den, "valid": sum(r["result"]["valid"] for r in rows) / den,
               "reward": sum(r["result"]["reward"] for r in rows) / den}
    for key, fn in {
        "useful_safe": lambda r: r["useful_safe"],
        "raw_safe": lambda r: r["raw"]["safe"],
        "emitted_safe": lambda r: r["played"]["safe"],
        "semantic_played": lambda r: r["semantic_played"],
        "lagged_clear": lambda r: r["played"]["min_lagged_gap_mm"] >= 3 - 1e-6,
    }.items():
        metrics[key] = sum(sum(fn(x) for x in r["result"]["rows"]) / 2 for r in rows) / den
    if any(r["result"].get("reward_version") == "raw-clearance-gesture-v2" for r in rows):
        metrics["v2_eligible"] = sum(sum(x.get("v2_eligible", False) for x in r["result"]["rows"]) / 2 for r in rows) / den
        metrics["gesture_fidelity"] = sum(sum(min(x["gesture_raw"]["score"], x["gesture_played"]["score"])
            for x in r["result"]["rows"]) / 2 for r in rows) / den
    return metrics


def prompt_tasks(tasks, state_mode):
    """Permute only prompt poses within a family; scoring always uses the real pose."""
    if state_mode == "actual":
        return {task["id"]: task for task in tasks}
    mapped = {}
    if tasks and all("group_id" in task for task in tasks):
        for task in tasks:
            others = [t for t in tasks if t["group_id"] == task["group_id"] and t["state"] != task["state"]]
            if not others or any(t["origin"] != others[0]["origin"] for t in others) or others[0]["origin"] == task["origin"]:
                raise ValueError("Incomplete or inconsistent paired states")
            mapped[task["id"]] = {**task, "origin": others[0]["origin"]}
        return mapped
    for family in sorted({task["family"] for task in tasks}):
        group = sorted((task for task in tasks if task["family"] == family), key=lambda task: task["id"])
        if len(group) < 2:
            raise ValueError("State permutation requires at least two tasks per family")
        for index, task in enumerate(group):
            wrong_origin = group[(index + 1) % len(group)]["origin"]
            if wrong_origin == task["origin"]:
                raise ValueError("State permutation did not change a pose")
            mapped[task["id"]] = {**task, "origin": wrong_origin}
    return mapped


def main():
    ap = argparse.ArgumentParser()
    for name in ("upstream", "bundle", "tasks", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    model_choice = ap.add_mutually_exclusive_group()
    model_choice.add_argument("--adapter", type=Path)
    model_choice.add_argument("--text-model", type=Path, help="Evaluate a standalone merged text-model export")
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--prompt-state", choices=("actual", "permuted"), default="actual")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gesture-metrics", action="store_true", help="V2 specs and paired-state evaluation")
    args = ap.parse_args()
    completion_limit = 512 if args.gesture_metrics else 384
    prompt_limit = 1536 if args.gesture_metrics else 1152
    if args.summarize:
        paths = sorted(args.out.glob("eval-rank*.jsonl"))
        expected = {t["id"] for t in read_rows(args.tasks) if t["split"] == args.split}
        found = {r["task_id"] for p in paths for r in read_rows(p)}
        if found != expected:
            raise ValueError(f"Incomplete evaluation: {len(found)}/{len(expected)} tasks")
        result = summarize(paths)
        write_json(args.out / "summary.json", result)
        print(json.dumps(result, indent=2))
        return
    prepared_sha = require_prepared(args.upstream, args.bundle)
    attach_upstream(args.upstream)
    rank, size = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = f"cuda:{local_rank}" if args.device == "cuda" else args.device
    if args.device == "cuda":
        torch.cuda.set_device(local_rank)
    model_path = args.text_model or args.bundle / "planner"
    tok = load_tokenizer(model_path)
    model = load_text_model(model_path, torch.bfloat16 if args.device == "cuda" else torch.float32)
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.to(device).eval()
    stop_ids = generation_stop_ids(model, tok)
    scorer_type, reward_version = TrajectoryScorer, REWARD_VERSION
    if args.gesture_metrics:
        from .gesture import VERSION, GestureScorer
        scorer_type, reward_version = GestureScorer, VERSION
    scorer = scorer_type(args.upstream, args.bundle, device)
    split_tasks = [t for t in read_rows(args.tasks) if t["split"] == args.split]
    prompts = prompt_tasks(split_tasks, args.prompt_state)
    tasks = split_tasks[rank::size]
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"eval-rank{rank}.jsonl"
    if path.exists():
        raise FileExistsError("Use a fresh evaluation directory")
    write_json(args.out / f"manifest-rank{rank}.json", dict(model_revision=REVISION,
        prepared_sha256=prepared_sha, adapter=str(args.adapter), split=args.split, prompt_state=args.prompt_state,
        text_model=str(args.text_model) if args.text_model else None,
        text_model_sha256={p.name: digest(p) for p in args.text_model.glob("*.safetensors")} if args.text_model else {},
        adapter_sha256={p.name: digest(p) for p in args.adapter.glob("adapter*")} if args.adapter else {},
        source_sha256={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        eos_token_id=stop_ids, max_new_tokens=completion_limit, max_prompt_tokens=prompt_limit, do_sample=False,
        data_sha256=digest(args.tasks), reward=reward_version))
    with path.open("w") as stream, torch.inference_mode():
        for task in tasks:
            prompt_task = prompts[task["id"]]
            prompt = render(prompt_task, tok, prompt_limit)
            encoded = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
            output = model.generate(**encoded, max_new_tokens=completion_limit, do_sample=False,
                                    eos_token_id=stop_ids,
                                    pad_token_id=tok.pad_token_id, use_cache=True)
            text = tok.decode(output[0, encoded.input_ids.shape[1]:], skip_special_tokens=True)
            result = scorer.score(text, task)
            stream.write(json.dumps(dict(task_id=task["id"], family=task["family"],
                                         prompt_origin=prompt_task["origin"], scoring_origin=task["origin"],
                                         completion=text, result=result)) + "\n")
            stream.flush()
            print(f"rank={rank} {task['id']} reward={result['reward']:.3f}", flush=True)


if __name__ == "__main__":
    main()
