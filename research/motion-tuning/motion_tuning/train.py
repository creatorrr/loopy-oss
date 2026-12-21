"""SFT/GRPO entrypoint, one process per GPU via torchrun. No robot imports."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import time
from pathlib import Path

import torch
from datasets import Dataset
from transformers import TrainerCallback, set_seed
from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

from .core import (
    CONTRACT,
    REVISION,
    attach_upstream,
    digest,
    messages,
    read_rows,
    require_prepared,
    write_json,
)
from .model import add_adapter, load_text_model, load_tokenizer
from .reward import REWARD_VERSION, MotionReward, TrajectoryScorer


class WallTimeLimit(TrainerCallback):
    def __init__(self, seconds):
        self.seconds = seconds
        self.started = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.started = time.monotonic()

    def on_step_end(self, args, state, control, **kwargs):
        stop = int(time.monotonic() - self.started >= self.seconds)
        if torch.distributed.is_initialized():
            flag = torch.tensor(stop, device=args.device)
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
            stop = flag.item()
        if stop:
            control.should_training_stop = True
            control.should_save = True
        return control


def render(task, tokenizer, limit):
    text = tokenizer.apply_chat_template(messages(task), tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if len(tokenizer.encode(text, add_special_tokens=False)) > limit:
        raise ValueError(f"Prompt exceeds {limit} tokens: {task['id']}; refusing silent state truncation")
    return text


def make_trainer(stage, model, tokenizer, dataset, cfg, out, reward=None, cpu=False):
    common = dict(output_dir=str(out), learning_rate=cfg["learning_rate"], max_steps=cfg["max_steps"],
                  per_device_train_batch_size=cfg["micro_batch"], gradient_accumulation_steps=cfg["gradient_accumulation"],
                  bf16=not cpu, use_cpu=cpu, gradient_checkpointing=True,
                  gradient_checkpointing_kwargs={"use_reentrant": False}, optim="adamw_torch",
                  max_grad_norm=1., warmup_steps=cfg["max_steps"] // 20, lr_scheduler_type="cosine", logging_steps=1,
                  save_steps=cfg["save_steps"], save_total_limit=3, report_to="none", seed=cfg["seed"],
                  remove_unused_columns=False, ddp_find_unused_parameters=False,
                  dataloader_num_workers=0, ddp_timeout=1800)
    callbacks = [WallTimeLimit(cfg["max_seconds"])]
    if stage == "sft":
        args = SFTConfig(**common, max_length=cfg["max_length"], packing=False,
                         completion_only_loss=True, dataset_num_proc=None)
        return SFTTrainer(model=model, args=args, processing_class=tokenizer,
                          train_dataset=dataset, callbacks=callbacks)
    args = GRPOConfig(**common, num_generations=cfg["num_generations"],
                      max_completion_length=cfg["max_completion_length"],
                      temperature=.8, top_p=.95, beta=cfg["beta"], loss_type="dr_grpo",
                      scale_rewards="batch", mask_truncated_completions=True,
                      use_vllm=False, chat_template_kwargs={"enable_thinking": False})
    return GRPOTrainer(model=model, args=args, processing_class=tokenizer,
                       train_dataset=dataset, reward_funcs=reward, callbacks=callbacks)


def load_sft_targets(data_dir, tasks_path, train_tasks):
    paths = sorted(data_dir.glob("sft-rank[0-9]*.jsonl"))
    summaries = [json.loads(p.read_text()) for p in sorted(data_dir.glob("sft-summary-rank*.json"))]
    if not summaries:
        raise ValueError("SFT target generation has no completion receipts")
    prepared_world = summaries[0]["world_size"]
    if ({s["rank"] for s in summaries} != set(range(prepared_world))
            or len(summaries) != prepared_world or len(paths) != prepared_world
            or any(s["world_size"] != prepared_world or s["tasks_sha256"] != digest(tasks_path) for s in summaries)
            or sum(s["tasks"] for s in summaries) != len(train_tasks)):
        raise ValueError("Incomplete or mismatched SFT generation shards")
    for receipt in summaries:
        target = data_dir / f"sft-rank{receipt['rank']}.jsonl"
        details = data_dir / f"sft-candidates-rank{receipt['rank']}.jsonl"
        if digest(target) != receipt["target_sha256"] or digest(details) != receipt["details_sha256"]:
            raise ValueError("SFT generation files changed after verification")
    targets = [r for p in paths for r in read_rows(p)]
    if len({r["task"]["id"] for r in targets}) != len(targets):
        raise ValueError("Duplicate SFT target task")
    return targets, paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("sft", "grpo"))
    for name in ("upstream", "bundle", "tasks", "config", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--sft-data", type=Path)
    ap.add_argument("--warm-adapter", type=Path)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--cold-start", action="store_true")
    args = ap.parse_args()
    attach_upstream(args.upstream)
    prepared_sha = require_prepared(args.upstream, args.bundle)
    cfg = json.loads(args.config.read_text())
    reward_version = cfg.get("reward_version", REWARD_VERSION)
    scorer_type = TrajectoryScorer
    if reward_version != REWARD_VERSION:
        from .gesture import VERSION, GestureScorer
        if reward_version != VERSION:
            raise ValueError("Unknown reward_version")
        scorer_type = GestureScorer
    rank, size = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if not args.cpu:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required; --cpu is reserved for tiny-model tests")
        torch.cuda.set_device(local_rank)
    if args.stage == "grpo" and not (args.warm_adapter or args.cold_start):
        raise ValueError("Provide the SFT adapter or explicitly choose --cold-start")
    batch = size * cfg["micro_batch"] * cfg["gradient_accumulation"]
    if args.stage == "grpo" and batch % cfg["num_generations"]:
        raise ValueError("Effective batch must be divisible by num_generations")
    tasks = read_rows(args.tasks)
    if len({t["id"] for t in tasks}) != len(tasks) or any(t["contract"] != CONTRACT for t in tasks):
        raise ValueError("Duplicate task ids or wrong state contract")
    train_tasks = [t for t in tasks if t["split"] == "train"]
    set_seed(cfg["seed"])
    path = args.bundle / "planner"
    tok = load_tokenizer(path)
    if args.stage == "sft":
        if args.sft_data is None:
            raise ValueError("--sft-data required")
        targets, paths = load_sft_targets(args.sft_data, args.tasks, train_tasks)
        if len(targets) < cfg.get("min_sft_examples", 32):
            raise ValueError(f"Only {len(targets)} verified SFT examples; inspect acceptance report")
        known = {t["id"]: t for t in train_tasks}
        samples = []
        for row in targets:
            task = row["task"]
            if known.get(task["id"]) != task:
                raise ValueError("SFT target is not from the frozen training tasks")
            prompt = render(task, tok, cfg["max_length"] - cfg["max_completion_length"])
            completion = row["completion"] + tok.eos_token
            if len(tok.encode(prompt + completion, add_special_tokens=False)) > cfg["max_length"]:
                raise ValueError("SFT example exceeds context; refusing target truncation")
            samples.append(dict(prompt=prompt, completion=completion))
    else:
        paths = []
        samples = [dict(prompt=render(t, tok, cfg["max_length"] - cfg["max_completion_length"]), task_id=t["id"])
                   for t in train_tasks]
    if not samples:
        raise ValueError("No training samples")
    manifest = dict(stage=args.stage, config=cfg, world_size=size, contract=CONTRACT,
                    reward_version=reward_version, model_revision=REVISION, prepared_sha256=prepared_sha,
                    warm_sha256={p.name: digest(p) for p in args.warm_adapter.glob("adapter*")} if args.warm_adapter else {},
                    data_sha256=digest(args.tasks), sft_sha256={p.name: digest(p) for p in paths},
                    source_sha256={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
                    packages={p: importlib.metadata.version(p) for p in ("torch", "transformers", "trl", "peft", "accelerate")},
                    warm_adapter=str(args.warm_adapter.resolve()) if args.warm_adapter else None)
    if args.resume:
        previous = json.loads((args.out / "manifest.json").read_text())
        if previous != manifest:
            raise ValueError("Resume manifest differs; use the same code, data, configuration and world size")
    elif rank == 0 and (args.out / "manifest.json").exists():
        raise FileExistsError("Run exists: use --resume or a fresh output directory")
    if rank == 0:
        write_json(args.out / "manifest.json", manifest)
    model = load_text_model(path, torch.float32 if args.cpu else torch.bfloat16)
    model = add_adapter(model, cfg["lora_rank"], cfg["lora_alpha"], args.warm_adapter)
    if rank == 0:
        model.print_trainable_parameters()
    reward = None
    if args.stage == "grpo":
        scorer = scorer_type(args.upstream, args.bundle, "cpu" if args.cpu else f"cuda:{local_rank}")
        reward = MotionReward(scorer, train_tasks, args.out / f"rewards-rank{rank}.jsonl", version=reward_version)
    trainer = make_trainer(args.stage, model, tok, Dataset.from_list(samples), cfg, args.out, reward, args.cpu)
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    trainer.save_model(str(args.out / "final"))
    if trainer.is_world_process_zero():
        tok.save_pretrained(args.out / "final")
        write_json(args.out / "finished.json", dict(global_step=trainer.state.global_step,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated() if not args.cpu else None))


if __name__ == "__main__":
    main()
