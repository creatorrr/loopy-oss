"""Fit the Gemma body policy on temporally stratified decisions from every episode."""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.io import wavfile
from torch.utils.data import DataLoader, Dataset

from .backbones import REVISIONS, checkpoint_config
from .corpus import restore
from .curriculum import PRIMARY_TASKS
from .hud import add_dashboard
from .policy import Policy, loss

SEED = 824


def sample_steps(episode, count, rng):
    steps = episode["steps"]
    if not 2 <= count <= len(steps):
        raise ValueError("sample count must be between 2 and episode length")
    starts = {e["step"] for e in episode["events"]}
    selected = set(starts)
    # Preserve directive onsets, later issued plans, continued plans in flight,
    # and settled holds. Listening samples favor actual speech-offset nods.
    active = [
        i for i, r in enumerate(steps) if r["action"]["count"] and i not in starts
    ]
    if episode["task"] == "listen":
        nods = [i for i in active if steps[i]["action"]["target"][0][1] > 0.03]
        if nods and len(selected) < count:
            selected.add(rng.choice(nods))
    continuing = [
        i
        for i, r in enumerate(steps)
        if not r["action"]["count"] and r["observation"]["remaining"][0] > 0.01
    ]
    held = [
        i
        for i, r in enumerate(steps)
        if i > max(starts)
        and not r["action"]["count"]
        and not r["observation"]["remaining"][0]
    ]
    for group in (active, continuing, held):
        eligible = sorted(set(group) - selected)
        if eligible and len(selected) < count:
            selected.add(rng.choice(eligible))
    rest = sorted(set(range(len(steps))) - selected)
    selected.update(rng.sample(rest, count - len(selected)))
    return sorted(selected)


class Decisions(Dataset):
    def __init__(
        self,
        episodes,
        split,
        bakes,
        per_episode,
        hud_fraction,
        seed=SEED,
        primary_per_episode=None,
        primary_only=False,
    ):
        self.rows = []
        self.bakes = bakes
        rng = random.Random(seed)
        paths = sorted((episodes / split).glob("*/episode.json"))
        design = json.loads((episodes / "design.json").read_text())
        expected = 6 * len(design["tasks"]) * design["groups"][split]
        if len(paths) != expected:
            raise ValueError(f"{split} contains {len(paths)} of {expected} episodes")
        if primary_only:
            paths = paths[: 6 * len(PRIMARY_TASKS) * design["groups"][split]]
        index_hash = hashlib.sha256()
        self.huds = 0
        for path in paths:
            episode = json.loads(path.read_bytes())
            n = (
                primary_per_episode
                if primary_per_episode is not None and episode["task"] in PRIMARY_TASKS
                else per_episode
            )
            indices = sample_steps(episode, n, rng)
            for i in indices:
                hud = rng.random() < hud_fraction
                self.huds += int(hud)
                row = episode["steps"][i]
                self.rows.append(
                    (
                        path.parent,
                        row["observation"],
                        row["action"],
                        episode["room"],
                        episode["perch"],
                        hud,
                        episode["task"],
                        i,
                    )
                )
                index_hash.update(f"{path.parent.name} {i} {int(hud)}\n".encode())
        self.digest = index_hash.hexdigest()
        self.episode_count = len(paths)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path, meta, action, room, perch, hud, task, step = self.rows[idx]
        _, audio = wavfile.read(path / "audio.wav", mmap=True)
        obs = restore(path, meta, audio)
        if hud:
            add_dashboard(obs, self.bakes, room, perch)
        return obs, action, task, path.name, step


def collate(rows):
    return tuple(map(list, zip(*rows, strict=True)))


def init_worker(worker_id):
    del worker_id
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def batches(data, batch, shuffle, workers, seed=SEED):
    return DataLoader(
        data,
        batch_size=batch,
        shuffle=shuffle,
        num_workers=workers,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=collate,
        worker_init_fn=init_worker,
        **({"prefetch_factor": 1} if workers else {}),
    )


@torch.no_grad()
def validation_loss(policy, loader):
    policy.eval()
    total = n = 0
    for obs, actions, *_ in loader:
        total += float(loss(policy(obs), actions)) * len(obs)
        n += len(obs)
    return total / n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("episodes", "bakes", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--per-episode", type=int, default=6)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--hud-fraction", type=float, default=0.25)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--initial-checkpoint", type=Path)
    p.add_argument("--model", choices=REVISIONS)
    p.add_argument("--primary-per-episode", type=int)
    p.add_argument(
        "--primary-only",
        action="store_true",
        help="Reproduce the initial fit on the first 21 families",
    )
    p.add_argument("--lr-scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    model = args.model
    if args.resume and model is None:
        model = json.loads((args.out / "run.json").read_text())["model"]
    backbone = checkpoint_config(args.initial_checkpoint, model)
    cv2.setNumThreads(1)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    train = Decisions(
        args.episodes,
        "train",
        args.bakes,
        args.per_episode,
        args.hud_fraction,
        args.seed,
        args.primary_per_episode,
        args.primary_only,
    )
    valid = Decisions(
        args.episodes,
        "validation",
        args.bakes,
        2,
        args.hud_fraction,
        args.seed + 1,
        primary_only=args.primary_only,
    )
    batch = args.batch
    steps = math.ceil(len(train) / batch)
    # The checkpoint directory also serves the normal Mac inference worker.
    args.out.mkdir(exist_ok=args.resume, parents=True)
    receipt = dict(
        model=backbone["model"],
        revision=backbone["revision"],
        seed=args.seed,
        epochs=1,
        training_episodes=train.episode_count,
        examples=len(train),
        validation_episodes=valid.episode_count,
        validation_examples=len(valid),
        hud_examples=train.huds,
        train_index_sha256=train.digest,
        valid_index_sha256=valid.digest,
        per_episode=args.per_episode,
        batch=batch,
        steps=steps,
        lora_rank=8,
        action_head="multimodal plus directive and pose residual",
    )
    if args.initial_checkpoint:
        receipt.update(
            initial_weights_sha256=hashlib.sha256(
                (args.initial_checkpoint / "head.pt").read_bytes()
            ).hexdigest(),
            initial_checkpoint=str(args.initial_checkpoint),
            lr_scale=args.lr_scale,
            primary_per_episode=args.primary_per_episode,
        )
    config = args.out / "run.json"
    if args.resume and json.loads(config.read_text()) != receipt:
        raise ValueError("resume inputs changed")
    config.write_text(json.dumps(receipt, indent=2))
    snapshots = sorted(args.out.glob("step-[0-9]*"))
    previous = snapshots[-1] if args.resume and snapshots else None
    policy = Policy(
        "cuda",
        previous or args.initial_checkpoint,
        train_adapter=True,
        model=backbone["model"],
    )
    if policy.context_head is None:
        policy.enable_context_head()
    optimizer = torch.optim.AdamW(
        [
            dict(
                params=[p for p in policy.backbone.parameters() if p.requires_grad],
                lr=6e-5,
            ),
            dict(
                params=[*policy.head.parameters(), *policy.context_head.parameters()],
                lr=4e-4,
            ),
        ]
    )
    resumed = 0
    if previous:
        state = torch.load(previous / "optimizer.pt", weights_only=True)
        resumed = state["step"]
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
    print(json.dumps(receipt), flush=True)
    loader = batches(train, batch, True, args.workers, args.seed)
    val_loader = batches(valid, batch, False, args.workers)
    start = time.monotonic()
    policy.train()
    losses = []
    for i, (obs, actions, *_) in enumerate(loader, 1):
        if i <= resumed:
            continue
        scale = min(1.0, i / 50) * (
            0.2 + 0.8 * (0.5 + 0.5 * math.cos(math.pi * i / steps))
        )
        for group, lr in zip(optimizer.param_groups, (6e-5, 4e-4), strict=True):
            group["lr"] = lr * scale * args.lr_scale
        optimizer.zero_grad(set_to_none=True)
        val = loss(policy(obs), actions)
        if not torch.isfinite(val):
            raise ValueError(f"nonfinite training loss at {i}")
        val.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        losses.append(float(val.detach()))
        if i % 20 == 0 or i in (1, steps):
            record = dict(
                step=i,
                steps=steps,
                train_loss=float(np.mean(losses)),
                elapsed_s=round(time.monotonic() - start, 1),
            )
            with (args.out / "train.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            print(record, flush=True)
            losses = []
        if i % 400 == 0 and i < steps:
            target = args.out / f"step-{i:05d}"
            tmp = args.out / f".saving-{i:05d}"
            policy.save(tmp)
            torch.save(
                dict(
                    step=i,
                    optimizer=optimizer.state_dict(),
                    cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),
                ),
                tmp / "optimizer.pt",
            )
            tmp.rename(target)
    final = args.out / "baseline"
    policy.save(final)
    val_loss = validation_loss(policy, val_loader)
    (final / "training.json").write_text(
        json.dumps(
            dict(
                **receipt, validation_loss=val_loss, elapsed_s=time.monotonic() - start
            ),
            indent=2,
        )
    )
    print("final", final, "validation", val_loss, flush=True)


if __name__ == "__main__":
    main()
