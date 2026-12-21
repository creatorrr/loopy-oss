"""Fit a nine-axis action head on causal E4B features, mixing paired and legacy examples."""

import argparse
import json
import random
from pathlib import Path

import cv2
import torch
from scipy.io import wavfile

from .actions import nine
from .conversation import PACKET, sound_window
from .corpus import restore
from .hud import add_dashboard
from .policy import Policy, loss


def observations(paths, paired, rng, per_episode, bakes=None):
    for path in paths:
        ep = json.loads(path.read_bytes())
        base = path.parent
        rows = ep["steps"]
        pos = [i for i, row in enumerate(rows) if row["action"]["count"]]
        neg = [i for i, row in enumerate(rows) if not row["action"]["count"]]
        indices = rng.sample(pos, min(len(pos), per_episode // 2))
        # Sample before/after events as well as genuinely quiet intervals.
        near = sorted(set(i + d for i in indices for d in (-2, -1, 1, 2)) & set(neg))
        indices += rng.sample(near, min(len(near), per_episode // 4))
        indices += rng.sample(
            sorted(set(range(len(rows))) - set(indices)), per_episode - len(indices)
        )
        _, mic = wavfile.read(base / "audio.wav")
        own = wavfile.read(base / "own_audio.wav")[1] if paired else None
        queued = wavfile.read(base / "queued.wav")[1] if "interrupt_at" in ep else None
        for i in indices:
            row = rows[i]
            o = restore(base, row["observation"], mic)
            if paired:
                o["own_audio"] = sound_window(
                    own, round((o["time"][0] + o["preview"]) * 50) * PACKET
                )
                if queued is not None and row["tick"] < ep["interrupt_at"]:
                    full = own.copy()
                    start = ep["playback_start"] * PACKET
                    full[start : start + len(queued)] = queued
                    o["own_audio"] = sound_window(
                        full, round((o["time"][0] + o["preview"]) * 50) * PACKET
                    )
            if bakes and rng.random() < 0.25:
                add_dashboard(o, bakes, ep["room"], ep["perch"])
            yield o, nine(row["action"])


@torch.no_grad()
def features(args, policy, split):
    cv2.setNumThreads(1)
    rng = random.Random(731)
    roots = [args.episodes, *args.extra_episodes]
    paired = [
        p for root in roots for p in sorted((root / split).glob("*/episode.json"))
    ]
    legacy = sorted((args.legacy / split).glob("*/episode.json"))
    if not paired or not legacy:
        raise ValueError(f"missing {split} corpus")
    features, targets = [], []
    for paths, new, per in [
        (paired, True, 8),
        (rng.sample(legacy, len(paired)), False, 4),
    ]:
        batch = []
        for obs, target in observations(paths, new, rng, per, args.bakes):
            batch.append(obs)
            targets.append(target)
            if len(batch) == args.batch:
                features.append(policy.conversation_features(batch).cpu())
                batch = []
        if batch:
            features.append(policy.conversation_features(batch).cpu())
    torch.save(dict(x=torch.cat(features), y=targets), args.work / f"{split}.pt")
    print(split, len(targets), flush=True)


def fit(args, policy):
    data = {}
    for split in ("train", "validation"):
        d = torch.load(args.work / f"{split}.pt", weights_only=True)
        data[split] = (d["x"].cuda(), d["y"])
    if args.corrections:
        extra = torch.load(args.corrections, weights_only=True)
        x, y = data["train"]
        data["train"] = (torch.cat([x, extra["x"].cuda()]), y + extra["y"])
    opt = torch.optim.AdamW(policy.conversation_head.parameters(), lr=0.00045)
    best = float("inf")
    history = []
    for _ in range(45):
        result = {}
        for split, (x, y) in data.items():
            training = split == "train"
            order = torch.randperm(len(y)) if training else torch.arange(len(y))
            total = 0.0
            with torch.set_grad_enabled(training):
                for ids in order.split(64):
                    logits = policy.conversation_head(x[ids])
                    batch_loss = loss(policy.unpack(logits), [y[i] for i in ids])
                    if not torch.isfinite(batch_loss):
                        raise ValueError("nonfinite loss")
                    if training:
                        opt.zero_grad()
                        batch_loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            policy.conversation_head.parameters(), 1
                        )
                        opt.step()
                    total += batch_loss.item() * len(ids)
            result[split] = total / len(y)
        history.append(result)
        if result["validation"] < best:
            best = result["validation"]
            policy.save(args.output)
    (args.output / "conversation-training.json").write_text(
        json.dumps(
            dict(rows={k: len(y) for k, (_, y) in data.items()}, history=history),
            indent=2,
        )
    )
    print("best validation", best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("episodes", "legacy", "checkpoint", "work", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--bakes", type=Path)
    p.add_argument("--corrections", type=Path)
    p.add_argument("--extra-episodes", nargs="+", type=Path, default=[])
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    cache_marker = args.work / "input-corpora.json"
    corpus_key = dict(
        episodes=[str(p.resolve()) for p in (args.episodes, *args.extra_episodes)],
        legacy=str(args.legacy.resolve()),
        bakes=str(args.bakes.resolve()) if args.bakes else None,
    )
    if cache_marker.is_file() and json.loads(cache_marker.read_bytes()) != corpus_key:
        p.error(
            "feature cache belongs to a different corpus; choose a fresh work directory"
        )
    if (
        args.extra_episodes
        and not cache_marker.is_file()
        and any(args.work.glob("*.pt"))
    ):
        p.error(
            "choose a fresh work directory when adding a corpus to an older feature cache"
        )
    cache_marker.write_text(json.dumps(corpus_key, indent=2))
    torch.manual_seed(630)
    policy = Policy("cuda", args.checkpoint).eval()
    if policy.conversation_head is None:
        policy.enable_conversation()
    for split in ("train", "validation"):
        if not (args.work / f"{split}.pt").exists():
            features(args, policy, split)
    fit(args, policy)
