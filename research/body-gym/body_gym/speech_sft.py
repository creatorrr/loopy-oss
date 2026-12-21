"""Cache frozen multimodal features by split and fit a conversational warm start."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace

import cv2
import torch

from .policy import Policy
from .train_conversation import fit, observations


def signature(policy, checkpoint):
    adapter = checkpoint / "adapter/adapter_model.safetensors" if checkpoint else None
    digest = hashlib.sha256(adapter.read_bytes()).hexdigest() if adapter else "base"
    return {
        "model": policy.config["model"],
        "revision": policy.config["revision"],
        "adapter": digest,
        "feature_version": 2,
    }


def extract(args, policy):
    cv2.setNumThreads(1)
    rng = random.Random(731)
    for split in ("train", "validation"):
        paths = sorted((args.corpus / split).glob("*/episode.json"))
        if not paths:
            raise ValueError(f"missing {split} in {args.corpus}")
        if args.legacy:
            # Stratify before sampling so every canonical motor family is rehearsed.
            families = {}
            for p in paths:
                task = json.loads(p.read_bytes())["task"]
                families.setdefault(task, []).append(p)
            if len(families) != 24:
                raise ValueError(
                    f"expected the 24-family release, found {len(families)}"
                )
            paths = [
                p for v in families.values() for p in rng.sample(v, min(24, len(v)))
            ]
        batch, features, targets = [], [], []
        for obs, label in observations(
            paths, not args.legacy, rng, args.per_episode, args.bakes
        ):
            batch.append(obs)
            targets.append(label)
            if len(batch) == args.batch:
                with torch.no_grad():
                    features.append(policy.conversation_features(batch).cpu())
                batch.clear()
        if batch:
            with torch.no_grad():
                features.append(policy.conversation_features(batch).cpu())
        payload = dict(
            x=torch.cat(features),
            y=targets,
            source=str(args.corpus.resolve()),
            fingerprint=signature(policy, args.checkpoint),
        )
        tmp = args.work / f"{split}.partial"
        torch.save(payload, tmp)
        tmp.replace(args.work / f"{split}.pt")
        print(split, len(targets), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--model")
    sub = p.add_subparsers(dest="command", required=True)
    x = sub.add_parser("extract")
    x.add_argument("corpus", type=Path)
    x.add_argument("bakes", type=Path)
    x.add_argument("--legacy", action="store_true")
    x.add_argument("--per-episode", type=int, default=8)
    x.add_argument("--batch", type=int, default=20)
    f = sub.add_parser("fit")
    f.add_argument("output", type=Path)
    f.add_argument("sources", type=Path, nargs="+")
    args = p.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(630)
    policy = Policy("cuda", args.checkpoint, model=args.model).eval()
    if policy.conversation_head is None:
        policy.enable_conversation()
    if args.command == "extract":
        extract(args, policy)
        return
    for split in ("train", "validation"):
        shards = [
            torch.load(path / f"{split}.pt", weights_only=True) for path in args.sources
        ]
        if any(s["fingerprint"] != signature(policy, args.checkpoint) for s in shards):
            raise ValueError("incompatible cached backbone or adapter")
        torch.save(
            dict(
                x=torch.cat([s["x"] for s in shards]),
                y=sum((s["y"] for s in shards), []),
            ),
            args.work / f"{split}.pt",
        )
    fit(SimpleNamespace(work=args.work, output=args.output, corrections=None), policy)


if __name__ == "__main__":
    main()
