"""Matched head-only SFT with and without the imported emotion demonstrations."""

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from body_gym.policy import Policy, loss
from body_gym.train_conversation import observations


@torch.no_grad()
def encode(policy, roots, work, batch, splits=("train", "validation", "test")):
    # Store per-episode features so an interrupted encoder can resume.
    sources = {}
    sizes = {"train": 48, "validation": 16, "test": 24}
    for split in splits:
        size = sizes[split]
        for source, root in roots.items():
            paths = sorted((root / split).glob("*/episode.json"))
            if source == "core":
                paths = random.Random(62101 + size).sample(paths, size)
            xs, ys = [], []
            for i, path in enumerate(paths):
                cached = work / "features" / source / split / (path.parent.name + ".pt")
                if not cached.exists():
                    cached.parent.mkdir(parents=True, exist_ok=True)
                    pairs = list(observations([path], True, random.Random(731 + i), 8))
                    features = []
                    for j in range(0, len(pairs), batch):
                        features.append(
                            policy.conversation_features(
                                [o for o, _ in pairs[j : j + batch]]
                            )
                            .float()
                            .cpu()
                        )
                    data = dict(x=torch.cat(features), y=[y for _, y in pairs])
                    part = cached.with_suffix(".tmp")
                    torch.save(data, part)
                    part.replace(cached)
                data = torch.load(cached, weights_only=True)
                xs.append(data["x"])
                ys.extend(data["y"])
                if (i + 1) % 8 == 0:
                    print(source, split, i + 1, "/", len(paths), flush=True)
            sources[source, split] = torch.cat(xs), ys
    return sources


@torch.no_grad()
def score(head, data):
    x, y = data
    pred = Policy.unpack(head(x))
    count = pred[0].argmax(1).numpy()
    ref = np.array([row["count"] for row in y])
    mask = np.array([row["axes"] for row in y], bool) & (
        np.arange(4)[None, :, None] < ref[:, None, None]
    )
    targets = np.array([row["target"] for row in y])
    return dict(
        rows=len(y),
        positives=int((ref > 0).sum()),
        continue_rows=int((ref == 0).sum()),
        loss=loss(pred, y).item(),
        recalled=int(((count > 0) & (ref > 0)).sum()),
        false_responses=int(((count > 0) & (ref == 0)).sum()),
        exact_count=float((count == ref).mean()),
        target_mae=float(np.mean(abs(pred[2].numpy() - targets)[mask])),
    )


def train(head, sources, seed, augmented, work):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(head.parameters(), lr=0.00018)
    best = float("inf")
    name = ("mixed" if augmented else "core") + f"-{seed}"
    path = work / (name + ".pt")
    train_core, train_new = sources["core", "train"], sources["recordings", "train"]
    history = []
    for epoch in range(16):
        for _ in range(8):
            original = rng.choice(len(train_core[1]), 48, replace=False)
            extra = rng.choice(len(train_new[1]), 16, replace=False)
            repeat = rng.choice(len(train_core[1]), 16, replace=False)
            supplement, ids = (train_new, extra) if augmented else (train_core, repeat)
            x = torch.cat([train_core[0][original], supplement[0][ids]])
            y = [train_core[1][i] for i in original] + [supplement[1][i] for i in ids]
            error = loss(Policy.unpack(head(x)), y)
            opt.zero_grad(set_to_none=True)
            error.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
        val = {
            s: score(head, sources[s, "validation"])["loss"]
            for s in ("core", "recordings")
        }
        metric = np.mean(list(val.values()))
        history.append(val)
        if metric < best:
            best = metric
            torch.save(head.state_dict(), path)
            best_epoch = epoch + 1
    head.load_state_dict(torch.load(path, weights_only=True))
    return dict(
        seed=seed,
        best_epoch=best_epoch,
        history=history,
        test={s: score(head, sources[s, "test"]) for s in ("core", "recordings")},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("core", "recordings", "checkpoint", "work"):
        p.add_argument(name, type=Path)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument(
        "--new-context",
        type=Path,
        help="score existing fits on a separate held-out context corpus",
    )
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    config = dict(
        core=str(a.core.resolve()),
        recordings=str(a.recordings.resolve()),
        checkpoint=str(a.checkpoint.resolve()),
        sampler=731,
        rows_per_episode=8,
    )
    marker = a.work / "inputs.json"
    if marker.exists() and json.loads(marker.read_bytes()) != config:
        raise ValueError("cached features belong to different inputs")
    marker.write_text(json.dumps(config, indent=2))
    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    policy = Policy(device, a.checkpoint).eval()
    reference = copy.deepcopy(policy.conversation_head).cpu().float()
    if a.new_context:
        context_root = a.new_context.resolve()
        marker = a.work / "new-context-input.txt"
        if marker.exists() and marker.read_text() != str(context_root):
            raise ValueError("new context feature cache belongs to a different corpus")
        marker.write_text(str(context_root))
        context = encode(
            policy, {"new-context": context_root}, a.work, a.batch, ("test",)
        )
        data = context["new-context", "test"]
        result = {"frozen": score(reference, data)}
        for seed in (17, 41):
            for source in ("core", "mixed"):
                name = f"{source}-{seed}"
                reference.load_state_dict(
                    torch.load(a.work / (name + ".pt"), weights_only=True)
                )
                result[name] = score(reference, data)
        (a.work / "new-context-results.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        return
    sources = encode(
        policy, {"core": a.core, "recordings": a.recordings}, a.work, a.batch
    )
    del policy
    torch.set_num_threads(4)
    result = {
        "frozen": {
            s: score(reference, sources[s, "test"]) for s in ("core", "recordings")
        }
    }
    for seed in (17, 41):
        for mixed in (False, True):
            name = ("mixed" if mixed else "core") + f"-{seed}"
            result[name] = train(copy.deepcopy(reference), sources, seed, mixed, a.work)
            print(name, result[name]["test"], flush=True)
            (a.work / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
