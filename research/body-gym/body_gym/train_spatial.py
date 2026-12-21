"""Fit the E4B action readout on frozen multimodal features and student-state corrections."""

import argparse
import json
import random
from pathlib import Path

import cv2
import torch
from scipy.io import wavfile

from .backbones import E4B, REVISIONS
from .corpus import restore
from .curriculum import TASKS, episode_index
from .hud import add_dashboard
from .policy import Policy, loss
from .train_curriculum import sample_steps


def rows(root, split, corpus):
    rng = random.Random(1411)
    if corpus:
        # Both perches and every task, pace and sign at each selected repeat.
        repeats = (0, 1, 6, 11, 16, 21, 26, 31) if split == "train" else (0, 1)
        paths = [
            root / split / f"{episode_index(split, r, t, c):05d}" / "episode.json"
            for r in repeats
            for t in TASKS
            for c in range(6)
        ]
    else:
        paths = sorted((root / split).glob("*/episode.json"))
    if not paths:
        raise ValueError(f"no {split} episodes in {root}")
    for path in paths:
        ep = json.loads(path.read_bytes())
        _, pcm = wavfile.read(path.parent / "audio.wav")
        indices = sample_steps(ep, 4, rng) if corpus else range(len(ep["steps"]))
        for k in indices:
            row = ep["steps"][k]
            obs = restore(path.parent, row["observation"], pcm)
            yield obs, row["action"], ep["room"], ep["perch"], rng.random() < 0.25


def append_features(policy, result, obs, actions):
    fused = policy.features(obs)
    lang, salient = policy.text_summary(
        [f"{o['instruction']} Affect: {o['affect']}" for o in obs]
    )
    for name, part in [
        ("fused", fused),
        ("language", lang),
        ("salient", salient),
    ]:
        result[name].append(part.to(device="cpu", dtype=torch.float32))
    result["cue"].extend([o.get("sound_direction", [0.0] * 4) for o in obs])
    result["actions"].extend(actions)


@torch.no_grad()
def cache(args):
    policy = Policy("cuda", model=E4B, spatial=True).eval()
    for split in ("train", "validation"):
        result = dict(fused=[], language=[], salient=[], cue=[], actions=[])

        obs, actions = [], []
        for o, a, room, perch, hud in rows(
            args.episodes, split, args.kind == "general"
        ):
            if hud:
                add_dashboard(o, args.bakes, room, perch)
            obs.append(o)
            actions.append(a)
            if len(obs) == args.batch:
                append_features(policy, result, obs, actions)
                obs, actions = [], []
        if obs:
            append_features(policy, result, obs, actions)
        for k in ("fused", "language", "salient"):
            result[k] = torch.cat(result[k])
        result["cue"] = torch.tensor(result["cue"])
        dest = args.output / f"{args.kind}-{split}.pt"
        tmp = dest.with_suffix(".tmp")
        torch.save(result, tmp)
        tmp.replace(dest)
        print(dest, len(result["actions"]), flush=True)


def fit(args):
    policy = Policy("cuda", model=E4B, spatial=True)
    policy.enable_context_head()
    optimizer = torch.optim.AdamW(
        [*policy.head.parameters(), *policy.context_head.parameters()], lr=0.0005
    )
    data = {}
    for split in ("train", "validation"):
        sets = [
            torch.load(args.cache / f"{k}-{split}.pt", weights_only=True)
            for k in ("general", "corrections")
        ]
        data[split] = {
            k: torch.cat([d[k] for d in sets]).to("cuda")
            for k in ("fused", "language", "salient", "cue")
        }
        data[split]["actions"] = [a for d in sets for a in d["actions"]]

    def batch_loss(d, idx):
        fused = d["fused"][idx]
        raw = policy.head(fused)
        logits = policy.context_logits(
            fused, d["language"][idx], d["salient"][idx], raw, d["cue"][idx]
        )
        return loss(policy.unpack(logits), [d["actions"][i] for i in idx])

    history = []
    best = float("inf")
    args.output.mkdir(exist_ok=False, parents=True)
    for epoch in range(1, 31):
        for split in ("train", "validation"):
            training = split == "train"
            d = data[split]
            n = len(d["actions"])
            order = torch.randperm(n) if training else torch.arange(n)
            total = 0.0
            with torch.set_grad_enabled(training):
                for idx in order.split(64):
                    objective = batch_loss(d, idx)
                    if not torch.isfinite(objective):
                        raise ValueError("non-finite readout loss")
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                        objective.backward()
                        torch.nn.utils.clip_grad_norm_(
                            [
                                *policy.head.parameters(),
                                *policy.context_head.parameters(),
                            ],
                            1.0,
                        )
                        optimizer.step()
                    total += float(objective.detach()) * len(idx)
            if training:
                train_loss = total / n
            else:
                val_loss = total / n
        history.append(dict(epoch=epoch, train=train_loss, validation=val_loss))
        if val_loss < best:
            best = val_loss
            best_epoch = epoch
            policy.save(args.output)
    print(best_epoch, best, flush=True)
    (args.output / "training.json").write_text(
        json.dumps(
            dict(
                model=E4B,
                revision=REVISIONS[E4B],
                seed=1411,
                method="Frozen Gemma multimodal backbone with trained waypoint and spatial context heads",
                train=len(data["train"]["actions"]),
                validation=len(data["validation"]["actions"]),
                best_epoch=best_epoch,
                validation_loss=best,
                history=history,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("cache")
    c.add_argument("kind", choices=("general", "corrections"))
    for name in ("episodes", "bakes", "output"):
        c.add_argument(name, type=Path)
    c.add_argument("--batch", type=int, default=8)
    f = sub.add_parser("fit")
    f.add_argument("cache", type=Path)
    f.add_argument("output", type=Path)
    a = p.parse_args()
    torch.manual_seed(1411)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if a.command == "cache":
        a.output.mkdir(exist_ok=True, parents=True)
        cache(a)
    else:
        fit(a)
