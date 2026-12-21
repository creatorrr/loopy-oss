"""Train the adapter using a seeded temporal sample from every demonstration."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

from .corpus import restore
from .policy import MODEL, REVISION, Policy, loss


def examples(root, split, per_episode, rng, *, include_plan_starts=False):
    rows = []
    for path in sorted((root / split).glob("*/episode.json")):
        episode = json.loads(path.read_text())
        steps = episode["steps"]
        if not steps:
            continue
        selected = [
            rng.choice(indices)
            for indices in np.array_split(
                np.arange(len(steps)), min(len(steps), per_episode)
            )
        ]
        if include_plan_starts:
            selected = sorted(
                set(selected)
                | {i for i, row in enumerate(steps) if row["action"]["count"]}
            )
        rows.extend((path.parent, steps[i]) for i in selected)
    rng.shuffle(rows)
    return rows


def batch(rows, hud_bakes=None):
    obs, actions = [], []
    for path, row in rows:
        _, audio = wavfile.read(path / "audio.wav")
        observation = restore(path, row["observation"], audio)
        if hud_bakes:
            from .hud import add_dashboard

            episode = json.loads((path / "episode.json").read_text())
            add_dashboard(observation, hud_bakes, episode["room"], episode["perch"])
        obs.append(observation)
        actions.append(row["action"])
    return obs, actions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--split", default="train")
    ap.add_argument("--per-episode", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument(
        "--hud-bakes",
        type=Path,
        help="Render the sensor dashboard using these room bakes",
    )
    ap.add_argument(
        "--extra-episodes",
        action="append",
        type=Path,
        default=[],
        help="Mix in another episode corpus",
    )
    args = ap.parse_args()
    rng = random.Random(720)
    torch.manual_seed(720)
    rows = examples(args.episodes, args.split, args.per_episode, rng)
    for root in args.extra_episodes:
        rows.extend(
            examples(root, args.split, args.per_episode, rng, include_plan_starts=True)
        )
    if args.extra_episodes:
        rng.shuffle(rows)
    rows = rows[: args.limit]
    if not rows:
        raise ValueError("empty training set")
    policy = Policy("cuda")
    params = [p for p in policy.backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [dict(params=params, lr=1e-4), dict(params=policy.head.parameters(), lr=8e-4)]
    )
    args.output.mkdir(parents=True, exist_ok=True)
    trace = []
    start = time.monotonic()
    for i in range(0, len(rows), args.batch):
        obs, actions = batch(rows[i : i + args.batch], args.hud_bakes)
        optimizer.zero_grad(set_to_none=True)
        value = loss(policy(obs), actions)
        if not torch.isfinite(value):
            raise ValueError("nonfinite loss")
        value.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        trace.append(float(value.detach()))
        if len(trace) % 10 == 0 or i == 0:
            print(
                i + len(obs),
                round(np.mean(trace[-10:]), 4),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    policy.save(args.output)
    (args.output / "training.json").write_text(
        json.dumps(
            dict(
                model=MODEL,
                revision=REVISION,
                seed=720,
                samples=len(rows),
                hud=args.hud_bakes is not None,
                extra_episodes=[str(p) for p in args.extra_episodes],
                steps=len(trace),
                loss=trace,
                elapsed=time.monotonic() - start,
            )
        )
    )
    print("saved", args.output, flush=True)


if __name__ == "__main__":
    main()
