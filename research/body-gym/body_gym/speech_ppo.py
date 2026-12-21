"""Clipped PPO on verified, latency-aware conversation rollouts with legacy rehearsal."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from .conversation_env import ConversationGym
from .joint_actions import catalog, template_distribution, template_outputs
from .policy import Policy, actions_from, loss


def decision(raw, table, index=None, z=None):
    discrete = template_distribution(raw, table)
    index = discrete.sample() if index is None else index
    mean = raw[:, 5:].reshape(-1, 4, 20)[:, :, 9:]
    sigma = mean.new_tensor([0.045] * 9 + [0.16, 0.18])
    distribution = Normal(mean, sigma)
    z = distribution.sample() if z is None else z
    n, mask, _, _ = template_outputs(raw, table, index, z)
    active = torch.arange(4, device=raw.device)[None, :] < n.argmax(1)[:, None]
    used = torch.cat(
        [(mask > 0) & active[:, :, None], active[:, :, None].expand(-1, -1, 2)], dim=2
    )
    logp = discrete.log_prob(index) + (distribution.log_prob(z) * used).sum((1, 2))
    return index, z, logp, discrete.entropy()


def advantage(reward, done, value, bootstrap):
    out = torch.zeros_like(reward)
    tail = torch.zeros_like(bootstrap)
    for t in range(len(reward) - 1, -1, -1):
        alive = 1 - done[t]
        delta = reward[t] + 0.99 * alive * bootstrap - value[t]
        tail = delta + 0.99 * 0.95 * alive * tail
        out[t] = tail
        bootstrap = value[t]
    return out


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    cv2.setNumThreads(1)
    policy = Policy("cuda", args.checkpoint).eval()
    if policy.trajectory_policy is not None:
        raise ValueError("speech PPO requires the trainable regression action head")
    data = torch.load(args.supervision, weights_only=True)
    legacy = torch.load(args.legacy_features, weights_only=True)
    table = catalog(data["y"]).cuda()
    policy.templates = table
    policy.config["joint_templates"] = True
    if args.supervised_baseline is not None:
        policy.save(args.supervised_baseline)
    head = policy.conversation_head
    value = nn.Sequential(
        nn.Linear(data["x"].shape[1], 128), nn.Tanh(), nn.Linear(128, 1)
    ).cuda()
    opt = torch.optim.AdamW([*head.parameters(), *value.parameters()], lr=2e-5)
    args.output.mkdir(parents=True, exist_ok=True)
    envs = [
        ConversationGym(
            args.corpus[i % len(args.corpus)],
            args.bakes,
            args.voices,
            reward_mode="events",
            latency_s=args.latency,
            hud=i % 4 == 0,
        )
        for i in range(args.lanes)
    ]
    obs = [e.reset(seed=int(rng.integers(2**31)))[0] for e in envs]
    if args.decisions % args.lanes:
        raise ValueError("decisions must be divisible by lanes")
    progress = []
    steps = 0
    while steps < args.decisions:
        rows = []
        components, admissions, outcomes = Counter(), Counter(), Counter()
        for _ in range(min(args.rollout, (args.decisions - steps) // args.lanes)):
            with torch.no_grad():
                x = policy.conversation_features(obs)
                raw = head(x)
                choices, z, lp, _ = decision(raw, table)
                actions = actions_from(template_outputs(raw, table, choices, z))
                values = value(x).squeeze(1)
            results = [e.step(a) for e, a in zip(envs, actions, strict=True)]
            for action, (_, _, _, _, info) in zip(actions, results, strict=True):
                components.update(info["components"])
                admission = info["rejection"] or (
                    "accepted" if action["count"] else "continue"
                )
                admissions[admission] += 1
                for event in info["outcomes"]:
                    outcomes[(event["kind"], event["success"])] += 1
            obs = [
                e.reset()[0] if end else nxt
                for e, (nxt, _, _, end, _) in zip(envs, results, strict=True)
            ]
            reward = torch.tensor(
                [r[1] for r in results], device="cuda", dtype=torch.float32
            )
            done = torch.tensor(
                [r[3] for r in results], device="cuda", dtype=torch.float32
            )
            rows.append((x, choices, z, lp, values, reward, done))
            steps += args.lanes
        x, choices, z, old, values, reward, done = map(
            torch.stack, zip(*rows, strict=True)
        )
        with torch.no_grad():
            boot = value(policy.conversation_features(obs)).squeeze(1)
            adv = advantage(reward, done, values, boot)
            returns = (adv + values).flatten()
            adv = (adv.flatten() - adv.mean()) / (adv.std(unbiased=False) + 1e-6)
        x, choices, z, old = (
            x.flatten(0, 1),
            choices.flatten(),
            z.flatten(0, 1),
            old.flatten(),
        )
        for _ in range(3):
            for ids in torch.randperm(len(x), device="cuda").split(64):
                raw = head(x[ids])
                _, _, lp, entropy = decision(raw, table, choices[ids], z[ids])
                ratio = (lp - old[ids]).clamp(-12, 12).exp()
                clipped = torch.minimum(
                    ratio * adv[ids], ratio.clamp(0.8, 1.2) * adv[ids]
                )
                idx = rng.integers(len(legacy["y"]), size=len(ids))
                rehearsal = loss(
                    policy.unpack(head(legacy["x"][idx].cuda())),
                    [legacy["y"][j] for j in idx],
                )
                loss_value = (
                    -clipped.mean()
                    + 0.5 * (value(x[ids]).squeeze(1) - returns[ids]).square().mean()
                    - 0.005 * entropy.mean()
                    + 0.25 * rehearsal
                )
                if not torch.isfinite(loss_value):
                    raise ValueError("nonfinite PPO update")
                opt.zero_grad()
                loss_value.backward()
                nn.utils.clip_grad_norm_([*head.parameters(), *value.parameters()], 1.0)
                opt.step()
        progress.append(
            dict(
                decisions=steps,
                mean_reward=float(reward.mean()),
                episodes=int(done.sum()),
                components=dict(components),
                admissions=dict(admissions),
                outcomes={
                    f"{kind}/{int(success)}": n
                    for (kind, success), n in outcomes.items()
                },
            )
        )
        print(steps, progress[-1], flush=True)
        if steps % 4096 == 0 or steps == args.decisions:
            policy.save(args.output)
            (args.output / "ppo.json").write_text(
                json.dumps(
                    dict(seed=args.seed, latency_s=args.latency, updates=progress)
                )
            )
    for e in envs:
        e.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "checkpoint",
        "supervision",
        "legacy_features",
        "bakes",
        "voices",
        "output",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--corpus", type=Path, nargs="+", required=True)
    p.add_argument("--supervised-baseline", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--latency", type=float, required=True)
    p.add_argument("--decisions", type=int, default=32768)
    p.add_argument("--lanes", type=int, default=16)
    p.add_argument("--rollout", type=int, default=32)
    train(p.parse_args())
