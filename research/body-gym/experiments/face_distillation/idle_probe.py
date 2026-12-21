"""Learn four-second idle outcomes averaged over independent teacher timings."""

import argparse
import json
from pathlib import Path

import numpy as np


def generate(folder):
    import random

    from loopy.motion.body import Pose
    from loopy.motion.idle import IdleMotion
    from loopy.motion.reach import WriterCheck

    for split, n, seed in (("train", 768, 841), ("dev", 128, 842), ("test", 256, 843)):
        rng = np.random.default_rng(seed)
        xs, ys = [], []
        for _ in range(n):
            yaw, body, explore = (
                rng.uniform(-36, 36),
                rng.uniform(-28, 28),
                rng.uniform(0, 1),
            )
            free, empty, settled = rng.random(3) < [0.8, 0.6, 0.85]
            pitch, height = rng.uniform(-5, 5), rng.uniform(0.002, 0.009)
            x = [
                yaw / 40,
                body / 30,
                explore,
                float(free),
                float(empty),
                float(settled),
                pitch / 10,
                height / 0.01,
            ]
            start = Pose(yaw=yaw, body=body, pitch=pitch, z=height, right=-12, left=12)
            outcomes = []
            for _ in range(3):
                idle = IdleMotion(random.Random(int(rng.integers(2**32))))
                guard = WriterCheck()
                pose, glance = start, 0.0
                if free:
                    for tick in range(201):
                        pose = idle.step(
                            tick / 50,
                            pose,
                            explore=explore,
                            can_glance=empty,
                            goal_clear=guard.goal_clear,
                            can_balance=settled,
                        )
                        if abs(idle.glance) > abs(glance):
                            glance = idle.glance
                outcomes.append([glance, idle.center - start.body if free else 0.0])
            xs.append(x)
            ys.append(outcomes)
        np.savez_compressed(folder / ("idle-" + split + ".npz"), x=xs, y=ys)


def fit(folder):
    import torch
    from torch import nn

    torch.manual_seed(901)
    device = torch.device("cuda")

    def split(name):
        with np.load(folder / ("idle-" + name + ".npz")) as f:
            return torch.tensor(
                f["x"], dtype=torch.float32, device=device
            ), torch.tensor(f["y"].mean(axis=1), dtype=torch.float32, device=device)

    x, y = split("train")
    vx, vy = split("dev")
    tx, ty = split("test")
    results = {}
    for name in ("hold", "conditioned", "without_context"):
        if name == "hold":
            pred = torch.zeros_like(ty)
        else:
            mask = torch.ones(8, device=device)
            if name == "without_context":
                mask[3:6] = 0
            net = nn.Sequential(
                nn.Linear(8, 64),
                nn.Tanh(),
                nn.Linear(64, 64),
                nn.Tanh(),
                nn.Linear(64, 2),
            ).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.002)
            best = float("inf")
            for i in range(1600):
                ids = torch.randint(len(x), (128,), device=device)
                loss = nn.functional.smooth_l1_loss(
                    net(x[ids] * mask), y[ids], beta=0.2
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
                if (i + 1) % 200 == 0:
                    with torch.no_grad():
                        score = (net(vx * mask) - vy).abs().mean().item()
                        if score < best:
                            state = {
                                k: v.detach().cpu().clone()
                                for k, v in net.state_dict().items()
                            }
                            best = score
            net.load_state_dict(state)
            with torch.no_grad():
                pred = net(tx * mask)
            np.savez(
                folder / ("idle-head-" + name + ".npz"),
                mask=mask.cpu(),
                **{k: v.numpy() for k, v in state.items()},
            )
        err = (pred - ty).abs()
        busy = tx[:, 3] == 0
        results[name] = dict(
            mae_deg=err.mean(0).tolist(),
            active_mae_deg=[float(err[ty[:, i].abs() > 0.5, i].mean()) for i in (0, 1)],
            busy_count=int(busy.sum()),
            busy_over_half_deg=int((pred[busy].abs().amax(1) > 0.5).sum()),
            max_busy_request_deg=float(pred[busy].abs().max()),
        )
    (folder / "idle-probe.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("generate", "fit"))
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    (generate if a.mode == "generate" else fit)(a.folder)
