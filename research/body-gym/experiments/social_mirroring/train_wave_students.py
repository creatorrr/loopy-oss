"""Fit matched waypoint and candidate-selection students on a CUDA machine."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

EXPERIMENTS = {
    "waypoints_blind": ("direct_blind", 17, 96),
    "waypoints_variant": ("direct", 17, 96),
    "waypoints_phase": ("phase", 17, 96),
    "feasibility": ("feasible", 17, 96),
    "graded_return": ("return", 17, 96),
    "joint_no_pose": ("no_pose", 17, 96),
    "joint_small": ("joint", 17, 32),
    "joint_17": ("joint", 17, 96),
    "joint_41": ("joint", 41, 96),
    "joint_89": ("joint", 89, 96),
}


def read(path, device):
    with np.load(path) as data:
        return {
            k: torch.as_tensor(data[k], device=device)
            for k in ("x", "candidate", "present", "scores")
        }


def is_direct(mode):
    return mode in ("direct", "direct_blind", "phase")


def inputs(rows, mode):
    x = rows["x"]
    if is_direct(mode):
        if mode == "direct_blind":
            x = x.clone()
            x[:, -3:] = 0
        return x
    if mode == "no_pose":
        x = x.clone()
        x[:, :19] = 0
    return torch.cat(
        [x[:, None].expand(-1, rows["candidate"].shape[1], -1), rows["candidate"]],
        dim=-1,
    )


def preference(output, mode):
    if mode == "feasible":
        return output[..., 0].sigmoid()
    if mode == "return":
        return output[..., 1].sigmoid()
    if mode in ("quality", "visibility", "visibility_guard"):
        penalty = {"quality": 0.0, "visibility": 0.22, "visibility_guard": 0.55}[mode]
        return output[..., 1].sigmoid() - penalty * (1 - output[..., 0].sigmoid()).pow(
            4
        )
    return output[..., 0].sigmoid() * output[..., 1].sigmoid()


def train_loss(output, targets):
    q, ok, present, motor, mode = targets
    if is_direct(mode):
        feasible = ok.any(dim=1)
        loss = F.binary_cross_entropy_with_logits(output[:, 32], feasible.float())
        if not feasible.any():
            return loss
        prediction = output[feasible, :32].reshape(-1, 4, 8)
        target = motor[feasible].reshape(-1, 4, 8)
        err = F.smooth_l1_loss(prediction, target, reduction="none", beta=0.18)
        if mode == "phase":
            err = err * output.new_tensor([2.0, 2.0, 0.7, 1.0, 0.6, 0.6, 1.25, 0.6])
            beat_loss = F.smooth_l1_loss(
                prediction[:, :3, :2].diff(dim=1),
                target[:, :3, :2].diff(dim=1),
                beta=0.18,
            )
            return loss + err.mean() + 0.38 * beat_loss + 0.28 * err[:, 0, :2].mean()
        return loss + err.mean()
    logits = output[..., 0]
    feas = F.binary_cross_entropy_with_logits(logits[present], ok[present].float())
    if mode == "feasible":
        return feas
    if mode == "return":
        return F.mse_loss(output[..., 1].sigmoid()[present], q.clamp_min(0.0)[present])
    utility = (
        F.smooth_l1_loss(output[..., 1].sigmoid()[ok], q[ok], beta=0.10)
        if ok.any()
        else output.sum() * 0.0
    )
    has = ok.any(dim=1)
    if not has.any():
        return feas
    if mode in ("quality", "visibility", "visibility_guard"):
        # Conditional ordering learns expressive differences between two reachable
        # moves without pushing every conservative move above the other shapes.
        score = output[has, :, 1].sigmoid().masked_fill(~ok[has], -1e3)
        target = (q[has] * 28).masked_fill(~ok[has], -1e4).softmax(dim=1)
        conditional = -(target * F.log_softmax(score * 28, dim=1)).sum(dim=1).mean()
        return feas + 3 * utility + 0.4 * conditional
    rank = preference(output, mode)[has].masked_fill(~present[has], -1e3)
    oracle = (q[has] * 18).masked_fill(~ok[has], -1e4).softmax(dim=1)
    listwise = -(oracle * F.log_softmax(rank * 18, dim=1)).sum(dim=1).mean()
    return feas + utility + 0.30 * listwise


def targets(rows, mode):
    q = rows["scores"][:, :, 0]
    ok = q >= 0
    best = q.argmax(dim=1)
    motor = rows["candidate"][torch.arange(len(q), device=q.device), best, :32]
    return q, ok, rows["present"], motor, mode


def fit(name, config, train, dev, out, device):
    mode, seed, width = config
    torch.manual_seed(seed)
    x, y = inputs(train, mode), targets(train, mode)
    vx, vy = inputs(dev, mode), targets(dev, mode)
    net = nn.Sequential(
        nn.Linear(x.shape[-1], width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, 33 if is_direct(mode) else 2),
    ).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.001)
    best_metric = -float("inf")
    best_state = None
    best_epoch = 0
    curves = []
    start = time.monotonic()
    for epoch in range(1, 125):
        net.train()
        for ix in torch.randperm(len(x), device=device).split(192):
            part = tuple(t[ix] for t in y[:-1]) + (mode,)
            loss = train_loss(net(x[ix]), part)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch % 4:
            continue
        with torch.no_grad():
            output = net(vx)
            val_loss = float(train_loss(output, vy))
            if is_direct(mode):
                metric = -val_loss
            else:
                q, ok, present, *_ = vy
                order = (
                    preference(output, mode)
                    .masked_fill(~present, -1e3)
                    .argsort(descending=True, dim=1)
                )
                ranked = q.gather(1, order)
                # The final score penalizes extra proposals. Used for within-run
                # early stopping only; cross-run selection uses writer replay.
                metric = float(
                    (ranked[:, 0].clamp_min(0.0) + 0.15 * (ranked[:, 0] >= 0)).mean()
                )
                if mode in ("quality", "visibility", "visibility_guard"):
                    ranked = ranked[ok.any(1)]
                    first = (ranked >= 0).int().argmax(1)
                    final = ranked.gather(1, first[:, None]).mean()
                    metric = float(
                        final
                        - 0.003 * first.float().mean()
                        - 0.15 * (0.80 - (first == 0).float().mean()).clamp_min(0)
                    )
        curves.append([epoch, round(val_loss, 5), round(metric, 5)])
        if metric > best_metric + 1e-5:
            best_epoch, best_metric = epoch, metric
            best_state = {
                k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()
            }
        if epoch - best_epoch >= 32:
            break
    if best_state is None:
        raise RuntimeError("No finite development checkpoint")
    dest = out / name
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest / "student.npz", mode=mode, **best_state)
    report = dict(
        mode=mode,
        seed=seed,
        width=width,
        device=str(device),
        best_epoch=best_epoch,
        total_epochs=epoch,
        dev_metric=best_metric,
        seconds=round(time.monotonic() - start, 2),
        curves=curves,
    )
    (dest / "fit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(name, report["best_epoch"], report["seconds"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--visibility-dev", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA worker required for this sweep")
    print(torch.cuda.get_device_name(0), flush=True)
    train = read(args.data / "train.npz", device)
    dev = read(args.visibility_dev or args.data / "dev.npz", device)
    args.out.mkdir(parents=True, exist_ok=True)
    experiments = EXPERIMENTS
    if args.expanded or args.visibility_dev:
        extra = read(args.data / "extra-train.npz", device)
        train = {k: torch.cat((train[k], extra[k]), dim=0) for k in train}
        experiments = {
            "expanded_return_17": ("return", 17, 96),
            "expanded_return_41": ("return", 41, 96),
            "expanded_return_small": ("return", 17, 48),
            "expanded_joint": ("joint", 17, 96),
        }
    if args.visibility_dev:
        experiments = {
            "quality_17": ("quality", 17, 96),
            "visibility_17": ("visibility", 17, 96),
            "visibility_41": ("visibility", 41, 96),
            "visibility_guard_17": ("visibility_guard", 17, 96),
        }
    for name, config in experiments.items():
        fit(name, config, train, dev, args.out, device)


if __name__ == "__main__":
    main()
