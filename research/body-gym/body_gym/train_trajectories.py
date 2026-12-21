"""Distill verified whole-plan exemplars and fit a controller on frozen Gemma features."""

import argparse
import json
import shutil
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.cluster.vq import kmeans2
from torch.nn import functional as F

from .trajectory_policy import TrajectoryPolicy


def vocabulary(y, pose, cluster_size):
    groups = defaultdict(list)
    for i, a in enumerate(y):
        if a["count"]:
            groups[a["count"], np.asarray(a["axes"], np.int8).tobytes()].append(i)
    labels = np.full(len(y), -1, int)
    exemplars = []
    for (n, _), ids in sorted(groups.items()):
        targets = np.array([y[i]["target"] for i in ids], np.float32)
        times = np.array([y[i]["seconds"] for i in ids], np.float32)
        masks = np.asarray(y[ids[0]]["axes"], bool)
        origin = pose[ids, None, :]
        # Include displacement to each waypoint, reversal between waypoints,
        # absolute endpoint and travel/hold time. These all affect readability.
        relative = (targets - origin)[:, masks]
        absolute = targets[:, masks]
        path = np.diff(targets[:, :n], axis=1).reshape(len(ids), -1)
        descriptor = np.column_stack(
            (relative, absolute * 0.5, path, times[:, :n].reshape(len(ids), -1) * 0.5)
        )
        k = min(
            80,
            int(np.ceil(len(ids) / cluster_size)),
            len(np.unique(descriptor, axis=0)),
        )
        if k > 1:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="One of the clusters is empty"
                )
                centers, assignments = kmeans2(
                    descriptor, k, minit="++", seed=1661, iter=30
                )
        else:
            centers, assignments = (
                descriptor.mean(0, keepdims=True),
                np.zeros(len(ids), int),
            )
        for group in np.unique(assignments):
            members = np.flatnonzero(assignments == group)
            medoid = members[
                np.argmin(((descriptor[members] - centers[group]) ** 2).sum(1))
            ]
            # Estimate how each target should move if the input pose changes.
            starts = origin[members] - origin[members].mean(0)
            ends = targets[members] - targets[members].mean(0)
            var = np.square(starts).sum(0)
            # With little observed travel in the starting pose, translate a
            # multi-waypoint gesture as a unit and retain single absolute goals.
            slope = ((starts * ends).sum(0) + 0.005 * (n > 1)) / (var + 0.005)
            labels[np.take(ids, members)] = len(exemplars)
            exemplars.append((ids[medoid], slope.clip(0, 1) * masks))
    return exemplars, labels


def match(y, x, model):
    # The validation label is the nearest available training trajectory with a
    # matching count and joint mask. Unseen patterns still supervise the gate.
    labels = np.full(len(y), -1, int)
    groups = defaultdict(list)
    for i, (n, m) in enumerate(
        zip(model.counts.numpy(), model.masks.numpy(), strict=True)
    ):
        groups[n, m.astype(np.int8).tobytes()].append(i)
    pose = model.pose(x).numpy()
    for i, a in enumerate(y):
        ids = groups.get((a["count"], np.array(a["axes"], np.int8).tobytes()))
        if not ids:
            continue
        m = np.asarray(a["axes"], bool)
        goals = (
            model.targets[ids]
            + (torch.from_numpy(pose[i]) - model.origins[ids])[:, None]
            * model.slopes[ids]
        ).numpy()
        spatial = np.square(goals[:, m] - np.asarray(a["target"])[m]).sum(1)
        travel = np.square(
            model.seconds[ids, : a["count"]].numpy()
            - np.asarray(a["seconds"])[: a["count"]]
        ).sum((1, 2))
        labels[i] = ids[np.argmin(spatial + 0.25 * travel)]
    return labels


def train(args):
    if args.cluster_size < 1 or not 0 < args.move_weight or args.epochs < 1:
        raise ValueError("invalid training parameters")
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.manual_seed(args.seed)
    data = [
        torch.load(args.features / f"{s}.pt", weights_only=True)
        for s in ("train", "validation")
    ]
    config = json.loads((args.base / "backbone.json").read_text())
    if config["model"].endswith("A4B-it"):
        raise ValueError("use native-audio features for this readout")
    x, y = data[0]["x"].float(), data[0]["y"]
    width = x.shape[1]
    hidden = (width - 145) // 2
    if 2 * hidden + 145 != width:
        raise ValueError("unexpected frozen representation")
    pose = TrajectoryPolicy(width, 1, hidden).pose(x).numpy()
    exemplars, train_labels = vocabulary(y, pose, args.cluster_size)
    model = TrajectoryPolicy(width, len(exemplars), hidden)
    model.mean.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp_min(0.07))
    for c, (i, slope) in enumerate(exemplars):
        model.counts[c] = y[i]["count"]
        for field, key in (
            ("masks", "axes"),
            ("targets", "target"),
            ("seconds", "seconds"),
        ):
            getattr(model, field)[c] = torch.as_tensor(y[i][key])
        model.origins[c] = torch.as_tensor(pose[i])
        model.slopes[c] = torch.as_tensor(slope)
    val_labels = match(data[1]["y"], data[1]["x"], model)
    batches = [
        (
            d["x"].cuda(),
            torch.tensor(labels, device="cuda"),
            torch.tensor(
                [bool(a["count"]) for a in d["y"]], dtype=torch.float32, device="cuda"
            ),
        )
        for d, labels in zip(data, (train_labels, val_labels), strict=True)
    ]
    model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.00035)
    shutil.copytree(args.base, args.output)
    history, best = [], float("inf")
    for epoch in range(args.epochs):
        metrics = {}
        for training, (features, code, movement) in zip(
            (True, False), batches, strict=True
        ):
            model.train(training)
            loss_sum = 0.0
            with torch.set_grad_enabled(training):
                order = (
                    torch.randperm(len(features), device="cuda")
                    if training
                    else torch.arange(len(features), device="cuda")
                )
                for ids in order.split(128):
                    z = model.logits(features[ids])
                    gate = F.binary_cross_entropy_with_logits(
                        z[:, 0],
                        movement[ids],
                        pos_weight=z.new_tensor(args.move_weight),
                    )
                    active = code[ids] >= 0
                    code_loss = (
                        F.cross_entropy(z[active, 1:], code[ids][active])
                        if active.any()
                        else z.sum() * 0
                    )
                    loss = gate + code_loss
                    if not torch.isfinite(loss):
                        raise ValueError("nonfinite vocabulary loss")
                    if training:
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                        opt.step()
                    loss_sum += float(loss.detach()) * len(ids)
            metrics["train" if training else "validation"] = loss_sum / len(features)
        history.append(metrics)
        if metrics["validation"] < best:
            model.save(args.output / "trajectory-policy.pt")
            best = metrics["validation"]
        if epoch % 8 == 0:
            print(epoch, metrics, flush=True)
    config["trajectory_policy"] = True
    (args.output / "backbone.json").write_text(json.dumps(config, indent=2))
    (args.output / "trajectory-training.json").write_text(
        json.dumps(
            dict(
                seed=args.seed,
                cluster_size=args.cluster_size,
                move_weight=args.move_weight,
                train=len(x),
                validation=len(val_labels),
                prototypes=len(exemplars),
                history=history,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("base", "features", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--seed", type=int, default=731)
    p.add_argument("--cluster-size", type=int, default=20)
    p.add_argument("--move-weight", type=float, default=1)
    p.add_argument("--epochs", type=int, default=32)
    train(p.parse_args())
