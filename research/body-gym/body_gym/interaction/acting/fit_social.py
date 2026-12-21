"""Fit two camera-rate opportunity estimates on local, procedural pairs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits

from loopy.perception.mirror_policy import CHANNEL, WIDTH, History, MirrorPolicy

from .social_data import schedule


def calibrated(take):
    from loopy.motion.body import Pose
    from loopy.perception.face_movement import FaceMovement
    from loopy.perception.mirror_session import ResponsiveTilt, observation

    from .social_replay import candidate

    tilt = ResponsiveTilt("mirror")
    movement = FaceMovement(mirror_distance=True)
    pose = Pose()
    for frame in take.frames:
        if frame.value is None:
            continue
        face = candidate(take, frame)
        stamp = frame.value.stamp
        movement.observe(face, stamp)
        sample = observation(face, stamp, tilt, movement, take.listening, take.talking)
        # Do not invoke the actor while fitting. Only acquire the tracker's
        # own neutral from the observations that would have been available.
        tilt.step(frame.at, pose, face, stamp, allowed=not take.occupied(frame.at))
        yield frame, sample


def examples(split, n, anchors):
    inputs = []
    targets = []
    for take in schedule(split, n):
        history = History()
        points = calibrated(take) if anchors else ((f, f.value) for f in take.frames)
        for frame, sample in points:
            if take.occupied(frame.at):
                history.clear()
                continue
            if frame.value is None:
                continue
            x = history.push(sample)
            if x is not None:
                inputs.append(x)
                targets.append(frame.labels)
    return np.stack(inputs), np.array(targets, dtype=np.float32)


def score(x, y, pred):
    stats = []
    for j, i in enumerate((0, CHANNEL)):
        valid = (
            (x[:, i] > 0) & (x[:, i + 1] > 0) & (x[:, i + 4] > 0) & (x[:, i + 4] <= 0.4)
        )
        actual = y[:, j] > 0
        rows = []
        for prob in np.arange(0.4, 0.985, 0.025):
            guess = valid & (pred[:, j] >= prob)
            tp = int(np.sum(guess & actual))
            fp = int(np.sum(guess & ~actual))
            fn = int(np.sum(~guess & actual))
            # Frame scores only. Event counts and lag are measured on test.
            rows.append(
                dict(
                    cut=round(float(prob), 4),
                    tp=tp,
                    fp=fp,
                    fn=fn,
                    score=1.36 * tp / max(1.0, 1.36 * tp + fp + 0.36 * fn),
                )
            )
        stats.append(max(rows, key=lambda r: r["score"]))
    return stats


def fit(root, n=6400, dev=1200, anchors=False, folder_name="social"):
    start = perf_counter()
    torch.set_num_threads(2)
    x, y = examples("train", n, anchors)
    vx, vy = examples("dev", dev, anchors)
    print("train", x.shape, y.sum(0), "dev", vx.shape, vy.sum(0))
    folder = root / folder_name
    folder.mkdir(exist_ok=True)
    tx, ty = torch.tensor(x), torch.tensor(y)
    ledger = dict(
        anchors=anchors,
        train=n,
        dev=dev,
        train_frames=len(x),
        development_frames=len(vx),
        trials=[],
    )
    best = -1
    for seed in (731, 937, 1061):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(WIDTH, 32),
            nn.Tanh(),
            nn.Linear(32, 16),
            nn.Tanh(),
            nn.Linear(16, 2),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for epoch in range(16):
            for ix in torch.randperm(len(x)).split(1024):
                opt.zero_grad()
                loss = binary_cross_entropy_with_logits(
                    net(tx[ix]), ty[ix], pos_weight=torch.tensor([2.0, 2.0])
                )
                loss.backward()
                opt.step()
            if epoch in (3, 7, 11, 15):
                with torch.no_grad():
                    pred = torch.sigmoid(net(torch.tensor(vx))).numpy()
                stats = score(vx, vy, pred)
                result = dict(
                    epoch=epoch + 1,
                    seed=seed,
                    frame=stats,
                    score=sum(s["score"] for s in stats) / 2,
                )
                ledger["trials"].append(result)
                print("dev", seed, epoch + 1, round(result["score"], 5))
                if result["score"] > best:
                    best = result["score"]
                    path = folder / "policy.npz"
                    np.savez(
                        path,
                        **{
                            f"w{k}": p.detach().numpy()
                            for k, p in enumerate(net.parameters())
                        },
                        cut=np.array([s["cut"] for s in stats]),
                        version=1,
                    )
                    ledger["selected"] = result
                    loaded = MirrorPolicy(path)
                    drift = float(np.abs(loaded.scores(vx) - pred).max())
                    if drift > 2e-5:
                        raise ValueError("NumPy reload drift")
                    ledger["max_drift"] = drift
    ledger.update(
        device="cpu",
        seconds=perf_counter() - start,
        size=path.stat().st_size,
        parameters=sum(p.numel() for p in net.parameters()),
    )
    (folder / "fit.json").write_text(json.dumps(ledger, indent=2))
    print("selected", ledger["selected"], "seconds", ledger["seconds"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--anchors", action="store_true")
    p.add_argument("--folder-name", default="social")
    fit(**vars(p.parse_args()))
