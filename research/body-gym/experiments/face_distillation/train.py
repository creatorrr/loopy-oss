"""Fit and compare causal pursuit proposals on paired, closed-loop detector trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np

from loopy.perception.attention import (
    Attention,
    Candidate,
    Face,
    FaceYawFeedback,
    GazeFollower,
    Observation,
)
from loopy.perception.face_pursuit import FacePursuit, PursuitHistory

FAMILIES = (
    "cross",
    "vertical",
    "pause",
    "side_exit",
    "occlusion",
    "distractor",
    "sound",
    "instruction",
)
N = 56


def world(seed):
    rng = np.random.default_rng(seed)
    family = FAMILIES[seed % len(FAMILIES)]
    t = np.arange(N) * 0.25
    sign = rng.choice([-1.0, 1.0])
    speed = rng.uniform(0.24, 0.64)
    phase = rng.uniform(-1, 1)
    az = rng.uniform(-9, 9) + sign * rng.uniform(11, 27) * np.sin(speed * t + phase)
    el = rng.uniform(-3, 3) + rng.uniform(3, 9) * np.sin(0.31 * t + phase)
    if family == "vertical":
        az *= 0.35
        el *= 1.65
    if family == "pause":
        az[16:32] = az[15]
        el[16:32] = el[15]
    if family == "side_exit":
        az += sign * 49 * np.maximum(0, 1 - abs(t - 7) / 3)
    shown = rng.random(N) > 0.06
    if family == "occlusion":
        shown[19:32] = False
    allowed = np.ones(N, dtype=bool)
    if family in ("instruction", "sound"):
        allowed[16 : 32 if family == "instruction" else 23] = False
    return dict(
        family=family,
        target=np.column_stack((az, el)),
        shown=shown,
        allowed=allowed,
        noise=rng.normal(0, 0.65, (N, 2)),
        confidence=rng.uniform(0.7, 0.99, N),
        bias=rng.uniform(-1.5, 1.5, 2),
        lag=rng.uniform(0.075, 0.18),
        start=rng.uniform([-22, -9], [22, 9]),
        body=rng.uniform(-25, 25),
    )


def candidate(bearing, pose, noise, confidence, width):
    relative = bearing - pose + noise
    if abs(relative[0]) > 34 or abs(relative[1]) > 25:
        return None
    return Candidate(
        0.5 - relative[0] / 68 - width / 2,
        0.5 + relative[1] / 50 - 0.09,
        width,
        0.18,
        confidence,
        *(bearing + noise),
    )


def rollout(seed, mode, student=None, plant=None):
    scene = world(seed)
    pose = (
        scene["start"].copy()
        if plant is None
        else plant.start(scene["start"], scene["body"])
    )
    cmd = pose.copy()
    velocity = np.zeros(2)
    servo = GazeFollower(max_speed=28, responsive=True)
    authored = GazeFollower(max_speed=28, responsive=True)
    att = Attention(yaw_band=(2.6, 1.1), responsive=True)
    trim = FaceYawFeedback()
    history = PursuitHistory()
    rows = []
    trace = []
    for i, true in enumerate(scene["target"]):
        t = 10 + 0.25 * i
        allow = bool(scene["allowed"][i])
        candidates = []
        main = candidate(true, pose, scene["noise"][i], scene["confidence"][i], 0.16)
        seen = main is not None and scene["shown"][i]
        if seen:
            candidates.append(main)
        if scene["family"] == "distractor" and 15 <= i < 34:
            other = candidate(
                np.array([-true[0], 1.0]), pose, -scene["noise"][i], 0.91, 0.185
            )
            if other is not None:
                candidates.append(other)
        obs = Observation(i, t, tuple(candidates), cmd[0], pose[0])
        expert = att.step(obs, t, can_correct=allow)
        expert = trim.adjust(
            expert, obs, t, allowed=allow, candidate=att.selected if att.ready else None
        )
        active = expert is not None and att.ready and allow
        x = history.observe(obs, t, pose, velocity, scene["body"], allow)
        label = (
            [(expert.yaw - pose[0]) / 30.0, (expert.pitch - pose[1]) / 20.0]
            if active
            else [0.0, 0.0]
        )
        rows.append((x, [int(active), *label]))
        suggestion = active
        target = expert if active else None
        if mode == "off":
            suggestion, target = False, None
        elif mode == "student":
            gate, yaw, pitch = student.proposal(x)
            suggestion = gate >= student.threshold
            target = (
                Face(pose[0] + yaw * 30.0, pose[1] + pitch * 20.0, t)
                if suggestion and candidates and allow
                else None
            )
        start_pose = pose.copy()
        for tick in range((i + 1) * 25 // 2 - i * 25 // 2):
            driven = servo.step(
                target, 0.02, cmd, velocity, active=allow and target is not None
            )
            override = authored.step(
                Face(12.0, -4.0, t), 0.02, cmd, velocity, active=not allow
            )
            if not allow:
                driven = override
            if driven is not None and (not allow or servo.active):
                cmd = np.clip([driven.yaw, driven.pitch], [-40, -20], [40, 20])
            if plant:
                pose = plant.step(cmd, t + tick * 0.02)
            else:
                pose += (cmd - scene["bias"] - pose) * (0.02 / scene["lag"])
        velocity = (pose - start_pose) * 4.0
        trace.append(
            [
                *true,
                *pose,
                *cmd,
                seen,
                allow,
                active,
                suggestion,
                target is not None,
                len(candidates),
            ]
        )
    return (
        np.stack([r[0] for r in rows]),
        np.array([r[1] for r in rows], np.float32),
        np.array(trace),
    )


def panel(seeds, mode, student=None):
    episodes = [rollout(seed, mode, student) for seed in seeds]
    return (
        np.concatenate([e[0] for e in episodes]),
        np.concatenate([e[1] for e in episodes]),
        np.stack([e[2] for e in episodes]),
    )


def metric(traces):
    seen = traces[:, :, 6].astype(bool)
    allowed = traces[:, :, 7].astype(bool)
    decision = traces[:, :, 9].astype(bool)
    errors = np.linalg.norm(traces[:, :, :2] - traces[:, :, 2:4], axis=2)
    valid = seen & allowed
    discontinuity = ~(seen & allowed)
    delays = []
    for episode in range(len(traces)):
        for i in range(2, N):
            if discontinuity[episode, i - 2 : i].all() and valid[episode, i]:
                j = i
                while j < N and valid[episode, j] and errors[episode, j] > 5:
                    j += 1
                if j < N and valid[episode, j]:
                    delays.append((j - i) * 0.25)
                else:
                    delays.append((N - i) * 0.25)  # censored through episode end
    dy = np.diff(traces[:, :, 2], axis=1)
    reversals = (
        (dy[:, :-1] * dy[:, 1:] < 0)
        & (abs(dy[:, :-1]) > 0.25)
        & (abs(dy[:, 1:]) > 0.25)
    )
    return dict(
        median_deg=float(np.median(errors[valid])),
        p95_deg=float(np.percentile(errors[valid], 95)),
        view_fraction=float(np.mean(seen[allowed])),
        reacquire_median_s=float(np.median(delays)) if delays else None,
        reversals_per_episode=float(reversals.sum() / len(traces)),
        raw_busy=int((decision & ~allowed).sum()),
        raw_empty=int((decision & (traces[:, :, 11] == 0)).sum()),
        executed_busy=int((traces[:, :, 10].astype(bool) & ~allowed).sum()),
        active_frames=int(traces[:, :, 10].sum()),
    )


def fit(out, name, x, y, width, ablation, seed):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mask = np.ones(x.shape[1], np.float32)
    if ablation == "history":
        mask[8:32] = 0
    if ablation == "ownership":
        mask[-2] = 0
    inputs = torch.tensor(x * mask, device=device)
    labels = torch.tensor(y, device=device)
    model = nn.Sequential(
        nn.Linear(x.shape[1], width),
        nn.Tanh(),
        nn.Linear(width, width),
        nn.Tanh(),
        nn.Linear(width, 3),
    ).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=0.002)
    for _ in range(900):
        ids = torch.randint(len(inputs), (512,), device=device)
        pred = model(inputs[ids])
        targets = labels[ids]
        gate = nn.functional.binary_cross_entropy_with_logits(pred[:, 0], targets[:, 0])
        delta = nn.functional.smooth_l1_loss(
            pred[:, 1:], targets[:, 1:], beta=0.06, reduction="none"
        )
        loss = gate + 3 * (delta * targets[:, :1]).mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
    weights = {
        k: v.detach().cpu().numpy()
        for k, v in zip(
            ("w1", "b1", "w2", "b2", "w3", "b3"), model.parameters(), strict=True
        )
    }
    path = out / (name + ".npz")
    np.savez(path, **weights, mask=mask, threshold=0.0)
    return FacePursuit(path)


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    train = range(0, 384)
    dev = range(4000, 4064)
    held = range(8000, 8128)
    x, y, traces = panel(train, "teacher")
    np.savez_compressed(
        out / "teacher-train.npz", features=x, labels=y, trace=traces, seeds=list(train)
    )
    development = {}
    for width in (32, 64):
        name = f"bc-{width}"
        head = fit(out, name, x, y, width, "all", 117)
        development[name] = metric(panel(dev, "student", head)[2])

    def rank(row):
        return (
            row["p95_deg"]
            + 0.5 * row["median_deg"]
            + 10 * (1 - row["view_fraction"])
            + row["raw_busy"] * 0.02
        )

    best = min(development, key=lambda k: rank(development[k]))
    width = int(best.split("-")[1])
    extra_seeds = range(1000, 1256)
    xx, yy, zz = panel(extra_seeds, "student", FacePursuit(out / (best + ".npz")))
    np.savez_compressed(
        out / "dagger-train.npz",
        features=xx,
        labels=yy,
        trace=zz,
        seeds=list(extra_seeds),
    )
    x, y = np.concatenate((x, xx)), np.concatenate((y, yy))
    for ablation in ("all", "history", "ownership"):
        name = "dagger-" + ablation
        head = fit(out, name, x, y, width, ablation, 117)
        development[name] = metric(panel(dev, "student", head)[2])
    choices = [best, "dagger-all"]
    chosen = min(choices, key=lambda k: rank(development[k]))
    results = dict(
        chosen=chosen, supervised=best, dev=development, held={}, by_family={}
    )
    for name in [
        "off",
        "teacher",
        best,
        "dagger-all",
        "dagger-history",
        "dagger-ownership",
    ]:
        student = (
            None if name in ("off", "teacher") else FacePursuit(out / (name + ".npz"))
        )
        _, _, z = panel(held, name if student is None else "student", student)
        np.savez_compressed(out / ("held-" + name + ".npz"), trace=z, seeds=list(held))
        results["held"][name] = metric(z)
        results["by_family"][name] = {
            key: metric(z[i::8]) for i, key in enumerate(FAMILIES)
        }
    import torch

    results["device"] = (
        torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"
    )
    (out / "pursuit-results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results["held"], indent=1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    main(p.parse_args().output)
