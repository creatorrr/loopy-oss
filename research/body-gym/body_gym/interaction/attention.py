"""Separate causal forecast of large gaze shifts from body-gym telemetry."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn


def state(pose, velocity, bearing, face, playing, moving):
    # Pose and relative face bearing in degrees. The last channel marks a tracked face.
    return np.asarray(
        [
            pose[0] / 50,
            pose[1] / 30,
            velocity[0] / 60,
            velocity[1] / 60,
            *bearing[:3],
            float(playing),
            float(moving),
            0 if face is None else face[0] / 50,
            0 if face is None else face[1] / 30,
            float(face is not None),
        ],
        np.float32,
    )


class AttentionForecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal = nn.GRU(12, 48, batch_first=True)
        self.out = nn.Linear(48, 4)

    def forward(self, x):
        return self.out(self.temporal(x)[0])


def rows(p):
    from scipy.io import wavfile

    d = json.loads((p / "episode.json").read_bytes())
    pose = np.load(p / "measured.npy")[:, [2, 1]]
    sr, voice = wavfile.read(p / "own_audio.wav")
    data = []
    for item in d["steps"]:
        t = item["tick"]
        if t >= len(pose):
            break
        o = item["observation"]
        k = int(t * sr / 50)
        active = np.max(abs(voice[max(0, k - sr // 10) : k]), initial=0) > 0.005
        curr = np.array(o["state"])[[2, 1]]
        vel = (curr - pose[max(0, t - 6)]) / 0.12 if t else curr * 0.0
        data.append(
            state(
                curr, vel, o["sound_direction"], None, active, o["remaining"][0] > 0.02
            )
        )
    return np.array(data), np.array(
        [r["observation"]["state"][2:0:-1] for r in d["steps"][: len(data)]]
    )


def trajectories(split):
    from experiments.face_distillation.train import rollout

    root = (
        Path.home() / "loopy-data/experiments/body-gym-conversation-v1/dataset/corpus"
    )
    for p in sorted((root / split).iterdir()):
        if p.is_dir():
            yield (*rows(p), "conversation")
    start, n = {"train": (52000, 320), "validation": (54000, 64), "test": (56000, 64)}[
        split
    ]
    for i in range(start, start + n):
        _, _, tr = rollout(i, "teacher")
        pose = tr[:, 2:4]
        yield (
            np.stack(
                [
                    state(
                        pose[j],
                        (pose[j] - pose[max(0, j - 1)]) * 4,
                        [0] * 3,
                        r[:2] - pose[j] if r[6] else None,
                        False,
                        r[8],
                    )
                    for j, r in enumerate(tr)
                ]
            ),
            pose,
            "tracking",
        )


def examples(split):
    xs = []
    ys = []
    tags = []
    for x, p, tag in trajectories(split):
        for i in range(3, len(x) - 8, 2):
            hist = x[max(i - 31, 0) : i + 1]
            xs.append(np.pad(hist, ((32 - len(hist), 0), (0, 0))))
            future = p[i + np.array([1, 2, 4, 8])]
            ys.append(np.linalg.norm(future - p[i], axis=1) > 5)
            tags.append(tag)
    return (
        torch.tensor(np.stack(xs)),
        torch.tensor(np.stack(ys)).float(),
        np.asarray(tags),
    )


def fit(out):
    torch.set_num_threads(3)
    torch.manual_seed(937)
    x, y, _ = examples("train")
    xd, yd, _ = examples("validation")
    net = AttentionForecast()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    criterion = nn.BCEWithLogitsLoss()
    curve = []
    best = 1e9
    for _ in range(10):
        for i in torch.randperm(len(x)).split(512):
            opt.zero_grad()
            cost = criterion(net(x[i])[:, -1], y[i])
            cost.backward()
            opt.step()
        with torch.no_grad():
            dev = float(criterion(net(xd)[:, -1], yd))
            curve.append(dev)
            if dev < best:
                best = dev
                torch.save(net.state_dict(), out / "attention.pt")
        print("development", dev, flush=True)
    net.load_state_dict(torch.load(out / "attention.pt", weights_only=True))
    xt, yt, t = examples("test")
    with torch.no_grad():
        pred = net(xt)[:, -1]
        prior = torch.logit(y.mean(0).clamp(0.001, 0.999)).expand_as(pred)
        scores = {
            tag: dict(
                n=int(sum(t == tag)),
                loss=float(criterion(pred[t == tag], yt[t == tag])),
                prior=float(criterion(prior[t == tag], yt[t == tag])),
            )
            for tag in set(t)
        }
    print(scores)
    (out / "attention.json").write_text(
        json.dumps(dict(train=len(x), dev=curve, test=scores), indent=2)
    )


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
