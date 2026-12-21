"""Matched-budget, weakly supervised causal wave readers on detected hand crops."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

REAL = {"utd": 0.4, "natural": 0.5, "kth": 0.1}
ARMS = {
    "real": REAL,
    "real_atlas": {**{k: 0.75 * v for k, v in REAL.items()}, "atlas": 0.25},
    "real_atlas_kimodo": {
        **{k: 0.75 * v for k, v in REAL.items()},
        "atlas": 0.125,
        "kimodo": 0.125,
    },
}
HISTORY = 8


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(
            nn.Conv2d(1, 8, 5, stride=2),
            nn.SiLU(),
            nn.Conv2d(8, 12, 3, stride=2),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((3, 3)),
            nn.Flatten(),
            nn.Linear(108, 20),
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(20 + 7 + 6, 32, 4),
            nn.SiLU(),
            nn.Conv1d(32, 24, 3),
            nn.SiLU(),
            nn.Conv1d(24, 1, 3),
        )

    def forward(self, crop, body):
        b, t, h = body.shape[:3]
        img = crop.transpose(1, 2).reshape(-1, 1, 32, 32).float() / 255.0
        # Per-patch illumination normalization leaves fingertip silhouettes and local motion.
        img = (img - img.mean((2, 3), keepdim=True)) / (
            0.10 + img.std((2, 3), keepdim=True)
        )
        appearance = self.image(img).reshape(b, h, t, -1)
        pose = body.transpose(1, 2)
        diff = torch.cat(
            [
                torch.zeros_like(pose[:, :, :1, :6]),
                pose[:, :, 1:, :6] - pose[:, :, :-1, :6],
            ],
            dim=2,
        )
        valid = pose[:, :, :, 6].bool()
        pair_valid = F.pad(valid[:, :, 1:] & valid[:, :, :-1], (1, 0))
        signal = torch.cat(
            [appearance * valid[..., None], pose, diff * pair_valid[..., None]], dim=-1
        )
        signal = signal.reshape(b * h, t, -1).transpose(1, 2)
        raw = self.temporal(signal).reshape(b, h, -1)
        # Two consecutive windows on the same hand must support the cue.
        mask = valid.unfold(2, HISTORY, 1).sum(-1) >= 5
        raw = raw.masked_fill(~(mask & valid[:, :, HISTORY - 1 :]), -24.0)
        return torch.minimum(raw[:, :, 1:], raw[:, :, :-1]).amax(1)


class Corpus:
    def __init__(self, folder, device):
        self.rows = json.loads((folder / "manifest.json").read_text())
        n = len(self.rows)
        crops = np.zeros((n, 40, 2, 32, 32), np.uint8)
        body = np.zeros((n, 40, 2, 7), np.float32)
        for i, r in enumerate(self.rows):
            with np.load(folder / "features" / r["cache"]) as d:
                t = len(d["crop"])
                crops[i, :t] = d["crop"]
                body[i, :t] = d["body"]
        self.crop = torch.from_numpy(crops).to(device)
        self.body = torch.from_numpy(body).to(device)
        self.y = torch.tensor(
            [r["positive"] for r in self.rows], device=device, dtype=torch.float
        )
        mask = body[:, :, :, 6].astype(bool)
        w = (
            np.lib.stride_tricks.sliding_window_view(mask, HISTORY, axis=1).sum(-1) >= 5
        ) & mask[:, HISTORY - 1 :]
        seen = (w[:, 1:] & w[:, :-1]).any((1, 2))
        self.pools = {
            (d, y): [
                i
                for i, r in enumerate(self.rows)
                if r["domain"] == d
                and r["split"] == "train"
                and r["positive"] == bool(y)
                and seen[i]
            ]
            for d in ARMS["real_atlas_kimodo"]
            for y in (0, 1)
        }
        for k, v in self.pools.items():
            if not v:
                raise ValueError(f"No observable training clips for {k}")


@torch.inference_mode()
def predict(model, data, idx):
    model.eval()
    return np.concatenate(
        [
            model(data.crop[batch], data.body[batch]).cpu().numpy()
            for batch in np.array_split(idx, max(1, (len(idx) + 15) // 16))
        ]
    )


def calibrate(scores, labels, domains):
    peak = scores.max(axis=1)
    thresholds = np.unique(np.r_[peak[peak > -23], max(0.0, peak.max() + 0.01)])
    best = None
    for th in thresholds:
        hit = peak >= th
        recalls = []
        false_alarms = 0
        feasible = True
        for domain in ("natural", "utd"):
            group = domains == domain
            fp = int(np.sum(hit & ~labels & group))
            feasible &= fp <= int(np.sum(~labels & group) // 50)
            false_alarms += fp
            recalls.append(np.mean(hit[labels & group]))
        if not feasible:
            continue
        rank = (np.mean(recalls), -false_alarms, float(th))
        if best is None or rank > best[0]:
            best = (rank, float(th))
    return best


def fit(folder, data, arm, seed, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Reader().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.01)
    mix = ARMS[arm]
    vi = [
        i
        for i, r in enumerate(data.rows)
        if r["domain"] in ("utd", "natural") and r["split"] == "val"
    ]
    yy = np.array([data.rows[i]["positive"] for i in vi])
    best = None
    for step in range(1, 241):
        model.train()
        domains = rng.choice(list(mix), 24, p=list(mix.values()))
        batch = [int(rng.choice(data.pools[d, i % 2])) for i, d in enumerate(domains)]
        logits = model(data.crop[batch], data.body[batch]).amax(1)
        loss = F.binary_cross_entropy_with_logits(logits, data.y[batch])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if step in (60, 120, 180, 240):
            val = predict(model, data, vi)
            rank, threshold = calibrate(
                val, yy, np.array([data.rows[i]["domain"] for i in vi])
            )
            # Prefer larger margins between val wave and control peaks at tied recall.
            margin = float(val[yy].max(1).mean() - val[~yy].max(1).mean())
            quality = (*rank[:2], margin)
            if best is None or quality > best[0]:
                best = (
                    quality,
                    step,
                    threshold,
                    {
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                    },
                )
    _, step, threshold, weights = best
    dest = folder / "checkpoints" / f"{arm}-{seed}.pt"
    dest.parent.mkdir(exist_ok=True)
    torch.save(
        dict(
            weights=weights,
            threshold=threshold,
            step=step,
            seed=seed,
            arm=arm,
            history=HISTORY,
            fps=8,
        ),
        dest,
    )
    model.load_state_dict(weights)
    return model, threshold, step


def main(folder, seeds):
    data = Corpus(folder, "cuda")
    details = []
    for seed in seeds:
        for arm in ARMS:
            model, threshold, step = fit(folder, data, arm, seed, "cuda")
            held = [i for i, r in enumerate(data.rows) if r["split"] != "train"]
            for i, seq in zip(held, predict(model, data, held), strict=True):
                hits = np.flatnonzero(seq >= threshold)
                first = (int(hits[0]) + HISTORY) / 8 if len(hits) else None
                details.append(
                    dict(
                        **data.rows[i],
                        arm=arm,
                        seed=seed,
                        threshold=threshold,
                        selected_step=step,
                        peak=float(seq.max()),
                        first_s=first,
                    )
                )
            print(seed, arm, step, threshold, flush=True)
    (folder / "predictions.json").write_text(json.dumps(details, indent=2))
    print(
        "train pools with usable detections",
        {str(k): len(v) for k, v in data.pools.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[155, 255])
    main(**vars(p.parse_args()))
