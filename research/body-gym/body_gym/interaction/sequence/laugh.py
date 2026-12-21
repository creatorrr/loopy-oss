"""Causal laughter evidence from a mono room channel, evaluated every 100 ms."""

from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HOP = 320
WINDOW = 640
BANDS = 64
HISTORY = 80


@lru_cache
def filters():
    hz = np.arange(513) * 16000 / 1024
    edges = 700 * np.expm1(
        np.linspace(np.log1p(60 / 700), np.log1p(7750 / 700), BANDS + 2)
    )
    low, mid, high = (a[:, None] for a in (edges[:-2], edges[1:-1], edges[2:]))
    weights = np.maximum(
        0, np.minimum((hz - low) / (mid - low), (high - hz) / (high - mid))
    )
    return (weights / weights.sum(axis=1, keepdims=True)).T.astype(np.float32)


def mel(x):
    """One complete frame ends at each multiple of HOP. No centered future samples."""
    x = np.asarray(x, np.float32)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Finite mono samples required")
    if len(x) < HOP:
        return np.empty((0, BANDS), np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (HOP, 0)), WINDOW)[
        ::HOP
    ]
    z = frames * np.hanning(WINDOW).astype(np.float32)
    power = abs(np.fft.rfft(z, 1024, axis=-1)) ** 2
    return ((np.log(power @ filters() + 1e-8) + 7) / 4).astype(np.float32)


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(a, b, 3, stride=(1, 2), bias=False), nn.BatchNorm2d(b), nn.SiLU()
        )

    def forward(self, x):
        return self.layers(F.pad(x, (1, 1, 2, 0)))


class Laugh(nn.Module):
    def __init__(self, kind="conv"):
        super().__init__()
        self.kind = kind
        if kind == "conv":
            self.encoder = nn.Sequential(Block(1, 16), Block(16, 24), Block(24, 32))
            width = 32 * 8
        elif kind == "dense":
            self.encoder = nn.Sequential(
                nn.Linear(BANDS, 160), nn.LayerNorm(160), nn.SiLU(), nn.Dropout(0.12)
            )
            width = 160
        else:
            raise ValueError(kind)
        self.gru = nn.GRU(width, 96, 2, batch_first=True, dropout=0.20)
        self.head = nn.Sequential(
            nn.LayerNorm(96),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        if self.kind == "conv":
            z = self.encoder(x[:, None]).transpose(1, 2).flatten(2)
        else:
            z = self.encoder(x)
        return self.head(self.gru(z)[0]).squeeze(-1)

    @classmethod
    def load(cls, path):
        d = torch.load(path, map_location="cpu", weights_only=True)
        net = cls(d["kind"])
        net.load_state_dict(d["state"])
        return net.eval()

    @torch.inference_mode()
    def probability(self, room):
        x = np.asarray(room, dtype=np.float32)
        pad = (HISTORY + 1) * HOP
        y = mel(np.pad(x[-pad:], (max(0, pad - len(x)), 0)))[1:]
        return float(self(torch.from_numpy(y)[None])[0, -1].sigmoid())
