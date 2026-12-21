"""Train or load the causal turn forecast. One row is 100 ms."""

import torch
from torch import nn


class Timing(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.encoder = nn.Sequential(nn.Linear(30, 128), nn.SiLU(), nn.Linear(128, 256))
        if kind == "gru":
            self.temporal = nn.GRU(
                256, 256, batch_first=True, num_layers=2, dropout=0.12
            )
        elif kind == "transformer":
            self.temporal = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    256, 4, 512, 0.12, batch_first=True, norm_first=True
                ),
                2,
                enable_nested_tensor=False,
            )
            self.position = nn.Parameter(torch.randn(1, 80, 256) * 0.02)
            self.register_buffer(
                "mask", torch.ones(80, 80, dtype=torch.bool).triu(1), persistent=False
            )
        else:
            raise ValueError(kind)
        self.readout = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 24))

    def forward(self, x):
        h = self.encoder(x)
        if self.kind == "gru":
            h, _ = self.temporal(h)
        else:
            n = x.shape[1]
            h = self.temporal(
                h + self.position[:, :n], mask=self.mask[:n, :n], is_causal=True
            )
        return self.readout(h).unflatten(-1, (4, 6))

    @classmethod
    def load(cls, path):
        b = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(b["kind"])
        model.load_state_dict(b["model"])
        return model.eval()
