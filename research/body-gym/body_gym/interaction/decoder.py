"""Conditioned residual trajectories in phase coordinates. No actuator I/O."""

import torch
import torch.nn.functional as F
from torch import nn


class Decoder(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in ("residual", "flow"):
            raise ValueError(kind)
        self.kind = kind
        dim = 64 + (9 * 51 + 1 if kind == "flow" else 0)
        self.net = nn.Sequential(
            nn.Linear(dim, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, 384),
            nn.SiLU(),
            nn.Linear(384, 384),
            nn.SiLU(),
            nn.Linear(384, 459),
        )

    def forward(self, cond, z=None, t=None):
        x = (
            cond
            if self.kind == "residual"
            else torch.cat([cond, z.flatten(1), t.flatten(1)], 1)
        )
        return self.net(x).view(-1, 51, 9)

    def objective(self, c, offset):
        if self.kind == "residual":
            return F.smooth_l1_loss(self(c), offset, beta=0.025)
        noise = torch.randn_like(offset) * 0.075
        t = torch.rand(len(c), 1, 1, device=c.device)
        return F.mse_loss(self(c, noise.lerp(offset, t), t), offset - noise)

    def sample(self, c, noise=None):
        if self.kind == "residual":
            z = self(c)
        else:
            z = c.new_zeros(len(c), 51, 9) if noise is None else 0.075 * noise
            for i in range(8):
                z = z + self(c, z, c.new_full((len(c), 1, 1), i / 8)) / 8
        # Match both ends, suppress phase-grid noise, keep coordinated shape.
        z = F.avg_pool1d(z.transpose(1, 2), 5, stride=1, padding=2).transpose(1, 2)
        ramp = torch.linspace(0, 1, 51, device=z.device).reshape(1, -1, 1)
        return (z - z[:, :1].lerp(z[:, -1:], ramp)).clamp(-0.25, 0.25)

    @classmethod
    def load(cls, path):
        d = torch.load(path, map_location="cpu", weights_only=True)
        m = cls(d["kind"])
        m.load_state_dict(d["model"])
        return m.eval()


def retrieve(c, bank):
    # Only training examples participate. Equal role is preferred.
    d = torch.cdist(c[:, :36], bank["x"][:, :36]) + 0.5 * torch.cdist(
        c[:, 56:], bank["x"][:, 56:]
    )
    return bank["offset"][d.argmin(1)].clamp(-0.25, 0.25)
