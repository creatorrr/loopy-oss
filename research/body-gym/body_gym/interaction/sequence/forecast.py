"""Two speakers, shared network. Reversing the input exchanges the output roles."""

import torch
from torch import nn

if __package__:
    from .frontend import DIM, VAD_WIDTH
else:
    from frontend import DIM, VAD_WIDTH

HISTORY = 80
KINDS = ("activity", "spectrum", "joint", "attention")


class Projection(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        d = (
            VAD_WIDTH
            if kind == "activity"
            else DIM - VAD_WIDTH
            if kind == "spectrum"
            else DIM
        )
        h = 96 if kind == "activity" else 160
        self.encode = nn.Sequential(
            nn.Linear(d, h),
            nn.LayerNorm(h),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(h, h // 2),
        )
        self.input = nn.LayerNorm(h)
        if kind == "attention":
            self.pos = nn.Parameter(torch.randn(1, HISTORY, h) * 0.03)
            self.register_buffer(
                "mask",
                torch.ones(HISTORY, HISTORY, dtype=torch.bool).triu(1),
                persistent=False,
            )
            self.temporal = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    h, 4, h * 2, 0.17, batch_first=True, norm_first=True
                ),
                2,
                enable_nested_tensor=False,
            )
        else:
            self.temporal = nn.GRU(h, h, 2, dropout=0.2, batch_first=True)
        self.readout = nn.Sequential(
            nn.LayerNorm(h),
            nn.Linear(h, 96),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(96, 20),
        )

    def forward(self, x):
        batch, n, _, _ = x.shape
        if self.kind == "activity":
            x = x[..., :VAD_WIDTH]
        if self.kind == "spectrum":
            x = x[..., VAD_WIDTH:]
        coded = self.encode(x)
        pair = torch.cat((coded, coded.flip(2)), dim=-1)
        z = self.input(pair.transpose(1, 2).reshape(batch * 2, n, -1))
        if self.kind == "attention":
            out = self.temporal(
                z + self.pos[:, :n], mask=self.mask[:n, :n], is_causal=True
            )
        else:
            out = self.temporal(z)[0]
        # Each row predicts this role, the opposite role and four related events.
        h = self.readout(out).view(batch, 2, n, 4, 5).transpose(1, 2)
        self_speech = h[..., 0:1]
        overlap = 0.5 * (h[..., 1:2] + h.flip(2)[..., 1:2])
        return torch.cat(
            [self_speech, self_speech.flip(2), overlap, h[..., 2:]], dim=-1
        )

    @classmethod
    def load(cls, path):
        obj = torch.load(path, map_location="cpu", weights_only=True)
        net = cls(
            "attention"
            if obj["kind"] in ("small-mix", "small-adapt", "soft35", "soft65")
            else obj["kind"]
        )
        net.load_state_dict(obj["model"])
        return net.eval()
