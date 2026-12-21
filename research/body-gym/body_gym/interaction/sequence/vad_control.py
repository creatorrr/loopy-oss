"""The matched WebRTC baseline as a drop-in for the forecasting head in a replay."""

import json
import sys
from pathlib import Path

import torch
from torch import nn


class Table(nn.Module):
    def __init__(self, scores):
        super().__init__()
        if scores.shape != (36, 4, 6) or not torch.isfinite(scores).all():
            raise ValueError("Invalid WebRTC state table")
        self.register_buffer("scores", scores)

    def forward(self, x):
        state = x[..., :5].sum(-1).round().long()
        return self.scores[state * 6 + state.flip(-1)]

    @classmethod
    def load(cls, path):
        return cls(torch.load(path, map_location="cpu", weights_only=True)).eval()


def fit(root):
    if __package__:
        from .fit_forecast import control, dataset
    else:
        from fit_forecast import control, dataset
    records = [
        r
        for r in json.loads((root / "audio.json").read_bytes())
        if r["split"] == "train"
    ]
    data, ix, _ = dataset(records, "cpu")
    index, scores = control(data, ix["train"], "webrtc")
    table = Table(scores)
    torch.testing.assert_close(table(data["x"]).flatten(0, 1), scores[index])
    torch.save(scores, root / "forecast/webrtc.pt")
    print("calls", len(records), "states", len(scores))


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
