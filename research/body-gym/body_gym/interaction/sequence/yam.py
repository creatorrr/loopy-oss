"""Inference on trailing 975 ms patches with Google's published YAMNet weights.

Reference architecture and weights, Copyright 2019 The TensorFlow Authors.
Apache License 2.0, https://github.com/tensorflow/models/tree/master/research/audioset/yamnet
This PyTorch implementation takes complete windows from the past only, exposes
pooled features, and folds the frozen batch normalization into the convolutions.
"""

import hashlib
import sys
from pathlib import Path

import torch
from torch import nn

DIGEST = "13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744"
SAMPLES = 15600
CHANNELS = (32, 64, 128, 128, 256, 256, 512, 512, 512, 512, 512, 512, 1024, 1024)


def bank():
    hz = torch.arange(257) * 16000 / 512
    edges = torch.linspace(
        torch.log1p(torch.tensor(125 / 700)), torch.log1p(torch.tensor(7500 / 700)), 66
    )
    f = torch.log1p(hz[:, None] / 700)
    return torch.minimum(
        (f - edges[:-2]) / (edges[1:-1] - edges[:-2]),
        (edges[2:] - f) / (edges[2:] - edges[1:-1]),
    ).clamp(min=0)


class Yam(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(400))
        self.register_buffer("bank", bank())
        layers = []
        self.names = []
        channels = 1
        for i, width in enumerate(CHANNELS, start=1):
            s = 2 if i in (1, 3, 5, 7, 13) else 1
            names = ["conv"] if i == 1 else ["depthwise_conv", "pointwise_conv"]
            for name in names:
                self.names.append(f"layer{i}/{name}")
                depthwise = name == "depthwise_conv"
                c = channels if depthwise else width
                kernel = 1 if name == "pointwise_conv" else 3
                stride = s if kernel == 3 else 1
                if stride == 2:
                    layers.append(nn.ZeroPad2d((0, 1, 0, 1)))
                layers.extend(
                    [
                        nn.Conv2d(
                            channels,
                            c,
                            kernel,
                            stride=stride,
                            padding=int(stride == 1 and kernel == 3),
                            groups=channels if depthwise else 1,
                        ),
                        nn.ReLU(),
                    ]
                )
                channels = c
        self.features = nn.Sequential(*layers)
        self.logits = nn.Linear(1024, 521)

    def forward(self, wav):
        if wav.shape[-1] != SAMPLES:
            raise ValueError("One trailing 975 ms patch is required")
        mag = torch.fft.rfft(wav.unfold(-1, 400, 160) * self.window, n=512).abs()
        patch = torch.log(mag @ self.bank + 0.001)
        emb = self.features(patch[:, None]).mean((2, 3))
        return self.logits(emb).sigmoid(), emb

    @classmethod
    def load(cls, path):
        net = cls()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return net.eval()


@torch.no_grad()
def convert(path, out):
    import h5py

    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected weight file")
    net = Yam().eval()
    with h5py.File(path) as f:

        def read(k):
            return torch.from_numpy(f[k + ":0"][...])

        layers = (layer for layer in net.features if isinstance(layer, nn.Conv2d))
        for name, layer in zip(net.names, layers, strict=True):
            depthwise = name.endswith("depthwise_conv")
            kernel = "depthwise_kernel" if depthwise else "kernel"
            w = (
                read(f"{name}/{name}/{kernel}").permute(2, 3, 0, 1)
                if depthwise
                else read(f"{name}/{name}/{kernel}").permute(3, 2, 0, 1)
            )
            bn = f"{name}/bn/{name}/bn/"
            scale = (read(bn + "moving_variance") + 1e-4).rsqrt()
            layer.weight.copy_(w * scale[:, None, None, None])
            layer.bias.copy_(read(bn + "beta") - read(bn + "moving_mean") * scale)
        net.logits.weight.copy_(read("logits/logits/kernel").T)
        net.logits.bias.copy_(read("logits/logits/bias"))
    torch.save(net.state_dict(), out)


if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
