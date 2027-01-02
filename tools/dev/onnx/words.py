"""The quick words as ONNX: Nemotron Speech Streaming en 0.6b in two files, for ``loopy/sound/words_onnx.py``.

    python words.py model.safetensors OUT [--small]

The weights are NVIDIA's own (huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b, model.safetensors). ``--small`` stores the matrices in 8 bits.

    encoder.onnx   mel [1, 9 + 8 looks, 128]     the rows before and the new ones. The first look of all has one row
                   skip [1]                      looks that the rows before give once more
                   keys, values [24, 8, n, 128]  of the last n looks, 70 at most, in any order
                   ages [n]                      how many looks before the first new one each of them was, from 1
                   tail [24, 1024, 8]            what the convolutions still need
                   -> seen [looks, 640], the new keys and values, the next tail
    pieces.onnx    seen [1, 640], piece [1], h and c [2, 1, 640]  -> odds [1, 1025], h, c. Piece 1024 is nothing, before the first one

The export of the maker works out keys, values and places of all 70 looks again for every new one. Here they are kept, or lie in the file.
"""

import argparse
import math
import tempfile
from pathlib import Path

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from parts import Half, Norm, told, write
from safetensors.torch import load_file
from torch import nn

LAYERS, HEADS, WIDE, BACK = 24, 8, 128, 70
MOST = 14  # looks at a time that the file can take


def silu(x):
    return x * torch.sigmoid(x)


class Block(nn.Module):
    def __init__(self, w, k):
        super().__init__()

        def of(name):
            return w[f"encoder.layers.{k}.{name}"]

        names = "norm_feed_forward1", "norm_self_att", "norm_conv", "conv.norm", "norm_feed_forward2", "norm_out"
        self.n1, self.n2, self.n3, self.n4, self.n5, self.n6 = (Norm(of(n + ".weight"), of(n + ".bias")) for n in names)
        self.a, self.b, self.d, self.e = (Half(of(f"feed_forward{i}.linear{j}.weight").T) for i in (1, 2) for j in (1, 2))
        self.qkv, self.o = Half(torch.cat([of(f"self_attn.{n}_proj.weight") for n in "qkv"]).T), Half(of("self_attn.o_proj.weight").T)
        self.g, self.p = (Half(of(f"conv.pointwise_conv{i}.weight")[..., 0].T) for i in (1, 2))
        self.deep = Half(of("conv.depthwise_conv.weight"))
        self.register_buffer("u", of("self_attn.bias_u").float().reshape(HEADS, 1, WIDE))
        self.register_buffer("w", of("self_attn.bias_v").float().reshape(HEADS, 1, WIDE))
        behind = torch.arange(BACK + MOST - 1, -MOST, -1).double()[:, None]  # a row of ``far`` for every distance between two looks
        speed = torch.exp(torch.arange(0, 1024, 2).double() * -(math.log(10000.0) / 1024))
        place = torch.stack([torch.sin(behind * speed), torch.cos(behind * speed)], -1).flatten(1)
        self.far = Half((place @ of("self_attn.relative_k_proj.weight").double().T).reshape(-1, HEADS, WIDE).transpose(0, 1).float())

    def forward(self, x, keys, values, tail, old, new):
        x = x + 0.5 * (silu(self.n1(x) @ self.a()) @ self.b())
        looks, n, far = x.shape[0], keys.shape[1], self.far()
        q, k, v = (self.n2(x) @ self.qkv()).reshape(looks, 3, HEADS, WIDE).permute(1, 2, 0, 3).unbind(0)
        by_place, by_sound = (q + self.w)[..., None], q + self.u
        a = [by_sound @ keys.transpose(1, 2) + (far[:, old] @ by_place)[..., 0], by_sound @ k.transpose(1, 2) + (far[:, new] @ by_place)[..., 0]]
        a = (torch.cat(a, 2) * WIDE**-0.5).softmax(-1)
        x = x + (a[..., :n] @ values + a[..., n:] @ v).transpose(0, 1).reshape(looks, HEADS * WIDE) @ self.o()
        g, gate = (self.n3(x) @ self.g()).chunk(2, -1)
        g = torch.cat([tail, (g * torch.sigmoid(gate)).T], 1)
        x = x + silu(self.n4(nn.functional.conv1d(g[None], self.deep(), groups=1024)[0].T)) @ self.p()
        x = x + 0.5 * (silu(self.n5(x) @ self.d()) @ self.e())
        return self.n6(x), k, v, g[:, -8:]


class Encoder(nn.Module):
    def __init__(self, w):
        super().__init__()
        front = "encoder.subsampling."
        names = "conv_in", "layers.0.depthwise_conv", "layers.0.pointwise_conv", "layers.1.depthwise_conv", "layers.1.pointwise_conv"
        self.conv, self.bias = (nn.ModuleList(Half(w[f"{front}{n}.{kind}"]) for n in names) for kind in ("weight", "bias"))
        self.into, self.give = Half(w[front + "linear.weight"].T), Half(w["encoder_projector.weight"].T)
        self.register_buffer("into_b", w[front + "linear.bias"].float())
        self.register_buffer("give_b", w["encoder_projector.bias"].float())
        self.blocks = nn.ModuleList(Block(w, k) for k in range(LAYERS))

    def forward(self, mel, skip, ages, keys, values, tail):
        x = mel[:, None]
        for k, (w, b) in enumerate(zip(self.conv, self.bias, strict=True)):
            if k in (0, 1, 3):  # every other row and band, and nothing of what comes later
                x = nn.functional.conv2d(nn.functional.pad(x, (2, 1, 2, 1)), w(), b(), 2, groups=1 if k == 0 else 256)
            else:
                x = nn.functional.conv2d(x, w(), b())
            if k in (0, 2, 4):
                x = torch.relu(x)
        x = (x[0].transpose(0, 1).flatten(1) @ self.into() + self.into_b)[skip[0] :]
        i = torch.arange(x.shape[0])[:, None]
        old, new = BACK + MOST - 1 - (ages[None] + i), BACK + MOST - 1 - (i - i.T)
        kept = []
        for n, block in enumerate(self.blocks):
            x, *more = block(x, keys[n], values[n], tail[n], old, new)
            kept.append(more)
        return (x @ self.give() + self.give_b, *(torch.stack(some) for some in zip(*kept, strict=True)))


class Pieces(nn.Module):
    """The two LSTM layers that know what was written, and what both together make likely next."""

    def __init__(self, w):
        super().__init__()
        table = w["decoder.embedding.weight"].float().clone()
        table[1024] = 0
        self.register_buffer("table", table)
        self.lstm, self.a, self.b = nn.LSTM(640, 640, 2), nn.Linear(640, 640), nn.Linear(640, 1025)
        for net, prefix in ((self.lstm, "decoder.lstm."), (self.a, "decoder.decoder_projector."), (self.b, "joint.head.")):
            net.load_state_dict({k.removeprefix(prefix): v.float() for k, v in w.items() if k.startswith(prefix)})

    def forward(self, seen, piece, h, c):
        y, (h, c) = self.lstm(self.table[piece][None], (h, c))
        return self.b(torch.relu(seen + self.a(y[0]))), h, c


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("weights", type=Path)
    ask.add_argument("out", type=Path)
    ask.add_argument("--small", action="store_true")
    a = ask.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    Half.WIDE, w = a.small, load_file(a.weights)
    n = 33  # looks behind, for the trace
    given = torch.zeros(1, 9 + 24, 128), torch.tensor([2]), torch.arange(n, 0, -1), *torch.zeros(2, LAYERS, HEADS, n, WIDE), torch.zeros(LAYERS, 1024, 8)
    free = dict(mel={1: "frames"}, ages={0: "behind"}, keys={2: "behind"}, values={2: "behind"}, seen={0: "looks"}, keys_new={2: "looks"}, values_new={2: "looks"})
    with tempfile.TemporaryDirectory(dir=a.out) as wide:  # more than 2 GB do not fit in one file, and come out as three hundred
        file = Path(wide) / "wide.onnx" if a.small else a.out / "encoder.onnx"
        write(Encoder(w), given, file, ["mel", "skip", "ages", "keys", "values", "tail"], ["seen", "keys_new", "values_new", "tail_next"], free)
        if a.small:
            onnx.save(onnx.load(str(file)), str(file), save_as_external_data=True, location="wide.data")
            how = dict(op_types_to_quantize=["MatMul"], per_channel=True, reduce_range=True, weight_type=QuantType.QInt8, extra_options=dict(MatMulConstBOnly=True))
            quantize_dynamic(str(file), str(a.out / "encoder.onnx"), **how)
    told(a.out / "encoder.onnx")
    nothing = torch.zeros(2, 1, 640)
    write(Pieces(w), (torch.zeros(1, 640), torch.tensor([5]), nothing, nothing), a.out / "pieces.onnx", ["seen", "piece", "h", "c"], ["odds", "h_next", "c_next"], {})
    told(a.out / "pieces.onnx")


if __name__ == "__main__":
    main()
