"""The two models that read text, as ONNX: a line reader, or her own quick decision.

    python texts.py lines|decide FOLDER OUT [--wide]

FOLDER is what the worker reads (``lines_worker.py``, ``decide_worker.py``). The ModernBERT inside is written out here once more, so that nothing
of transformers is in the graph. Heat, lean and which kinds a speaker may have are inside as well, so what comes out are the chances that
the workers give. Any number of texts of any length. ``--wide`` writes wide.onnx for small.py, with the word table in 8 bits.
"""

import argparse
import json
import math
from pathlib import Path

import torch
from parts import Half, Norm, told, write
from safetensors.torch import load_file
from torch import nn

NEVER = -3e38


class Table(nn.Module):
    """The word table. ``small`` keeps it in 8 bits, with one scale for each word."""

    def __init__(self, w, small):
        super().__init__()
        self.small = small
        if small:
            scale = w.float().abs().amax(1, keepdim=True).clamp_min(1e-9) / 127
            self.register_buffer("w", (w.float() / scale).round().clamp(-127, 127).to(torch.int8))
            self.register_buffer("scale", scale)
        else:
            self.register_buffer("w", w.half())

    def forward(self, ids):
        x = nn.functional.embedding(ids, self.w).float()
        return x * nn.functional.embedding(ids, self.scale) if self.small else x


class Layer(nn.Module):
    def __init__(self, w, k, about):
        super().__init__()
        self.heads = about["num_attention_heads"]
        self.wide = about["hidden_size"] // self.heads
        self.near = about["layer_types"][k] == "sliding_attention"
        self.first = nn.Identity() if k == 0 else Norm(w[f"layers.{k}.attn_norm.weight"], eps=about["norm_eps"])
        self.second = Norm(w[f"layers.{k}.mlp_norm.weight"], eps=about["norm_eps"])
        self.qkv, self.o, self.ig, self.p = (Half(w[f"layers.{k}.{name}.weight"].T) for name in ("attn.Wqkv", "attn.Wo", "mlp.Wi", "mlp.Wo"))

    def turn(self, x, cos, sin):
        half = self.wide // 2
        return x * cos + torch.cat([-x[..., half:], x[..., :half]], -1) * sin

    def forward(self, x, cos, sin, masks):
        b, n = x.shape[0], x.shape[1]
        q, k, v = (self.first(x) @ self.qkv()).reshape(b, n, 3, self.heads, self.wide).permute(2, 0, 3, 1, 4).unbind(0)
        a = self.turn(q, cos, sin) @ self.turn(k, cos, sin).transpose(2, 3) * self.wide**-0.5 + masks[self.near]
        x = x + (a.softmax(-1) @ v).transpose(1, 2).reshape(b, n, self.heads * self.wide) @ self.o()
        into, gate = (self.second(x) @ self.ig()).chunk(2, -1)
        return x + (nn.functional.gelu(into) * gate) @ self.p()


class ModernBert(nn.Module):
    def __init__(self, w, about, small):
        super().__init__()
        plain = about["hidden_activation"] == "gelu" and not any(about[k] for k in ("norm_bias", "attention_bias", "mlp_bias"))
        thetas = {v["rope_theta"] for v in about["rope_parameters"].values()}
        if not plain or len(thetas) != 1:
            raise SystemExit("this ModernBERT is built in another way than ours")
        self.table = Table(w["embeddings.tok_embeddings.weight"], small)
        self.norm, self.last = (Norm(w[name], eps=about["norm_eps"]) for name in ("embeddings.norm.weight", "final_norm.weight"))
        self.layers = nn.ModuleList(Layer(w, k, about) for k in range(about["num_hidden_layers"]))
        self.near = about["local_attention"] // 2
        wide = about["hidden_size"] // about["num_attention_heads"]
        self.register_buffer("speed", 1 / (thetas.pop() ** (torch.arange(0, wide, 2).float() / wide)))

    def forward(self, ids, mask):
        at = torch.arange(ids.shape[1]).float()
        angle = at[:, None] * self.speed[None]
        angle = torch.cat([angle, angle], -1)
        cos, sin, never = angle.cos()[None, None], angle.sin()[None, None], torch.tensor(NEVER)
        everywhere = torch.where(mask[:, None, None, :] > 0, 0.0, never)
        far = torch.where((at[None] - at[:, None]).abs() > self.near, never, 0.0)[None, None]
        masks = {False: everywhere, True: torch.minimum(everywhere, far)}
        x = self.norm(self.table(ids))
        for layer in self.layers:
            x = layer(x, cos, sin, masks)
        return self.last(x)


def read(folder, about):
    folder = Path(folder)
    return (json.loads((folder / name).read_text()) for name in ("config.json", about)), load_file(folder / "model.safetensors")


def under(w, prefix):
    return {k.removeprefix(prefix): v for k, v in w.items() if k.startswith(prefix)}


class Lines(nn.Module):
    INPUTS = "input_ids", "attention_mask", "who"

    def __init__(self, folder, small=False):
        super().__init__()
        (about, reader), w = read(folder, "reader.json")
        if about["classifier_pooling"] != "mean" or about["classifier_bias"] or about["classifier_activation"] != "gelu":
            raise SystemExit("this line reader is built in another way than ours")
        self.bert, self.heat = ModernBert(under(w, "model."), about, small), reader["heat"]
        self.dense, self.norm, self.out = Half(w["head.dense.weight"].T), Norm(w["head.norm.weight"], eps=about["norm_eps"]), Half(w["classifier.weight"].T)
        self.register_buffer("bias", w["classifier.bias"].float())
        self.register_buffer("may", torch.tensor([[float(n == who) for n, _ in reader["names"]] for who in ("loopy", "room")]))

    def forward(self, input_ids, attention_mask, who):
        there = attention_mask.float()[..., None]
        x = (self.bert(input_ids, attention_mask) * there).sum(1) / there.sum(1)
        x = (self.norm(nn.functional.gelu(x @ self.dense())) @ self.out() + self.bias) / self.heat
        return torch.where(self.may[who] > 0, x, torch.tensor(-1e4)).softmax(-1)


class Decide(nn.Module):
    INPUTS = "input_ids", "attention_mask"

    def __init__(self, folder, small=False):
        super().__init__()
        (about, own), w = read(folder, "about.json")
        names = own["names"]
        self.bert, self.sizes = ModernBert(under(w, "encoder."), about, small), [len(v) for v in names.values()]
        self.norm = Norm(w["norm.weight"], w["norm.bias"])
        lean = torch.zeros(sum(self.sizes))
        lean[0] = own.get("lean", 0.0)  # the first option of the first question: for her
        self.register_buffer("look", w["look"].float().T.contiguous() / math.sqrt(about["hidden_size"]))
        self.register_buffer("out", w["out.weight"].float().T.contiguous())
        self.register_buffer("bias", w["out.bias"].float())
        self.register_buffer("mine", torch.block_diag(*[torch.ones(1, n) for n in self.sizes]))
        self.register_buffer("heat", torch.cat([torch.full((len(v),), own.get("heat", {}).get(k, 1.0)) for k, v in names.items()]))
        self.register_buffer("lean", lean)

    def forward(self, input_ids, attention_mask):
        x = self.bert(input_ids, attention_mask)
        seen = torch.where(attention_mask[..., None] > 0, x @ self.look, torch.tensor(NEVER)).softmax(1)
        y = (((self.norm(seen.transpose(1, 2) @ x) @ self.out) * self.mine).sum(1) + self.bias) / self.heat + self.lean
        return torch.cat([p.sigmoid() if n == 1 else p.softmax(-1) for n, p in zip(self.sizes, y.split(self.sizes, -1), strict=True)], -1)


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("kind", choices=("lines", "decide"))
    ask.add_argument("folder", type=Path)
    ask.add_argument("out", type=Path)
    ask.add_argument("--wide", action="store_true")
    a = ask.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    Half.WIDE = a.wide
    kind = Lines if a.kind == "lines" else Decide
    ids, mask = torch.randint(5, 4000, (2, 23), generator=torch.Generator().manual_seed(0)), torch.ones(2, 23, dtype=torch.long)
    mask[1, 17:] = 0
    free = {name: {0: "batch", 1: "length"} for name in kind.INPUTS[:2]} | {name: {0: "batch"} for name in (*kind.INPUTS[2:], "chances")}
    file = a.out / ("wide.onnx" if a.wide else "model.onnx")
    write(kind(a.folder, a.wide), (ids, mask, torch.tensor([0, 1]))[: len(kind.INPUTS)], file, list(kind.INPUTS), ["chances"], free)
    told(file)


if __name__ == "__main__":
    main()
