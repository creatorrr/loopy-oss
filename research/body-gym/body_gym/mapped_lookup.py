"""Gather used rows of the frozen E4B per-layer embedding from its BF16 checkpoint."""

import json
from pathlib import Path

from safetensors import safe_open
from torch import nn


class MappedPerLayerEmbedding(nn.Module):
    def __init__(self, table, scale):
        super().__init__()
        # Keeping an ordinary CPU tensor retains the safetensors mapping across .to("mps").
        # Only the small scale buffer and the rows selected for one forward live on Metal.
        self.table = table
        self.register_buffer("scale", scale.to(table.dtype), persistent=False)

    def forward(self, ids):
        rows = self.table[ids.detach().cpu()]
        return rows.to(self.scale.device) * self.scale


def map_per_layer_embedding(backbone, base):
    base = Path(base)
    key = "model.language_model.embed_tokens_per_layer.weight"
    index = base / "model.safetensors.index.json"
    shard = (
        json.loads(index.read_text())["weight_map"][key]
        if index.is_file()
        else "model.safetensors"
    )
    with safe_open(str(base / shard), framework="pt", device="cpu") as data:
        table = data.get_tensor(key)
    name, old = next(
        (name, module)
        for name, module in backbone.named_modules()
        if name.endswith(".embed_tokens_per_layer")
    )
    if table.shape != old.weight.shape or table.dtype != old.weight.dtype:
        raise ValueError("Per-layer table differs from the loaded model")
    parent, child = name.rsplit(".", 1)
    setattr(
        backbone.get_submodule(parent),
        child,
        MappedPerLayerEmbedding(table, old.embed_scale),
    )
    return table.numel()
