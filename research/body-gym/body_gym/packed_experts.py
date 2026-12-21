"""Weight-only 4-bit routing experts for the optional 26B Mac worker."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from .backbones import MOE, REVISIONS, weights

GROUP = 32


def pack(weight):
    groups = weight.float().reshape(*weight.shape[:-1], -1, GROUP)
    scale = (groups.abs().amax(-1) / 7).clamp_min(1e-8)
    nibble = (groups / scale.unsqueeze(-1)).round().clamp(-7, 7).to(torch.int16) + 8
    nibble = nibble.flatten(-2)
    return (nibble[..., ::2] | (nibble[..., 1::2] << 4)).byte(), scale.to(
        torch.bfloat16
    )


def unpack(bits, scale):
    q = torch.stack((bits & 15, bits >> 4), -1).reshape(*scale.shape, GROUP)
    return ((q.to(scale.dtype) - 8) * scale.unsqueeze(-1)).flatten(-2)


class RoutedExperts(nn.Module):
    def __init__(self, original, *, encode):
        super().__init__()
        self.act_fn = original.act_fn
        for name in ("gate_up_proj", "down_proj"):
            source = getattr(original, name)
            if encode:
                # Process one expert at a time to bound quantizer memory.
                pairs = [pack(w) for w in source.detach().unbind()]
                bits, scale = (torch.stack(parts) for parts in zip(*pairs, strict=True))
            else:
                dims = source.shape
                bits = torch.empty(
                    *dims[:-1], dims[-1] // 2, device="meta", dtype=torch.uint8
                )
                scale = torch.empty(
                    *dims[:-1], dims[-1] // GROUP, device="meta", dtype=torch.bfloat16
                )
            self.register_buffer(name + "_bits", bits)
            self.register_buffer(name + "_scale", scale)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        result = torch.zeros_like(hidden_states)
        for expert in top_k_index.unique().tolist():
            if expert >= len(self.down_proj_bits):
                continue
            rows, slots = torch.where(top_k_index == expert)
            gate, up = F.linear(
                hidden_states[rows],
                unpack(self.gate_up_proj_bits[expert], self.gate_up_proj_scale[expert]),
            ).chunk(2, -1)
            out = F.linear(
                self.act_fn(gate) * up,
                unpack(self.down_proj_bits[expert], self.down_proj_scale[expert]),
            )
            result.index_add_(
                0, rows, (out * top_k_weights[rows, slots, None]).to(result.dtype)
            )
        return result


def replace(model, encode):
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextExperts

    names = [k for k, m in model.named_modules() if isinstance(m, Gemma4TextExperts)]
    if not names:
        raise ValueError("expected Gemma 4 routed experts")
    for k in names:
        model.set_submodule(k, RoutedExperts(model.get_submodule(k), encode=encode))


def export(destination):
    from transformers import AutoModel, AutoProcessor

    if destination.exists():
        raise FileExistsError(destination)
    base = weights(MOE)
    model = AutoModel.from_pretrained(
        base, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    replace(model, True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "packed"
        root.mkdir()
        model.config.save_pretrained(root)
        AutoProcessor.from_pretrained(base).save_pretrained(root)
        part, size = {}, 0
        files = []

        def flush():
            fname = f"weights-{len(files):03}.safetensors"
            save_file(part, root / fname)
            files.append(fname)
            part.clear()

        for k, v in model.state_dict().items():
            # A shard may include tied weights; the file format needs distinct storage.
            part[k] = v.contiguous().clone()
            size += v.numel() * v.element_size()
            if size >= 512 * 1024**2:
                flush()
                size = 0
        if part:
            flush()
        (root / "packed.json").write_text(
            json.dumps(
                dict(model=MOE, revision=REVISIONS[MOE], group=GROUP, files=files)
            )
        )
        root.rename(destination)


def load(path, device):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModel

    meta = json.loads((path / "packed.json").read_text())
    if (meta["model"], meta["revision"], meta["group"]) != (MOE, REVISIONS[MOE], GROUP):
        raise ValueError("incompatible packed backbone")
    with init_empty_weights():
        model = AutoModel.from_config(
            AutoConfig.from_pretrained(path),
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
    replace(model, False)
    missing = set(model.state_dict())
    for name in meta["files"]:
        with safe_open(path / name, framework="pt", device="cpu") as f:
            for key in f.keys():
                missing.remove(key)
                parent, attr = key.rsplit(".", 1)
                module = model.get_submodule(parent)
                value = f.get_tensor(key).to(device)
                if attr in module._parameters:
                    value = nn.Parameter(value, requires_grad=False)
                setattr(module, attr, value)
    if missing:
        raise ValueError("incomplete packed model")
    return model.to(device).eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    export(p.parse_args().destination)
