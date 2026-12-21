"""Inspect the effective v62 LoRA branches without loading the base model."""

import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file


def audit(path):
    cfg = json.loads((path / "adapter_config.json").read_bytes())
    weights = path / "adapter_model.safetensors"
    with weights.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    tensors = load_file(str(weights), device="cpu")
    branches = {}
    for part in ("A", "B"):
        suffix = f".lora_{part}.weight"
        branch = {
            k.removesuffix(suffix): v for k, v in tensors.items() if k.endswith(suffix)
        }
        if not branch or not all(t.isfinite().all() for t in branch.values()):
            raise ValueError("Missing or nonfinite LoRA weights")
        branches[part] = branch
    a, b = branches.values()
    if set(a) != set(b) or len(tensors) != 2 * len(a) or cfg.get("use_dora"):
        raise ValueError("Expect only paired LoRA matrices")
    return dict(
        sha256=digest,
        rank=cfg["r"],
        alpha=cfg["lora_alpha"],
        targets=sorted({k.rsplit(".", 1)[-1] for k in a}),
        pattern=cfg["target_modules"],
        bias=cfg["bias"],
        pairs=len(a),
        **{
            p: dict(
                zeros=sum(not t.count_nonzero() for t in vec.values()),
                elements=sum(t.numel() for t in vec.values()),
                l2=sum(float(t.double().square().sum()) for t in vec.values()) ** 0.5,
            )
            for p, vec in branches.items()
        },
    )


def main(root):
    torch.set_num_threads(1)
    return {
        kind: audit(path / "adapter")
        for kind, path in (("body", root), ("speech", root / "speech-motor"))
    }


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=2, allow_nan=False))
