"""Exercise every GPU and an NCCL collective before model allocation."""
import argparse
import os
import subprocess
from datetime import timedelta

import torch
import torch.distributed as dist

from .core import write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rank, local = int(os.environ.get("RANK", 0)), int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA runtime unavailable: check wheel and host driver compatibility")
    torch.cuda.set_device(local)
    props = torch.cuda.get_device_properties(local)
    if props.total_memory < 38_000_000_000 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected a BF16-capable GPU with at least 38 GB")
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(seconds=120))
    a = torch.randn(1024, 1024, dtype=torch.bfloat16, device=f"cuda:{local}", requires_grad=True)
    (a @ a.T).float().square().mean().backward()
    assert torch.isfinite(a.grad).all()
    x = torch.tensor([rank + 1.], device=a.device)
    if world > 1:
        dist.all_reduce(x)
    assert x.item() == world * (world + 1) / 2
    from pathlib import Path
    write_json(Path(args.out) / f"rank{rank}.json", dict(rank=rank, gpu=props.name,
        bytes=props.total_memory, torch=torch.__version__, cuda=torch.version.cuda, world_size=world,
        driver=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()))
    print(f"rank {rank}: {props.name}; BF16 backward and NCCL passed", flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
