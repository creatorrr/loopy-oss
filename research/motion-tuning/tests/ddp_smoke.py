"""Two-process CPU smoke for distributed SFT, GRPO and checkpoint synchronization."""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from datasets import Dataset
from transformers import PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motion_tuning.model import add_adapter, load_text_model
from motion_tuning.train import make_trainer
from test_training import config, tiny_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    torch.set_num_threads(1)
    if rank == 0:
        tiny_checkpoint(args.out / "base")
    dist.barrier()
    tok = PreTrainedTokenizerFast.from_pretrained(args.out / "base", padding_side="left")
    model = add_adapter(load_text_model(args.out / "base", torch.float32), rank=2, alpha=4)
    ds = Dataset.from_list([dict(prompt="w4 w5", completion=" w6 w7 <eos>")] * 8)
    cfg = config()
    cfg["max_steps"] = 2
    sft = make_trainer("sft", model, tok, ds, cfg, args.out / "sft", cpu=True)
    sft.train()
    sft.save_model(str(args.out / "adapter"))
    dist.barrier()
    warm = add_adapter(load_text_model(args.out / "base", torch.float32), warm_adapter=args.out / "adapter")
    warm.generation_config.forced_eos_token_id = tok.eos_token_id
    def reward(completions, **kwargs):
        return [float(sum(tok.encode(s)) % 17) for s in completions]
    ds = Dataset.from_list([dict(prompt="w4 w5")] * 8)
    grpo = make_trainer("grpo", warm, tok, ds, cfg, args.out / "grpo", reward, cpu=True)
    grpo.train()
    checksum = torch.tensor(sum(p.detach().double().sum().item() for p in warm.parameters() if p.requires_grad), dtype=torch.float64)
    all_sums = [torch.zeros_like(checksum) for _ in range(dist.get_world_size())]
    dist.all_gather(all_sums, checksum)
    assert all(torch.allclose(checksum, value, atol=1e-8, rtol=1e-8) for value in all_sums)
    if rank == 0:
        (args.out / "passed.json").write_text(json.dumps(dict(world_size=dist.get_world_size(),
            sft_steps=sft.state.global_step, grpo_steps=grpo.state.global_step, synchronized=True)))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
