"""Merge a validated adapter into a standalone text planner; never upload or deploy."""
import argparse
from pathlib import Path

import torch
from peft import PeftModel

from .core import CONTRACT, MODEL, REVISION, STATE_NOTE, write_json
from .model import generation_stop_ids, load_text_model, load_tokenizer


def main():
    ap = argparse.ArgumentParser()
    for name in ("bundle", "adapter", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    model = load_text_model(args.bundle / "planner", torch.bfloat16)
    model = PeftModel.from_pretrained(model, str(args.adapter))
    model = model.merge_and_unload(safe_merge=True)
    tok = load_tokenizer(args.bundle / "planner")
    # Match Trainer's chat EOS alignment: the original generation_config has
    # endoftext, while the tokenizer and SFT targets use im_end.
    model.generation_config.eos_token_id = generation_stop_ids(model, tok)
    model.config.eos_token_id = tok.eos_token_id
    model.config.pad_token_id = model.generation_config.pad_token_id = tok.pad_token_id
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    write_json(args.out / "motion_contract.json", dict(contract=CONTRACT, prompt_suffix=STATE_NOTE,
        original_model=MODEL, revision=REVISION, adapter=str(args.adapter),
        architecture="Qwen3_5ForCausalLM", mtp=False, vision=False))


if __name__ == "__main__":
    main()
