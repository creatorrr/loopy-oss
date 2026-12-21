"""Load the frozen planner's text decoder without changing its weights."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj", "gate_proj", "up_proj", "down_proj"]


def load_text_model(path, dtype=torch.bfloat16):
    path = Path(path)
    raw = json.loads((path / "config.json").read_text())
    config = Qwen3_5TextConfig.from_dict(raw.get("text_config", raw))
    kwargs = dict(config=config, dtype=dtype, attn_implementation="sdpa", output_loading_info=True)
    if "text_config" in raw:
        kwargs["key_mapping"] = {r"^model\.language_model\.": "model."}
    model, info = Qwen3_5ForCausalLM.from_pretrained(str(path), **kwargs)
    unexpected = [k for k in info["unexpected_keys"] if not k.startswith(("model.visual.", "mtp.", "model.mtp."))]
    if info["missing_keys"] or info.get("mismatched_keys") or unexpected:
        raise RuntimeError(f"Unmatched text weights: {info}")
    return model


def add_adapter(model, rank=16, alpha=32, warm_adapter=None):
    if warm_adapter:
        model = PeftModel.from_pretrained(model, str(warm_adapter), is_trainable=True)
        # GRPOTrainer copies the loaded adapter into its frozen `ref` adapter.
    else:
        model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.,
                                               target_modules=TARGETS, bias="none", task_type="CAUSAL_LM"))
    model.enable_input_require_grads()
    return model


def load_tokenizer(path):
    tok = AutoTokenizer.from_pretrained(str(path), padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def generation_stop_ids(model, tokenizer):
    """Preserve the original stop token and add chat EOS, as GRPOTrainer does."""
    original = model.generation_config.eos_token_id
    original = [] if original is None else [original] if isinstance(original, int) else original
    return list(dict.fromkeys([tokenizer.eos_token_id, *original]))
