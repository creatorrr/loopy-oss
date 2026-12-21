import json

import torch
from datasets import Dataset
from motion_tuning.model import add_adapter, generation_stop_ids, load_text_model
from motion_tuning.train import make_trainer
from peft import PeftModel
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
)


def tiny_checkpoint(path):
    torch.set_num_threads(1)
    torch.manual_seed(4)
    text = dict(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                layer_types=["linear_attention", "full_attention"], linear_conv_kernel_dim=4,
                linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2,
                linear_num_value_heads=4, max_position_embeddings=256,
                pad_token_id=0, bos_token_id=1, eos_token_id=2,
                rope_parameters=dict(rope_type="default", rope_theta=10000., partial_rotary_factor=.5,
                                     mrope_section=[1, 1, 0], mrope_interleaved=True))
    vision = dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2,
                  out_hidden_size=32, num_position_embeddings=16, patch_size=2,
                  spatial_merge_size=1, temporal_patch_size=1)
    full = Qwen3_5ForConditionalGeneration(Qwen3_5Config(text_config=text, vision_config=vision)).eval()
    full.save_pretrained(path)
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
    vocab.update({f"w{i}": i for i in range(4, 32)})
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", bos_token="<bos>", eos_token="<eos>", unk_token="<unk>", padding_side="left")
    tok.save_pretrained(path)
    return full, tok


def config():
    return dict(learning_rate=.001, max_steps=1, micro_batch=1, gradient_accumulation=2,
                save_steps=1, seed=3, max_seconds=120, max_length=32,
                max_completion_length=8, num_generations=2, beta=.04)


def test_chat_and_original_eos_both_stop_generation(tmp_path):
    from transformers import LogitsProcessor, LogitsProcessorList
    full, tok = tiny_checkpoint(tmp_path / "base")
    del full
    model = load_text_model(tmp_path / "base", torch.float32).eval()
    model.generation_config.eos_token_id = 31

    class ForceToken(LogitsProcessor):
        def __init__(self, token):
            self.token = token

        def __call__(self, input_ids, scores):
            scores.fill_(-float("inf"))
            scores[:, self.token] = 0
            return scores

    inputs = torch.tensor([[1, 4, 5]])
    for stop in (31, tok.eos_token_id):
        result = model.generate(inputs, max_new_tokens=3, do_sample=False,
                                eos_token_id=generation_stop_ids(model, tok),
                                logits_processor=LogitsProcessorList([ForceToken(stop)]))
        assert result.shape[1] == inputs.shape[1] + 1
        assert result[0, -1].item() == stop


def test_extraction_gradients_checkpoint_reload_and_grpo(tmp_path):
    full, tok = tiny_checkpoint(tmp_path / "base")
    model = load_text_model(tmp_path / "base", torch.float32).eval()
    inputs = torch.tensor([[1, 4, 5, 6]])
    with torch.no_grad():
        a, b = full(inputs).logits, model(inputs).logits
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
    del full
    model = add_adapter(model, rank=2, alpha=4)
    frozen_before = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
    lora_before = {n: p.clone() for n, p in model.named_parameters() if p.requires_grad}
    ds = Dataset.from_list([dict(prompt="w4 w5", completion=" w6 w7 <eos>")] * 4)
    trainer = make_trainer("sft", model, tok, ds, config(), tmp_path / "sft", cpu=True)
    trainer.train()
    assert any(not torch.equal(p, lora_before[n]) for n, p in model.named_parameters() if n in lora_before)
    assert all(torch.equal(p, frozen_before[n]) for n, p in model.named_parameters() if n in frozen_before)
    model.save_pretrained(tmp_path / "adapter")
    model.eval()
    with torch.no_grad():
        expected = model(inputs).logits
    restored = PeftModel.from_pretrained(load_text_model(tmp_path / "base", torch.float32), tmp_path / "adapter").eval()
    with torch.no_grad():
        torch.testing.assert_close(expected, restored(inputs).logits)
    warm = add_adapter(load_text_model(tmp_path / "base", torch.float32), warm_adapter=tmp_path / "adapter")
    # Test the actual trainer's sampling, logprobs, loss and optimizer separately
    # from motion semantics. The real generator/reward is checked in test_contract.
    def varied_reward(completions, **kwargs):
        return [float(sum(tok.encode(s)) % 17) for s in completions]
    rl_ds = Dataset.from_list([dict(prompt="w4 w5")] * 4)
    warm.generation_config.forced_eos_token_id = tok.eos_token_id
    before = {n: p.clone() for n, p in warm.named_parameters() if p.requires_grad}
    rl = make_trainer("grpo", warm, tok, rl_ds, config(), tmp_path / "grpo", varied_reward, cpu=True)
    assert "ref" in warm.peft_config
    assert all(not p.requires_grad for n, p in warm.named_parameters() if ".ref." in n)
    rl.train()
    assert rl.state.global_step == 1
    assert any(not torch.equal(p, before[n]) for n, p in warm.named_parameters() if n in before)
    assert all(torch.isfinite(p).all() for p in warm.parameters())
    (tmp_path / "checked.json").write_text(json.dumps(dict(sft_steps=trainer.state.global_step, grpo_steps=rl.state.global_step)))
