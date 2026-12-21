import json
import math
from contextlib import ExitStack

import pytest
import torch
from motion_tuning.merge_weights import (
    ShardWriter,
    TensorFiles,
    adapter_spec,
    effective_weight,
    interpolate,
    merge,
    sha,
    tensor_diagnostics,
    text_key,
)
from safetensors import safe_open
from safetensors.torch import save_file


def test_effective_weight_interpolation_does_not_average_lora_factors():
    base = torch.zeros((2, 2), dtype=torch.bfloat16)
    a1, b1 = torch.tensor([[1., 2.]]), torch.tensor([[3.], [4.]])
    a2, b2 = torch.tensor([[5., 6.]]), torch.tensor([[7.], [8.]])
    first, second = effective_weight(base, a1, b1, 2), effective_weight(base, a2, b2, 2)
    result = interpolate(first, second, .25)
    expected = .75 * (2 * b1 @ a1) + .25 * (2 * b2 @ a2)
    wrong = 2 * (.75 * b1 + .25 * b2) @ (.75 * a1 + .25 * a2)
    assert torch.equal(result, expected)
    assert not torch.equal(result, wrong)


@pytest.mark.parametrize("method", ["linear", "slerp"])
def test_endpoints_match_identical_effective_merge_path(method):
    base = torch.tensor([[1., 1.], [-1., 2.]], dtype=torch.bfloat16)
    first = effective_weight(base, torch.tensor([[.17, .04]]), torch.tensor([[.07], [-.01]]), 2)
    second = effective_weight(base, torch.tensor([[.09, .13]]), torch.tensor([[-.02], [.05]]), 2)
    assert torch.equal(interpolate(first, second, 0, method), first)
    assert torch.equal(interpolate(first, second, 1, method), second)
    assert torch.equal(interpolate(first, second, 0, method).bfloat16(), first.bfloat16())
    assert torch.equal(interpolate(first, second, 1, method).bfloat16(), second.bfloat16())


def test_slerp_collinear_and_antipodal_use_same_linear_path():
    a = torch.tensor([1., 2., 3.])
    for b in (a + .0001, -a):
        assert tensor_diagnostics(a, b)["linear_fallback"]
        assert torch.equal(interpolate(a, b, .3, "slerp"), interpolate(a, b, .3, "linear"))


def test_slerp_rotates_orthogonal_equal_norm_weights():
    a, b = torch.tensor([1., 0.]), torch.tensor([0., 1.])
    assert not tensor_diagnostics(a, b)["linear_fallback"]
    spherical = interpolate(a, b, .5, "slerp")
    assert torch.allclose(spherical, torch.tensor([math.sqrt(.5), math.sqrt(.5)]))
    assert torch.allclose(spherical.norm(), torch.tensor(1.))
    assert interpolate(a, b, .5, "linear").norm() < .71


def test_only_final_output_cast_preserves_small_updates_until_interpolation():
    base = torch.ones((1, 1), dtype=torch.bfloat16)
    left = effective_weight(base, torch.ones((1, 1)), torch.tensor([[.003]]), 1)
    right = effective_weight(base, torch.ones((1, 1)), torch.tensor([[.004]]), 1)
    correct = interpolate(left, right, .5).bfloat16()
    prematurely_rounded = interpolate(left.bfloat16(), right.bfloat16(), .5).bfloat16()
    assert left.dtype == right.dtype == torch.float32
    assert correct.item() == 1
    assert prematurely_rounded.item() == 1
    # A higher weight crosses the final BF16 rounding boundary only in the early-cast path.
    correct = interpolate(left, right, .6).bfloat16()
    prematurely_rounded = interpolate(left.bfloat16(), right.bfloat16(), .6).bfloat16()
    assert correct.item() == 1 and prematurely_rounded.item() > 1


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -.1, 1.1])
def test_invalid_interpolation_weight_is_rejected(bad):
    with pytest.raises(ValueError, match="weight"):
        interpolate(torch.ones(2), torch.ones(2), bad)


def test_shape_and_nonfinite_failures_are_rejected():
    with pytest.raises(ValueError, match="matching"):
        interpolate(torch.ones(2), torch.ones(3), .5)
    with pytest.raises(ValueError, match="finite"):
        interpolate(torch.tensor([float("nan")]), torch.ones(1), .5)
    with pytest.raises(ValueError, match="match"):
        effective_weight(torch.ones(2, 2), torch.ones(1, 3), torch.ones(2, 1), 1)


def test_shard_writer_and_reader_round_trip_without_a_full_model(tmp_path):
    writer = ShardWriter(tmp_path, limit_bytes=16)
    weights = {"model.a": torch.arange(8).reshape(2, 4).bfloat16(), "model.b": torch.ones(3),
               "lm_head.weight": torch.arange(6).reshape(2, 3).float()}
    for key, tensor in weights.items():
        writer.add(key, tensor)
    writer.finish()
    assert len(list(tmp_path.glob("*.safetensors"))) == 3
    with ExitStack() as stack:
        found = TensorFiles(tmp_path, stack)
        assert found.handles.keys() == weights.keys()
        for key, tensor in weights.items():
            assert torch.equal(found.tensor(key), tensor)
    path = tmp_path / "model.safetensors.index.json"
    index = json.loads(path.read_text())
    index["weight_map"].pop("model.b")
    path.write_text(json.dumps(index))
    with ExitStack() as stack, pytest.raises(ValueError, match="index"):
        TensorFiles(tmp_path, stack)


def test_consolidated_single_file_takes_precedence_and_reports_stale_index(tmp_path):
    weights = {"model.a": torch.tensor([1., 2.]), "model.b": torch.tensor([3.])}
    single = tmp_path / "model.safetensors"
    save_file(weights, str(single))
    # If old shards remain, they are ignored just as they are by Transformers.
    save_file({"model.a": torch.tensor([-50., -60.])}, str(tmp_path / "old-00001.safetensors"))
    index = dict(weight_map={"model.a": "old-00001.safetensors", "model.b": "old-00002.safetensors"})
    index_path = tmp_path / "model.safetensors.index.json"
    index_path.write_text(json.dumps(index))
    before = index_path.read_bytes()
    with ExitStack() as stack:
        found = TensorFiles(tmp_path, stack)
        assert found.files == [single]
        assert found.layout["selection"] == "canonical_single"
        assert found.layout["index_keys_verified"] and found.layout["stale_index_layout"]
        assert found.layout["ignored_safetensors"] == ["old-00001.safetensors"]
        assert found.layout["declared_files"] == ["old-00001.safetensors", "old-00002.safetensors"]
        assert all(torch.equal(found.tensor(key), tensor) for key, tensor in weights.items())
    assert index_path.read_bytes() == before


@pytest.mark.parametrize("keys", [["model.a"], ["model.a", "model.b", "unexpected"]])
def test_consolidated_single_file_rejects_index_keyset_mismatch(tmp_path, keys):
    save_file({"model.a": torch.ones(1), "model.b": torch.ones(1)}, str(tmp_path / "model.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(
        dict(weight_map=dict.fromkeys(keys, "old-00001.safetensors"))))
    with ExitStack() as stack, pytest.raises(ValueError, match="index keys"):
        TensorFiles(tmp_path, stack)


def test_consolidated_base_reports_discarded_mtp_without_relaxing_default_reader(tmp_path):
    weights = {"model.language_model.embed_tokens.weight": torch.ones(2, 2)}
    save_file(weights, str(tmp_path / "model.safetensors"))
    ignored = ["mtp.fc.weight", "model.mtp.layers.0.mlp.down_proj.weight"]
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(
        dict(weight_map=dict.fromkeys([*weights, *ignored], "old-00001.safetensors"))))
    with ExitStack() as stack:
        found = TensorFiles(tmp_path, stack, allowed_missing_prefixes=("mtp.", "model.mtp."))
        assert found.layout["ignored_index_keys"] == sorted(ignored)
        assert found.layout["index_keys_verified"] and found.layout["stale_index_layout"]
        assert found.handles.keys() == weights.keys()
    # Adapters and other callers never opt into the base-only MTP exception.
    with ExitStack() as stack, pytest.raises(ValueError, match="index keys"):
        TensorFiles(tmp_path, stack)


@pytest.mark.parametrize("missing,extra", [
    ("model.language_model.layers.0.input_layernorm.weight", None),
    ("model.visual.patch_embed.weight", None),
    ("mtp.fc.weight", "model.language_model.unindexed.weight"),
])
def test_mtp_exception_keeps_missing_text_visual_and_extra_keys_strict(tmp_path, missing, extra):
    weights = {"model.language_model.embed_tokens.weight": torch.ones(2, 2)}
    declared = dict.fromkeys([*weights, missing], "old-00001.safetensors")
    if extra:
        weights[extra] = torch.ones(1)
    save_file(weights, str(tmp_path / "model.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=declared)))
    with ExitStack() as stack, pytest.raises(ValueError, match="index keys"):
        TensorFiles(tmp_path, stack, allowed_missing_prefixes=("mtp.", "model.mtp."))


def test_adapter_validation_and_prefix_mapping(tmp_path):
    config = dict(peft_type="LORA", task_type="CAUSAL_LM", bias="none", r=2, lora_alpha=4,
                  target_modules=["q_proj"])
    (tmp_path / "adapter_config.json").write_text(json.dumps(config))
    save_file({"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones(2, 3),
               "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones(4, 2)},
              str(tmp_path / "adapter_model.safetensors"))
    with ExitStack() as stack:
        _, _, pairs = adapter_spec(tmp_path, stack)
        assert set(pairs) == {"model.layers.0.self_attn.q_proj.weight"}
    assert text_key("model.language_model.layers.0.self_attn.q_proj.weight") == next(iter(pairs))
    assert text_key("model.visual.patch_embed.weight") is None
    assert text_key("model.mtp.layers.0.weight") is None
    config["use_dora"] = True
    (tmp_path / "adapter_config.json").write_text(json.dumps(config))
    with ExitStack() as stack, pytest.raises(ValueError, match="Unsupported"):
        adapter_spec(tmp_path, stack)


def test_tied_multimodal_checkpoint_exports_reloadable_text_endpoints(tmp_path):
    from motion_tuning.model import add_adapter, load_text_model
    from peft import PeftModel
    from test_training import tiny_checkpoint

    bundle = tmp_path / "bundle"
    planner = bundle / "planner"
    full, _ = tiny_checkpoint(planner)
    full.config.tie_word_embeddings = full.config.text_config.tie_word_embeddings = True
    full.tie_weights()
    assert full.get_input_embeddings().weight.data_ptr() == full.get_output_embeddings().weight.data_ptr()
    full.bfloat16().save_pretrained(planner)
    full.generation_config.eos_token_id = 31
    full.generation_config.save_pretrained(planner)
    del full
    with safe_open(str(planner / "model.safetensors"), framework="pt", device="cpu") as handle:
        stale_index = dict(weight_map=dict.fromkeys(handle.keys(), "original-shard-00001.safetensors"))
    stale_index["weight_map"]["mtp.fc.weight"] = "original-shard-00001.safetensors"
    index_path = planner / "model.safetensors.index.json"
    index_path.write_text(json.dumps(stale_index))
    model = add_adapter(load_text_model(planner, torch.float32), rank=2, alpha=4)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_" in name:
                parameter.uniform_(-.1, .1)
    sft, rl = tmp_path / "sft", tmp_path / "rl"
    model.save_pretrained(sft)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_" in name:
                parameter.add_(.015)
    model.save_pretrained(rl)
    del model
    for weight, adapter in ((0, sft), (1, rl)):
        out = tmp_path / f"merged-{weight}"
        manifest = merge(bundle, sft, rl, out, weight=weight, max_shard_mb=.01)
        expected = PeftModel.from_pretrained(load_text_model(planner, torch.float32), adapter).merge_and_unload()
        actual = load_text_model(out, torch.float32)
        assert actual.__class__.__name__ == "Qwen3_5ForCausalLM"
        assert actual.generation_config.eos_token_id == [2, 31]
        assert actual.get_input_embeddings().weight.data_ptr() == actual.get_output_embeddings().weight.data_ptr()
        assert manifest["omitted_tied_weights"] == ["lm_head.weight"]
        assert manifest["tensor_layouts"]["base"]["stale_index_layout"]
        assert manifest["tensor_layouts"]["base"]["index_keys_verified"]
        assert manifest["tensor_layouts"]["base"]["ignored_index_keys"] == ["mtp.fc.weight"]
        assert manifest["source_sha256"]["base"][index_path.name] == sha(index_path)
        for key, tensor in actual.state_dict().items():
            assert torch.equal(tensor, expected.state_dict()[key].bfloat16().float()), key
    report = merge(bundle, sft, rl, tmp_path / "analysis", analyze_only=True)
    assert report["analyze_only"] and not list((tmp_path / "analysis").glob("*.safetensors"))
    assert report["summary"]["adapted_tensors"] > 0
