import pytest

torch = pytest.importorskip("torch")
safetensors = pytest.importorskip("safetensors.torch")


def test_scaled_lookup_preserves_repeated_ids_and_sharded_weights(tmp_path):
    import json

    from body_gym.mapped_lookup import map_per_layer_embedding

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = torch.nn.Module()
            emb = torch.nn.Embedding(9, 16, dtype=torch.bfloat16)
            emb.register_buffer("embed_scale", torch.tensor(4.0))
            self.language_model.embed_tokens_per_layer = emb

    model = Backbone()
    emb = model.language_model.embed_tokens_per_layer
    ids = torch.tensor([[4, 2, 4, 8]])
    expected = (emb(ids) * emb.embed_scale).detach()
    key = "model.language_model.embed_tokens_per_layer.weight"
    shard = "one.safetensors"
    safetensors.save_file({key: emb.weight.detach()}, tmp_path / shard)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: shard}})
    )
    assert map_per_layer_embedding(model, tmp_path) == 9 * 16
    assert torch.equal(model.language_model.embed_tokens_per_layer(ids), expected)
