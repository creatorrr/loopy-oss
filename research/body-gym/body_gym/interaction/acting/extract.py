"""Speech features shared by the frozen trials. No access to device inputs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

if __package__:
    from body_gym.speech_stance import MAX_SPEECH_TOKENS, encode_words, stance_features

    from ..sequence.shared import PROMPT
    from .scripts import corpus, describe, digest
else:
    from shared import PROMPT
    from speech_stance import MAX_SPEECH_TOKENS, encode_words, stance_features

    from scripts import corpus, describe, digest


def data():
    return corpus(Path.home() / "loopy-sequence" / "variety" / "corpus")


def open_gemma(path="speech-motor/adapter", *, train=False, attention="eager"):
    from peft import PeftModel
    from transformers import AutoModel

    base = AutoModel.from_pretrained(
        "gemma",
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation={
            "audio_config": "eager",
            "vision_config": "sdpa",
            "text_config": attention,
        },
    ).cuda()
    net = PeftModel.from_pretrained(base, str(path), is_trainable=train)
    net.config.text_config._attn_implementation = attention
    return net.eval()


def tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gemma", local_files_only=True)
    tok.padding_side = "left"
    return tok


def encode(tok, words):
    token, mask = encode_words(
        tok, [(PROMPT, r) for r in words], "cpu", locate_words=True
    )
    lengths = token["attention_mask"].sum(1)
    if not ((lengths < MAX_SPEECH_TOKENS) & mask.any(1)).all():
        raise ValueError(f"Too long or empty {lengths.max()}")
    return {k: v.cuda() for k, v in token.items()}, mask.cuda(), lengths


def feature(net, batch, idx, n):
    token, mask, _ = batch
    tensors = {k: v[idx, -n:].contiguous() for k, v in token.items()}
    return stance_features(
        net(**tensors, use_cache=False).last_hidden_state, mask[idx, -n:]
    ).flatten(1)


@torch.inference_mode()
def predict(net, batch, size=64, *, progress=False):
    start = perf_counter()
    lengths = batch[-1]
    out = torch.zeros(
        len(lengths), 3 * net.config.text_config.hidden_size, device="cuda"
    )
    count = 0
    for n in lengths.unique().tolist():
        for ix in torch.where(lengths == n)[0].split(size):
            out[ix] = feature(net, batch, ix, n)
            count += len(ix)
            if progress and count % 1536 < len(ix):
                torch.cuda.synchronize()
                print("examples", count, "seconds", round(perf_counter() - start, 2))
    return out.cpu().numpy()


def main(root, batch):
    start = perf_counter()
    rows = data()
    texts = list(dict.fromkeys(r["text"] for r in rows))
    print(len(texts), describe(rows), digest(rows))
    tok = tokenizer()
    inputs = encode(tok, texts)
    net = open_gemma()
    x = predict(net, inputs, batch, progress=True)
    lookup = {s: i for i, s in enumerate(texts)}
    idx = np.array([lookup[r["text"]] for r in rows])
    if not np.isfinite(x).all():
        raise ValueError("non-finite Gemma features")
    np.savez(root / "gemma.npz", x=x, idx=idx, digest=digest(rows))
    check = np.random.default_rng(731).choice(len(texts), 12, replace=False)
    one = predict(net, encode(tok, [texts[i] for i in check]), 1)
    print("batch distance", np.max(np.linalg.norm(one - x[check], axis=1)))
    info = dict(
        digest=digest(rows),
        inventory=describe(rows),
        unique=len(texts),
        max_distance=float(np.max(np.linalg.norm(one - x[check], axis=1))),
        seconds=perf_counter() - start,
        device=torch.cuda.get_device_name(),
    )
    (root / "extract.json").write_text(json.dumps(info, indent=2))
    print("complete", info["seconds"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--batch", type=int, default=48)
    main(**vars(p.parse_args()))
