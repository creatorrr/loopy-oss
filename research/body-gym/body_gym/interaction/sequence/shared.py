"""Reuse the three frozen Gemma speech vectors for the public M4 style labels.

Standalone on CUDA. Only published sentences, preinstalled adapters and the fixed
simulated speaker style are used. This script never imports the live policy.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

if __package__:
    from body_gym.speech_stance import MAX_SPEECH_TOKENS, encode_words, stance_features
else:
    from speech_stance import MAX_SPEECH_TOKENS, encode_words, stance_features

PROMPT = "You are Loopy. Be playful and a little shy. Notice with one antenna first, then gently lean in. Let uncertainty linger."
SPLITS = ("train", "val", "test", "test_real", "hard")
SEEDS = (731, 937, 1061)
KINDS = ("base", "body", "speech")


def contents(root):
    path = root / "corpus"
    labels = json.loads((path / "labels.json").read_bytes())["say"]
    rows = []
    for name in SPLITS:
        for line in (path / (name + ".jsonl")).read_text().splitlines():
            row = json.loads(line)
            if row["kind"] == "say":
                rows.append(dict(row, split=name))
    if (
        labels[-1] != "none"
        or len(labels) != 23
        or sum(r["split"] == "train" for r in rows) != 20323
    ):
        raise ValueError("Changed style corpus")
    return rows, labels


def annotations(rows, labels):
    good = np.array([[k in r["ok"] for k in labels] for r in rows])
    fav = np.array([labels.index(r["best"]) for r in rows])
    if not good[np.arange(len(good)), fav].all():
        raise ValueError("Unacceptable favorite")
    target = good / good.sum(1, keepdims=True) * 0.35
    target[np.arange(len(rows)), fav] += 0.65
    return dict(
        split=np.array([SPLITS.index(r["split"]) for r in rows]),
        english=np.array(
            [r.get("language", "English").casefold() in ("en", "english") for r in rows]
        ),
        good=good,
        fav=fav,
        target=target.astype(np.float32),
    )


@torch.inference_mode()
def extract(args):
    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer

    start = perf_counter()
    rows, _ = contents(args.root)
    tok = AutoTokenizer.from_pretrained("gemma", local_files_only=True)
    tok.padding_side = "left"
    token, mask = encode_words(
        tok, [(PROMPT, r["text"]) for r in rows], "cpu", locate_words=True
    )
    lengths = token["attention_mask"].sum(1)
    valid = (lengths < MAX_SPEECH_TOKENS) & mask.any(1)
    print("tokenized", len(rows), int(valid.sum()), list(token), flush=True)
    net = AutoModel.from_pretrained(
        "gemma",
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation={
            "audio_config": "eager",
            "vision_config": "sdpa",
            "text_config": "eager",
        },
    ).cuda()
    if args.kind != "base":
        path = "speech-motor/adapter" if args.kind == "speech" else "adapter"
        net = PeftModel.from_pretrained(net, path, is_trainable=False)
    net.eval()
    param = net.config.text_config
    param._attn_implementation = "eager"
    if args.check:
        return check_single(args.root / args.kind, rows, tok, net, valid)
    output = torch.zeros(
        len(rows), 3 * param.hidden_size, dtype=torch.float32, device="cuda"
    )
    count = 0
    for n in lengths[valid].unique().tolist():
        indices = torch.where(valid & (lengths == n))[0]
        for ix in indices.split(args.batch):
            tensors = {k: x[ix, -n:].contiguous().cuda() for k, x in token.items()}
            z = net(**tensors, use_cache=False).last_hidden_state
            vec = stance_features(z, mask[ix, -n:].cuda()).flatten(1)
            output[ix.cuda()] = vec
            count += len(ix)
            if count % 1536 < len(ix):
                print("rows", count, "elapsed", round(perf_counter() - start, 2))
    check = []
    for j in np.random.default_rng(731).choice(
        torch.where(valid)[0].numpy(), 24, replace=False
    ):
        single, m = encode_words(
            tok, [(PROMPT, rows[j]["text"])], "cuda", locate_words=True
        )
        ref = stance_features(
            net(**single, use_cache=False).last_hidden_state, m
        ).flatten()
        check.append(
            dict(
                row=int(j),
                distance=float(torch.linalg.vector_norm(ref - output[j])),
                cos=float(torch.nn.functional.cosine_similarity(ref, output[j], dim=0)),
            )
        )
    if not output.isfinite().all() or count != int(valid.sum()):
        raise ValueError("Incomplete style features")
    destination = args.root / args.kind
    destination.mkdir(exist_ok=True)
    np.savez(destination / "frozen.npz", x=output.cpu().numpy(), valid=valid.numpy())
    info = dict(
        kind=args.kind,
        n=len(rows),
        usable=count,
        seconds=perf_counter() - start,
        full_batch=args.batch,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        checks=check,
    )
    print(
        count,
        "max distance",
        max(m["distance"] for m in check),
        "time",
        info["seconds"],
    )
    (destination / "extract.json").write_text(json.dumps(info, indent=2))


def check_single(dest, rows, tok, net, valid):
    """Compare all eligible English evaluation rows with one request per utterance."""
    from torch.nn import functional as F

    with np.load(dest / "frozen.npz", allow_pickle=False) as f:
        feats = torch.tensor(f["x"], device="cuda")
        np.testing.assert_array_equal(valid.numpy(), f["valid"])
    with np.load(dest / "style.npz", allow_pickle=False) as f:
        w = torch.tensor(f["weight"], device="cuda")
        bias = torch.tensor(f["bias"], device="cuda")
    with np.load(dest / "prob.npz", allow_pickle=False) as f:
        batched = torch.tensor(f["prob"], device="cuda")
    stats = []
    for i, row in enumerate(rows):
        if row["split"] == "train" or not valid[i]:
            continue
        if row.get("language", "English").casefold() not in ("en", "english"):
            continue
        tokens, m = encode_words(
            tok, [(PROMPT, row["text"])], "cuda", locate_words=True
        )
        x = stance_features(
            net(**tokens, use_cache=False).last_hidden_state, m
        ).flatten()
        p = F.linear(x, w, bias).softmax(dim=-1)
        ref = batched[i]

        def call(v, threshold):
            value, idx = v[:-1].max(0)
            return int(idx) if value >= threshold else len(v) - 1

        stats.append(
            dict(
                row=i,
                split=row["split"],
                cos=float(F.cosine_similarity(x, feats[i], dim=0)),
                error=float((p - ref).abs().max()),
                single=call(p, 0.4),
                batch=call(ref, 0.4),
                single80=call(p, 0.8),
                batch80=call(ref, 0.8),
            )
        )
    result = dict(
        n=len(stats),
        same=sum(x["single"] == x["batch"] for x in stats),
        same80=sum(x["single80"] == x["batch80"] for x in stats),
        min_cos=min(x["cos"] for x in stats),
        max_error=max(x["error"] for x in stats),
    )
    print(result, flush=True)
    (dest / "agreement.json").write_text(
        json.dumps(dict(**result, rows=stats), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("kind", choices=KINDS)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(4)
    extract(a)
