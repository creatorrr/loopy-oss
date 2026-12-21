"""Cache speaker-adapter activations locally. Only previously labeled training or validation text."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

if sdk := os.environ.get("LOOPY_SDK_PACKAGES"):
    sys.path.append(sdk)
from body_gym.speech_stance import MAX_SPEECH_TOKENS, encode_words, stance_features

LABELS = ("wait", "yes", "no", "unsure", "curiosity", "delight", "disappointment")


@torch.inference_mode()
def main(root, checkpoint, base, batch=8, extra=False):
    from body_gym.policy import Policy

    output = root / ("v5.npz" if extra else "activation.npz")
    if extra:
        if __package__:
            from .curriculum import describe, groups
        else:
            from curriculum import describe, groups
        rows = groups(base, LABELS)
        print(describe(rows), flush=True)
        (root / "v5-source.json").write_text(json.dumps(describe(rows), indent=2))
    else:
        rows = []
        for split in ("train", "validation"):
            for p in sorted(
                (base / "loopy-speech-commit-v13/prefix" / split).glob("*.json")
            ):
                for r in json.loads(p.read_bytes())["rows"]:
                    rows.append((split, r["text"].strip(), LABELS.index(r["label"])))
    style = json.loads((base / "loopy-listener-beats-v49/styles.json").read_bytes())[8][
        "system"
    ]
    start = time.monotonic()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    policy = Policy(device, checkpoint).eval()
    net = policy.backbone
    net.set_adapter("speech_motor")
    net.config.text_config._attn_implementation = "eager"
    tok = policy.processor.tokenizer
    tok.padding_side = "left"
    features = []
    valid = []
    temp = root / "v5-parts"
    if extra:
        temp.mkdir(exist_ok=True)
    for i in range(0, len(rows), batch):
        part = temp / f"{i:06d}.npz"
        if extra and part.is_file():
            with np.load(part) as d:
                if d["digest"].item() != describe(rows[i : i + batch])["digest"]:
                    raise ValueError("Changed training rows")
                features.extend(d["x"])
                valid.extend(d["valid"])
            continue
        tokens, mask = encode_words(
            tok,
            [(style, t) for _, t, _ in rows[i : i + batch]],
            device,
            locate_words=True,
        )
        x = net(**tokens, use_cache=False).last_hidden_state
        features.extend(stance_features(x, mask).cpu().numpy())
        valid.extend(
            (mask.any(dim=1) & (tokens["attention_mask"].sum(1) < MAX_SPEECH_TOKENS))
            .cpu()
            .numpy()
        )
        if extra:
            tmp = part.with_suffix(".tmp.npz")
            np.savez(
                tmp,
                x=np.stack(features[i:]),
                valid=valid[i:],
                digest=describe(rows[i : i + batch])["digest"],
            )
            tmp.replace(part)
        if i % 64 == 0:
            print(i, len(rows), round(time.monotonic() - start, 2), flush=True)
    v = np.stack(features)
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite features")
    np.savez_compressed(
        output,
        x=v,
        y=[r[2] for r in rows],
        train=[r[0] == "train" for r in rows],
        valid=valid,
    )
    print(v.shape, "valid", sum(valid), flush=True)


if __name__ == "__main__":
    main(*(Path(x) for x in sys.argv[1:4]), extra="--extra" in sys.argv)
