"""Compare reading an opening inside a longer utterance with an isolated pass."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from .focus import features
    from .shared import PROMPT, contents, encode_words, stance_features
else:
    from focus import features
    from shared import PROMPT, contents, encode_words, stance_features


@torch.inference_mode()
def check(root):
    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    rows, _ = contents(root)
    folder = root / "focus"
    with np.load(folder / "style.npz") as z:
        w, b = [torch.tensor(z[k], device="cuda") for k in ("weight", "bias")]
    model = AutoModel.from_pretrained(
        "gemma",
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation={
            "audio_config": "eager",
            "vision_config": "sdpa",
            "text_config": "eager",
        },
    ).cuda()
    net = PeftModel.from_pretrained(
        model, "speech-motor/adapter", is_trainable=False
    ).eval()
    net.config.text_config._attn_implementation = "eager"
    tok = AutoTokenizer.from_pretrained("gemma", local_files_only=True)
    tok.padding_side = "left"
    checks = []
    for i, row in enumerate(rows):
        if row["split"] == "train" or row.get("language", "English").casefold() not in (
            "en",
            "english",
        ):
            continue
        text = row["text"].strip()
        if not text.endswith(("!", "?", ".")) or len(text.split()) > 12:
            continue
        extra = "The next"
        longer = text + " " + extra
        obs = dict(
            system=PROMPT,
            playback_prior_words=text + " ",
            playback_words=extra,
            playback_phrase_age=0.6,
        )
        t, mask = encode_words(tok, [(PROMPT, longer)], "cuda", locate_words=True)
        seq = net(**t, use_cache=False).last_hidden_state
        z, used = features(tok, obs, longer, seq, mask)
        check = dict(row=i, used=used)
        checks.append(check)
        if not used:
            continue
        r, m = encode_words(tok, [(PROMPT, text)], "cuda", locate_words=True)
        ref = stance_features(net(**r, use_cache=False).last_hidden_state, m)[
            :, 1:
        ].flatten(1)
        p, q = F.linear(torch.cat([z, ref]), w, b).softmax(-1)

        def pick(prob):
            v, j = prob[:-1].max(0)
            return int(j) if v >= 0.4 else len(prob) - 1

        check.update(
            cos=float(F.cosine_similarity(z, ref)[0]),
            error=float((p - q).abs().max()),
            within=pick(p),
            alone=pick(q),
        )
    selected = [c for c in checks if c["used"]]
    result = dict(
        n=len(checks),
        used=len(selected),
        same=sum(x["within"] == x["alone"] for x in selected),
        min_cos=min(x["cos"] for x in selected),
        max_error=max(x["error"] for x in selected),
    )
    print(result, flush=True)
    (folder / "agreement.json").write_text(
        json.dumps(dict(**result, rows=checks), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
