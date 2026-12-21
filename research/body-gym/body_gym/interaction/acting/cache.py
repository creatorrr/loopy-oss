"""Cache frozen speech features for the local timing and hybrid experiments."""

import json
import sys
from pathlib import Path

import numpy as np
from extract import encode, open_gemma, predict, tokenizer


def prepare(root, tables):
    tok = tokenizer()
    net = open_gemma()
    for name in tables:
        texts = json.loads((root / (name + ".json")).read_bytes())
        x = predict(net, encode(tok, texts))
        print(name, len(texts), x.shape)
        np.savez(root / (name + "-x.npz"), texts=texts, x=x)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), sys.argv[2:])
