"""Run the published Reachy gesture classifier on CPU, using only completed prefixes."""

import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL = "2fc53edfd5a7be4fa2c11d13d1a79ac3e20a6109"
CORPUS = "268f053e1f321688459b3c492561729665b909a0"
CHECKS = {
    "gesture_heads.npz": "c87f4ea0f482758ebeb565dee8de4e56b2f8c8f3ecb61f4c8b99eade0d53abc5",
    "gesture_labels.json": "fe413ba7c152dbdb9df03616cbba8bfda8f2fafad24d38036807b55c4a6db3a2",
    "model_qint8.onnx": "92f05c8ac4cb3d517ead296d60229eb45806c938341fd746a772c90a7084f050",
    "tokenizer.json": "bc5c1151948923156f20bcafd54fd796705d693f8d7b56c83aec49d651f6d602",
}


def ids(sequence):
    return np.array(
        [[sequence[0], *sequence[1:-1][-62:], sequence[-1]]], dtype=np.int64
    )


def score(probs, labels):
    top = int(np.argmax(probs))
    move = max((j for j, k in enumerate(labels) if k != "none"), key=lambda j: probs[j])
    return labels[move], float(probs[move]), labels[top]


class Reader:
    def __init__(self, path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        for name, sha in CHECKS.items():
            with (path / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                    raise ValueError("Published artifact mismatch " + name)
        self.labels = json.loads((path / "gesture_labels.json").read_bytes())
        with np.load(path / "gesture_heads.npz", allow_pickle=False) as z:
            self.heads = dict(z)
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.net = ort.InferenceSession(
            str(path / "model_qint8.onnx"), options, providers=["CPUExecutionProvider"]
        )

        self.read = lru_cache(maxsize=2048)(self.classify)

    def classify(self, x, role="say"):
        idx = ids(self.tokenizer.encode(x).ids)
        features = self.net.run(
            None,
            dict(
                input_ids=idx,
                attention_mask=np.ones_like(idx),
                token_type_ids=np.zeros_like(idx),
            ),
        )[0][0]
        h = features.mean(axis=0)
        h /= np.linalg.norm(h)
        z = self.heads[role + "_weight"] @ (h * 10.0) + self.heads[role + "_bias"]
        p = np.exp(z - z.max())
        p /= p.sum()
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite readout")
        return score(p, self.labels[role])


def pick(result, threshold=0.4):
    move, p, favorite = result
    return favorite if threshold is None else move if p >= threshold else "none"


def metrics(rows, outputs):
    if len(rows) != len(outputs):
        raise ValueError("Unpaired labels")

    def count(fn):
        return sum(bool(fn(r, a)) for r, a in zip(rows, outputs, strict=True))

    return dict(
        n=len(rows),
        ok=count(lambda r, a: a in r["ok"]),
        best=count(lambda r, a: a == r["best"]),
        must=count(lambda r, a: "none" not in r["ok"]),
        hit=count(lambda r, a: "none" not in r["ok"] and a in r["ok"]),
        started=count(lambda r, a: "none" not in r["ok"] and a != "none"),
        still=count(lambda r, a: r["ok"] == ["none"]),
        false=count(lambda r, a: r["ok"] == ["none"] and a != "none"),
        distinct=len(set(outputs) - {"none"}),
        choices=dict(Counter(outputs)),
    )


def first(votes, consecutive=1):
    return next(
        (
            v
            for i, v in enumerate(votes)
            if v != "none"
            and i + 1 >= consecutive
            and all(x == v for x in votes[i + 1 - consecutive : i + 1])
        ),
        "none",
    )


def prefixes(text):
    return [text[: m.end()] for m in re.finditer(r"\S+", text)]


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def prefix_check(read, rows):
    answers = []
    for row in rows:
        votes = [pick(read(x, row["kind"])) for x in prefixes(row["text"])]
        answers.append(votes)
    return dict(
        end=metrics(rows, [v[-1] for v in answers]),
        single=metrics(rows, [first(v) for v in answers]),
        double=metrics(rows, [first(v, 2) for v in answers]),
        switched=sum(len(set(v) - {"none"}) >= 2 for v in answers),
        changed_after_action=sum(
            first(v) != "none" and first(v) != v[-1] for v in answers
        ),
    )


def public(root):
    reader = Reader(root / "model")

    def load(name):
        return [
            json.loads(line)
            for line in (root / "corpus" / (name + ".jsonl")).read_text().splitlines()
        ]

    train = load("train")
    seen = {normalized(r["text"]) for r in train}
    result = dict(model=MODEL, data=CORPUS, training=len(train), splits={})
    for name in ("val", "test", "test_real", "hard"):
        rows = load(name)
        if any(
            r["best"] not in r["ok"] or r["best"] not in reader.labels[r["kind"]]
            for r in rows
        ):
            raise ValueError("Favorite outside vocabulary")
        # Some reaction cases accept an additional speech-only gesture.
        # Retain every row, the original favorite and the full acceptable set.
        extra = Counter(
            r["kind"] + "/" + label
            for r in rows
            for label in r["ok"]
            if label not in reader.labels[r["kind"]]
        )
        values = [reader.read(r["text"], r["kind"]) for r in rows]
        english = [
            r
            for r in rows
            if r.get("language", "English").casefold() in ("en", "english")
            and prefixes(r["text"])
        ]
        outcomes = list(map(pick, values))
        fresh = [
            (r, y)
            for r, y in zip(rows, outcomes, strict=True)
            if normalized(r["text"]) not in seen
        ]
        info = dict(
            threshold=metrics(rows, outcomes),
            top=metrics(rows, [pick(v, None) for v in values]),
            unseen=metrics([r for r, _ in fresh], [a for _, a in fresh]),
            repeats=len(rows) - len(fresh),
            unavailable_options=dict(extra),
            english=prefix_check(reader.read, english),
        )
        result["splits"][name] = info
        print(
            name,
            len(rows),
            info["threshold"]["ok"],
            info["top"]["ok"],
            len(english),
            info["repeats"],
            flush=True,
        )
    return result


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    report = public(folder)
    (folder / "official.json").write_text(json.dumps(report, indent=2, allow_nan=False))
