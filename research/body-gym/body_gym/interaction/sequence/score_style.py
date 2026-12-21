"""Compare frozen hidden states and the released compact model on identical speech rows."""

import json
import sys
from pathlib import Path

import numpy as np

from .shared import KINDS, SPLITS, annotations, contents
from .variety import Reader, metrics, normalized, pick


def benchmark(folder):
    rows, labels = contents(folder)
    index = annotations(rows, labels)
    reader = Reader(folder / "model")
    if reader.labels["say"] != labels:
        raise ValueError("Model and corpus column mismatch")
    frozen = {}
    for kind in (*KINDS, "focus"):
        p = folder / kind
        selection = json.loads((p / "selection.json").read_bytes())
        if len(selection["grid"]) != 6:
            raise ValueError("Missing style fit")
        if selection["selected"] != max(
            selection["grid"], key=lambda x: (x["ok"], -x["loss"])
        ):
            raise ValueError("Mismatch with dev selection")
        with np.load(p / "prob.npz") as z:
            values = z["prob"]
            valid = z["valid"]
            idx = values[:, :-1].argmax(-1)
            choices = np.where(
                valid & (values[:, :-1].max(-1) >= 0.40), idx, len(labels) - 1
            )
            if (
                len(choices) != len(rows)
                or not np.array_equal(z["votes"], choices)
                or not np.isfinite(values).all()
                or values.min() < 0
                or values.max() > 1
                or not np.allclose(values.sum(-1), 1.0, atol=1e-5)
            ):
                raise ValueError("Incorrect classes or scores")
            dev = np.flatnonzero((index["split"] == 1) & index["english"])
            if (
                int(index["good"][dev, choices[dev]].sum())
                != selection["selected"]["ok"]
            ):
                raise ValueError("Mismatched development score")
            frozen[kind] = choices
        with np.load(p / "style.npz") as f:
            if list(f["names"]) != labels or f["weight"].shape[0] != len(labels):
                raise ValueError("Incorrect gesture order")
    seen = {normalized(r["text"]) for r in rows if r["split"] == "train"}
    report = {}
    for i, name in enumerate(SPLITS[1:], 1):
        group = np.flatnonzero(index["split"] == i)
        orig = {j: pick(reader.read(rows[j]["text"], "say")) for j in group}
        panel = {}
        for ix, key in ((group, "all"), (group[index["english"][group]], "english")):
            examples = [rows[j] for j in ix]
            panel[key] = dict(
                repeats=sum(normalized(r["text"]) in seen for r in examples),
                published=metrics(examples, [orig[j] for j in ix]),
                **{
                    kind: metrics(examples, [labels[q[j]] for j in ix])
                    for kind, q in frozen.items()
                },
            )
        report[name] = panel
        print(
            name,
            [
                (k, v["n"], v["ok"], v["hit"], v["false"])
                for k, v in panel["english"].items()
                if isinstance(v, dict)
            ],
            flush=True,
        )
    return report


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    (folder / "comparison.json").write_text(
        json.dumps(benchmark(folder), indent=2, allow_nan=False)
    )
