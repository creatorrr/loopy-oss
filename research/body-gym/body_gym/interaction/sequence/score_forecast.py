"""Choose a frozen single forecast on development, then score by independent call."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce

if __package__:
    from .fit_forecast import control, dataset, predict
    from .forecast import Projection
else:
    from fit_forecast import control, dataset, predict
    from forecast import Projection


def summarize(loss, ii, records):
    avg = loss.mean(0)
    scalar = loss[:, :, :2].mean((1, 2)).cpu().numpy()
    times = ii.cpu().numpy() // 2
    rows = []
    for row in records:
        mask = (times >= row["begin"]) & (times < row["end"])
        if mask.any():
            rows.append(
                dict(
                    key=row["key"],
                    source=row["source"],
                    n=int(mask.sum()),
                    loss=float(scalar[mask].mean()),
                )
            )
    return dict(
        n=len(ii),
        primary=float(avg[:, :2].mean()),
        per_horizon=avg[:, :2].mean(1).tolist(),
        per_task=avg.mean(0).tolist(),
        macro=float(np.mean([r["loss"] for r in rows])),
        per_call=rows,
    )


def contrast(table, ref):
    rng = np.random.default_rng(731)
    test = table["per_call"]
    back = ref["per_call"]
    assert all(
        t["key"] == b["key"] and t["n"] == b["n"]
        for t, b in zip(test, back, strict=True)
    )
    n = np.array([t["n"] for t in test])
    a, b = [np.array([row["loss"] for row in rows]) for rows in (test, back)]
    index = rng.integers(0, len(n), (5000, len(n)))
    draws = 1 - (a * n)[index].sum(1) / (b * n)[index].sum(1)
    return dict(
        reduction=1 - table["primary"] / ref["primary"],
        macro_reduction=1 - a.mean() / b.mean(),
        wins=int((a < b).sum()),
        calls=len(n),
        call_bootstrap_95=np.quantile(draws, [0.025, 0.975]).tolist(),
    )


@torch.inference_mode()
def score(root, split, device):
    entries = json.loads((root / "audio.json").read_bytes())
    if split == "transfer":
        entries += json.loads((root / "ami.json").read_bytes())
    data, ix, records = dataset(
        [r for r in entries if r["split"] in ("train", split)], device
    )
    ii = ix[split][:: 10 if split == "dev" else 5]
    truth = data["y"].flatten(0, 1)[ii]
    out = {}

    def add(name, logit):
        out[name] = summarize(bce(logit, truth, reduction="none"), ii, records)

    for key in ("energy", "webrtc"):
        state, table = control(data, ix["train"], key)
        add(key, table[state[ii]])
    folder = root / "forecast"
    paths = sorted(folder.glob("*/model.pt"))
    if len(paths) < 12:
        raise ValueError("All four arms and three seeds are required")
    if split == "dev":
        for f in paths:
            score = json.loads(f.with_name("selection.json").read_bytes())
            assert f.parent.name == f"{score['kind']}-{score['seed']}"
    else:
        freeze = json.loads((folder / "winner.json").read_bytes())
        weights = {p.parent.name: p for p in paths}
        assert set(weights) == set(freeze["scores"])
        assert (
            weights[freeze["choice"]].read_bytes()
            == (folder / "selected.pt").read_bytes()
        )
    for path in paths:
        model = Projection.load(path).to(device)
        pred = torch.cat([predict(model, data, sub) for sub in ii.split(512)])
        add(path.parent.name, pred)
    if split == "dev":
        scores = {f.parent.name: out[f.parent.name]["primary"] for f in paths}
        choice = min(scores, key=scores.get)
        shutil.copyfile(folder / choice / "model.pt", folder / "selected.pt")
        (folder / "winner.json").write_text(
            json.dumps(dict(scores=scores, choice=choice), indent=2)
        )
    else:
        choice = freeze["choice"]
    result = dict(
        split=split,
        selected=choice,
        results=out,
        comparisons={k: contrast(out[choice], out[k]) for k in ("energy", "webrtc")},
    )
    (folder / f"{split}.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(
        split,
        choice,
        {k: round(v["primary"], 5) for k, v in out.items()},
        result["comparisons"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=["dev", "test", "transfer"])
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_float32_matmul_precision("high")
    score(args.root, args.split, args.device)
