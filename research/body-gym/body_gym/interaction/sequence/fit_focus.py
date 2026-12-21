"""Read an earlier clause in a single audible-words forward pass."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from .fit_style import choice, run
    from .shared import SEEDS, SPLITS, annotations, contents
else:
    from fit_style import choice, run
    from shared import SEEDS, SPLITS, annotations, contents


def fit(root):
    torch.set_num_threads(4)
    destination = root / "focus"
    destination.mkdir(exist_ok=True)
    rows, names = contents(root)
    y = annotations(rows, names)
    with np.load(root / "speech/frozen.npz") as z:
        y["valid"] = z["valid"]
        x = torch.tensor(
            z["x"].reshape(len(rows), 3, -1)[:, 1:].copy(), device="cuda"
        ).flatten(1)
    y = {k: torch.tensor(v, device=x.device) for k, v in y.items()}
    models = []
    for language in ("english", "all"):
        idx = y["split"] == 0
        if language == "english":
            idx &= y["english"]
        for seed in SEEDS:
            result = run(x, y, idx, seed, dict(language=language, seed=seed))
            models.append(result)
            print(result[-1], flush=True)
    _, w, bias, selected = max(models, key=lambda item: item[0])
    probability = F.linear(x, w, bias).softmax(-1)
    if not probability.isfinite().all():
        raise ValueError("Invalid probability")
    votes = choice(probability, y["valid"])
    results = dict(selected=selected, grid=[m[-1] for m in models])
    test = {}
    for i, name in enumerate(SPLITS[1:], 1):
        total = y["split"] == i
        test[name] = {}
        for key, idx in (("all", total), ("english", total & y["english"])):
            count = torch.where(idx)[0]
            test[name][key] = dict(
                n=len(count),
                ok=int(y["good"][count, votes[count]].sum()),
                best=int((y["fav"][count] == votes[count]).sum()),
            )
    results["scores"] = test
    (destination / "selection.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )
    np.savez(
        destination / "style.npz",
        weight=w.cpu().numpy(),
        bias=bias.cpu().numpy(),
        names=names,
    )
    np.savez(
        destination / "prob.npz",
        prob=probability.cpu().numpy(),
        valid=y["valid"].cpu().numpy(),
        votes=votes.cpu().numpy(),
    )
    print(selected, test)


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
