"""One frozen feature pass, a small linear head, and an English validation rule."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from .shared import SEEDS, annotations, contents
else:
    from shared import SEEDS, annotations, contents


def choice(prob, valid):
    value, which = prob[:, :-1].max(-1)
    return torch.where(valid & (value >= 0.4), which, prob.shape[1] - 1)


def run(x, y, training, seed, meta):
    torch.manual_seed(seed)
    index = torch.where(training & y["valid"])[0]
    dev = torch.where((y["split"] == 1) & y["english"])[0]
    base = x[index]
    mean = base.mean(0)
    divisor = base.std(0).clamp(min=1e-5) * np.sqrt(x.shape[-1])
    whiten = (x - mean) / divisor
    target = y["target"]
    net = torch.nn.Linear(x.shape[-1], target.shape[1], device=x.device)
    with torch.no_grad():
        net.bias.copy_(target[index].mean(0).clamp(min=1e-4).log())
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.035, weight_decay=0.06, fused=x.device.type == "cuda"
    )
    ui = torch.arange(len(dev), device=x.device)
    best = None
    for epoch in range(1, 16):
        for i in index[torch.randperm(len(index), device=x.device)].split(192):
            loss = F.cross_entropy(net(F.dropout(whiten[i], 0.12)), target[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            # Export exactly one matrix and bias for inference with the stance features.
            w = net.weight / divisor
            b = net.bias - w @ mean
            logits = F.linear(x[dev], w, b)
            pred = choice(logits.softmax(-1), y["valid"][dev])
            mask = y["valid"][dev]
            loss = F.cross_entropy(logits[mask], target[dev][mask]).item()
            correct = int(y["good"][dev][ui, pred].sum())
            key = (correct, -loss)
            if best is None or key > best[0]:
                best = (
                    key,
                    w.clone(),
                    b.clone(),
                    dict(
                        meta,
                        epoch=epoch,
                        ok=correct,
                        loss=loss,
                        n=len(index),
                        dev=len(dev),
                    ),
                )
    return best


def fit(root, kind):
    torch.set_num_threads(4)
    dest = root / kind
    rows, labels = contents(root)
    y = annotations(rows, labels)
    with np.load(dest / "frozen.npz", allow_pickle=False) as f:
        y["valid"] = f["valid"]
        x = torch.tensor(f["x"], device="cuda")
    if len(x) != len(rows) or not x.isfinite().all():
        raise ValueError("Feature count")
    y = {k: torch.tensor(v, device=x.device) for k, v in y.items()}
    models = []
    for language in ("english", "all"):
        idx = y["split"] == 0
        if language == "english":
            idx &= y["english"]
        for seed in SEEDS:
            item = run(x, y, idx, seed, dict(seed=seed, language=language))
            models.append(item)
            print(kind, item[-1], flush=True)
    _, w, b, selected = max(models, key=lambda t: t[0])
    result = dict(kind=kind, selected=selected, grid=[m[-1] for m in models])
    (dest / "selection.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    probs = F.linear(x, w, b).softmax(-1)
    if not probs.isfinite().all():
        raise ValueError("Invalid predictions")
    np.savez(
        dest / "style.npz", weight=w.cpu().numpy(), bias=b.cpu().numpy(), names=labels
    )
    np.savez(
        dest / "prob.npz",
        prob=probs.cpu().numpy(),
        valid=y["valid"].cpu().numpy(),
        votes=choice(probs, y["valid"]).cpu().numpy(),
    )
    print(kind, "chosen", selected, flush=True)


if __name__ == "__main__":
    fit(Path(sys.argv[1]), sys.argv[2])
