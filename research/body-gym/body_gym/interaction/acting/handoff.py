"""Learn whether words following a quoted voice belong to a new opinion."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .director import Director, probabilities
from .mix import source


def after_quote(text):
    pieces = re.split('["“”]', text)
    return len(pieces) >= 3 and len(pieces) % 2 == 1 and bool(pieces[-1].strip())


def run(root, sequence):
    torch.set_num_threads(3)
    x, rows = source(root, sequence)
    indices = [i for i, r in enumerate(rows) if after_quote(r[1])]
    chosen = [rows[i] for i in indices]
    tx = torch.tensor(x[indices])
    dev = torch.tensor([r[0] == "dev" and r[-1] == "activation" for r in chosen])
    train = torch.tensor([r[0] == "train" for r in chosen])
    w = torch.tensor([1.0 if r[-1] == "activation" else 0.2 for r in chosen])
    label = torch.tensor([r[2] for r in chosen])
    assert dev.sum() > 60 and train.sum() > 1000
    folder = root / "mix"
    with torch.inference_mode():
        net = Director(folder / "director.npz")
        stance = torch.tensor(probabilities(net(tx))[:, :7])
    print(
        "train",
        int(train.sum()),
        "primary development",
        int(dev.sum()),
        "data",
        tx.shape,
    )
    # Compare logistic confidence in a new stance with the seven-way readout.
    # Maximize balanced accuracy on the held-out historical examples. Ties
    # favor correct polarity, then fewer quiet mistakes.
    gold = label[dev]
    present = gold > 0
    confident, decision = stance[dev, 1:].max(1)
    decision += 1
    results = []
    weights = []
    center = tx[train].mean(0)
    feature = F.normalize(tx - center, dim=1)

    def fit_gate(penalty):
        weight = torch.zeros(tx.shape[-1], requires_grad=True)
        bias = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS(
            [weight, bias], max_iter=35, line_search_fn="strong_wolfe"
        )

        def closure():
            opt.zero_grad()
            score = feature[train] @ weight + bias
            cost = (
                F.binary_cross_entropy_with_logits(
                    score, (label[train] > 0).float(), reduction="none"
                )
                * w[train]
            ).sum()
            loss = cost + 0.5 * penalty * weight.square().sum()
            loss.backward()
            return loss

        opt.step(closure)
        return weight, bias

    for penalty in (0.01, 0.1, 1.0):
        weight, bias = fit_gate(penalty)
        p = (feature[dev] @ weight.detach() + bias.detach()).sigmoid()
        for alpha in (0.0, 0.5, 1.0):
            score = p * alpha + (1 - stance[dev, 0]) * (1 - alpha)
            for cutoff in (0.35, 0.5, 0.65, 0.8):
                answer = score >= cutoff
                positive = (answer & present).sum()
                wrong = (answer & ~present).sum()
                exact = int(
                    ((answer & (decision == gold)) | (~answer & ~present)).sum()
                )
                metric = 0.5 * float(positive / present.sum()) + 0.5 * float(
                    1 - wrong / (~present).sum()
                )
                results.append(
                    dict(
                        alpha=alpha,
                        cutoff=cutoff,
                        penalty=penalty,
                        exact=exact,
                        balanced=metric,
                        false=int(wrong),
                        correct_opportunities=int(positive),
                    )
                )
                weights.append(
                    (center.numpy(), weight.detach().numpy(), bias.detach().numpy())
                )
    winner = max(
        range(len(results)),
        key=lambda j: (
            results[j]["balanced"],
            results[j]["exact"],
            -results[j]["false"],
        ),
    )
    info = results[winner]
    print("dev choice", info)
    output = root / "handoff"
    output.mkdir(exist_ok=True)
    base = np.load(folder / "director.npz")
    center, weight, bias = weights[winner]
    np.savez(
        output / "director.npz",
        **{k: base[k] for k in base.files if k != "version"},
        version=2,
        center=center,
        opinion=weight,
        intercept=bias,
        alpha=info["alpha"],
        cutoff=info["cutoff"],
    )
    report = dict(
        selected=info,
        all=results,
        train=int(train.sum()),
        dev=int(dev.sum()),
        positive=int(present.sum()),
    )
    (output / "fit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:3]))
