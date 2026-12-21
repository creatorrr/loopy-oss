"""Select a single local Gemma readout using v13 sequences and v5 partial statements."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve

from body_gym.speech_commit import CommitReadout

from .commit import metric, validation


def parameters(a, b):
    x = a["x"]
    if x.shape[1] != 3 or x.shape[1:] != b["x"].shape[1:]:
        raise ValueError("Features changed")
    paths, unique = validation()
    train = a["train"].copy()
    train[train] = unique
    train &= a["valid"]
    extra = b["train"] & b["valid"]
    use = ~b["train"] & b["valid"]
    if not a["valid"][~a["train"]].all():
        raise ValueError("Incomplete v13 validation")
    tx = np.concatenate((x[train], b["x"][extra]))
    y = np.concatenate((a["y"][train], b["y"][extra]))
    vx = np.concatenate((x[~a["train"]], b["x"][use]))
    vy = a["y"][~a["train"]]
    by = b["y"][use]
    split = int(train.sum())
    return tx, y, vx, vy, by, split, paths


def export(path, w, b, cutoff, vx, gold):
    h = vx.shape[-1]
    head = CommitReadout(h)
    with torch.no_grad():
        for p in head.parameters():
            p.zero_()
        head.words.weight.copy_(torch.from_numpy(w.T / h**0.5))
        head.words.bias.copy_(torch.from_numpy(b))
    torch.save(dict(state=head.state_dict(), cutoff=cutoff), path)
    model = CommitReadout.load(path, h)
    with torch.no_grad():
        result = model(
            torch.from_numpy(vx.astype(np.float32)).flatten(1) * h**0.5,
            torch.zeros(len(vx), 12),
        )
        result[:, 0] += model.cutoff
        np.testing.assert_allclose(result.numpy(), gold, atol=2.0e-4, rtol=2.0e-4)


def fit(root):
    with np.load(root / "activation.npz") as a, np.load(root / "v5.npz") as b:
        tx, y, vx, vy, by, split, paths = parameters(a, b)
    print(
        "v13 train",
        split,
        "v5 train",
        len(y) - split,
        "v13 validation",
        len(vy),
        "v5 validation",
        len(by),
        flush=True,
    )
    labels = np.eye(7)[y]
    rows = tx.reshape(len(tx), -1).astype(np.float64)
    validation_rows = vx.reshape(len(vx), -1).astype(np.float64)
    single = [[i] for i in range(len(by))]
    best = float("inf")
    trials = []
    for factor in (0.5, 1.0, 2.0):
        # Three relative weights per v13 training prefix, unit weight for v5.
        weight = np.ones(len(rows))
        weight[:split] = factor
        center = np.average(rows, axis=0, weights=weight)
        total = np.average(labels, axis=0, weights=weight)
        z = (rows - center) * np.sqrt(weight[:, None])
        truth = (labels - total) * np.sqrt(weight[:, None])
        kernel = z @ z.T
        for reg in (0.08, 0.4, 2.0, 10.0):
            regularized = kernel.copy(order="F")
            regularized.flat[:: len(regularized) + 1] += reg
            beta = solve(
                regularized, truth, assume_a="pos", overwrite_a=True, check_finite=False
            )
            w = z.T @ beta
            bias = total - center @ w
            logits = validation_rows @ w + bias
            for offset in (-0.23, -0.17, -0.11, -0.05, 0.01, 0.07, 0.13, 0.19):
                scores = logits.copy()
                scores[:, 0] += offset
                original = metric(6 * scores[: len(vy)], vy, paths)
                auxiliary = metric(6 * scores[len(vy) :], by, single)
                loss = original["loss"] / len(paths) + auxiliary["loss"] / len(single)
                item = dict(
                    loss=loss,
                    v13=original,
                    v5=auxiliary,
                    weight=factor,
                    regularization=reg,
                    offset=offset,
                )
                trials.append(item)
                if loss < best:
                    best = loss
                    export(root / "mix.pt", w, bias, offset, vx, scores)
                    choice = item
            print(factor, reg, best, flush=True)
    (root / "mix-validation.json").write_text(
        json.dumps(
            dict(winner=choice, grid=trials, v13=split, v5=len(y) - split), indent=2
        )
    )
    print(choice, flush=True)


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
