"""Fit a small commitment classifier on frozen, on-device Gemma activations."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve
from scipy.special import softmax

from body_gym.speech_commit import CommitReadout

from ..panel import BASE


def validation():
    base = BASE / "loopy-speech-commit-v13"
    texts = {
        k: [
            r["text"].strip()
            for p in sorted((base / "prefix" / k).glob("*.json"))
            for r in json.loads(p.read_bytes())["rows"]
        ]
        for k in ["train", "validation"]
    }
    index = {s: i for i, s in enumerate(texts["validation"])}
    trajectories = []
    for f in sorted((base / "validation").glob("*/clips.json")):
        for clip in json.loads(f.read_bytes())["clips"]:
            entire = clip["heard"].strip()
            ids = [
                index[s]
                for s in sorted(index, key=len)
                if entire.startswith(s) and len(s) >= 2
            ]
            if not ids or ids[-1] != index[entire]:
                raise ValueError("Invalid label coverage")
            trajectories.append(ids)
    return trajectories, np.array([s not in index for s in texts["train"]])


def metric(logits, y, paths):
    pred = logits.argmax(1)
    hits = wrong = early = false = misses = positive = 0
    for indices in paths:
        goal = y[indices[-1]]
        event = next((k for k in indices if pred[k]), None)
        if not goal:
            false += int(event is not None)
            continue
        positive += 1
        if event is None:
            misses += 1
        elif not y[event]:
            early += 1
        elif pred[event] != goal:
            wrong += 1
        else:
            hits += 1
    probability = softmax(logits, 1)
    nll = float(-np.log(probability[np.arange(len(y)), y] + 1e-7).mean())
    loss = misses + 1.5 * wrong + 1.7 * early + 3 * false + 4 * nll
    return dict(
        loss=loss,
        nll=nll,
        hits=hits,
        positive=positive,
        wrong=wrong,
        early=early,
        false=false,
        misses=misses,
    )


def fit(root):
    d = np.load(root / "activation.npz")
    x = d["x"].astype(np.float64)
    n, c, h = x.shape
    train = d["train"]
    paths, unique = validation()
    use = train.copy()
    use[train] = unique
    use &= d["valid"]
    if not d["valid"][~train].all():
        raise ValueError("Incomplete context in a validation prefix")
    y = d["y"]
    target = np.eye(7)[y[use]]
    priors = target.mean(0)
    results = []
    best = float("inf")
    for mix in ((1, 1, 1), (1, 0.5, 1.5)):
        scale = np.asarray(mix)[None, :, None]
        z = (x * scale).reshape(n, -1)
        center = z[use].mean(0)
        a = z[use] - center
        kernel = a @ a.T
        for reg in (0.01, 0.1, 0.5, 2.0):
            weights = a.T @ solve(
                kernel + reg * np.eye(len(kernel)), target - priors, assume_a="pos"
            )
            bias = priors - center @ weights
            logits = z[~train] @ weights + bias
            for cutoff in (-0.15, -0.05, 0.05, 0.15, 0.25):
                out = logits.copy()
                out[:, 0] += cutoff
                score = metric(6 * out, y[~train], paths)
                record = dict(scores=score, mix=mix, reg=reg, cutoff=cutoff)
                results.append(record)
                if score["loss"] >= best:
                    continue
                best = score["loss"]
                readout = CommitReadout(h)
                with torch.no_grad():
                    for parameter in readout.parameters():
                        parameter.zero_()
                    w = (weights.T.reshape(7, c, h) * scale).reshape(7, -1)
                    readout.words.weight.copy_(torch.from_numpy(w / h**0.5))
                    readout.words.bias.copy_(torch.from_numpy(bias))
                torch.save(
                    dict(state=readout.state_dict(), cutoff=cutoff),
                    root / "speech-commit.pt",
                )
                # Test the actual float32 checkpoint and tensor scaling.
                model = CommitReadout.load(root / "speech-commit.pt", h)
                with torch.no_grad():
                    got = model(
                        torch.from_numpy(x[~train].astype(np.float32)).flatten(1)
                        * h**0.5,
                        torch.zeros(len(out), 12),
                    )
                    got[:, 0] += model.cutoff
                    np.testing.assert_allclose(got.numpy(), out, atol=1e-4, rtol=1e-4)
    winner = min(results, key=lambda r: r["scores"]["loss"])
    summary = dict(
        winner=winner,
        candidates=results,
        train=int(use.sum()),
        validation=int((~train).sum()),
        dropped=int((~unique).sum()),
    )
    (root / "speech-dev.json").write_text(json.dumps(summary, indent=2))
    print(winner, summary["train"], summary["validation"], summary["dropped"])


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
