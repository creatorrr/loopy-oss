"""Calibrate the first response after a portrayal on the new clause alone."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from .mix import source
from .scripts import canonical


def evaluate(scores, y):
    k = scores.argmax(1)
    present = y > 0
    hit = int((k[present] == y[present]).sum())
    silent = int((k[~present] == 0).sum())
    return dict(
        n=len(k),
        hit=hit,
        positive=int(present.sum()),
        quiet=silent,
        negative=int((~present).sum()),
        score=0.57 * float((k[present] == y[present]).float().mean())
        + 0.43 * float((k[~present] == 0).float().mean()),
    )


def load_examples(root, name, features):
    rows = json.loads((root / (name + "-labels.json")).read_bytes())
    with np.load(root / (features + "-x.npz"), allow_pickle=False) as data:
        lookup = {s: i for i, s in enumerate(data["texts"])}
        return rows, torch.from_numpy(
            data["x"][[lookup[r["text"]] for r in rows]]
        ).float()


def run(root, sequence, *, contrast=False):
    torch.set_num_threads(3)
    directory = root / ("evidence" if contrast else "reply")
    directory.mkdir(exist_ok=True)
    x, rows = source(root, sequence)
    new, newx = load_examples(root, "response", "responses")
    avoid = set()
    if contrast:
        from .contrast import reserved

        more, morex = load_examples(root, "contrast", "contrast")
        avoid = {canonical(t["text"]) for t in more} | reserved()
        keep = [
            i
            for i, r in enumerate(new)
            if r["split"] != "train" or canonical(r["text"]) not in avoid
        ]
        new = [new[i] for i in keep] + more
        newx = torch.cat((newx[keep], morex))
    # Selection uses the v13 development examples and, in the additional
    # contrast run, separately held out ambiguous stems.
    # Scripted prefixes augment training. All reference labels are constant
    # for a given sequence of audible words.
    train = [j for j, r in enumerate(new) if r["split"] == "train"]
    dev = [j for j, r in enumerate(new) if r["split"] == "dev" and r["source"] == "v13"]
    held = {r["text"].strip().casefold() for r in new if r["split"] != "train"}
    idx = [
        j
        for j, r in enumerate(rows)
        if r[0] == "train"
        and r[-1] in ("say", "v5", "m4", "activation")
        and r[1].strip().casefold() not in held
        and canonical(r[1]) not in avoid
    ]
    tx = torch.cat((torch.tensor(x[idx]), newx[train]))
    yy = torch.tensor([rows[i][2] for i in idx] + [new[i]["y"] for i in train])
    w = torch.tensor(
        [1.0 if rows[i][-1] != "m4" else 0.45 for i in idx]
        + [
            {"v13": 3.0, "unknown": 3.0, "revealed": 0.7, "clear": 2.0}.get(
                new[i]["source"], 1.0
            )
            for i in train
        ]
    )
    n_old = len(dev)
    if contrast:
        dev.extend(
            j
            for j, r in enumerate(new)
            if r["split"] == "dev" and r["source"] in ("unknown", "revealed")
        )
    dx = newx[dev]
    dy = torch.tensor([new[i]["y"] for i in dev])
    print("train", len(tx), "dev", len(dx))
    center = tx.mean(0)
    features = normalize(tx - center, dim=1)
    check = normalize(dx - center, dim=1)
    results = []
    best = None
    # Linear discriminants keep inference small. This probe shares the
    # existing Gemma read. Early neutral prefixes compete with active classes.
    cls = torch.bincount(yy, minlength=7).float()

    def fit_response(penalty, weights):
        beta = torch.zeros((7, features.shape[1]), requires_grad=True)
        bias = torch.zeros(7, requires_grad=True)
        opt = torch.optim.LBFGS(
            [beta, bias], max_iter=32, line_search_fn="strong_wolfe"
        )

        def closure():
            opt.zero_grad()
            logits = features @ beta.T + bias
            loss = (
                torch.nn.functional.cross_entropy(logits, yy, reduction="none")
                * weights
            ).sum() + 0.5 * penalty * beta.square().sum()
            loss.backward()
            return loss

        opt.step(closure)
        return beta, bias

    for weight in (0.25, 0.55):
        weights = w * (cls[yy] / cls.mean()).pow(-weight)
        for penalty in (0.05, 0.5, 5.0):
            beta, bias = fit_response(penalty, weights)
            z = check @ beta.detach().T + bias.detach()
            for margin in (0.0, 0.4, 0.9, 1.6):
                adjustment = torch.zeros(7)
                adjustment[0] += margin
                result = dict(
                    strength=penalty,
                    balance=weight,
                    margin=margin,
                    **evaluate(z + adjustment, dy),
                )
                if contrast:
                    historical = evaluate((z + adjustment)[:n_old], dy[:n_old])
                    paired = evaluate((z + adjustment)[n_old:], dy[n_old:])
                    result.update(
                        historical=historical,
                        paired=paired,
                        score=(historical["score"] + paired["score"]) / 2,
                    )
                results.append(result)
                if best is None or (result["score"], result["quiet"]) > (
                    best["score"],
                    best["quiet"],
                ):
                    best = result
                    extra = dict(
                        answer_center=center.numpy(),
                        answer_weight=beta.detach().numpy().copy(),
                        answer_bias=(bias.detach() + adjustment).numpy().copy(),
                    )
            print("trial", weight, penalty, "best", round(best["score"], 4))
    base = np.load(root / "mix/director.npz", allow_pickle=False)
    np.savez(
        directory / "director.npz",
        version=3,
        **{k: base[k] for k in base.files if k != "version"},
        **extra,
    )
    (directory / "fit.json").write_text(
        json.dumps(dict(selected=best, grid=results, n=len(tx)), indent=2)
    )
    print("selected", best)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("sequence", type=Path)
    p.add_argument("--contrast", action="store_true")
    run(**vars(p.parse_args()))
