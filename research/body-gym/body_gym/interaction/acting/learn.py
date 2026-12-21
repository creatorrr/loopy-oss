"""Matched frozen and LoRA trials. Select on development only."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .scripts import ACTIONS, ROLES, TRANSITIONS, digest
else:
    from scripts import ACTIONS, ROLES, TRANSITIONS, digest

SEEDS = (731, 937, 1061)
VOCABS = (ACTIONS, ROLES, TRANSITIONS)
FIELDS = ("y", "role", "change")


class Actor(nn.Module):
    """Read the current evidence and account for what has already played."""

    def __init__(self, width=7680, state=True):
        super().__init__()
        self.state = state
        self.layers = nn.Sequential(
            nn.LayerNorm(width),
            nn.Dropout(0.12),
            nn.Linear(width, 160),
            nn.GELU(),
            nn.LayerNorm(160),
        )
        self.mixer = nn.Sequential(
            nn.Linear(160 + len(ACTIONS), 96),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(96, sum(map(len, VOCABS))),
        )

    def forward(self, x, previous):
        z = self.layers(x)
        prior = (
            F.one_hot(previous, len(ACTIONS)).to(z.dtype) * 4
            if self.state
            else z.new_zeros((len(z), len(ACTIONS)))
        )
        scores = self.mixer(torch.cat((z, prior), dim=-1))
        return scores.split(list(map(len, VOCABS)), dim=-1)


def choose(mask):
    return np.flatnonzero(mask)


def targets(rows, device):
    return (
        torch.tensor([[r[f] for f in FIELDS] for r in rows], device=device),
        torch.tensor([r["prior"] for r in rows], device=device),
    )


def metrics(rows, prob):
    if not rows:
        return {}
    result = {}
    for key, vocab, p in zip(FIELDS, VOCABS, prob, strict=True):
        gold = np.array([r[key] for r in rows])
        p = np.asarray(p)
        if p.shape != (len(rows), len(vocab)) or not np.isfinite(p).all():
            raise ValueError("bad predictions")
        pred = p.argmax(1)
        confusion = np.zeros((len(vocab), len(vocab)), dtype=int)
        np.add.at(confusion, (gold, pred), 1)
        n = confusion.sum(1)
        recall = {
            k: round(float(confusion[i, i] / n[i]), 6)
            for i, k in enumerate(vocab)
            if n[i]
        }
        result[key] = dict(
            count=len(gold),
            correct=int((gold == pred).sum()),
            accuracy=float((gold == pred).mean()),
            balanced=float(np.mean(list(recall.values()))),
            recall=recall,
            confusion=confusion.tolist(),
            logloss=float(-np.log(p[np.arange(len(gold)), gold].clip(1e-8, 1)).mean()),
        )
    result["score"] = (
        0.55 * result["y"]["balanced"]
        + 0.15 * result["role"]["balanced"]
        + 0.15 * result["change"]["balanced"]
        + 0.15 * result["y"]["recall"].get("wait", 0)
    )
    return result


def report(rows, prob):
    result = metrics(rows, prob)
    result["slices"] = {}
    for name in ["fiction", *sorted(set(r["kind"] for r in rows))]:
        mask = np.array(
            [
                r["kind"] != "m4" if name == "fiction" else r["kind"] == name
                for r in rows
            ]
        )
        if mask.any():
            result["slices"][name] = metrics(
                [r for r, m in zip(rows, mask, strict=True) if m],
                [p[mask] for p in prob],
            )
    return result


def load_actor(path, device):
    ck = torch.load(path, map_location=device, weights_only=True)
    if tuple(ck["vocabulary"]) != ACTIONS:
        raise ValueError("vocabulary mismatch")
    model = Actor(state=ck["arm"] != "stateless").to(device)
    model.load_state_dict(ck["actor"])
    return model.eval(), ck


@torch.no_grad()
def infer(model, x, previous):
    return [p.softmax(-1).cpu().numpy() for p in model(x, previous)]


def groups(order, size):
    return [order[i : i + size] for i in range(0, len(order), size)]


def fit(root, seed, arm, batch, epochs, tag=None):
    from extract import data, encode, feature, open_gemma, tokenizer

    start = perf_counter()
    rows = data()
    train = choose([r["split"] == "train" for r in rows])
    dev = choose([r["split"] == "dev" for r in rows])
    dev_rows = [rows[i] for i in dev]
    device = "cuda"
    torch.manual_seed(seed)
    gen = np.random.default_rng(seed)
    head = Actor(state=(arm != "stateless")).to(device)
    y, prior = targets(rows, device)
    out = root / (tag or f"{arm}-{seed}")
    out.mkdir(exist_ok=False)
    costs = []
    for j, v in enumerate(VOCABS):
        weights = torch.bincount(y[train, j], minlength=len(v)).clamp_min(
            1
        ).float() ** (-0.6)
        costs.append(weights / weights.mean())
    # A lower weight on the mapped public labels preserves their breadth
    # while giving the precise paired examples greater influence.
    weight = torch.tensor(
        [0.65 if r["kind"] == "m4" else 1.0 for r in rows], device=device
    )
    trainable = arm == "lora"
    params = [{"params": head.parameters(), "lr": 0.001}]
    rates = [0.001]
    if trainable:
        tok = tokenizer()
        # Only the training and dev partitions enter a gradient-enabled process.
        keep = np.r_[train, dev]
        inputs = encode(tok, [rows[i]["text"] for i in keep])
        ids = np.full(len(rows), -1)
        ids[keep] = np.arange(len(keep))
        model = open_gemma(train=True, attention="sdpa")
        tuned = [
            v for n, v in model.named_parameters() if v.requires_grad and "lora_" in n
        ]
        assert tuned and all(
            "lora_" in n for n, v in model.named_parameters() if v.requires_grad
        )
        params.append({"params": tuned, "lr": 3e-5})
        rates.append(3e-5)

        def getx(ix):
            return feature(model, inputs, ids[ix], int(inputs[-1][ids[ix]].max()))
    else:
        with np.load(root / "gemma.npz", allow_pickle=False) as datafile:
            if str(datafile["digest"]) != digest(rows):
                raise ValueError("mismatched feature cache")
            table = torch.tensor(datafile["x"][datafile["idx"]], device=device)

        def getx(ix):
            return table[ix]

        tuned = []
    info = dict(
        seed=seed,
        arm=arm,
        epochs=epochs,
        batch=batch,
        head=sum(v.numel() for v in head.parameters()),
        lora=sum(v.numel() for v in tuned),
        device=torch.cuda.get_device_name(),
        rows=digest(rows),
        schedule=rates,
        history=[],
    )
    (out / "start.json").write_text(json.dumps(info, indent=2))
    print("start", info)
    opt = torch.optim.AdamW(params, weight_decay=0.01)
    total = epochs * len(groups(train, batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=rates, total_steps=total, pct_start=0.08, cycle_momentum=False
    )
    best = -1.0
    steps = 0
    for epoch in range(epochs):
        head.train()
        order = gen.permutation(train)
        losses = []
        for ix in groups(order, batch):
            opt.zero_grad(set_to_none=True)
            xx = getx(ix)
            logits = head(xx, prior[ix])
            ce = [
                F.cross_entropy(logit, y[ix, j], weight=costs[j], reduction="none")
                for j, logit in enumerate(logits)
            ]
            loss = ((ce[0] + 0.28 * ce[1] + 0.28 * ce[2]) * weight[ix]).mean()
            loss.backward()
            if trainable and steps == 0:
                assert any(p.grad is not None and p.grad.abs().max() > 0 for p in tuned)
            nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            if tuned:
                nn.utils.clip_grad_norm_(tuned, 1.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
            losses.append(loss.detach())
            steps += 1
            if trainable and (steps % 80 == 0 or steps == 1):
                print(
                    "step",
                    steps,
                    "of",
                    total,
                    "loss",
                    round(float(loss.detach()), 4),
                    "seconds",
                    round(perf_counter() - start, 1),
                    "GB",
                    round(torch.cuda.max_memory_allocated() / 1e9, 2),
                )
        head.eval()
        with torch.no_grad():
            xdev = torch.cat([getx(ix) for ix in groups(dev, batch)])
            prob = infer(head, xdev, prior[dev])
        results = metrics(dev_rows, prob)
        record = dict(
            epoch=epoch + 1,
            seconds=perf_counter() - start,
            loss=float(torch.stack(losses).mean()),
            dev=results["score"],
            accuracies=[results[k]["accuracy"] for k in FIELDS],
            memory=torch.cuda.max_memory_allocated(),
        )
        info["history"].append(record)
        print("epoch", record)
        if results["score"] > best:
            best = results["score"]
            info.update(selected=epoch + 1, score=best)
            torch.save(
                dict(
                    arm=arm,
                    seed=seed,
                    actor=head.state_dict(),
                    vocabulary=ACTIONS,
                    rows=digest(rows),
                    epoch=epoch + 1,
                ),
                out / "actor.pt",
            )
            if trainable:
                model.save_pretrained(out / "adapter", safe_serialization=True)
            np.savez(out / "dev.npz", **dict(zip(FIELDS, prob, strict=True)))
            (out / "dev.json").write_text(json.dumps(report(dev_rows, prob), indent=2))
        (out / "progress.json").write_text(json.dumps(info, indent=2))
    info["seconds"] = perf_counter() - start
    (out / "fit.json").write_text(json.dumps(info, indent=2))
    print("complete", arm, seed, "dev", best, "epoch", info["selected"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--arm", choices=("stateless", "frozen", "lora"), required=True)
    p.add_argument("--seed", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--tag")
    a = p.parse_args()
    for seed in a.seed:
        fit(a.root, seed, a.arm, a.batch, a.epochs, a.tag)
