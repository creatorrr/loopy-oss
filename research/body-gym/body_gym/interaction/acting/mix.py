"""Refit stance and portrayal on frozen v62 features, locally.

Disentangle the voice Loopy is acting out from the stance Loopy takes. This
lets a character ask a curious question without voting on it for the narrator.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..sequence.curriculum import groups
from ..sequence.encode import LABELS
from ..sequence.shared import PROMPT
from .scripts import BLOCK, canonical, corpus, digest

NAMES = ("stance", "narration", "tone")
SIZES = (7, 3, 7)


def local(base, extra):
    if extra:
        return groups(base, LABELS)
    return [
        (split, r["text"].strip(), LABELS.index(r["label"]))
        for split in ("train", "validation")
        for file in sorted(
            (base / "loopy-speech-commit-v13" / "prefix" / split).glob("*.json")
        )
        for r in json.loads(file.read_bytes())["rows"]
    ]


def source(root, sequence):
    rows = corpus(sequence / "variety" / "corpus")
    scripts = []
    data = np.load(root / "gemma.npz", allow_pickle=False)
    if digest(rows) != data["digest"].item():
        raise ValueError("feature cache mismatch")
    for r in rows:
        y = r["y"]
        kind = r["kind"]
        stance = y if y <= 6 else 0
        narration = 1 if y == 7 else 2 if y == 8 else 0
        tone = int(r["group"].split("/")[2]) if y == 7 else stance
        w = {
            "m4": 0.48,
            "portray": 0.26,
            "settle": 0.5,
            "sustain": 0.35,
            "report": 0.5,
        }.get(kind, 1.0)
        scripts.append((r["split"], r["text"], stance, narration, tone, w, kind))
    base = sequence.parent
    prompt = json.loads(
        (base / "loopy-listener-beats-v49" / "styles.json").read_bytes()
    )[8]["system"]
    if prompt != PROMPT:
        raise ValueError("incompatible prompts")
    allx = [data["x"][data["idx"]]]
    for name, weight in [("v5", 1.0), ("activation", 2.4)]:
        example = local(base, name == "v5")
        pack = np.load(sequence / (name + ".npz"), allow_pickle=False)
        if len(example) != len(pack["x"]):
            raise ValueError("wrong archive")
        scores, train_mask, valid = pack["y"], pack["train"], pack["valid"]
        for i, (split, text, y) in enumerate(example):
            if scores[i] != y or (split == "train") != train_mask[i]:
                raise ValueError("label mismatch")
            # Endorsement and paraphrase carry separate labels. Ambiguous
            # reporting examples have no tone target in the old archive.
            quotes = text.count('"') + text.count("“") + text.count("”")
            inside = quotes % 2 and len(re.split('["“”]', text)[-1].split()) >= 2
            narrator = 1 if inside and y == 0 else (0 if not quotes or y else -1)
            tone = y if not quotes or y else -1
            if not valid[i] or BLOCK.search(text.replace("’", "'")):
                split = "skip"
            scripts.append(
                (
                    "dev" if split == "validation" else split,
                    text,
                    y,
                    narrator,
                    tone,
                    weight,
                    name,
                )
            )
        allx.append(pack["x"].reshape(len(example), -1))
    # Drop duplicate strings across sources and preserve whole split boundaries.
    # New audition data are kept disjoint even from development.
    from .fresh import CASES as FIRST
    from .second import CASES as NEXT

    excluded = {canonical(words.replace("|", "")) for _, words, _ in (*FIRST, *NEXT)}
    for k in ("prefixes", "fresh"):
        excluded.update(
            canonical(w) for w in json.loads((root / (k + ".json")).read_bytes())
        )
    withheld = {canonical(s[1]) for s in scripts if s[0] == "test"}
    dev = {canonical(s[1]) for s in scripts if s[0] == "dev"}
    seen = set()
    usable = []
    for j, (split, text, *_) in enumerate(scripts):
        key = canonical(text)
        if (
            split not in ("train", "dev")
            or key in withheld
            or key in excluded
            or key in seen
            or (split == "train" and key in dev)
        ):
            continue
        seen.add(key)
        usable.append(j)
    return np.concatenate(allx)[usable], [scripts[i] for i in usable]


def inventory(rows):
    return {
        name: dict(Counter(r[-1] for r in rows if r[0] == name))
        for name in ("train", "dev")
    }


class Dual(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.LayerNorm(7680),
            nn.Dropout(0.12),
            nn.Linear(7680, 144),
            nn.GELU(),
            nn.LayerNorm(144),
        )
        self.out = nn.Linear(144, sum(SIZES))

    def forward(self, x):
        return self.out(self.stem(x)).split(SIZES, dim=-1)


def report(rows, pred, gold):
    output = {}
    for i, name in enumerate(NAMES):
        y = gold[:, i].cpu().numpy()
        guess = pred[i].argmax(1).cpu().numpy()
        for tag in ("all", "activation", "v5", "m4", "acting"):
            mask = (y >= 0) & np.array(
                [
                    tag == "all"
                    or r[-1] == tag
                    or (tag == "acting" and r[-1] not in ("activation", "v5", "m4"))
                    for r in rows
                ]
            )
            n = int(mask.sum())
            if not n:
                continue
            by = [
                float((guess[mask & (y == k)] == k).mean())
                for k in range(SIZES[i])
                if (mask & (y == k)).any()
            ]
            output[name + "-" + tag] = dict(
                n=n,
                correct=int((guess[mask] == y[mask]).sum()),
                balanced=float(np.mean(by)),
            )
    output["score"] = sum(
        w * output[k]["balanced"]
        for k, w in [
            ("stance-activation", 0.38),
            ("stance-v5", 0.17),
            ("stance-acting", 0.12),
            ("narration-acting", 0.18),
            ("tone-acting", 0.15),
        ]
    )
    return output


def run(root, sequence):
    torch.set_num_threads(4)
    start = perf_counter()
    x, rows = source(root, sequence)
    folder = root / "mix"
    folder.mkdir(exist_ok=True)
    info = dict(digest=digest(rows), counts=inventory(rows), history=[])
    print(
        "data", info["counts"], info["digest"], len(x), round(perf_counter() - start, 2)
    )
    x = torch.tensor(x, dtype=torch.float32)
    train = torch.tensor([i for i, r in enumerate(rows) if r[0] == "train"])
    dev = torch.tensor([i for i, r in enumerate(rows) if r[0] == "dev"])
    dev_rows = [rows[i] for i in dev]
    y = torch.tensor([r[2:5] for r in rows])
    weight = torch.tensor([r[5] for r in rows], dtype=torch.float32)
    weights = []
    for j, count in enumerate(SIZES):
        t = y[train, j]
        w = torch.bincount(t[t >= 0], minlength=count).clamp(min=1).float() ** (-0.57)
        weights.append(w / w.mean())
    best = -1
    for seed in (731, 937, 1061):
        torch.manual_seed(seed)
        net = Dual()
        opt = torch.optim.AdamW(net.parameters(), lr=0.0007)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=0.0007,
            total_steps=10 * len(train.split(128)),
            pct_start=0.08,
            cycle_momentum=False,
        )
        for epoch in range(10):
            net.train()
            for ix in train[torch.randperm(len(train))].split(128):
                opt.zero_grad()
                p = net(x[ix])
                loss = sum(
                    k
                    * (
                        weight[ix]
                        * F.cross_entropy(
                            pred,
                            y[ix, j],
                            weight=weights[j],
                            reduction="none",
                            ignore_index=-1,
                        )
                    ).mean()
                    for j, (k, pred) in enumerate(
                        zip((1.0, 0.55, 0.45), p, strict=True)
                    )
                )
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                schedule.step()
            net.eval()
            with torch.inference_mode():
                devpred = net(x[dev])
            r = report(dev_rows, devpred, y[dev])
            score = r["score"]
            print("trial", seed, epoch + 1, round(score, 5))
            info["history"].append(dict(epoch=epoch + 1, seed=seed, **r))
            if score > best:
                best = score
                info["selected"] = info["history"][-1]
                np.savez(
                    folder / "director.npz",
                    version=1,
                    **{k: v.detach().numpy() for k, v in net.state_dict().items()},
                )
                np.savez(
                    folder / "reload.npz",
                    x=x[dev[:48]].numpy(),
                    pred=torch.cat(devpred, 1)[:48].numpy(),
                )
    info.update(
        seconds=perf_counter() - start,
        device="CPU",
        parameters=sum(v.numel() for v in net.parameters()),
    )
    (folder / "fit.json").write_text(json.dumps(info, indent=2))
    print("best", best, info["seconds"])


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:3]))
