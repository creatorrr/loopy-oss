"""Freeze selection before opening test logits or preparing simulator lookups."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from extract import data, encode, open_gemma, predict, tokenizer
from learn import FIELDS, SEEDS, infer, load_actor, report, targets

from scripts import ACTIONS, digest

ARMS = ("stateless", "frozen", "lora")


def select(root):
    fits = {
        a: {
            str(s): json.loads((root / f"{a}-{s}" / "fit.json").read_text())
            for s in SEEDS
        }
        for a in ARMS
    }
    chosen = {a: a + "-" + max(x, key=lambda s: x[s]["score"]) for a, x in fits.items()}
    scores = {a: max(f["score"] for f in x.values()) for a, x in fits.items()}
    winner = chosen[max(("frozen", "lora"), key=scores.get)]
    out = dict(chosen=chosen, dev=scores, winner=winner, all=fits)
    path = root / "selected.json"
    value = json.dumps(out, indent=2)
    if path.exists() and path.read_text() != value:
        raise ValueError("Selection changed since evaluation")
    path.write_text(value)
    print("development", scores, chosen, "selected", winner)
    return out


def evaluate(root, selection, table, arms):
    start = perf_counter()
    rows = data()
    tok = tokenizer()
    network = None
    selected = selection["winner"]
    if not arms:
        arms = [selected.split("-")[0]]
    for arm in arms:
        out = root / selection["chosen"][arm]
        actor, info = load_actor(out / "actor.pt", "cuda")
        if info["rows"] != digest(rows) or info["arm"] != arm:
            raise ValueError("invalid checkpoint")
        if arm == "lora":
            network = None
        if network is None:
            path = out / "adapter" if arm == "lora" else "speech-motor/adapter"
            network = open_gemma(path)
        print("open", arm, out.name, round(perf_counter() - start, 1))
        if not table:
            stats = {}
            for split in ("dev", "test"):
                r = [item for item in rows if item["split"] == split]
                x = predict(network, encode(tok, [z["text"] for z in r]))
                xx = torch.tensor(x, device="cuda")
                _, prior = targets(r, "cuda")
                prob = infer(actor, xx, prior)
                stats[split] = report(r, prob)
                print(
                    "reload",
                    arm,
                    split,
                    stats[split]["score"],
                    stats[split]["y"]["accuracy"],
                    stats[split]["y"]["recall"],
                )
                with torch.inference_mode():
                    other = infer(actor, xx, prior.roll(1))
                    stats[split]["shuffle"] = {
                        f: float((p.argmax(1) == np.array([z[f] for z in r])).mean())
                        for f, p in zip(FIELDS, other, strict=True)
                    }
                if split == "dev":
                    with np.load(out / "dev.npz", allow_pickle=False) as prev:
                        stats["recheck"] = {
                            f: dict(
                                same=int((p.argmax(1) == prev[f].argmax(1)).sum()),
                                n=len(r),
                                maximum_change=float(np.max(np.abs(p - prev[f]))),
                            )
                            for f, p in zip(FIELDS, prob, strict=True)
                        }
                    print("dev consistency", stats["recheck"])
                np.savez(
                    out / f"reload-{split}.npz", **dict(zip(FIELDS, prob, strict=True))
                )
            (out / "evaluation.json").write_text(json.dumps(stats, indent=2))
        else:
            texts = json.loads((root / (table + ".json")).read_text())
            if not texts or texts != sorted(set(texts)):
                raise ValueError("expected unique sorted prefixes")
            x = predict(network, encode(tok, texts))
            x = torch.tensor(x, device="cuda")
            forecast = []
            for a in range(len(ACTIONS)):
                prior = torch.full((len(x),), a, device="cuda", dtype=torch.long)
                forecast.append(infer(actor, x, prior))
            fields = {
                f: np.stack([z[i] for z in forecast], axis=1)
                for i, f in enumerate(FIELDS)
            }
            np.savez(
                out / (table + ".npz"),
                texts=np.array(texts),
                actions=np.array(ACTIONS),
                **fields,
            )
            print("prefixes", table, arm, len(texts), round(perf_counter() - start, 1))
        if arm == "lora":
            network = None
    print("seconds", round(perf_counter() - start, 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--arms", nargs="+", choices=ARMS)
    p.add_argument("--table")
    args = p.parse_args()
    evaluate(
        args.root,
        select(args.root),
        args.table,
        args.arms or (ARMS if not args.table else []),
    )
