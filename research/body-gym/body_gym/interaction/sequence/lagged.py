"""Lag only the expensive context. The latest fast features stay current."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce

if __package__:
    from .expanded import prepare, read
    from .fit_codec import factory
    from .fit_forecast import control, predict, train
    from .forecast import HISTORY
    from .score_forecast import contrast, summarize
    from .soft_targets import teach_set
else:
    from expanded import prepare, read
    from fit_codec import factory
    from fit_forecast import control, predict, train
    from forecast import HISTORY
    from score_forecast import contrast, summarize
    from soft_targets import teach_set

KINDS = {"lag1": (1, 0), "lag2": (2, 0), "lag1-soft": (1, 0.65), "lag2-soft": (2, 0.65)}


def delay(x, where, lag):
    if lag not in (1, 2):
        raise ValueError(lag)
    index = torch.arange(len(x), device=x.device) - lag
    context = x[..., -512:][index.clamp(min=0)]
    beginnings = [r["begin"] - HISTORY + 1 for r in where]
    if beginnings[0] != 0 or any(
        i != j["end"] for i, j in zip(beginnings[1:], where[:-1], strict=True)
    ):
        raise ValueError("Invalid recording boundaries")
    if where[-1]["end"] != len(x):
        raise ValueError("Incomplete recordings")
    zero = torch.tensor(beginnings, device=x.device)[:, None] + torch.arange(
        lag, device=x.device
    )
    context[zero] = 0
    x[..., -512:] = context


def fit(args):
    parent = args.out
    lag, weight = KINDS[args.kind]
    data, ix, where = prepare(parent, "dev", "mimi", True)
    delay(data["x"], where, lag)
    if weight:
        approved = {r["key"] for r in teach_set(parent)}
        for r in where:
            if r["key"] not in approved:
                continue
            y = data["y"][r["begin"] - HISTORY + 1 : r["end"], ..., :2]
            z = torch.from_numpy(np.load(Path("soft") / (r["key"] + ".npy"))).cuda()
            if y.shape != z.shape:
                raise ValueError(r["key"])
            y.lerp_(z, weight)
    extra = ix["aux"][ix["aux"] % 2 == 0] // 2

    def draw(t, n):
        return t[torch.randint(len(t), (n,), device=t.device)]

    def sampler(e, real, b):
        return torch.cat([draw(real, b - b // 4), draw(extra, b // 4)])

    args.out = parent / "lagged"
    for seed in (731, 937, 1061):
        train(args, data, ix, seed, lambda _: factory("context"), sampler)


@torch.inference_mode()
def evaluate(root, split):
    local = root / "lagged"
    paths = {p.parent.name: p for p in sorted(local.glob("*/model.pt"))}
    if len(paths) != 12:
        raise ValueError("Incomplete lag comparison")
    data, ix, where = prepare(root, split, "mimi")
    rows = ix[split][:: 10 if split == "dev" else 5]
    truth = data["y"].flatten(0, 1)[rows]

    def score(p):
        return summarize(bce(p, truth, reduction="none"), rows, where)

    result = {}
    for key in ("webrtc", "energy"):
        state, table = control(data, ix["train"], key)
        result[key] = score(table[state[rows]])
    if split != "dev":
        choice = read(local / "dev.json")["selected"]
        paths = {choice: paths[choice]}
        if paths[choice].read_bytes() != (local / "selected.pt").read_bytes():
            raise ValueError("Inconsistent checkpoint")
    for name, prior in [
        ("student", root / "distillation" / (split + ".json")),
        ("mimi", root / ("mimi-" + split + ".json")),
    ]:
        old = read(prior)
        result[name] = old["results"][old["selected"]]
        if (
            abs(old["results"]["webrtc"]["primary"] - result["webrtc"]["primary"])
            > 1.0e-6
        ):
            raise ValueError("Evaluation grid changed")
    initial = data["x"][..., -512:].clone()
    for lag in (1, 2):
        data["x"][..., -512:] = initial
        delay(data["x"], where, lag)
        for key, path in paths.items():
            if not key.startswith(f"lag{lag}-"):
                continue
            state = torch.load(path, map_location="cpu", weights_only=True)
            if KINDS[state["kind"]][0] != lag:
                raise ValueError(key)
            model = factory("context")
            model.load_state_dict(state["model"])
            model = model.eval().cuda()
            result[key] = score(
                torch.cat([predict(model, data, i) for i in rows.split(384)])
            )
    if split == "dev":
        choice = min(paths, key=lambda k: result[k]["primary"])
        shutil.copyfile(paths[choice], local / "selected.pt")
    out = dict(
        selected=choice,
        split=split,
        results=result,
        comparisons={
            k: contrast(result[choice], result[k])
            for k in ("webrtc", "energy", "student", "mimi")
        },
    )
    (local / (split + ".json")).write_text(json.dumps(out, indent=2, allow_nan=False))
    print(
        split,
        choice,
        {k: round(v["primary"], 6) for k, v in result.items()},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=("score", *KINDS))
    p.add_argument("out", type=Path)
    p.set_defaults(epochs=16, steps=120, batch=192)
    args = p.parse_args()
    torch.set_float32_matmul_precision("high")
    if args.kind == "score":
        for s in ("dev", "test", "transfer", "external"):
            evaluate(args.out, s)
    else:
        fit(args)
