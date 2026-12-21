"""Offline speaker-probability distillation. Store estimates for training endpoints only."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce

if __package__:
    from .expanded import net, prepare, read
    from .fit_codec import with_codec
    from .fit_forecast import control, predict, train
    from .forecast import HISTORY, Projection
    from .score_forecast import contrast, summarize
else:
    from expanded import net, prepare, read
    from fit_codec import with_codec
    from fit_forecast import control, predict, train
    from forecast import HISTORY, Projection
    from score_forecast import contrast, summarize

TYPES = {"soft35": 0.35, "soft65": 0.65}


def teach_set(root):
    records = [r for r in read(root.parent / "audio.json") if r["split"] == "train"]
    return records + read(root / "aux.json")


@torch.inference_mode()
def teachers(args):
    root = args.out
    files = teach_set(root)[args.rank :: args.jobs]
    if set(r["split"] for r in files) - {"train", "aux"}:
        raise ValueError("Mixed splits")
    data, _, locations = with_codec(files, "cuda")
    weights = torch.load(root / "mimi.pt", weights_only=True, map_location="cpu")
    model = net(weights["kind"])
    model.load_state_dict(weights["model"])
    model = model.eval().cuda()
    folder = Path("soft")
    folder.mkdir(exist_ok=True)
    # First window covers the prefix. Subsequent batches contribute their last
    # 16 positions only, so the teacher always sees at least 65 frames there.
    rows = []
    for item in locations:
        start = item["begin"] - HISTORY + 1
        end = item["end"]
        rows.append((start, HISTORY))
        for pos in range(start + HISTORY, end, 16):
            count = min(16, end - pos)
            rows.append((pos + count - HISTORY, count))
    indices = torch.arange(HISTORY, device="cuda")
    outputs = torch.full((len(data["x"]), 2, 4, 2), float("nan"), device="cuda")
    for begin in range(0, len(rows), 384):
        part = rows[begin : begin + 384]
        starts, count = torch.tensor(part, device="cuda").T
        times = starts[:, None] + indices
        result = model(data["x"][times])[..., :2].sigmoid()
        valid = indices[None, :] >= HISTORY - count[:, None]
        outputs[times[valid]] = result[valid]
    soft = outputs.cpu().numpy()
    if not np.isfinite(soft).all():
        raise ValueError("Missing targets")
    for item in locations:
        np.save(
            folder / (item["key"] + ".npy"),
            soft[item["begin"] - HISTORY + 1 : item["end"]],
        )
    print("training predictions", len(files), len(soft), flush=True)


def student(args):
    parent = args.out
    data, ix, where = prepare(parent, "dev", "small", True)
    approved = {r["key"] for r in teach_set(parent)}
    targets = data["y"]
    for item in where:
        if item["key"] not in approved:
            continue
        y = targets[item["begin"] - HISTORY + 1 : item["end"], ..., :2]
        z = torch.from_numpy(np.load(Path("soft") / (item["key"] + ".npy"))).cuda()
        if y.shape != z.shape:
            raise ValueError(item["key"])
        y.lerp_(z, TYPES[args.kind])
    extra = ix["aux"][ix["aux"] % 2 == 0] // 2

    def draw(t, n):
        return t[torch.randint(len(t), (n,), device=t.device)]

    def sampler(e, real, b):
        return torch.cat([draw(real, b - b // 4), draw(extra, b // 4)])

    args.out = parent / "distillation"
    for seed in (731, 937, 1061):
        train(args, data, ix, seed, lambda _: Projection("attention"), sampler)


@torch.inference_mode()
def evaluate(root, split):
    paths = {"small": root / "small.pt"}
    local = root / "distillation"
    paths.update({p.parent.name: p for p in sorted(local.glob("*/model.pt"))})
    if len(paths) != 7:
        raise ValueError("Incomplete comparison")
    data, ix, where = prepare(root, split, "small")
    rows = ix[split][:: 10 if split == "dev" else 5]
    truth = data["y"].flatten(0, 1)[rows]

    def score(p):
        return summarize(bce(p, truth, reduction="none"), rows, where)

    result = {}
    for key in ("webrtc", "energy"):
        state, table = control(data, ix["train"], key)
        result[key] = score(table[state[rows]])
    if split != "dev":
        selection = read(local / "dev.json")
        best = selection["selected"]
        challenger = selection["student"]
        if paths[best].read_bytes() != (local / "selected.pt").read_bytes():
            raise ValueError("Changed model")
        paths = {k: v for k, v in paths.items() if k in ("small", challenger)}
    for k, file in paths.items():
        obj = torch.load(file, map_location="cpu", weights_only=True)
        model = Projection("attention")
        model.load_state_dict(obj["model"])
        model = model.cuda().eval()
        result[k] = score(torch.cat([predict(model, data, i) for i in rows.split(384)]))
    if split == "dev":
        challenger = min(
            [k for k in paths if k != "small"], key=lambda k: result[k]["primary"]
        )
        best = min(paths, key=lambda k: result[k]["primary"])
        shutil.copyfile(paths[best], local / "selected.pt")
    previous = read(root / ("small-" + split + ".json"))
    assert (
        abs(
            result["small"]["primary"]
            - previous["results"][previous["selected"]]["primary"]
        )
        < 1e-5
    )
    summary = dict(
        selected=best,
        student=challenger,
        split=split,
        results=result,
        comparisons={
            k: contrast(result[challenger], result[k])
            for k in ("webrtc", "energy", "small")
        },
    )
    (local / (split + ".json")).write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )
    print(
        split, best, {k: round(v["primary"], 6) for k, v in result.items()}, flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=("teacher", "score", *TYPES))
    p.add_argument("out", type=Path)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--jobs", type=int, default=1)
    p.set_defaults(epochs=16, steps=120, batch=192)
    args = p.parse_args()
    torch.set_float32_matmul_precision("high")
    if args.kind == "teacher":
        teachers(args)
    elif args.kind == "score":
        for s in ("dev", "test", "transfer", "external"):
            evaluate(args.out, s)
    else:
        student(args)
