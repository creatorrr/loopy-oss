"""Isolate the contribution of auxiliary stereo speech on the fixed original evaluation."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce

if __package__:
    from .fit_codec import factory, with_codec
    from .fit_forecast import control, dataset, predict, train
    from .forecast import Projection
    from .score_forecast import contrast, summarize
else:
    from fit_codec import factory, with_codec
    from fit_forecast import control, dataset, predict, train
    from forecast import Projection
    from score_forecast import contrast, summarize

KINDS = ("small-mix", "small-adapt", "mimi-mix", "mimi-adapt")


def read(file):
    return json.loads(file.read_bytes())


def prepare(root, split, kind, training=False):
    records = [
        r for r in read(root.parent / "audio.json") if r["split"] in ("train", split)
    ]
    if training:
        records.extend(read(root / "aux.json"))
    if split == "external":
        records.extend(read(root / "external.json"))
    if split == "transfer":
        records.extend(read(root.parent / "ami.json"))
    return (with_codec if kind.startswith("mimi") else dataset)(records, "cuda")


def net(kind):
    if kind in ("attention", "context"):
        return factory(kind) if kind == "context" else Projection(kind)
    if kind not in KINDS:
        raise ValueError(kind)
    return factory("context") if kind.startswith("mimi") else Projection("attention")


def fit(args):
    data, ix, _ = prepare(args.out, "dev", args.kind, True)
    extra = ix["aux"][ix["aux"] % 2 == 0] // 2

    def draw(index, size):
        return index[torch.randint(len(index), (size,), device=index.device)]

    def sample(epoch, real, n):
        count = n // 4 if args.kind.endswith("-mix") else n if epoch <= 4 else 0
        if not count:
            return draw(real, n)
        return torch.cat([draw(real, n - count), draw(extra, count)])

    for seed in (731, 937, 1061):
        train(args, data, ix, seed, net, sample)


def candidates(root, name):
    baseline = (
        root.parent / ("forecast" if name == "small" else "codec") / "selected.pt"
    )
    return {
        name: baseline,
        **{f.parent.name: f for f in sorted(root.glob(name + "-*/model.pt"))},
    }


@torch.inference_mode()
def evaluate(root, split, name):
    data, ix, where = prepare(root, split, name)
    ii = ix[split][:: 10 if split == "dev" else 5]
    truth = data["y"].flatten(0, 1)[ii]

    def score(logits):
        return summarize(bce(logits, truth, reduction="none"), ii, where)

    result = {}
    for control_type in ("webrtc", "energy"):
        state, table = control(data, ix["train"], control_type)
        result[control_type] = score(table[state[ii]])
    paths = candidates(root, name)
    if len(paths) != 7:
        raise ValueError("Need prior plus six candidates")
    target = root / (name + ".pt")
    if split != "dev":
        choice = read(root / (name + "-dev.json"))["selected"]
        paths = {k: v for k, v in paths.items() if k in {choice, name}}
        if target.read_bytes() != paths[choice].read_bytes():
            raise ValueError("Validation selection changed")
    for key, p in paths.items():
        weights = torch.load(p, weights_only=True, map_location="cpu")
        model = net(weights["kind"])
        model.load_state_dict(weights["model"])
        model = model.cuda().eval()
        result[key] = score(torch.cat([predict(model, data, i) for i in ii.split(384)]))
    if split == "dev":
        choice = min(paths, key=lambda k: result[k]["primary"])
        shutil.copyfile(paths[choice], target)
    if split != "external":
        prior = read(
            root.parent
            / ("forecast" if name == "small" else "codec")
            / (split + ".json")
        )
        for k, v in (("webrtc", "webrtc"), (name, prior["selected"])):
            if abs(prior["results"][v]["primary"] - result[k]["primary"]) > 1e-5:
                raise ValueError("Baseline has changed")
    summary = dict(
        selected=choice,
        split=split,
        results=result,
        comparisons={
            k: contrast(result[choice], result[k]) for k in ("webrtc", "energy", name)
        },
    )
    (root / (name + "-" + split + ".json")).write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )
    print(
        name,
        split,
        choice,
        {k: round(v["primary"], 6) for k, v in result.items()},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=KINDS + ("small", "mimi"))
    p.add_argument("out", type=Path)
    p.add_argument(
        "--split", choices=("dev", "test", "transfer", "external"), default="dev"
    )
    p.set_defaults(epochs=16, steps=120, batch=192)
    args = p.parse_args()
    torch.set_float32_matmul_precision("high")
    if args.kind in KINDS:
        fit(args)
    else:
        evaluate(args.out, args.split, args.kind)
