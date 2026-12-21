"""Paired evaluation of frozen Mimi features added to the causal speaker model."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits

if __package__:
    from .fit_forecast import control, dataset, predict, train
    from .forecast import HISTORY, Projection
    from .frontend import DIM
    from .score_forecast import contrast, summarize
else:
    from fit_forecast import control, dataset, predict, train
    from forecast import HISTORY, Projection
    from frontend import DIM
    from score_forecast import contrast, summarize

KINDS = ("local", "context", "combined")


class Mixture(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        width = 1024 if kind == "combined" else 512
        self.acoustic = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 80, bias=False),
            nn.LayerNorm(80),
            nn.SiLU(),
            nn.Dropout(0.2),
        )
        self.plain = nn.Sequential(
            nn.Linear(DIM, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.12)
        )
        self.readout = nn.Linear(80 + 128, 80)

    def forward(self, x):
        signal = x[..., DIM:]
        if self.kind == "local":
            signal = signal[..., :512]
        if self.kind == "context":
            signal = signal[..., 512:]
        return self.readout(
            torch.cat([self.plain(x[..., :DIM]), self.acoustic(signal)], dim=-1)
        )


def factory(kind):
    net = Projection("attention")
    net.encode = Mixture(kind)
    return net


def prepare(root, split, device):
    records = json.loads((root / "audio.json").read_bytes())
    if split == "transfer":
        records += json.loads((root / "ami.json").read_bytes())
    entries = [r for r in records if r["split"] in ("train", split)]
    return with_codec(entries, device)


def with_codec(entries, device):
    data, ix, where = dataset(entries, device)
    x = data["x"]
    both = x.new_empty(len(x), 2, DIM + 1024)
    both[:, :, :DIM] = x
    for r in where:
        src = np.load(Path("coded") / (r["key"] + ".npy"))
        # begin is the first complete history's endpoint, not the file offset.
        offset = r["begin"] - HISTORY + 1
        if src.shape != (r["end"] - offset, 2, 1024):
            raise ValueError(r["key"])
        both[offset : r["end"], :, DIM:] = torch.from_numpy(src)
    data["x"] = both
    return data, ix, where


@torch.inference_mode()
def score(args):
    folder = args.out
    split = args.split
    data, ix, where = prepare(folder.parent, split, "cuda")
    ii = ix[split][:: 10 if split == "dev" else 5]
    truth = data["y"].flatten(0, 1)[ii]
    summary = {}

    def add(name, logit):
        loss = binary_cross_entropy_with_logits(logit, truth, reduction="none")
        summary[name] = summarize(loss, ii, where)

    for key in ("webrtc", "energy"):
        state, table = control(data, ix["train"], key)
        add(key, table[state[ii]])
    prior = json.loads((folder.parent / "forecast" / (split + ".json")).read_bytes())
    assert (
        abs(summary["webrtc"]["primary"] - prior["results"]["webrtc"]["primary"]) < 1e-6
    )
    summary["small"] = prior["results"][prior["selected"]]
    if split == "dev":
        paths = sorted(folder.glob("*/model.pt"))
    else:
        freeze = json.loads((folder / "winner.json").read_bytes())
        choice = freeze["choice"]
        paths = [folder / choice / "model.pt"]
        assert paths[0].read_bytes() == (folder / "selected.pt").read_bytes()
    for p in paths:
        state = torch.load(p, weights_only=True, map_location="cpu")
        net = factory(state["kind"])
        net.load_state_dict(state["model"])
        net = net.cuda().eval()
        pred = torch.cat([predict(net, data, k) for k in ii.split(384)])
        add(p.parent.name, pred)
        print(split, p.parent.name, summary[p.parent.name]["primary"], flush=True)
    if split == "dev":
        assert len(paths) == 9
        scores = {p.parent.name: summary[p.parent.name]["primary"] for p in paths}
        choice = min(scores, key=scores.get)
        shutil.copyfile(folder / choice / "model.pt", folder / "selected.pt")
        (folder / "winner.json").write_text(
            json.dumps(dict(choice=choice, scores=scores), indent=2)
        )
    result = dict(
        split=split,
        selected=choice,
        results=summary,
        comparisons={
            k: contrast(summary[choice], summary[k])
            for k in ("webrtc", "energy", "small")
        },
    )
    (folder / (split + ".json")).write_text(json.dumps(result, indent=2))
    print(split, choice, result["comparisons"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=KINDS + ("score",))
    p.add_argument("out", type=Path)
    p.add_argument("--split", choices=["dev", "test", "transfer"], default="dev")
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--seeds", type=int, nargs="+", default=[731, 937, 1061])
    args = p.parse_args()
    torch.set_float32_matmul_precision("high")
    if args.kind == "score":
        return score(args)
    data, ix, _ = prepare(args.out.parent, "dev", "cuda")
    for seed in args.seeds:
        train(args, data, ix, seed, factory)


if __name__ == "__main__":
    main()
