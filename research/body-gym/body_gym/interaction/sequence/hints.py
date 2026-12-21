"""Supervise per-speaker acoustic embeddings from frozen training-time features."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .expanded import net, prepare, read
    from .fit_forecast import control, predict, train
    from .forecast import HISTORY, Projection
    from .frontend import DIM, VAD_WIDTH
    from .score_forecast import contrast, summarize
    from .soft_targets import teach_set
else:
    from expanded import net, prepare, read
    from fit_forecast import control, predict, train
    from forecast import HISTORY, Projection
    from frontend import DIM, VAD_WIDTH
    from score_forecast import contrast, summarize
    from soft_targets import teach_set


KINDS = ("frame", "frame-hint", "local", "local-hint")
SEEDS = (731, 937, 1061)


class Past(nn.Module):
    """Per-speaker temporal filter. Never pad an input with future frames."""

    def __init__(self, dilation):
        super().__init__()
        self.pad = 3 * dilation
        self.norm = nn.LayerNorm(128)
        self.filter = nn.Conv1d(128, 128, 4, dilation=dilation, groups=128)
        self.merge = nn.Sequential(nn.Linear(128, 256), nn.GLU(), nn.Dropout(0.12))

    def forward(self, x):
        z = self.norm(x).transpose(1, 2)
        return x + self.merge(self.filter(F.pad(z, (self.pad, 0))).transpose(1, 2))


class Student(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.frame = nn.Sequential(nn.Linear(21, 24), nn.LayerNorm(24), nn.SiLU())
        self.temporal = nn.Sequential(
            *([Past(1), Past(2)] if kind.startswith("local") else [])
        )
        self.predict = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 80), nn.LayerNorm(80)
        )
        self.signal = nn.Sequential(nn.Linear(DIM, 96), nn.LayerNorm(96), nn.SiLU())
        self.combine = nn.Sequential(nn.Dropout(0.12), nn.Linear(176, 80))
        self.joint = Projection("attention")
        self.joint.encode = nn.Identity()

    def features(self, x):
        batch, n, roles, _ = x.shape
        windows = x[..., VAD_WIDTH:-4].reshape(batch, n, roles, 5, 20)
        fine = self.frame(torch.cat([x[..., :5, None], windows], -1)).flatten(-2)
        h = torch.cat([fine, x[..., 5:VAD_WIDTH], x[..., -4:]], -1)
        h = self.temporal(h.transpose(1, 2).reshape(batch * roles, n, 128))
        hints = self.predict(h.reshape(batch, roles, n, 128).transpose(1, 2))
        return hints

    def outputs(self, x, h):
        return self.joint(self.combine(torch.cat([self.signal(x), F.silu(h)], -1)))

    def forward(self, x):
        return self.outputs(x, self.features(x))

    @classmethod
    def load(cls, path):
        w = torch.load(path, weights_only=True, map_location="cpu")
        result = cls(w["kind"])
        result.load_state_dict(w["model"])
        return result.eval()


@torch.no_grad()
def training(root, hidden):
    data, ix, where = prepare(root, "dev", "small", True)
    keys = {r["key"] for r in teach_set(root)}
    if keys & {
        r["key"] for r in read(root.parent / "audio.json") if r["split"] != "train"
    }:
        raise ValueError("Crossed split")
    hints = None
    if hidden:
        w = torch.load(root / "mimi.pt", map_location="cpu", weights_only=True)
        teacher = net(w["kind"])
        teacher.load_state_dict(w["model"])
        if teacher.encode.kind != "context":
            raise ValueError("Requires contextual teacher")
        # Stop before SiLU and dropout, on layer-normalized channels.
        front = teacher.encode.acoustic[:3].eval().cuda()
        hints = torch.full(
            (len(data["x"]), 2, 80), float("nan"), device="cuda", dtype=torch.float16
        )
    for entry in where:
        key = entry["key"]
        if key not in keys:
            continue
        sl = slice(entry["begin"] - HISTORY + 1, entry["end"])
        y = data["y"][sl, ..., :2]
        target = torch.from_numpy(np.load(Path("soft") / (key + ".npy"))).cuda()
        if target.shape != y.shape:
            raise ValueError(key)
        y.lerp_(target, 0.65)
        if hidden:
            x = np.load(Path("coded") / (key + ".npy"))
            if x.shape != (len(y), 2, 1024):
                raise ValueError(key)
            hints[sl] = front(torch.from_numpy(x[..., 512:]).float().cuda())
    if hints is not None:
        good = torch.isfinite(hints).all(-1).all(-1)
        for split in ("train", "aux", "dev"):
            if not (good[ix[split] // 2] == (split != "dev")).all():
                raise ValueError("Missing or leaked training features")
    return data, ix, hints


def fit(args):
    data, ix, hints = training(args.root, args.kind.endswith("-hint"))
    extra = ix["aux"][ix["aux"] % 2 == 0] // 2

    def sampler(e, real, b):
        def take(x, n):
            return x[torch.randint(len(x), (n,), device=x.device)]

        return torch.cat([take(real, b - b // 4), take(extra, b // 4)])

    def auxiliary(net, x, cols):
        h = net.features(x)
        # Match the teacher's direction on the same rows as the speech loss.
        loss = 1 - F.cosine_similarity(
            h[:, 19::3].float(), hints[cols[:, 19::3]].float(), dim=-1
        )
        return net.outputs(x, h), 0.08 * loss.mean()

    args.out = args.root / "hints"
    for seed in SEEDS:
        train(
            args,
            data,
            ix,
            seed,
            Student,
            sampler,
            auxiliary=auxiliary if hints is not None else None,
        )


@torch.inference_mode()
def evaluate(root, split):
    local = root / "hints"
    paths = {p.parent.name: p for p in sorted(local.glob("*/model.pt"))}
    if set(paths) != {f"{k}-{s}" for k in KINDS for s in SEEDS}:
        raise ValueError("Missing or unexpected fit")
    if split != "dev":
        challenger = read(local / "dev.json")["challenger"]
        paths = {challenger: paths[challenger]}
        if paths[challenger].read_bytes() != (local / "challenger.pt").read_bytes():
            raise ValueError("Changed challenger")
    data, ix, where = prepare(root, split, "small")
    rows = ix[split][:: 10 if split == "dev" else 5]
    truth = data["y"].flatten(0, 1)[rows]
    result = {}

    def score(x):
        return summarize(
            F.binary_cross_entropy_with_logits(x, truth, reduction="none"), rows, where
        )

    for k in ("webrtc", "energy"):
        state, table = control(data, ix["train"], k)
        result[k] = score(table[state[rows]])
    for k, src in (
        ("student", root / "distillation" / (split + ".json")),
        ("mimi", root / ("mimi-" + split + ".json")),
    ):
        ref = read(src)
        if (
            abs(ref["results"]["webrtc"]["primary"] - result["webrtc"]["primary"])
            > 1e-6
        ):
            raise ValueError("Evaluation grid changed")
        result[k] = ref["results"][ref["selected"]]
    for k, path in paths.items():
        model = Student.load(path).cuda()
        result[k] = score(torch.cat([predict(model, data, i) for i in rows.split(384)]))
    if split == "dev":
        challenger = min(paths, key=lambda k: result[k]["primary"])
        shutil.copyfile(paths[challenger], local / "challenger.pt")
        selected = min(["student", challenger], key=lambda k: result[k]["primary"])
    else:
        selected = read(local / "dev.json")["selected"]
    out = dict(
        split=split,
        selected=selected,
        challenger=challenger,
        results=result,
        comparisons={
            k: contrast(result[challenger], result[k])
            for k in ("webrtc", "energy", "student", "mimi")
        },
    )
    (local / (split + ".json")).write_text(json.dumps(out, indent=2, allow_nan=False))
    print(
        split,
        selected,
        {k: round(v["primary"], 6) for k, v in result.items()},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=(*KINDS, "score"))
    p.add_argument("root", type=Path)
    p.set_defaults(epochs=16, steps=120, batch=192)
    args = p.parse_args()
    torch.set_float32_matmul_precision("high")
    if args.kind == "score":
        for split in ("dev", "test", "transfer", "external"):
            evaluate(args.root, split)
    else:
        fit(args)
