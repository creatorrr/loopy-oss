"""Teaches ``loopy.sound.names`` to name sounds, in simulated rooms, and scores it on dev and by author.

    python -m body_gym.v70.names hear OUT train   # simulated rooms, as the encoder is given them; then dev
    python -m body_gym.v70.names fit OUT          # learn, set the heat, score on dev and by author: names.npz

OUT/names.npz goes to assets/sound, and what it scored to OUT/names.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from pathlib import Path

import numpy as np

from loopy.sound.names import (
    HEARD,
    MODEL,
    NAMES,
    PLACES,
    REVISION,
    SHA256,
    SURE,
    TENTHS,
    WINDOW_S,
    Encoder,
    _softmax,
    fetch,
    fresh,
    spectrum,
)

from .contract import HZ, RATE
from .hearing import HOME

FOLDER = Path(os.environ.get("LOOPY_V70_NAMES", HOME.parent / "hear/names"))  # where it learns
CHANGED = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "fc1", "fc2")

# Simulated rooms -----------------------------------------------------------------------------

BEGIN = 4.0  # when the sound to be named starts
ENDS_S = 5.4
AGES = (0.5, 1.0)  # when the name is asked for, seconds after the start
LATE_S = 0.1  # the ear's own error about when it started
FALSE_STARTS = dict(speech=800, music=300, background=800)  # nothing new: people or music went on, or Loopy itself was heard
DULL = ("household", "mechanical", "water", "nature")
BODY = dict(Laughter="laugh", Applause="clap", Cheering="clap", Whispering="speech", Chatter="speech", Breathing="background",
            Chewing_and_mastication="background", Walk_and_footsteps="background", Tap="tapping")


def name_of(kind, family) -> str:
    """The name a catalogued sound should get. Coughs, sneezes, sighs and sobs are odd, as the rules have them."""
    return BODY.get(kind) or dict(sudden_loud="bang", human="odd").get(family) or ("background" if family in DULL else family)


def clips(library, split) -> list[dict]:
    """Everything that can begin: asset, name, kind, and an author nobody else shares. The last ones are false starts of the ear."""
    from .music import names

    out = [dict(asset=f"fsd/{r['id']}", name=name_of(r["kind"], r["family"]), kind=r["kind"], author=r["author"]) for r in library.find(split)]
    out += [dict(asset=f"{r['id']}.wav", name="speech", kind="line", author=r["voice"]) for r in library.voiced.values() if r["split"] == split and r["who"] == "room" and r["usable"]]
    out += [dict(asset=a, name="music", kind="song", author=a) for a in songs(library, split)]
    out += [dict(asset=a, name="tapping", kind="rhythm", author=a) for a in names(split, 120, "rhythm")]
    return out + [dict(asset=None, name=n, kind="nothing new", author=f"{n} {i}") for n, most in FALSE_STARTS.items() for i in range(most // (1 if split == "train" else 10))]


@cache
def songs(library, split):
    """Commercial recordings may score but never train."""
    from .music import names

    return [f"song/{k}" for k, r in library.songs.items() if r["split"] == split and (r["generated"] or split == "dev")] + names(split, 12)


def room(clip, library, split, rng, vary=False):
    """The microphone while ``clip`` begins, usually over people talking, music or Loopy's own voice, and what else there was."""
    from .soundscape import Placed, mix

    def near():
        return float(rng.uniform(-150, 150)), float(rng.uniform(0.6, 2.2))

    def lines(who):
        return [r["id"] + ".wav" for r in library.voiced.values() if r["split"] == split and r["who"] == who and r["usable"]]

    name, new = clip["name"], clip["asset"] is not None
    talk = rng.random() < 0.5 or name == "speech" and not new
    tune = rng.random() < 0.45 if name != "music" else not new
    own, sources, voice = rng.random() < 0.25, [], []
    if name == "background" and not new:
        talk, tune, own = False, False, rng.random() < 0.7
    if talk:
        spot, gain, mine = near(), float(rng.normal(0, 4)), lines("room")
        before = name == "speech" and new  # the new line is the next one of a conversation
        t = BEGIN - float(rng.uniform(0.15, 1.2)) if before else float(-rng.uniform(0, 3))
        while 0 < t if before else t < ENDS_S:
            pcm = library.load(str(rng.choice(mine)))
            lasts, pause = len(pcm) / RATE, float(rng.uniform(0.1, 1.0))
            sources.append(Placed(t - lasts if before else t, pcm, *spot, gain, speech=True))
            t += -lasts - pause if before else lasts + pause
    if tune:
        sources.append(Placed(float(-rng.uniform(0, 15)), library.load(str(rng.choice(songs(library, split)))), near()[0], 1.5, float(rng.uniform(-10, -2))))
    if own:
        voice.append(Placed(float(rng.uniform(-1, 4)), library.load(str(rng.choice(lines("loopy")))) * 1.4))
    if new:
        pcm = library.load(clip["asset"])
        if vary:
            pcm = _varied(pcm, rng, clip["kind"] not in ("line", "rhythm"))
            if name in ("laugh", "clap") and rng.random() < 0.35:  # more than one person, made from the same clip so that no author is in two folds
                other, wait = _varied(library.load(clip["asset"]), rng, True), int(rng.uniform(0, 0.8) * RATE)
                both = np.zeros(max(len(pcm), wait + len(other)), np.float32)
                both[: len(pcm)] += pcm
                both[wait : wait + len(other)] += other * np.float32(rng.uniform(0.3, 1.0))
                pcm = both
        sources.append(Placed(BEGIN, pcm, *near(), float(rng.uniform(-10, -2) if clip["kind"] == "song" else rng.normal(0, 4))))
    where = rng.integers(400) + (400 if split == "dev" else 0)  # dev is heard in rooms that training never was in
    audio = mix(sources, ENDS_S, room=f"room {where}", seed=int(rng.integers(1 << 30)), own=voice)
    first = (audio.levels[:, round(BEGIN * HZ) : round((BEGIN + 1) * HZ)] ** 2).mean(1)
    over = 10 * np.log10((first[-1] + 1e-9) / (first[:-1].sum() + 1e-7)) if new else 0.0  # its first second against everything else
    return audio, dict(talk=talk, tune=tune, own=own, over_db=round(float(over), 1))


def _varied(pcm, rng, late):
    """A clip a little faster or slower, and sometimes from part-way through, so that few laughs go further."""
    if late and len(pcm) > 2 * RATE and rng.random() < 0.4:
        pcm = pcm[int(rng.uniform(0, len(pcm) - 1.5 * RATE)) :].copy()
        pcm[: RATE // 100] *= np.linspace(0, 1, RATE // 100, dtype=np.float32)
    at = np.arange(0, len(pcm) - 1, rng.uniform(0.82, 1.22))
    return np.interp(at, np.arange(len(pcm)), pcm).astype(np.float32)


# Learning ------------------------------------------------------------------------------------

RARE = dict(laugh=(3, 4), clap=(2, 4))  # how many times more scenes, in train and in dev


@cache
def _library():
    from .soundscape import Library

    return Library()


def scenes(library, split, per):
    """(clip, number) of every scene. Names come equally often in training; each dev clip comes ``per`` times."""
    by = {}
    for c in clips(library, split):
        by.setdefault(c["name"], []).append(c)
    if split == "train":
        return [(v[i % len(v)], i // len(v)) for name, v in by.items() for i in range(per * RARE.get(name, (1, 1))[0])]
    return [(c, i) for name, v in by.items() for c in v for i in range(per * RARE.get(name, (1, 1))[1])]


def play(scene, split):
    """The audio of one scene, what is true of it, and its own source of chance."""
    clip, i = scene
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(repr((split, clip["asset"], clip["author"], i)).encode()).digest()[:8], "big"))
    audio, others = room(clip, _library(), split, rng, vary=split == "train")
    return audio, dict(clip, scene=i, **others), rng


def _asked(scene, split):
    """One scene asked about at both ages: what is true, and the spectrum."""
    (audio, row, rng), out = play(scene, split), []
    for age in AGES:
        t = age + (rng.uniform(-0.15, 0.25) if split == "train" else 0)
        pcm = audio.room[: int((BEGIN + t) * RATE)]
        if split == "train" and rng.random() < 0.15:  # Loopy has only just begun to listen
            pcm = pcm[-int(rng.uniform(t + 0.1, WINDOW_S) * RATE) :]
        out.append((dict(row, age=age, since=max(0.1, t + rng.normal(0, LATE_S))), spectrum(pcm).astype(np.float16)))
    return out


def hear(out: Path, split, per, workers):
    """Scenes of a split as spectra, with what is true of each."""
    todo = scenes(_library(), split, per)
    out.mkdir(parents=True, exist_ok=True)
    mel, rows = np.lib.format.open_memmap(out / f"{split}.npy", "w+", np.float16, (len(AGES) * len(todo), 2 * PLACES, 80)), []
    with ProcessPoolExecutor(workers) as pool:
        for got in pool.map(partial(_asked, split=split), todo, chunksize=16):
            for row, x in got:
                mel[len(rows)] = x
                rows.append(row)
    mel.flush()
    (out / f"{split}.json").write_text(json.dumps(rows))


def load(out: Path, split):
    """(spectra, names as numbers, which tenths are new, rows)"""
    rows = json.loads((out / f"{split}.json").read_text())
    return np.load(out / f"{split}.npy", mmap_mode="r"), np.array([NAMES.index(r["name"]) for r in rows]), np.stack([fresh(r["since"]) for r in rows]), rows


def alike(y) -> np.ndarray:
    """Weights that make every name count the same."""
    return (len(y) / len(NAMES) / np.maximum(np.bincount(y, minlength=len(NAMES)), 1))[y].astype(np.float32)


def network(encoder: Encoder, rank=16):
    """The encoder in torch with a small learned change to each matrix, and the naming layer on top."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    fixed = {k: torch.from_numpy(v) for k, v in encoder.w.items()}

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.fixed = nn.ParameterDict({k.replace(".", "/"): nn.Parameter(v, requires_grad=False) for k, v in fixed.items()})
            self.down, self.up = nn.ParameterDict(), nn.ParameterDict()
            for i in range(HEARD[-1]):
                for part in CHANGED:
                    name = f"layers/{i}/{part}".replace(".", "/")
                    wide, high = fixed[f"layers.{i}.{part}.weight"].shape
                    self.down[name], self.up[name] = nn.Parameter(torch.randn(rank, high) / high**0.5), nn.Parameter(torch.zeros(wide, rank))
            size = 512 * len(HEARD)
            self.even = nn.BatchNorm1d(size, affine=False)
            self.look, self.new, self.before = nn.Parameter(torch.zeros(size)), nn.Linear(size, len(NAMES)), nn.Linear(size, len(NAMES), bias=False)
            self.heat = nn.Buffer(torch.ones(()))

        def lin(self, x, name):
            name = name.replace(".", "/")
            y = F.linear(x, self.fixed[name + "/weight"], self.fixed[name + "/bias"] if name + "/bias" in self.fixed else None)
            return y + (x @ self.down[name].T) @ self.up[name].T

        def norm(self, x, name):
            name = name.replace(".", "/")
            return F.layer_norm(x, (512,), self.fixed[name + "/weight"], self.fixed[name + "/bias"])

        def forward(self, mel, new, drop=0.0):
            x = mel.transpose(1, 2)
            for i in (1, 2):
                x = F.gelu(F.conv1d(x, self.fixed[f"conv{i}/weight"], self.fixed[f"conv{i}/bias"], stride=i, padding=1), approximate="tanh")
            x, kept, n = x.transpose(1, 2) + self.fixed["embed_positions/weight"][:PLACES], [], len(mel)
            for i in range(HEARD[-1]):
                at = f"layers.{i}."
                h = self.norm(x, at + "self_attn_layer_norm")
                q, k, v = (self.lin(h, f"{at}self_attn.{c}_proj").view(n, PLACES, 8, 64).transpose(1, 2) for c in "qkv")
                x = x + self.lin(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, PLACES, 512), at + "self_attn.out_proj")
                x = x + self.lin(F.gelu(self.lin(self.norm(x, at + "final_layer_norm"), at + "fc1"), approximate="tanh"), at + "fc2")
                kept += [x] if i + 1 in HEARD else []
            x, k = torch.cat(kept, -1), 5 * TENTHS
            x = torch.cat([x[:, -k:].reshape(n, TENTHS, 5, -1).mean(2), x[:, :-k].mean(1, keepdim=True)], 1)
            x = F.dropout(self.even(x.flatten(0, 1)).view_as(x), drop, self.training)
            look = (x[:, :TENTHS] @ self.look).masked_fill(~new, -1e4).softmax(1)
            return (self.new((x[:, :TENTHS] * look[..., None]).sum(1)) + self.before(x[:, TENTHS])) * self.heat

        def export(self) -> dict:
            """Everything ``Namer`` needs besides the encoder. Evening out and heat are folded into the layer."""
            even, heat = self.even.running_var.add(self.even.eps).sqrt(), self.heat
            w = dict(look=self.look / even, new=(self.new.weight / even).T * heat, before=(self.before.weight / even).T * heat)
            shift = self.even.running_mean / even
            w["bias"] = heat * (self.new.bias - (self.new.weight + self.before.weight) @ shift)
            w |= {f"{k}/{side}".replace("/", "."): v for side in ("down", "up") for k, v in getattr(self, side).items()}
            return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in w.items()}

    return Net()


def train(mel, y, new, keep, encoder, *, epochs=4, size=64, device="cuda", seed=0):
    """Fit on the rows in ``keep``. The answer is a running average of the weights, which guesses less wildly."""
    import torch
    from torch.nn import functional as F

    torch.manual_seed(seed)
    net, rng = network(encoder).to(device), np.random.default_rng(seed)
    changes = [*net.down.values(), *net.up.values()]
    layer = [net.look, *net.new.parameters(), *net.before.parameters()]
    rates, steps = [2e-3, 3e-4], epochs * len(keep) // size
    opt = torch.optim.AdamW([dict(params=layer, weight_decay=0.05), dict(params=changes, weight_decay=0.01)], lr=rates[0])
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, rates, total_steps=steps, pct_start=0.15)
    weight = np.zeros(len(y), np.float32)
    weight[keep] = alike(y[keep])
    order, band = np.concatenate([rng.permutation(keep) for _ in range(epochs)]), torch.arange(80, device=device)
    mean = {k: v.clone() for k, v in net.state_dict().items() if not k.startswith("fixed")}
    for step in range(steps):
        i = np.sort(order[step * size : (step + 1) * size])
        x = torch.from_numpy(mel[i]).to(device).float()
        for _ in range(2):  # no single band may decide
            a, wide = torch.randint(0, 74, (len(i), 1), device=device), torch.randint(0, 12, (len(i), 1), device=device)
            x = torch.where(((band >= a) & (band < a + wide))[:, None], x.mean((1, 2), keepdim=True), x)
        net.train()
        with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            said = net(x, torch.from_numpy(new[i]).to(device), 0.3)
        loss = F.cross_entropy(said.float(), torch.from_numpy(y[i]).to(device), reduction="none", label_smoothing=0.05)
        loss = (loss * torch.from_numpy(weight[i]).to(device)).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*layer, *changes], 1.0)
        opt.step()
        plan.step()
        for k, v in net.state_dict().items():
            if k in mean:
                mean[k] = mean[k].lerp(v, 1 / min(step + 1, 400)) if v.is_floating_point() else v.clone()
        if step % 500 == 0:
            print(f"{step}/{steps} {float(loss.detach()):.3f}", flush=True)
    net.load_state_dict(mean, strict=False)
    return net.eval()


def answers(net, mel, new, rows) -> np.ndarray:
    import torch

    device = net.look.device
    with torch.no_grad():
        return np.concatenate([net(torch.from_numpy(mel[i]).to(device).float(), torch.from_numpy(new[i]).to(device)).cpu().numpy()
                               for i in np.array_split(rows, max(1, len(rows) // 256))])


def folds(rows, y, by, n=5, seed=1) -> np.ndarray:
    """A fold for each row, so that nobody is on both sides. Kinds split the names that have many, and authors the rest."""
    def deal(key):
        names = sorted({r[key] for r in rows})
        at = dict(zip(np.random.default_rng(seed).permutation(names).tolist(), np.arange(len(names)) % n, strict=True))
        return np.array([at[r[key]] for r in rows])

    author = deal("author")
    if by == "author":
        return author
    kinds = {i: {r["kind"] for r, k in zip(rows, y, strict=True) if k == i} for i in range(len(NAMES))}
    return np.where([len(kinds[i]) < 5 for i in y], author, deal("kind"))


def heat(scores, y) -> float:
    """The scale at which chances can be believed."""
    options, w, at = np.geomspace(0.4, 2, 60), alike(y), np.arange(len(y))
    return float(min(options, key=lambda h: -(w * np.log(_softmax(scores * h)[at, y] + 1e-9)).mean()))


def off_by(p, y, bins=10) -> float:
    """Mean distance between the chance of the name given and how often that name was right, names counting alike."""
    w, top = alike(y) / len(y), p.max(1)
    miss, at = w * (top - (p.argmax(1) == y)), np.minimum((top * bins).astype(int), bins - 1)
    return float(sum(abs(miss[at == b].sum()) for b in range(bins)))


def table(p, y, rows, age=1.0) -> dict:
    """How well real events are named at one age, names counting alike. False starts are left out."""
    m = np.array([r["age"] == age and r["kind"] != "nothing new" for r in rows])
    p, y = p[m], y[m]
    w, said, given, laugh = alike(y), p.argmax(1), p.max(1) >= SURE, NAMES.index("laugh")
    likeliest = {k: round(float((said == i)[y == i].mean()), 3) for i, k in enumerate(NAMES) if (y == i).any()}
    calls = given & (said == laugh)
    share = {k: round(float(np.average(ok[at], weights=w[at])), 3) if at.any() else None for k, ok, at in (
        ("given", given, y >= 0), ("given_right", said == y, given), ("laughs_found", calls, y == laugh), ("laughs_right", y == laugh, calls))}
    return dict(mean=round(float(np.mean(list(likeliest.values()))), 3), likeliest=likeliest, off_by=round(off_by(p, y), 3), **share)


def fit(out: Path, device="cuda"):
    """Learn from train, set the heat on sounds left out, and write names.npz with a card of what it scored."""
    mel, y, new, rows = load(out, "train")
    encoder, left = Encoder(fetch()), {}
    for by in ("kind", "author"):
        fold, left[by] = folds(rows, y, by), np.zeros((len(y), len(NAMES)), np.float32)
        for f in range(5):
            out_of = np.flatnonzero(fold == f)
            left[by][out_of] = answers(train(mel, y, new, np.flatnonzero(fold != f), encoder, device=device), mel, new, out_of)
    np.savez(out / "left.npz", **left)
    # In a home some sounds are of a kind it learned, by somebody new, and some are of a kind it never met.
    warm = heat(np.concatenate(list(left.values())), np.concatenate([y, y]))
    net = train(mel, y, new, np.arange(len(y)), encoder, device=device)
    net.heat.fill_(warm)
    np.savez_compressed(out / "names.npz", **{k: v.astype(np.float16) if v.ndim == 2 else v for k, v in net.export().items()})
    dev, z, dev_new, dev_rows = load(out, "dev")
    p = _softmax(answers(net, dev, dev_new, np.arange(len(z))))
    card = dict(encoder=[MODEL, REVISION, SHA256], heat=round(warm, 3), dev=table(p, z, dev_rows), dev_early=table(p, z, dev_rows, AGES[0]),
                **{f"by_{k}": table(_softmax(v * warm), y, rows) for k, v in left.items()})
    (out / "names.json").write_text(json.dumps(card, indent=1))
    return card


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("hear", "fit"))
    p.add_argument("out", type=Path, nargs="?", default=FOLDER)
    p.add_argument("split", choices=("train", "dev"), nargs="?", default="train")
    p.add_argument("--per", type=int, help="scenes of each name in train, or of each clip in dev")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.step == "hear":
        hear(a.out, a.split, a.per or (2400 if a.split == "train" else 3), a.workers)
    else:
        print(json.dumps(fit(a.out, a.device), indent=1))


if __name__ == "__main__":
    main()
