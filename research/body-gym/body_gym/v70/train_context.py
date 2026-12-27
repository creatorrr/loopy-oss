"""Teach a slow reader to say what is happening, and compare readers on the very same looks.

What is true at a look comes from the script of the scene: the kinds of event that are under way, can already
be told and are in view. What to do about them is no part of it.

    feed   EPISODES FEED                  run the picture and sound encoders once over the looks
    fit    FEED OUT                       tune its language layers and the heads together, stopped on train families held out
    fit    EPISODES OUT --start OUT       go on from there with the picture encoder learning too
    read   EPISODES OUT [--tuned DIR]     store the state of a stock or tuned reader at the same looks
    probe  OUT                            fit fresh heads on stored states
    judge  OUT OUT ...                    what each names on dev when all raise equally many false alarms
    small  EPISODES OUT                   the compact vector of a tuned reader at every look, for ``train_mind --slow``
    pack   OUT FOLDER                     everything Play's ``--look-reader`` needs, in one folder

``fit`` and ``probe`` leave ``dev.npz``, the chances on every dev look, and ``heads.safetensors``. ``fit`` also leaves
``tuned``, which ``Reader(tuned=OUT / "tuned")`` reads.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from loopy.judgment.looks import spoken

from .context import (
    AGO,
    NAME,
    NAMES,
    REVISION,
    WIDTH,
    Moment,
    Reader,
    encode,
    heads,
    processor,
    stock,
)
from .contract import HZ, MIC_LAG_S, MOTION_EVERY, RATE, situation
from .mind import SLOW

TICK_S = MOTION_EVERY / HZ
FRESH_S = 1.5  # an event is news for this long after it can be told, or for as long as it lasts
TRACE_S = max(AGO)  # after that it can still be seen in the older pictures and heard in the sound
QUIET_SHARE = 0.25  # of training looks where nothing is happening
COMMONEST = 6.0  # a rare kind is drawn at most this many times more often than its share
ALARMS = 0.10  # of the looks with nothing new, how many may be given a name when readers are compared
MUSIC = NAMES.index("music")
LONGEST = 896  # tokens in one look
HELD = 5000  # looks at train families held out, which are looked at again and again
LATE_S, GAIN = 0.025, 0.04  # how far the robot's pose at an exposure is off: in time, and in how much a picture rolls with it

# What is true at a look ---------------------------------------------------------------------------

SEEN = frozenset(("arrive", "leave", "approach", "wave", "reach", "point", "show_object", "drop_object", "take_object", "move_object", "pet", "look_away",
                  "laugh", "clap", "dance", "conduct", "tilt_head"))  # by eye, and pictures arrive late
GOING = frozenset(("leave", "take_object", "drop_object"))  # told by what is no longer there
ACTIONS = dict(away="look_away", lean="approach", lean_in="approach", wave_small="wave", show="show_object", drop="drop_object", tilt="tilt_head",
               tilt_left="tilt_head", tilt_right="tilt_head", **{k: k for k in ("wave", "reach", "point", "pet", "laugh", "clap", "dance", "conduct")})
NOISES = ("bang", "odd_sound", "alarm")


def spans(s, in_view):
    """(sure, unsure) rows of (kind, from, until) in scene seconds.

    A sure one can be told, is in view and still news. Unsure is what comes before and after it, and whatever the
    script shows or plays without an event of its own: nobody is taught or marked on that. ``in_view(who, times)``
    says when an actor is in the picture.
    """
    sure, unsure = [], []
    for e in (e for e in s.events if e.kind in NAMES):
        told = known = e.t if e.evident is None else e.evident
        if e.kind in SEEN:
            when = np.arange(e.t, told + 0.01, 0.1) if e.kind in GOING else np.arange(told, told + FRESH_S, 0.1)
            there = in_view(e.about, when)
            known = math.inf if not there.any() else told if e.kind in GOING else float(when[there.argmax()])
        if known < math.inf:
            sure.append((e.kind, known, max(known + FRESH_S, e.end or 0)))
        last = max(min(known, told + FRESH_S) + FRESH_S, e.end or 0) + TRACE_S
        unsure += [(kind, e.t, last) for kind in (e.kind, *dict(arrive=("approach",), pet=("reach",)).get(e.kind, ()))]
    unsure += [(ACTIONS[name], a, z + TRACE_S) for x in s.actors for a, z, name in x.actions if name in ACTIONS]
    for r in s.sounds:  # a thud that belongs to something seen
        if not any(e.about == "sound" and abs(e.t - r.t) < 0.3 for e in s.events):
            unsure += [(kind, r.t, r.end + TRACE_S) for kind in NOISES]
    _lines(s, in_view, unsure)
    for m in s.music:
        _tune(m, sure, unsure)
    return sure, unsure


def _lines(s, in_view, unsure):
    lines = [(x.t, x.t + x.words[-1][2], x.who) for x in s.speech if x.words]
    for a, z, who in (x for x in lines if x[2] != "loopy"):
        unsure.append(("speech", a, z + TRACE_S))
        if not in_view(who, np.arange(a, z, 0.2)).any():
            unsure.append(("voice_offscreen", a, z + TRACE_S))
        unsure += [("overlap", max(a, b), min(z, y) + TRACE_S) for b, y, other in lines if other != who and min(z, y) > max(a, b)]


def _tune(m, sure, unsure):
    if m.asset.startswith("rhythm"):
        unsure += [(kind, m.t, m.end + TRACE_S) for kind in (*NOISES, "clap")]
        return
    unsure += [("music", m.t, m.end + TRACE_S), ("music_stop", m.end, m.end + FRESH_S + TRACE_S)]
    if m.t < 0:  # the first looks hold too little sound to tell that it was already on
        unsure.append(("music_start", 0, TRACE_S))
    edges = [m.t, *(x for pause in m.pauses for x in pause), m.end]
    sure += [("music", a + FRESH_S, z) for a, z in zip(edges[::2], edges[1::2], strict=True) if z > a + FRESH_S]


def happening(heard, newest, sure, unsure):
    """(looks, NAMES): 1 under way, 0 not, -1 nobody could say. ``heard`` is how far the room has been heard by each look, and
    ``newest`` when the last picture was taken."""
    out = np.zeros((len(heard), len(NAMES)), np.int8)
    for value, rows in ((-1, unsure), (1, sure)):
        for kind, a, z in rows:
            at = newest if kind in SEEN else heard
            out[(at >= a) & (at <= z), NAMES.index(kind)] = value
    return out


def quiet(now):
    """Nothing new: at most a song that plays on."""
    return (np.delete(now, MUSIC, 1) == 0).all(1)


@lru_cache(maxsize=1)
def _catalog():
    from .situation import load_catalog

    return load_catalog()


def of_its_split(s):
    """A scene written before the catalogue was corrected may hold sounds or people that are now kept for a later exam."""
    from .situation import assets

    strays = sorted(name for name, split in assets(s, _catalog()).items() if split != s.split)
    if strays:
        raise ValueError(f"{s.id} is a {s.split} scene with things of another split, so play it again: {', '.join(strays)}")
    return s


def told(path, looked=None, newest=None):
    """What was happening at the looks of an episode, or at other times, with the sure ``spans`` and since when its scene is its own."""
    from .stage import Stage

    with np.load(path) as f:
        s, poses, reads, pictures = of_its_split(situation(json.loads(str(f["situation"])))), f["poses"], f["reads"], f["pictures"]
    stage, known = Stage(s), {}

    def in_view(who, times):
        for t in times.tolist():
            if t not in known:
                known[t] = {r.id for r in stage.truth(t, poses) if r.visible > 0.4}
        return np.array([who in known[t] for t in times.tolist()], bool)

    sure, unsure = spans(s, in_view)
    looked, newest = (reads[:, 0], pictures[:, -1]) if looked is None else (looked, newest)
    return happening(looked - MIC_LAG_S, newest, sure, unsure), sure, 0.0 if s.id.endswith("-0") else s.diverge


def survey(root, split, workers=1):
    """The files, every look and what was happening then, and every event with the instant it could be told.

    Branches share their looks until they part. ``again`` marks the copies, and events before that are listed once.
    """
    files = sorted((Path(root) / split).glob("*.npz"))
    if not files:
        raise ValueError(f"no {split} episodes in {root}")
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(told, files, chunksize=4))
    count, at = [len(now) for now, *_ in rows], []
    for f in files:
        with np.load(f) as d:
            at.append(d["reads"][:, 0])
    openings = {name: i for i, name in enumerate(dict.fromkeys(f.stem.rsplit("-", 1)[0] for f in files))}
    scene = np.array([openings[f.stem.rsplit("-", 1)[0]] for f in files])
    table = dict(episode=np.repeat(np.arange(len(files)), count), look=np.concatenate([np.arange(n) for n in count]), scene=np.repeat(scene, count),
                 now=np.concatenate([r[0] for r in rows]), at=np.concatenate(at), again=np.concatenate([t < r[2] for t, r in zip(at, rows, strict=True)]))
    events = [(i, NAMES.index(kind), known) for i, (_, sure, parted) in enumerate(rows) for kind, known, _ in sure if known >= parted and kind != "music"]
    return files, table, np.array(events, float).reshape(-1, 3)


def index(root, split, workers=1):
    return survey(root, split, workers)[:2]


def subset(table, rows):
    return {k: v[rows] for k, v in table.items()}


def balance(now):
    """Sampling weights: rare events come up often, though never so often that a few scenes are memorised."""
    count = (now == 1).sum(0)
    each = np.where(count > 0, 1 / np.sqrt(np.maximum(count, 1)), 0)
    w = ((now == 1) * each).max(1)
    calm = w == 0
    if not calm.all():
        w = np.minimum(w, COMMONEST * w[~calm].mean())
        w[~calm] *= (1 - QUIET_SHARE) / w[~calm].sum()
    w[calm] = QUIET_SHARE / max(calm.sum(), 1)
    return w / w.sum()


def apart(scene, share=0.1, seed=0):
    """Rows of the train families nobody learns from."""
    names = np.random.default_rng(seed).permutation(np.unique(scene))
    return np.isin(scene, names[: max(1, round(share * len(names)))])


# One look -----------------------------------------------------------------------------------------


class Camera:
    """The head camera and the two sound tracks of one scene, as a reader gets them."""

    def __init__(self, s, sounds):
        from .soundscape import render
        from .stage import Stage

        self.stage, self.audio = Stage(s), render(s, sounds)

    def moment(self, seen, pictures, heads, direction="", said="") -> Moment:
        """What has arrived by ``seen``: these pictures, where the head was, and all sound older than the microphone's delay."""
        end = max(0, int((seen - MIC_LAG_S) * RATE))
        return Moment(np.stack(pictures), self.audio.room[:end], self.audio.own[:end], heads, direction, said)


@lru_cache(maxsize=2)
def _opened(path):
    with np.load(path) as f:
        d = {k: f[k] for k in ("reads", "pictures", "poses")}
        s = situation(json.loads(str(f["situation"])))
    return d, s, Camera(s, _sounds())


@lru_cache(maxsize=1)
def _sounds():
    from .soundscape import Library

    return Library()


def moment(path, look) -> Moment:
    """What a reader may see and hear at this look of an episode, and where the head was as far as the robot could tell."""
    from .perceived import perceived
    from .stage import dice, pose_at

    d, s, camera = _opened(str(path))
    seen, times, rng = float(d["reads"][look, 0]), d["pictures"][look].tolist(), dice(s.id, int(look))
    late, gain = rng.normal(0, LATE_S), 1 + rng.normal(0, GAIN)
    heads = [pose_at(d["poses"], max(0.0, t + late))[:3] * (gain, 1, 1) for t in times]
    return camera.moment(seen, [camera.stage.picture(t, d["poses"]) for t in times], heads, *spoken(perceived(s, seen, d["poses"][: int(seen * HZ) + 1])))


class Looks:
    """A torch dataset over chosen looks. Encoding happens in the workers, so the GPU never waits for it."""

    def __init__(self, files, table):
        self.files, self.table, self.processor = files, table, processor()

    def __len__(self):
        return len(self.table["look"])

    def __getitem__(self, i):
        return i, moment(self.files[self.table["episode"][i]], self.table["look"][i])

    def collate(self, items):
        return np.array([i for i, _ in items]), encode(self.processor, [m for _, m in items])


class Fed:
    """The same for looks whose pictures and sounds ``feed`` has already encoded."""

    def __init__(self, root, split):
        with np.load(root / f"{split}.npz") as f:
            d = {k: f[k] for k in f.files}
        self.ids, self.events, self.table = d.pop("ids"), d.pop("events"), d
        self.given = np.load(root / f"{split}-given.npy", mmap_mode="r")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return i

    def collate(self, rows):
        import torch

        n = int((self.ids[rows] >= 0).sum(1).max())
        n += -n % 32  # few lengths, so that little is compiled
        return np.array(rows), (torch.from_numpy(self.given[rows, :n].astype(np.float32)), torch.from_numpy(self.ids[rows, :n]))


def loader(looks, size, workers, order=None):
    from torch.utils.data import DataLoader

    return DataLoader(looks, batch_size=size, sampler=order, num_workers=workers, collate_fn=looks.collate, prefetch_factor=4, multiprocessing_context="fork")


# Learning and judging -----------------------------------------------------------------------------


def objective(scores, now):
    """Every kind at once. Where nobody could say, nothing is learned."""
    from torch.nn import functional as F

    return (F.binary_cross_entropy_with_logits(scores, now.clamp_min(0).float(), reduction="none") * (now >= 0)).sum(-1).mean()


def apply(net, h):
    import torch

    z = torch.tanh(net["squeeze"](h))
    return net["now"](z), z


def settle(net, scores, now):
    """Scale and shift each kind so that seven in ten means seven in ten, folded into the last layer. Pulled toward no change."""
    import torch

    z, y = torch.from_numpy(scores).double(), torch.from_numpy(now)
    a, b = torch.ones(z.shape[1], dtype=torch.double, requires_grad=True), torch.zeros(z.shape[1], dtype=torch.double, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        value = objective(z * a + b, y) + 1e-3 * ((a - 1) ** 2).sum() + 1e-5 * (b**2).sum()
        value.backward()
        return value

    opt.step(closure)
    last = net["now"]
    with torch.no_grad():
        a, b = a.to(last.weight), b.to(last.weight)
        last.weight.mul_(a[:, None])
        last.bias.mul_(a).add_(b)


def learn(states, table, steps=3000, seed=0):
    """Fresh heads on stored states. Stopped on train families held out, calibrated on them, and returned with what they named there."""
    import torch

    torch.manual_seed(seed)
    out = table["held"]
    mine, held = subset(table, ~out), subset(table, out)
    x, z, now = (torch.from_numpy(v).cuda() for v in (states[~out], states[out], mine["now"]))
    net, chance, rng = heads(states.shape[1]).cuda(), balance(mine["now"]), np.random.default_rng(seed)
    opt, best, kept = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05), -1.0, None
    for step in range(1, steps + 1):
        i = rng.choice(len(chance), 512, p=chance)
        value = objective(apply(net, torch.nn.functional.dropout(x[i].float(), 0.1))[0], now[i])
        opt.zero_grad()
        value.backward()
        opt.step()
        if step % max(1, steps // 20) == 0:
            with torch.no_grad():
                scores = apply(net, z.float())[0].cpu().numpy()
            if (found := macro(scores, held)) > best:
                best, kept, last = found, {k: v.clone() for k, v in net.state_dict().items()}, scores
    net.load_state_dict(kept)
    settle(net, last, held["now"])
    return net, best


def bar(p, now, alarms=ALARMS):
    """The chance above which a kind is named, so that this share of the looks with nothing new gets a name."""
    return float(np.quantile(loudest(p, now)[quiet(now)], 1 - alarms))


def loudest(p, now):
    """The highest chance given to anything that is not happening."""
    return np.where(now == 0, p, 0).max(1)


def named(p, now, least):
    """(looks, NAMES): said out loud, with nothing that is not happening rated higher."""
    return (p >= least) & (p >= loudest(p, now)[:, None])


def crossed(p, table, alarms=ALARMS, pick=None):
    """``named`` and the false alarms, each half of the openings judged with the bar of the other half."""
    now, least = table["now"], bars(p, table, alarms, pick)
    return named(p, now, least[:, None]), loudest(p, now) >= least


def bars(p, table, alarms=ALARMS, pick=None):
    """The bar at each look, set on the half of the openings it is not in."""
    now, half = table["now"], table["scene"] % 2
    count = np.ones(len(now), int) if pick is None else pick[table["scene"]].astype(int)
    halves = [np.repeat(np.arange(len(now)), count * (half == side)) for side in (0, 1)]
    return np.array([bar(p[rows], now[rows], alarms) for rows in halves])[1 - half]


def false_a_minute(p, table, least):
    """False names over whole scenes, busy moments included, which is what it would be like in Play. One that goes on counts once."""
    over, same = p >= np.broadcast_to(least, len(p))[:, None], np.diff(table["episode"]) == 0
    begins = over & ~np.concatenate([np.zeros_like(over[:1]), over[:-1] & same[:, None]])
    return float((begins & (table["now"] == 0)).sum() / (np.diff(table["at"])[same].sum() / 60))


def shares(said, false, now, weight):
    """Share of the looks showing each kind at which it was named, and share of quiet looks with a false alarm."""
    here, calm = (now == 1) * weight[:, None], quiet(now) * weight
    with np.errstate(invalid="ignore"):
        return (said * here).sum(0) / here.sum(0), float((false * calm).sum() / calm.sum())


def macro(p, table, least=10):
    """What is named on average over the kinds that were seen often enough, when all readers raise equally many false alarms."""
    said, false = crossed(p, table)
    share, _ = shares(said, false, table["now"], np.ones(len(said)))
    return float(np.mean(share[(table["now"] == 1).sum(0) >= least]))


def delays(said, table, events):
    """Seconds from when each event could be told to the look that first named it, inf if none did while it was news."""
    out = np.full(len(events), np.inf)
    for n, (episode, kind, known) in enumerate(events):
        rows = np.flatnonzero((table["episode"] == episode) & (table["at"] >= known) & (table["at"] <= known + 2 * FRESH_S))
        hit = rows[said[rows, int(kind)]]
        out[n] = table["at"][hit[0]] - known if len(hit) else np.inf
    return out


def off_by(p, now, bins=10):
    """Mean distance between the chance of the likeliest kind and how often it was right."""
    top = np.where(now >= 0, p, 0)
    best = top.argmax(1)
    rows = np.arange(len(now))
    true, p = now[rows, best] == 1, top[rows, best]
    at = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[at == i].mean() - true[at == i].mean()) * (at == i).mean() for i in range(bins) if (at == i).any()))


def verdict(p, table, events, alarms=ALARMS, least=10):
    """Plain numbers for each kind. ``macro`` weighs a rare event as much as a common one, and ``a_minute`` counts false names."""
    (said, false), sure = crossed(p, table, alarms), quiet(table["now"]) | (table["now"] == 1).any(1)
    share, alarm = shares(said, false, table["now"], np.ones(len(false)))
    late, count = delays(said, table, events), (table["now"] == 1).sum(0)
    kinds = {}
    for k, name in enumerate(NAMES):
        mine = late[events[:, 1] == k]
        caught = mine[np.isfinite(mine)]
        kinds[name] = dict(looks=int(count[k]), named=round(float(share[k]), 3) if count[k] else None, events=len(mine),
                           caught=round(len(caught) / len(mine), 3) if len(mine) else None, after_s=round(float(np.median(caught)), 2) if len(caught) else None)
    return dict(macro=round(float(np.mean(share[count >= least])), 4), false_alarm=round(alarm, 4), a_minute=round(false_a_minute(p, table, bars(p, table, alarms)), 2),
                off_by=round(off_by(p[sure], table["now"][sure]), 4), kinds=kinds)


def ranges(ps, table, alarms=ALARMS, least=10, times=400, seed=0):
    """{name: (macro, kinds)} over scenes drawn again and again, the same scenes for every reader, so that differences can be taken row by row."""
    rng, scenes, now = np.random.default_rng(seed), int(table["scene"].max()) + 1, table["now"]
    solid, out = (now == 1).sum(0) >= least, {name: [] for name in ps}
    for _ in range(times):
        pick = np.bincount(rng.integers(0, scenes, scenes), minlength=scenes)
        for name, p in ps.items():
            said, false = crossed(p, table, alarms, pick)
            share, _ = shares(said, false, now, pick[table["scene"]].astype(float))
            out[name].append([np.nanmean(share[solid]), *share])
    return {name: np.array(rows) for name, rows in out.items()}


# Steps --------------------------------------------------------------------------------------------


def chosen(a, split):
    """The looks to use, every opening once. Of the train ones a tenth of the openings is ``held``: those are drawn as they
    come, because chances are calibrated on them. Of the others the rare kinds come first. Of dev every look, so that false names can be counted by the minute."""
    files, table, events = survey(a.episodes, split, a.workers)
    table = subset(table, ~table["again"])
    table["held"], rng = apart(table["scene"]), np.random.default_rng(0)
    if split == "dev":
        return files, table, events
    mine, held = np.flatnonzero(~table["held"]), np.flatnonzero(table["held"])
    mine = rng.choice(mine, min(a.most, len(mine)), replace=False, p=balance(table["now"][mine]))
    return files, subset(table, np.sort(np.concatenate([mine, rng.permutation(held)[:HELD]]))), events


def quick(layers):
    """Compiled, the picture layers take half the time, and they are most of it."""
    for layer in layers:
        layer.compile()


def open_reader(a):
    reader = Reader(tuned=a.tuned)
    quick(reader.model.vision_tower.encoder.layers)
    return reader


def feed(a):
    import torch

    reader = open_reader(a)
    a.out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev"):
        files, table, events = chosen(a, split)
        ids = np.full((len(table["look"]), LONGEST), -1, np.int32)
        given = np.lib.format.open_memmap(a.out / f"{split}-given.npy", "w+", np.float16, (*ids.shape, reader.model.config.text_config.hidden_size))
        with torch.inference_mode():
            for i, batch in loader(Looks(files, table), 32, a.workers):
                x, kinds = reader.given(batch)
                given[i, : x.shape[1]], ids[i, : x.shape[1]] = x.float().half().cpu().numpy(), kinds.cpu().numpy()
        np.savez(a.out / f"{split}.npz", ids=ids, events=events, **table)
        print(split, len(ids), "looks", flush=True)


def looks_of(a, split):
    """(looks, table, events) from a folder of ``feed`` or from episodes."""
    if (a.episodes / f"{split}-given.npy").exists():
        fed = Fed(a.episodes, split)
        return fed, fed.table, fed.events
    files, table, events = chosen(a, split)
    return Looks(files, table), table, events


def answers(reader, net, looks, rows, a):
    """The scores at these rows."""
    import torch

    out = np.zeros((len(looks), len(NAMES)), np.float32)
    with torch.inference_mode():
        for i, batch in loader(looks, 32, a.workers, rows.tolist()):
            out[i] = apply(net, reader(batch))[0].float().cpu().numpy()
    return out[rows]


def finish(out, net, scores, table, events, **more):
    """Keep the heads, the chances on dev and what they are worth."""
    from safetensors.torch import save_file

    save_file({k: v.contiguous().cpu() for k, v in net.state_dict().items()}, out / "heads.safetensors")
    p = 1 / (1 + np.exp(-scores))
    np.savez_compressed(out / "dev.npz", p=p.astype(np.float32), **table, events=events)
    r = dict(verdict(p, table, events), **more)
    (out / "dev.json").write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k != "kinds"}), flush=True)


@dataclass(frozen=True)
class Course:
    learn: str  # which weights
    lr: float
    heads_lr: float
    steps: int
    size: int
    join: int  # batches joined into one step
    checks: int


LANGUAGE = r"language_model\.(layers|ple|norm)"
FIRST = Course(LANGUAGE, 6e-5, 1e-3, 2400, 32, 1, 8)
SECOND = Course(LANGUAGE + r"|vision_tower\.encoder|embed_", 2e-5, 2e-4, 1500, 8, 2, 5)


def fit(a):
    import torch
    from safetensors.torch import load_file, save_file
    from torch.utils.data import WeightedRandomSampler

    torch.manual_seed(a.seed)
    looks, table, _ = looks_of(a, "train")
    course = FIRST if isinstance(looks, Fed) else SECOND
    held, mine, now = np.flatnonzero(table["held"]), np.flatnonzero(~table["held"]), torch.from_numpy(table["now"])
    exam, chance = subset(table, held), np.zeros(len(looks))
    chance[mine] = balance(table["now"][mine])
    reader, net = Reader(tuned=a.start and a.start / "tuned", learn=course.learn), heads().cuda()
    if a.start:
        net.load_state_dict(load_file(a.start / "heads.safetensors"))
    quick([*reader.model.vision_tower.encoder.layers, *reader.model.language_model.layers])
    learning = reader.learning()
    opt = torch.optim.AdamW([dict(params=learning.values(), lr=course.lr), dict(params=net.parameters(), lr=course.heads_lr)], weight_decay=0.01)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda n: min(1, (n + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, n / course.steps)))))
    draw = WeightedRandomSampler(chance, course.steps * course.join * course.size, generator=torch.Generator().manual_seed(a.seed))
    (a.out / "tuned").mkdir(parents=True, exist_ok=True)
    best, began, seen = -1.0, time.time(), []
    for n, (i, batch) in enumerate(loader(looks, course.size, a.workers, draw), 1):
        value = objective(apply(net, reader(batch))[0], now[i].cuda()) / course.join
        value.backward()
        seen.append(float(value.detach()) * course.join)
        if n % course.join:
            continue
        torch.nn.utils.clip_grad_norm_(learning.values(), 1.0)
        opt.step()
        plan.step()
        opt.zero_grad(set_to_none=True)
        step = n // course.join
        if step % (course.steps // course.checks) == 0:
            scores = answers(reader, net, looks, held, a)
            found = macro(scores, exam)
            print(json.dumps(dict(step=step, minutes=round((time.time() - began) / 60, 1), loss=round(float(np.mean(seen)), 3), held_named=round(found, 4))), flush=True)
            seen = []
            if found > best:
                best, last, kept = found, scores, {k: v.detach().clone() for k, v in net.state_dict().items()}
                save_file({k: p.detach().to(torch.bfloat16).cpu().contiguous() for k, p in learning.items()}, a.out / "tuned/weights.safetensors")
    net.load_state_dict(kept)
    settle(net, last, exam["now"])
    looks, table, events = looks_of(a, "dev")
    finish(a.out, net, answers(Reader(tuned=a.out / "tuned"), net, looks, np.arange(len(looks)), a), table, events, held_named=round(best, 4), settings=str(course))


def read(a):
    import torch

    reader = open_reader(a)
    a.out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev"):
        looks, table, events = looks_of(a, split)
        states = np.zeros((len(looks), WIDTH), np.float16)
        with torch.inference_mode():
            for i, batch in loader(looks, 32, a.workers):
                states[i] = reader(batch).half().cpu().numpy()
        np.savez(a.out / f"{split}-states.npz", states=states, events=events, **table)
        print(split, len(states), "looks", flush=True)


def probe(a):
    """The same small heads on stored states, for a reader that is not tuned here."""
    import torch

    train, dev = ({k: v for k, v in np.load(a.episodes / f"{split}-states.npz").items()} for split in ("train", "dev"))
    states, _ = train.pop("states"), train.pop("events")
    net, found = learn(states, train, seed=a.seed)
    states, events = dev.pop("states"), dev.pop("events")
    with torch.no_grad():
        scores = apply(net, torch.from_numpy(states).float().cuda())[0].cpu().numpy()
    finish(a.episodes, net, scores, dev, events, held_named=round(found, 4))


def judge(a):
    """One table for readers that saw the same looks."""
    ps, table = {}, None
    for out in (a.episodes, a.out, *a.others):
        with np.load(out / "dev.npz") as f:
            ps[out.name], events, its = f["p"], f["events"], {k: f[k] for k in ("episode", "look", "scene", "now", "at")}
        if table and not all(np.array_equal(table[k], its[k]) for k in its):
            raise ValueError(f"{out} was judged on other looks than {a.episodes}")
        table = its
    spread, first = ranges(ps, table), a.episodes.name
    for name, p in ps.items():
        v, r = verdict(p, table, events), spread[name][:, 0]
        (low, high), (less, more) = (np.quantile(x, (0.025, 0.975)) for x in (r, r - spread[first][:, 0]))
        print(f"{name:20s} names {v['macro']:.3f} [{low:.3f}, {high:.3f}]  against {first} [{less:+.3f}, {more:+.3f}]  false alarms {v['false_alarm']:.3f}, {v['a_minute']:.1f} a minute  off by {v['off_by']:.3f}")


def small(a):
    import torch
    from safetensors.torch import load_file

    a.tuned = a.out / "tuned"
    reader, net = open_reader(a), heads().cuda()
    net.load_state_dict(load_file(a.out / "heads.safetensors"))
    for split in ("train", "dev"):
        files, table = index(a.episodes, split, a.workers)
        out = np.zeros((len(table["look"]), SLOW), np.float16)
        with torch.inference_mode():
            for i, batch in loader(Looks(files, table), 32, a.workers):
                out[i] = apply(net, reader(batch))[1].half().cpu().numpy()
        (a.out / "slow" / split).mkdir(parents=True, exist_ok=True)
        for n, f in enumerate(files):
            np.save(a.out / "slow" / split / f.stem, out[table["episode"] == n])


def pack(a):
    """The stock weights with the tuned ones in their place, the heads and the names."""
    import shutil

    from safetensors.torch import load_file, save_file

    a.out.mkdir(parents=True, exist_ok=True)
    weights, tuned = load_file(stock() / "model.safetensors"), load_file(a.episodes / "tuned/weights.safetensors")
    where = {k.removeprefix("model."): k for k in weights}
    if strange := set(tuned) - set(where):
        raise ValueError(f"{a.episodes} holds weights the stock model does not have: {sorted(strange)[:3]}")
    save_file(weights | {where[k]: v for k, v in tuned.items()}, a.out / "model.safetensors", metadata=dict(format="pt"))
    np.savez(a.out / "heads.npz", **{k: v.numpy() for k, v in load_file(a.episodes / "heads.safetensors").items()})
    for name in ("config.json", "tokenizer.json"):
        shutil.copyfile(stock() / name, a.out / name)
    (a.out / "reader.json").write_text(json.dumps(dict(names=NAMES, base=NAME, revision=REVISION, tuned=a.episodes.name)))


def attach(reads, small, ticks):
    """(ticks, SLOW + 2): the newest reading that has landed by each decision, its age in seconds and a flag."""
    out = np.zeros((ticks, SLOW + 2), np.float32)
    now = TICK_S * np.arange(1, ticks + 1)
    landed = np.searchsorted(reads[:, 1], now + 1e-6, "right") - 1
    have = landed >= 0
    out[have, :SLOW] = small[landed[have]]
    out[have, SLOW] = now[have] - reads[landed[have], 0]
    out[have, SLOW + 1] = 1
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = dict(feed=feed, fit=fit, read=read, probe=probe, judge=judge, small=small, pack=pack)
    p.add_argument("mode", choices=steps)
    p.add_argument("episodes", type=Path, metavar="FROM")
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("others", type=Path, nargs="*")
    p.add_argument("--tuned", type=Path, help="folder of tuned weights to read with")
    p.add_argument("--start", type=Path, help="what an earlier fit left, to go on from")
    p.add_argument("--most", type=int, default=100000, help="train looks to learn from, rare kinds first")
    p.add_argument("--workers", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    steps[a.mode](a)


if __name__ == "__main__":
    main()
