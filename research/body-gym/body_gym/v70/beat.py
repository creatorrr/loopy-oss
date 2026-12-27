"""Causal beat tracker: a Bayesian filter over tempo, phase and feel, plus the possibility of no beat at all.

It reads ``hearing`` rows and predicts beats before they are heard, so motion can be sent early enough
to land on them. A small net beside it hears when a song stops, builds up and drops, and another looks back for a beat
that explains the last seconds better.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from loopy.sound import beat as live
from loopy.sound.beat import (
    CAP,
    COLUMNS,
    DELAY,
    FAR,
    IDLE,
    LEVELS,
    MISS,
    NEAR,
    POWER,
    STEP,
    _against,
    cell,
    folded,
    relatives,
    signals,
)

from .contract import HZ, RATE, SPLITS
from .hearing import BANDS, COL, FEATURES, TICK, WEIGHTS, Hearing, features

# One table for each feel, the net that follows the song and the one that looks back. It is Play's own file, made for the ear in ``WEIGHTS``.
DECODER = Path(live.__file__).parents[3] / "assets/sound/beat.npz"


class BeatTracker(live.BeatTracker):
    def __init__(self, weights: Path = DECODER):
        super().__init__(weights)



# Lessons, fitting and evaluation. The tracker itself is ``loopy.sound.beat``, which Play runs too ---

SECONDS = 40
TARGETS = ("beat", "down", "music", "speech")
VOICED = {"Chatter", "Screaming", "Yell", "Laughter", "Whispering", "Cheering", "Crying_and_sobbing"}  # neither speech nor not


def _held(x, n):
    """The maximum of the last ``n`` ticks."""
    return np.lib.stride_tricks.sliding_window_view(np.pad(x, (n - 1, 0)), n).max(1)


def _paced(song, faster):
    """The same song at another speed, as from a record that turns too fast or too slowly."""
    x = np.interp(np.arange(0, len(song.pcm) - 1, faster), np.arange(len(song.pcm)), song.pcm)
    return replace(song, pcm=x, beats=song.beats / faster, downbeats=song.downbeats / faster)


def lesson(seed, split, library, kind=None):
    """One room with music, talk, noises and Loopy's own voice, and the truth for every 10 ms.

    Returns audio, targets, loss weights, beat times, and (start, end) of each song.
    """
    from . import music, soundscape
    from .soundscape import Placed

    r = np.random.default_rng([seed, SPLITS.index(split)])
    kind = kind or str(r.choice(["music", "talk", "noise"], p=[0.64, 0.18, 0.18]))
    sources, tags, beats, downs, songs = [], [], [], [], []

    def voice(loopy):
        lines = [v for v in library.lines if v["split"] == split and (v["who"] == "loopy") == loopy]
        return library.load(lines[r.integers(len(lines))]["asset"])

    def spot(near, far):
        return dict(bearing=float(r.uniform(-120, 120)), distance=float(r.uniform(near, far)))

    t = float(r.choice([0, r.uniform(0, 6)]))
    trusted = [k for k, v in library.songs.items() if v["split"] == split and "known" in v]
    while kind == "music" and t < SECONDS - 8:
        row = dict(known=True, either=False)
        if trusted and r.random() < 0.55:
            name = trusted[r.integers(len(trusted))]
            row, song = library.songs[name], _paced(library.song("song/" + name), float(np.exp(r.normal(0, 0.12))))
        else:
            pool = music.names(split, 1500 if split == "train" else 150)
            song = music.compose(pool[r.integers(len(pool))], SECONDS)
        x = 0.09 * song.pcm / np.sqrt(np.mean(song.pcm**2) + 1e-9)
        skip = float(r.uniform(0, max(0, len(x) / RATE - 15))) if r.random() < 0.5 else 0.0
        end = SECONDS if r.random() < 0.6 else float(r.uniform(t + 8, SECONDS))
        end = min(end, t + len(x) / RATE - skip)
        x, small = x[int(skip * RATE) : int((skip + end - t) * RATE) + RATE], r.random() < 0.7  # in a real room most music comes out of a small box
        sources.append(Placed(t, soundscape.loudspeaker(x, r) if small else x, gain_db=float(r.uniform(-12, 10) if small else r.uniform(-16, 3)), end=end, **spot(0.7, 3)))
        tags.append("song")
        here = song.beats[(song.beats >= skip) & (song.beats < skip + end - t)] - skip + t
        beats += list(here)
        downs += [d - skip + t for d in song.downbeats if skip <= d < skip + end - t]
        maybe = (here[1:] + here[:-1]) / 2 if row["either"] else []
        songs.append((t, end, len(song.downbeats) > 0, row["known"], maybe))
        t = end + float(r.uniform(0.3, 5))

    t, screen = float(r.uniform(0, 3)), r.random() < 0.35  # they may be on a television or a telephone, and that is no music
    for _ in range(99 if kind == "talk" else int(r.integers(1, 5)) if r.random() < 0.4 else 0):
        t = t if kind == "talk" else float(r.uniform(0, 36))
        if t > SECONDS - 1:
            break
        x = soundscape.loudspeaker(voice(False), r) if screen else voice(False)
        sources.append(Placed(t, x, gain_db=float(r.uniform(-6, 3)), speech=True, **spot(0.5, 3)))
        tags.append("speech")
        t += len(x) / RATE + float(r.exponential(0.8)) * (r.random() < 0.85)

    families = [f for f in soundscape.FAMILIES if library.find(split, family=f)]
    for _ in range(r.poisson(7 if kind == "noise" else 1.5)):
        clips = library.find(split, family=families[r.integers(len(families))])
        clip = clips[r.integers(len(clips))]
        x, t, gap = library.load("fsd/" + clip["id"])[: 6 * RATE], float(r.uniform(0, 38)), float(r.uniform(0.25, 3))
        where, gain = spot(0.7, 2), float(r.uniform(-14, 4))
        for i in range(int(r.integers(2, 7)) if r.random() < 0.35 else 1):
            if t + i * gap < SECONDS - 0.2:
                sources.append(Placed(t + i * gap, x, gain_db=gain, **where))
                tags.append("unsure" if clip["kind"] in VOICED else dict(music="tune", speech="speech").get(clip["family"], "sound"))

    own, t = [], float(r.uniform(0, 20))
    for _ in range(int(r.integers(1, 5)) if r.random() < 0.35 else 0):
        x = voice(True)
        own.append(Placed(t, x * 1.4))
        t += len(x) / RATE + float(r.uniform(0.5, 6))
        if t > 36:
            break
    audio = soundscape.mix(sources, SECONDS, room=f"{split}-{r.integers(40)}", seed=seed, own=own, array=r.random() < 0.6)

    level = {tag: _held(np.max(audio.levels[[t == tag for t in tags]], 0, initial=0), 12) for tag in ("song", "tune", "speech", "unsure")}
    tuneful, talk = np.maximum(level["song"], level["tune"]), level["speech"]
    n = 2 * len(talk)
    y, w = np.zeros((n, 4), np.float32), np.ones((n, 4), np.float32)

    def at(t):
        return int(round((t + DELAY) / STEP)) - 1

    for times, c in ((beats, 0), (downs, 1)):
        for t in times:
            for j, v in ((-1, 0.4), (0, 1.0), (1, 0.4)):
                if 0 <= at(t) + j < n:
                    y[at(t) + j, c] = max(y[at(t) + j, c], v)
    y[:, 2], y[:, 3] = np.repeat(tuneful > 0.0016, 2), np.repeat(talk > 0.002, 2)
    # No verdict where the truth is unclear: barely audible, shouts and laughter, pauses inside a song.
    w[np.repeat((np.maximum(level["unsure"], tuneful) > 0.0005) & (tuneful < 0.0016), 2), 2] = 0
    w[np.repeat((np.maximum(level["unsure"], talk) > 0.0005) & (talk < 0.004), 2), 3] = 0
    inside = np.zeros(n, bool)
    for start, end, barred, known, maybe in songs:
        span = slice(int(start / STEP), int(end / STEP))
        inside[span] = True
        w[span, 1] *= barred
        w[span, 0] *= known
        for t in maybe:
            w[max(0, at(t) - 2) : at(t) + 3, 0] = 0
    w[inside & np.repeat(_held(level["song"], 40) < 0.001, 2), :2] = 0
    w[~inside & np.repeat(level["tune"] > 0.001, 2), :2] = 0
    return audio, y, w, np.sort(beats), [s[:2] for s in songs]


def _spectra(audio):
    """What the ear reads during the lesson, one row per 10 ms."""
    ear = Hearing(None)
    rows = []
    for i in range(0, len(audio.room), TICK):
        rows += [ear.ear_input(outside, rise) for _, _, outside, rise in ear.spectra(np.stack([audio.room[i : i + TICK], audio.own[i : i + TICK]]).astype(float))]
        ear.tick += 1
    return np.array(rows, np.float16)


def _lesson_arrays(seed, split, library):
    audio, y, w, *_ = lesson(seed, split, library)
    return _spectra(audio), y.astype(np.float16), w.astype(np.float16)


def _net(gru, out, mean, scale):
    """The arrays that ``hearing._Ear`` reads."""
    names = dict(wi=gru.weight_ih_l0, wh=gru.weight_hh_l0, bi=gru.bias_ih_l0, bh=gru.bias_hh_l0, wo=out.weight, bo=out.bias, mean=mean, scale=scale)
    return {k: v.detach().numpy().astype(np.float32) for k, v in names.items()}


def fit(args, library):
    """Train the ear, on a GPU if there is one. Its decoder has to be made again afterwards."""
    import time

    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits as bce

    with ProcessPoolExecutor(args.workers) as pool:
        data, dev = ([torch.from_numpy(np.stack(part)) for part in zip(*pool.map(partial(_lesson_arrays, split=split, library=library), range(n), chunksize=4), strict=True)]
                     for split, n in (("train", args.lessons), ("dev", 96)))
    sample = data[0][::7].reshape(-1, 2 * BANDS).float()
    mean, scale = sample.mean(0), 1 / (sample.std(0) + 1e-3)
    torch.set_num_threads(args.workers)
    torch.manual_seed(0)
    on = "cuda" if torch.cuda.is_available() else "cpu"
    gru, out = torch.nn.GRU(2 * BANDS, args.hidden, batch_first=True).to(on), torch.nn.Linear(args.hidden, len(TARGETS)).to(on)
    params = [*gru.parameters(), *out.parameters()]
    optimizer, rng = torch.optim.AdamW(params, 3e-3, weight_decay=1e-3), np.random.default_rng(0)
    rarity, share, dev = torch.tensor([6.0, 10.0, 1.0, 1.0], device=on), torch.tensor([1.0, 0.5, 0.35, 0.35], device=on), [d.float().to(on) for d in dev]

    def loss(x, y, w):
        return bce(out(gru((x - mean.to(on)) * scale.to(on))[0]), y, reduction="none", pos_weight=rarity) * w * share

    begin, step, batch = time.time(), 0, 240
    while (done := (time.time() - begin) / 60 / args.minutes) < 1:
        i, j = rng.integers(0, len(data[0]), batch), rng.integers(0, data[0].shape[1] - 1200, batch)
        x, y, w = (torch.stack([d[a, b : b + 1200] for a, b in zip(i, j, strict=True)]).to(on).float() for d in data)
        # Random tone and level, so the ear learns rhythm rather than one microphone or one mix.
        tone = [np.interp(np.arange(BANDS), [0, 7, 15, 23, 31], rng.normal(0, 5, 5)) + rng.normal(0, 3) for _ in i]
        x[..., :BANDS] = (x[..., :BANDS] + torch.tensor(np.array(tone), dtype=torch.float32, device=on)[:, None]).clamp(min=-65)
        for row in x[: batch // 2]:  # and half of them with some bands missing
            low = int(rng.integers(0, BANDS - 4))
            gone = slice(low, low + int(rng.integers(1, 10)))
            row[:, :BANDS][:, gone], row[:, BANDS:][:, gone] = -65, 0
        w[:, :100] = 0
        for group in optimizer.param_groups:
            group["lr"] = 3e-3 * min(1, (step + 1) / 100) * (0.5 + 0.5 * np.cos(np.pi * done)) + 1e-5
        optimizer.zero_grad()
        loss(x, y, w).mean((0, 1)).sum().backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        step += 1
        if step % 1000 == 0:
            with torch.no_grad():
                print(step, "dev loss", dict(zip(TARGETS, loss(*dev).mean((0, 1)).cpu().numpy().round(4).tolist(), strict=True)), flush=True)
    np.savez(args.weights, **_net(gru.cpu(), out.cpu(), mean, scale))


def joined(music, speech):
    """Two ears side by side in one net: speech as the second hears it, all else as the first, and that once more as the second. Learning to know
    music that comes out of a small loudspeaker cost the first a third of the people who talk in a real room, and songs that begin with drums alone."""
    ears, out = [{k: v.astype(np.float64) for k, v in np.load(p).items()} for p in (music, speech)], {}
    sizes = [e["wh"].shape[1] for e in ears]
    whole, edges = sum(sizes), np.cumsum([0, *sizes])
    parts = [np.concatenate([gate * whole + np.arange(edges[i], edges[i + 1]) for gate in range(3)]) for i in range(2)]
    for k, wide in dict(wi=2 * BANDS, wh=whole, bi=None, bh=None).items():
        out[k] = np.zeros((3 * whole, wide) if wide else 3 * whole)
    out.update(mean=np.zeros(2 * BANDS), scale=np.ones(2 * BANDS), wo=np.zeros((2 * len(TARGETS) - 1, whole)), bo=np.zeros(2 * len(TARGETS) - 1))
    for i, (e, rows) in enumerate(zip(ears, parts, strict=True)):
        mine = slice(edges[i], edges[i + 1])
        out["wi"][rows] = e["wi"] * e["scale"]
        out["bi"][rows] = e["bi"] - out["wi"][rows] @ e["mean"]
        out["wh"][rows, mine], out["bh"][rows] = e["wh"], e["bh"]
        said, rows = ([0, 1, 2], [0, 1, 2]) if i == 0 else ([3, 0, 1, 2], [3, 4, 5, 6])  # of ``TARGETS``
        out["wo"][rows, mine], out["bo"][rows] = e["wo"][said], e["bo"][said]
    return {k: v.astype(np.float32) for k, v in out.items()}


def join(args, library):
    np.savez(args.weights, **joined(args.weights, args.speech))


def _alone(song, seconds, seed, room, small=False):
    """One song in one room after three seconds of quiet, as it is or out of a small loudspeaker."""
    from .soundscape import Placed, loudspeaker, mix

    rng = np.random.default_rng(seed)
    x = 0.09 * song.pcm / np.sqrt(np.mean(song.pcm**2) + 1e-9)
    if small:
        x = loudspeaker(x, np.random.default_rng([seed, 1])) * 2
    place = Placed(3.0, x[: int(seconds * RATE)], float(rng.uniform(-90, 90)), float(rng.uniform(0.7, 2.5)), float(rng.uniform(-12, 2)))
    return mix([place], seconds + 9, room=f"{room}-{rng.integers(9)}", seed=seed)


# First guess at the feel of a style: beats left whole, in thirds, swung. All others are in halves.
FEELS = {"reggae": 0, "claps": 0, "solowaltz": 0, "sixeight": 1, "jig": 1, "swing": 2}
FRESH = 2380  # earlier training songs taught the ear, or were kept for choosing settings
JUST = 0.06  # seconds after a change in which either answer will do


def _verdicts(n, at, first, end, sections):
    """(playing, build, drop) at each of ``n`` ticks for a song placed at ``at``, and their loss weights."""
    t, y, w = np.arange(n) / HZ, np.zeros((n, 3), np.float32), np.ones((n, 3), np.float32)

    def during(a, b):
        return (t >= a) & (t < min(b, end))

    start = max(at + first, 0)
    y[during(start, end), 0] = 1
    w[(t >= end) & (t < end + JUST), 0] = 0
    parts = [(at + s, kind) for s, kind in sections if kind not in ("tempo_change", "fade")]
    if not parts:
        w[during(start, end), 1:] = 0
    for (a, kind), (b, _) in zip(parts, [*parts[1:], (end, "")], strict=False):
        if kind == "stop":
            y[during(a, b), 0] = w[during(a, a + JUST), 0] = 0
        elif kind == "build":
            y[during(a, b), 1] = 1
        elif kind == "drop" and a > start + 1:
            y[during(a, a + 0.6), 2] = 1
            w[during(a + 0.6, a + 2), 2] = 0
        elif kind != "break":  # drums may come back here as they do in a drop
            w[during(a - 0.1, a + 2), 2] = 0
    for fade in (at + s for s, kind in sections if kind == "fade"):
        w[t > (fade + end) / 2] = 0
    return y, w


def _study(job, library, weights):
    """A song, a scene or a room as Loopy hears it: rows, verdicts and loss weights for the net, activation counts for the tables."""
    kind, name = job
    near, none = np.zeros((len(LEVELS) + 1, 2 * NEAR + 1 + FAR)), np.zeros(len(LEVELS) + 1)
    beats, style = (), ""
    if kind == "song":
        song = library.song(name)
        about = library.songs.get(name[5:], dict(known=True, either=False))
        seconds, style = len(song.pcm) / RATE, song.style
        if about["known"] and not about["either"]:  # its beats are sure
            beats = song.beats + 3
        seed = sum(map(ord, name))
        audio = _alone(song, seconds, seed, "train", small=seed % 2 > 0)
        y, w = _verdicts(audio.levels.shape[1], 3, song.beats[0], 3 + seconds, song.sections)
    elif kind == "scene":
        from .situation import generate, load_catalog
        from .soundscape import render

        catalog = load_catalog()
        scene = generate("train", name, catalog)[0]
        music = next((m for m in scene.music if m.asset in catalog.data["songs"]), None)
        if music is None:
            return None
        audio, known = render(scene, library), catalog.data["songs"][music.asset]
        y, w = _verdicts(audio.levels.shape[1], music.t, known["beats"][0], music.end, known["sections"])
    else:
        audio, truth, *_ = lesson(name, "train", library, kind)
        w = np.repeat(~_held(truth[::2, 2] > 0, 2 * HZ)[:, None], 3, 1).astype(np.float32)  # some clips hold music
        y = np.zeros_like(w)
    rows = features(audio.room, audio.own, weights)
    level = np.searchsorted(LEVELS, rows[:, [COL["beat_a"], COL["beat_b"]]].ravel())
    if len(beats):
        t = (np.arange(len(level)) + 1) * STEP - DELAY
        i = np.clip(np.searchsorted(beats, t, "right") - 1, 0, len(beats) - 2)
        gap = beats[i + 1] - beats[i]
        ok = (t >= beats[0]) & (t < beats[-1]) & (gap < 1.2)
        np.add.at(near, (level[ok], cell((t - beats[i])[ok] / gap[ok], gap[ok] / STEP)), 1)
    elif kind in ("talk", "noise"):
        np.add.at(none, level, 1)
    usual = None
    for r, row in enumerate(rows):
        usual, rows[r] = _against(usual, row)
    return rows, y, w, near, none, style


def _feels(near, styles):
    """Which table each song belongs to: a guess by style, then always the one that explains its activations best."""
    feel = np.array([FEELS.get(s, 3) for s in styles])
    while True:
        chance = [np.log((n := near[feel == k].sum(0) + 0.5) / n.sum(0)) for k in range(4)]
        better = np.argmax([(near * c).sum((1, 2)) for c in chance], 0)
        if np.array_equal(better, feel):
            return feel
        feel = better


def _follower(parts, args):
    """Train the small net that says whether a song plays, builds up or drops."""
    import time

    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits as bce

    torch.set_num_threads(args.workers)
    torch.manual_seed(0)
    length, rng = 12 * HZ, np.random.default_rng(0)
    x, y, w = (torch.from_numpy(np.concatenate([np.pad(p[i], ((0, max(0, length - len(p[0]))), (0, 0))) for p in parts])).float() for i in range(3))
    sizes = np.array([max(length, len(p[0])) for p in parts])
    first, chance = np.cumsum(sizes) - sizes, sizes / sizes.sum()
    mean, scale = x.mean(0), 1 / (x.std(0) + 1e-2)
    gru, out = torch.nn.GRU(len(FEATURES), 24, batch_first=True), torch.nn.Linear(24, 3)
    params = [*gru.parameters(), *out.parameters()]
    optimizer, rarity, share = torch.optim.AdamW(params, 4e-3, weight_decay=1e-3), torch.tensor([1.0, 3.0, 8.0]), torch.tensor([1.0, 0.3, 0.3])
    begin, step = time.time(), 0
    while (done := (time.time() - begin) / 60 / args.minutes) < 1:
        i = rng.choice(len(parts), 48, p=chance)
        at = first[i] + rng.integers(0, sizes[i] - length + 1)
        bx, by, bw = (torch.stack([v[a : a + length] for a in at]) for v in (x, y, w))
        bw[:, :HZ] = 0
        for group in optimizer.param_groups:
            group["lr"] = 4e-3 * min(1, (step + 1) / 50) * (0.5 + 0.5 * np.cos(np.pi * done)) + 1e-5
        optimizer.zero_grad()
        losses = (bce(out(gru((bx - mean) * scale)[0]), by, reduction="none", pos_weight=rarity) * bw * share).mean((0, 1))
        losses.sum().backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        step += 1
        if step % 500 == 0:
            print(step, "loss", losses.detach().numpy().round(4).tolist(), flush=True)
    return _net(gru, out, mean, scale)


def decoder(args, library):
    """Count one table for each feel and train the net that follows the song, for the ear in ``args.weights``."""
    from .music import names

    jobs = [("song", n) for n in names("train", FRESH + args.songs)[FRESH:]]
    jobs += [("song", f"song/{k}") for k, v in library.songs.items() if v["split"] == "train"]
    jobs += [(kind, seed) for kind in ("talk", "noise") for seed in range(3 * 10**6, 3 * 10**6 + 60)]
    jobs += [("scene", seed) for seed in range(60000, 60000 + 10 * args.songs)]  # one in six has a song
    with ProcessPoolExecutor(args.workers) as pool:
        parts = [p for p in pool.map(partial(_study, library=library, weights=args.weights), jobs, chunksize=4) if p]
    exact, none = [p for p in parts if p[3].any()], sum(p[4] for p in parts) + 0.5
    near = np.array([p[3] for p in exact])
    feel = _feels(near, [p[5] for p in exact])
    tables = []
    for k in range(4):
        n = near[feel == k].sum(0) + 0.5
        table = np.minimum(MISS + (1 - MISS) * n / n.sum(0) / (none / none.sum())[:, None], CAP) ** POWER
        table[0] *= IDLE
        tables.append(table.astype(np.float32))
    share = np.bincount(feel, minlength=4) / len(feel)
    print("songs whole, in thirds, swung, in halves", share.round(2).tolist())
    np.savez(args.decoder, tables=np.array(tables), share=share.astype(np.float32), **_follower(parts, args))


def is_beat(beats, period, at):
    """Whether a beat expected ``at`` this time, and one every ``period`` seconds, is a song's own, or every second one, or twice as many."""
    step = float(np.median(np.diff(beats)))
    level = np.log2(period / step)
    grid = beats if level > -0.5 else np.sort(np.r_[beats, (beats[1:] + beats[:-1]) / 2])
    return abs(level - round(level)) < 0.08 and np.abs(grid - at).min() < 0.15 * min(step, period)


def _hindsight(job, library, weights, decoder):
    """((kind, style), what the last seconds look like under each beat that could be taken for the right one, whether it is) for a scene
    with a song, or for a song alone."""
    from .situation import generate, load_catalog
    from .soundscape import render

    kind, name = job
    if kind == "scene":
        catalog = load_catalog()
        scene = generate("train", name, catalog)[0]
        song = next((m for m in scene.music if len(m.beats) > 8 and not m.asset.startswith("rhythm")), None)
        if song is None:
            return None
        audio, begin, beats, every = render(scene, library), max(song.t, 0), np.array(song.beats), 25
        style = catalog.songs["train"].get(song.asset, {}).get("style", "")
    else:
        song = library.song(name, 40.0)
        seconds = min(len(song.pcm) / RATE, 60.0)
        seed = sum(map(ord, name))
        audio, beats, every, style = _alone(song, seconds, seed, "train", small=seed % 2 > 0), song.beats[song.beats < seconds] + 3, 60, song.style
        if len(beats) < 9:
            return None
        begin = beats[0]
    rows, tracker, x, y = features(audio.room, audio.own, weights), BeatTracker(decoder), [], []
    tracker.back = None
    for i, row in enumerate(rows):
        tracker.push(row[None])
        now = (i + 1) / HZ
        if i % every or not tracker.found or not begin + 1 < now < beats[-1]:
            continue
        phase, period, _ = tracker.best()
        heard, period = signals(np.array(tracker.rows)), period * STEP
        for p, since in relatives(heard, period, (phase * period - DELAY) % period):
            x.append(folded(heard, p, since))
            y.append(is_beat(beats, p, now + p - since - DELAY))
    return ((kind, style), np.array(x, np.float32), np.array(y, np.float32)) if x else None


def back(args, library):
    """Teach the net that looks back, and put it beside the tables in ``args.decoder``."""
    import torch

    from .music import names

    torch.set_num_threads(args.workers)
    torch.manual_seed(0)
    jobs = [("scene", seed) for seed in range(60000, 60000 + 6 * args.songs)] + [("song", n) for n in names("train", args.songs // 2)]
    jobs += [("song", f"song/{k}") for k, v in library.songs.items() if v["split"] == "train"]
    with ProcessPoolExecutor(args.workers) as pool:
        parts = [p for p in pool.map(partial(_hindsight, library=library, weights=args.weights, decoder=args.decoder), jobs, chunksize=4) if p]
    common = {k: sum(p[0] == k for p in parts) for k in {p[0] for p in parts}}  # a style with many songs counts less for each
    x, y = (torch.from_numpy(np.concatenate([p[k] for p in parts])) for k in (1, 2))
    w = torch.from_numpy(np.concatenate([np.full(len(p[2]), common[p[0]] ** -0.5, np.float32) for p in parts]))
    mean, scale = x.mean(0), 1 / (x.std(0) + 0.05)
    into, out = torch.nn.Linear(x.shape[1], 48), torch.nn.Linear(48, 1)
    net = torch.nn.Sequential(torch.nn.Dropout(0.2), into, torch.nn.ReLU(), torch.nn.Dropout(0.3), out)
    optimizer = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.1)
    for epoch in range(14):
        for group in optimizer.param_groups:
            group["lr"] = 2e-3 * (1 - epoch / 15)
        for i in torch.randperm(len(x)).split(1024):
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(net((x[i] - mean) * scale)[:, 0], y[i], reduction="none") * w[i]).sum() / w[i].sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(epoch, f"{len(parts)} scenes, {len(x)} beats, loss {float(loss.detach()):.3f}", flush=True)
    with np.load(args.decoder) as f:
        kept = {k: f[k] for k in f.files if not k.startswith("back_")}
    np.savez(args.decoder, **kept, back_mean=mean.numpy(), back_scale=scale.numpy(), back_in=into.weight.detach().numpy().T, back_bias=into.bias.detach().numpy(),
             back_out=out.weight.detach().numpy()[0], back_last=out.bias.detach().numpy()[0])


def score(truth, marks, window=0.07):
    """F-measure, signed errors and the truths that were hit, matching each beat at most once."""
    i = j = 0
    errors, hits = [], []
    while i < len(truth) and j < len(marks):
        d = marks[j] - truth[i]
        if abs(d) <= window:
            errors.append(d)
            hits.append(i)
        i, j = i + (d >= -window), j + (d <= window)
    return 2 * len(hits) / max(1, len(truth) + len(marks)), errors, hits


def levels(beats):
    """The same pulse, its offbeats, twice and half as fast: all of them reasonable to dance to."""
    middle = (beats[1:] + beats[:-1]) / 2
    return beats, middle, np.sort(np.concatenate([beats, middle])), beats[::2], beats[1::2]


def _let_go(sure, start, end, pauses):
    """(times the beat was lost inside a song, seconds it could have been, seconds to notice the end)."""
    t = np.arange(len(sure)) / HZ
    inside = (t >= start) & (t < end)
    for a, b in pauses:
        inside &= (t < a - 0.05) | (t > b + 0.6)
    after = np.flatnonzero(~sure[int(end * HZ) :])
    noticed = after[0] / HZ if sure[int(end * HZ) - 1] and len(after) else np.nan
    return int((sure[:-1] & ~sure[1:] & inside[1:]).sum()), inside.sum() / HZ, noticed


def _judge(job, library, weights, decoder, split):
    """Track one test recording in a random room, after three seconds of quiet, or a song in a whole scene."""
    kind, name = job
    tracker = BeatTracker(decoder)
    if kind in ("talk", "noise"):
        audio, y, _, _, _ = lesson(int(name), split, library, kind)
        out = tracker.push(features(audio.room, audio.own, weights))
        plain = ~_held(y[::2, 2] > 0, 100)  # instrument clips may well have a beat
        marks = [m for m in tracker.marks if plain[min(len(plain) - 1, int(m * HZ))]]
        return dict(kind=kind, name=name, false=len(marks) / max(1, plain.sum()) * HZ * 60, on=float(np.mean(out[plain, 3] > 0)))
    if kind == "scene":
        from .situation import generate, load_catalog
        from .soundscape import render

        scene = generate(split, int(name), load_catalog())[0]
        song = next((m for m in scene.music if m.beats and not m.asset.startswith("rhythm")), None)
        if song is None:
            return None
        audio = render(scene, library)
        out = tracker.push(features(audio.room, audio.own, weights))
        lost, seconds, loss = _let_go(out[:, 3] > 0, max(song.t, 0) + 2.5, min(song.end, scene.seconds), song.pauses)
        return dict(kind=kind, name=name, lost=lost, seconds=seconds, loss=loss if song.end < scene.seconds - 1.5 else np.nan)
    song = library.song(name, 40.0)
    seconds = min(len(song.pcm) / RATE, 90.0)
    if kind == "gap":  # two and a half seconds of silence while the band keeps time
        song = replace(song, pcm=song.pcm * (np.abs(np.arange(len(song.pcm)) / RATE - 21.25) > 1.25))
    audio = _alone(song, seconds, sum(map(ord, name)), split, small=kind == "small")
    rows, ahead = features(audio.room, audio.own, weights), []
    out = np.zeros((len(rows), len(COLUMNS)), np.float32)
    for i, row in enumerate(rows):
        out[i] = tracker.push(row[None])[0]
        if i % 5 == 0 and len(p := tracker.predict(6)):
            ahead += [t for t in p if 0.4 <= t - tracker.now < 0.5][:1]
    marks, beats, bpm = np.array(tracker.marks), song.beats[song.beats < seconds] + 3, out[:, 3]
    f, errors, hits = score(beats, marks)
    good = set(hits)
    lock = next((beats[i] - beats[0] for i in range(len(beats) - 2) if {i, i + 1, i + 2} <= good), np.nan)
    settled = marks[marks > beats[0] + 4]
    late = [b[b > beats[0] + 4] for b in levels(beats)]
    t = (np.arange(len(rows)) + 1) / HZ
    gap = np.interp(t, beats[:-1], np.diff(beats))
    steady = (bpm > 0) & (t > beats[0] + 4) & (t < beats[-1])
    parts = [(at + 3, k) for at, k in song.sections if k != "tempo_change"]
    pauses = [(a, next((b for b, k in parts[i + 1 :] if k != "fade"), 3 + seconds)) for i, (a, k) in enumerate(parts) if k == "stop"]
    fade = next((at for at, k in parts if k == "fade"), None)
    lost, inside, loss = _let_go(bpm > 0, beats[0] + 4, fade or 3 + seconds, pauses)
    row = dict(kind=kind, name=name, style=song.style, f=f, settled=score(late[0], settled)[0], level=max(score(b, settled)[0] for b in late), lag=np.median(errors) if errors else np.nan,
               lock=lock, loss=np.nan if fade else loss, lost=lost, seconds=inside, on=float((bpm[3 * HZ : int((3 + seconds) * HZ)] > 0).mean()),
               tempo=float(np.median((bpm * gap / 60)[steady])) if steady.any() else np.nan,
               ahead=np.median([np.abs(beats - t).min() for t in ahead]) if ahead else np.nan)
    if kind == "gap":
        back = [m for i, m in enumerate(marks) if m > 25.5 and np.abs(beats - m).min() < 0.07]
        row["back"] = back[0] - 25.5 if back else np.nan
    if len(song.downbeats) > 3:
        called = [m for m in settled if out[min(len(out) - 1, max(0, int(m * HZ) - 3)), 5] > 0.5]
        row["down"] = score(song.downbeats[song.downbeats > beats[0] + 1] + 3, called)[0]
        parts = [(at, k) for at, k in parts if beats[0] + 1 < at < (fade or 3 + seconds) - 0.7]
        drops = [at for at, k in parts if k == "drop"]
        returns = [at for at, k in parts if k in ("verse", "chorus", "percussion")]  # drums come back here too, which is no mistake
        row["drops"], row["drops_heard"] = len(drops), sum(any(abs(d - at) < 0.2 for d in tracker.drops) for at in drops)
        row["drops_false"] = sum(not any(abs(d - at) < 0.2 for at in drops + returns) for d in tracker.drops)
    return row


def evaluate(args, library):
    from . import music

    rows = {k: v for k, v in library.songs.items() if v["split"] == args.split}
    made = [f"song/{k}" for k, v in rows.items() if v["generated"]]
    real = [f"song/{k}" for k, v in rows.items() if not v["generated"]]
    clear = {f"song/{k}" for k, v in rows.items() if v["clear"] > 3}
    tunes = music.names(args.split, 91)
    jobs = [(k, n) for k, group in (("synth", tunes), ("gap", tunes[:40]), ("generated", made), ("recorded", real), ("small", made + real)) for n in group]
    jobs += [(k, str(i)) for k in ("talk", "noise") for i in range(900, 940)] + [("scene", str(i)) for i in range(900, 1500)]
    with ProcessPoolExecutor(args.workers) as pool:
        results = [r for r in pool.map(partial(_judge, library=library, weights=args.weights, decoder=args.decoder, split=args.split), jobs) if r]
    groups = {k: [r for r in results if r["kind"] == k] for k in ("synth", "gap", "generated", "recorded", "small", "scene", "talk", "noise")}
    groups["recorded, clear reference"] = [r for r in groups["recorded"] if r["name"] in clear]
    for group, found in groups.items():
        if not found:
            continue
        if group in ("talk", "noise"):
            print(f"{group:26s} n={len(found):3d} false beats/min {np.mean([r['false'] for r in found]):.1f}  confident {np.mean([r['on'] for r in found]):.1%} of the time")
            continue
        table = {k: [r.get(k, np.nan) for r in found] for k in found[0]}
        stops = f"end noticed after {np.nanmedian(table['loss']):.2f} s  beat lost {60 * sum(table['lost']) / sum(table['seconds']):.1f} times/min"
        if group == "scene":
            print(f"{group:26s} n={len(found):3d} {stops}")
            continue
        mean = {k: np.nanmean(v) for k, v in table.items() if k not in ("kind", "name", "style")}
        middle = {k: np.nanmedian(v) for k, v in table.items() if k not in ("kind", "name", "style")}
        near = [np.mean(np.abs(np.array(table["tempo"]) / x - 1) <= 0.04) for x in (1, 0.5, 2)]
        print(f"{group:26s} n={len(found):3d} F {mean['f']:.3f}  after 4 s {mean['settled']:.3f}  any level {mean['level']:.3f}  tempo right {near[0]:.2f}, half {near[1]:.2f}, double {near[2]:.2f}  "
              f"lag {1000 * middle['lag']:+.0f} ms  0.45 s ahead {1000 * middle['ahead']:.0f} ms  lock {middle['lock']:.1f} s (never {np.isnan(table['lock']).sum()})  {stops}"
              + (f"  back {middle['back']:.2f} s" if "back" in middle else "")
              + (f"  downbeat F {mean['down']:.2f}  drops {np.nansum(table['drops_heard']):.0f} of {np.nansum(table['drops']):.0f}, false {60 * np.nansum(table['drops_false']) / sum(table['seconds']):.1f}/min" if "down" in middle else ""))
    if args.verbose:
        for r in sorted(results, key=lambda r: (r["kind"], r.get("level", 0))):
            print({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()})


def _agreement(stem, library, weights, decoder):
    song = library.song("song/" + stem)
    tracker = BeatTracker(decoder)
    tracker.push(features(np.rint(np.clip(0.09 * song.pcm / np.sqrt(np.mean(song.pcm**2)), -1, 1) * 32767), None, weights))
    marks = np.array([m for m in tracker.marks if m > 4])
    same, _, double, *_ = (score(b[b > 4], marks)[0] for b in levels(song.beats)) if len(song.beats) > 4 else [0.0] * 5
    return dict(known=bool(max(same, double) >= 0.78), either=bool(same < 0.75))


def trust(args, library):
    """Teach only from generated songs whose offline beats this tracker, trained without them, also finds."""
    stems = [k for k, v in library.songs.items() if v["generated"]]
    with ProcessPoolExecutor(args.workers) as pool:
        for stem, found in zip(stems, pool.map(partial(_agreement, library=library, weights=args.weights, decoder=args.decoder), stems), strict=True):
            library.songs[stem].update(found)
    (library.root / "songs.json").write_text(json.dumps(library.songs, indent=0))
    print("known", sum(library.songs[k]["known"] for k in stems), "of", len(stems))


if __name__ == "__main__":
    from .soundscape import Library

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("fit", "join", "decoder", "back", "trust", "evaluate"))
    parser.add_argument("--voices", type=Path, required=True, help="directory with lines.json and one recording per line")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--speech", type=Path, help="for join, the ear to go by for speech")
    parser.add_argument("--decoder", type=Path, default=DECODER)
    parser.add_argument("--workers", type=int, default=40)
    parser.add_argument("--lessons", type=int, default=5000, help="for fit")
    parser.add_argument("--songs", type=int, default=800, help="for decoder and back")
    parser.add_argument("--minutes", type=float, default=22, help="of training; six are enough for decoder")
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--split", choices=("dev", "sealed"), default="dev", help="sealed only once per release candidate")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    dict(fit=fit, join=join, decoder=decoder, back=back, trust=trust, evaluate=evaluate)[args.step](args, Library(speech=args.voices))
