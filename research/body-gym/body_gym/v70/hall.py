"""A song through the whole of Play on virtual time: its ears, its judgment, the writer, and a robot whose motors can be heard.

``episodes`` plays a scene whose sound is made before it begins. Here the sound of every 20 ms is the room's and that of the body as it
has just moved, so that a dance is heard by whoever dances it. The ears are Play's own, with the quick way's delay.

    PYTHONPATH=.:src:research/body-gym python -m body_gym.v70.hall OUT.pkl --songs 24 --workers 8
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import math
import pickle
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from loopy.judgment.mind import LiveMind
from loopy.motion.bank import Bank
from loopy.motion.dance import DANCES
from loopy.sound.room import WEIGHTS, RoomEars
from loopy.sound.room_worker import QUICK_LATE_S, QUICK_LOOP_S

from .contract import HZ, RATE
from .hearing import TICK
from .plant import Plant
from .whirr import Whirr

REAL = time.monotonic, asyncio.to_thread
LOUD = -34.0, -20.0  # dBFS of a song. The owners' were at -25 to -22, and 14 to 18 dB above the motors in all but a tenth of the time


async def _visit(bank, room, todo, seed, motors, reader):
    from tests.test_live_play import Eyes
    from tests.test_room_ears import Inline
    from tests.test_stream_body import play

    ears = RoomEars(WEIGHTS, late_s=QUICK_LATE_S, loop_s=QUICK_LOOP_S)
    ears.process, ears.start, ears.close = Inline(ears), lambda: asyncio.sleep(0), lambda: asyncio.sleep(0)
    eyes, mind, rows, made = Eyes(bearing=3.0), LiveMind(reader, seed=seed), [], []

    async def film():
        while True:
            eyes.look()
            await asyncio.sleep(1 / 15)

    filming = asyncio.create_task(film())
    async with play(bank, eyes=eyes, ears=ears, mind=mind) as p:
        zero, sent = p.host.clock(), p.motion.written
        plant, whirr, on_its_way = Plant(seed, sent[-1][1]), Whirr(seed), collections.deque()
        todo = collections.deque(sorted(todo, key=lambda e: e[0]))
        for i, frame in enumerate(room):  # each takes 20 ms, and is heard ``QUICK_LATE_S`` later
            while todo and todo[0][0] <= i / HZ:
                todo.popleft()[1](p)
            measured = plant.step(sent[-1][1])
            own = whirr(measured)
            made.append(own)
            on_its_way.append(np.clip(frame + own * motors, -32768, 32767).astype("<i2").tobytes())
            await asyncio.sleep(max(0.0, zero + (i + 1) / HZ - p.host.clock()))
            if len(on_its_way) > QUICK_LATE_S * HZ:
                ears.hear(on_its_way.popleft(), p.host.clock())
            status, dancer, tune = p.body.stream.status(p.host.clock()), p.body.stream.dancer, mind.scene.tune
            rows.append(((i + 1) / HZ, status["skill"], status["stage"], p.body.beat is not None, ears.playing, tune is not None and tune["quiet"] is None,
                         p.body.run.cue.step.summary if p.body.run and p.body.run.cue else "", dancer.soft or dancer.pulse is None, *measured))
        filming.cancel()
        assert p.body.total_failures == 0 and ears.fault is None
        poses = np.array(p.robot.rows)[np.searchsorted(p.robot.times, zero + np.arange(1, len(room) + 1) / HZ - 1e-6).clip(0, len(p.robot.rows) - 1)]
        told = [{**e, "at": e["at"] - zero} for e in p.motion.movements.recent]
        did = [(round(r["t"] + mind.began - zero, 2), r["phase"], r["skill"], r.get("note", "")) for r in mind.log.issued]
    return dict(rows=rows, poses=poses.astype(np.float32), whirr=np.concatenate(made).astype(np.float32), told=told, did=did)


def perform(room, todo=(), *, seed=0, motors=1.0, reader=None, bank=None):
    """What Play did with this room, 16 kHz samples of a 16 bit microphone. ``todo`` holds (seconds, call): each is called with the
    session of ``tests.test_stream_body.play``. ``motors`` is how loud its own motors are, 0 for a gym as it was.

    ``rows`` has one row a tick: when, skill, stage, whether there is a beat, whether the ears and the judgment hear music, the step that somebody
    asked for, whether the dance only sways, and the measured pose."""
    from tests.test_live_mind import Reader
    from tests.test_stream_body import STARTER, VirtualLoop

    loop = VirtualLoop()

    async def inline(call, *args, **kwargs):
        return call(*args, **kwargs)

    time.monotonic, asyncio.to_thread = loop.time, inline
    asyncio.set_event_loop(loop)
    try:
        frames = np.asarray(room, float)[: len(room) // TICK * TICK].reshape(-1, TICK)
        return loop.run_until_complete(_visit(bank or Bank(STARTER), frames, todo, seed, motors, reader or Reader()))
    finally:
        time.monotonic, asyncio.to_thread = REAL
        asyncio.set_event_loop(None)
        loop.close()


# Songs that are cut ---


def cut_song(x, gaps, level=-24.0, floor=-64.0, seed=0, fade=0.12):
    """A song at ``level`` dBFS that is silent in each of these (from, until) seconds, in a quiet room that rings for ``fade`` s."""
    rng, t = np.random.default_rng(seed), np.arange(len(x)) / RATE
    x = np.asarray(x, float) * 32768 * 10 ** (level / 20) / np.sqrt(np.mean(np.square(x)) + 1e-12)
    sounds = np.ones(len(x))
    for a, b in gaps:
        sounds *= np.where(t < a, 1, np.where(t < b, np.exp(-np.clip(t - a, 0, None) * 3 / fade), 1))
    return x * sounds + rng.standard_normal(len(x)) * 32768 * 10 ** (floor / 20)


def moving(out, window=0.1):
    """Degrees and millimetres a second that the measured head and torso go, over ``window`` s, one number a tick."""
    pose = np.array([r[8:] for r in out["rows"]], float)
    pose[:, 6:] *= 1000
    n = round(window * HZ)
    went = np.abs(pose[n:] - pose[:-n])[:, [0, 1, 2, 3, 6, 7, 8]].max(1) / window
    return np.concatenate([went, np.full(n, went[-1])])


def frozen(out, at, still=6.0, lasts=0.3):
    """Seconds from ``at`` until the measured body has come to rest and stays so for ``lasts`` s. inf when it does not within 30 s."""
    go, k, n = moving(out), round(at * HZ), round(lasts * HZ)
    for i in range(k, min(len(go) - n, k + 30 * HZ)):
        if go[i : i + n].max() < still:
            return (i - k) / HZ
    return math.inf


def dancing(out):
    """Whether it dances to a beat, one a tick. A pause to listen is none."""
    return np.array([r[1] in DANCES and r[2] == "play" and not r[7] for r in out["rows"]])


def on_the_beat(out, beats, begin, end):
    """(how many dips the measured head made while it danced, the share of them within 90 ms of a beat, the share that luck would give)."""
    pose, go = np.array([r[8:] for r in out["rows"]], float), dancing(out)
    down = np.convolve(-1000 * pose[:, 8] / 4, np.ones(5) / 5, "same")
    lows = [i for i in range(30, len(down) - 31) if go[i] and begin < i / HZ < end and down[i] == down[i - 12 : i + 13].max() and down[i] - down[i - 30 : i + 31].min() > 0.35]
    if len(lows) < 4 or len(beats) < 4:
        return len(lows), math.nan, math.nan
    off = np.abs(np.array(lows)[:, None] / HZ - np.asarray(beats)).min(1)
    return len(lows), float(np.mean(off < 0.09)), float(min(1.0, 0.18 / np.median(np.diff(beats))))


def _long(song, seconds):
    """(sound, beats) of a song that goes round from its last beat to its first until it is long enough."""
    pcm, beats = np.asarray(song.pcm, float), np.asarray(song.beats, float)
    a, b = beats[0], beats[-1]
    times = max(0, math.ceil((seconds - b) / (b - a)))
    turn = pcm[round(a * RATE) : round(b * RATE)]
    return np.concatenate([pcm[: round(b * RATE)], *[turn] * times]), np.concatenate([beats[:-1], *(beats[:-1] + (b - a) * k for k in range(1, times + 1))])


def scene(name, seed, library=None):
    """(sound, beats, cuts) of a song that is cut twice, comes back in between and has a break of its own. Every second one comes out of a small loudspeaker."""
    from . import music
    from .soundscape import loudspeaker

    rng = np.random.default_rng((zlib.crc32(name.encode()), seed))
    song = library.song(name, 90.0) if library is not None else music.compose(name, 90.0)
    first = float(rng.uniform(14, 60))
    back = first + float(rng.uniform(3, 9))
    last = back + float(rng.uniform(9, 16))
    pcm, beats = _long(song, last + 6)
    pcm = loudspeaker(pcm, rng) if seed % 2 else pcm
    stop = float(rng.uniform(0.45, 0.65)) * first
    gaps = [(stop, stop + float(rng.uniform(0.5, 1.0))), (first, back), (last, 1e9)]
    x = cut_song(pcm[: round((last + 6) * RATE)], gaps, level=float(rng.uniform(*LOUD)), floor=float(rng.uniform(-66, -58)), seed=seed)
    return x, beats, gaps


def one(job):
    """One such song through Play, in numbers."""
    name, seed, motors, packed = job
    library = None
    if packed:
        from .soundscape import Library

        library = Library()
    x, beats, ((a, b), (first, back), (last, _)) = scene(name, seed, library)
    out = perform(x, seed=seed, motors=motors)
    go, hears = dancing(out), np.array([r[4] for r in out["rows"]])
    t = np.arange(len(go)) / HZ
    ends = t[1:][hears[:-1] & ~hears[1:]]
    playing = (t < first) | (t > back) & (t < last)
    begun = t[go & (t > beats[0])]
    again = t[go & (t > back)]
    dips = on_the_beat(out, beats, 0, first)
    silent = (t > first + 2) & (t < back) | (t > last + 2)
    told = [next((e - c for e in ends if e > c), math.inf) for c in (first, last)]
    noticed = [next((x - c for x in t[~go] if x > c + 0.1), math.inf) for c in (first, last)]  # the body begins to stop
    return dict(name=name, seed=seed, level=float(20 * np.log10(np.std(x[: round(first * RATE)]) / 32768)), long=first, danced=float(go[(t > beats[0]) & (t < first)].mean()),
                begun=float(begun[0] - beats[0]) if len(begun) else math.inf, cut=[bool(go[round(c * HZ) - 25 : round(c * HZ)].any()) for c in (first, last)],
                noticed=noticed, frozen=[frozen(out, first), frozen(out, last)], told=told, false=int(sum(playing[(e * HZ).astype(int)] and not a < e < b + 0.8 for e in ends)),
                again=float(again[0] - back) if len(again) else math.inf, on_and_on=float(go[silent].mean()), over_break=float(go[(t > b + 0.3) & (t < b + 4)].mean()), dips=dips)


def show(rows, label=""):
    seen, f, told = (np.array([x for r in rows for x, was in zip(r[k], r["cut"], strict=True) if was]) for k in ("noticed", "frozen", "told"))
    minutes = sum(r["long"] for r in rows) / 60
    dips = np.array([r["dips"][1:] for r in rows if r["dips"][0] > 3])
    print(f"{label} {len(rows)} songs, {len(f)} cuts in a dance: it stops dancing after {np.median(seen):.2f} s, within 1 s {np.mean(seen <= 1.0):.0%} | at rest after {np.median(f):.2f} s (9 of 10 within {np.percentile(f, 90, method='higher'):.2f}), within 1 s {np.mean(f <= 1.0):.0%}, within 1.5 s {np.mean(f <= 1.5):.0%}, "
          f"not in 5 s {np.mean(f > 5):.0%} | the ears tell of it after {np.median(told):.2f} s, not in 5 s {np.mean(told > 5):.0%} | false ends a minute {sum(r['false'] for r in rows) / minutes:.2f} | "
          f"danced {np.mean([r['on_and_on'] for r in rows]):.1%} of the silence and {np.mean([r['danced'] for r in rows]):.1%}, begun after {np.median([r['begun'] for r in rows]):.1f} s | after its own break {np.mean([r['over_break'] for r in rows]):.0%} | "
          f"again after {np.median([r['again'] for r in rows]):.2f} s, within 2 s {np.mean([r['again'] <= 2 for r in rows]):.0%} | dips on a beat {np.nanmean(dips[:, 0]):.0%} (luck {np.nanmean(dips[:, 1]):.0%})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--songs", type=int, default=24)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--motors", type=float, default=1.0, help="how loud its own motors are, 0 for none")
    p.add_argument("--made", action="store_true", help="songs that the gym composes, where the recorded ones are not at hand")
    a = p.parse_args()
    if a.made:
        from .music import names

        songs = names("dev", a.first + a.songs)[a.first :]
    else:
        from .soundscape import Library

        songs = [k for k, v in sorted(Library().songs.items()) if v["split"] == "dev"][a.first :][: a.songs]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(one, [(name, a.first + i, a.motors, not a.made) for i, name in enumerate(songs)], chunksize=1))
    a.out.write_bytes(pickle.dumps(rows))
    show(rows, f"motors {a.motors:g}:")


if __name__ == "__main__":
    main()
