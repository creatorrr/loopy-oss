"""Does the look reader say the same in MLX as in PyTorch, how fast is it on the owner's Mac, and what does it cost the rest of Play?

    looks EPISODES.. LOOKS --reader DIR   on the GPU box: dev looks as v70 trains on them, and what PyTorch says of each
    agree LOOKS MODEL                     on the Mac: the same looks through Play's worker
    play  LOOKS MODEL --lines DIR PYTHON  beside the real workers of the eyes, the ears and the line reader and a 50 Hz loop

``--without`` leaves the look reader out of ``play``, to see what it costs the others. Everything the workers get comes from
the saved looks. Silent: no camera, microphone, speaker or robot.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

FREE_GB = 6.0  # of the owner's memory is never taken


def spread(seconds):
    ms = 1e3 * np.asarray(seconds)
    return dict(n=len(ms), median=round(float(np.median(ms)), 1), p95=round(float(np.percentile(ms, 95)), 1), most=round(float(ms.max()), 1)) if len(ms) else None


# Looks --------------------------------------------------------------------------------------------


def looks(a):
    """Half of them where something to be seen is going on, half as they come."""
    import torch
    from body_gym.v70 import train_context as C
    from body_gym.v70.context import NAMES, Reader, encode, heads
    from safetensors.torch import load_file

    from loopy.judgment.looks import KINDS, question

    *roots, out = a.paths
    picked, rng = [], np.random.default_rng(0)
    for root in roots:
        files, table = C.index(root, "dev", 8)
        busy = (table["now"][:, [NAMES.index(k) for k in KINDS]] == 1).any(1)
        for rows in (np.flatnonzero(busy), np.flatnonzero(~busy)):
            picked += [(files[table["episode"][r]], int(table["look"][r]), table["now"][r]) for r in rng.choice(rows, a.count // 2 // len(roots), replace=False)]
    picked.sort(key=lambda x: (x[0], x[1]))
    moments = [C.moment(path, look) for path, look, _ in picked]
    reader, net = Reader(tuned=a.reader / "tuned"), heads().to("cuda")
    net.load_state_dict(load_file(a.reader / "heads.safetensors"))

    def said(size):
        with torch.inference_mode():
            return np.concatenate([C.apply(net, reader(encode(reader.processor, moments[i : i + size])))[0].sigmoid().float().cpu().numpy() for i in range(0, len(moments), size)])

    out.mkdir(parents=True, exist_ok=True)
    sounds = np.zeros((len(moments), 2, 64000), np.int16)
    for row, m in zip(sounds, moments, strict=True):
        for track, x in zip(row, (m.room, m.own), strict=True):
            track[max(0, 64000 - len(x)) :] = x[-64000:]
    np.savez(out / "looks.npz", pictures=np.stack([m.frames for m in moments]), sounds=sounds, text=np.array([question(m.heads, m.direction, m.said) for m in moments]),
             now=np.stack([now for *_, now in picked]), alone=said(1), together=said(32), names=np.array(NAMES))
    print(len(moments), "looks from", len({path for path, *_ in picked}), "scenes")


def differ(name, want, got, now, names):
    """How far two readers' chances are apart, and whose answer changes at the bar."""
    from loopy.judgment.looks import KINDS, SURE

    mine = np.isin(names, list(KINDS))
    gap, (yes, no) = np.abs(want - got), (x[:, mine] >= SURE for x in (want, got))
    first, second = (np.log(np.clip(x, 1e-4, 1 - 1e-4) / (1 - np.clip(x, 1e-4, 1 - 1e-4))) for x in (want, got))
    print(f"{name}: chances apart by {gap.mean():.4f} on average, {np.quantile(gap, .99):.3f} at the 99th percentile, {gap.max():.3f} at most. "
          f"Seen kinds alone {gap[:, mine].mean():.4f}, {gap[:, mine].max():.3f} at most. Log odds {np.abs(first - second).mean():.3f}")
    print(f"  at {SURE:.0%}: {int((yes != no).sum())} of {int((yes | no).sum())} names change, in {int((yes != no).any(1).sum())} of {len(want)} looks. "
          f"Right names {int((yes & (now[:, mine] == 1)).sum())} against {int((no & (now[:, mine] == 1)).sum())}, false {int((yes & (now[:, mine] == 0)).sum())} against {int((no & (now[:, mine] == 0)).sum())}")


def agree(a):
    sys.path.insert(0, str(Path(__file__).parents[2] / "src/loopy/judgment"))
    from looks_worker import Looks

    data, model = np.load(a.paths[0] / "looks.npz"), Looks(a.paths[1])
    pictures, sounds, now, names = data["pictures"], data["sounds"].astype(np.float32) / 32768, data["now"], data["names"]
    if model.names != names.tolist():
        raise SystemExit("this model names other things")
    got, took = [], []
    for i, text in enumerate(data["text"].tolist()):
        began = time.perf_counter()
        got.append(model([(i, k) for k in range(6)], {(i, k): p for k, p in enumerate(pictures[i])}, list(sounds[i]), text))
        took.append(time.perf_counter() - began)
    got = np.array(got)
    np.save(a.paths[0] / f"{a.paths[1].name}-mlx.npy", got)
    differ("PyTorch alone and in batches", data["alone"], data["together"], now, names)
    differ("PyTorch and MLX, one look at a time", data["alone"], got, now, names)
    print("six new pictures a look:", spread(took[5:]))


# Beside Play --------------------------------------------------------------------------------------


def free_gb():
    """What macOS itself counts as neither wired nor compressed."""
    level = int(subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True, check=True).stdout)
    return level / 100 * os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9


def footprint_gb(pid):
    """A process as Activity Monitor counts it, with its Metal pages."""
    text = subprocess.run(["footprint", "-f", "bytes", str(pid)], capture_output=True, text=True).stdout
    return round(int(text.split("Footprint:")[1].split()[0]) / 1e9, 2) if "Footprint:" in text else None


def gpu_seconds(pid):
    """What a process has used of the GPU so far, which a busy CPU does not change as much as the clock on the wall."""
    text = subprocess.run(["ioreg", "-w", "0", "-l", "-r", "-c", "AGXDeviceUserClient"], capture_output=True, text=True).stdout
    mine = (part for part in text.split("+-o ") if f'"pid {pid}, ' in part)
    return sum(int(n) for part in mine for n in re.findall(r'"accumulatedGPUTime"=(\d+)', part)) / 1e9


async def play(a):
    import cv2

    from loopy.judgment.lines import LineReader
    from loopy.judgment.looks import LookReader
    from loopy.perception.watching import Watching
    from loopy.sound.names import fetched
    from loopy.sound.room import NamerWorker, RoomEars
    from loopy.sound.words import QuickWords

    data = np.load(a.paths[0] / "looks.npz")
    frames = [cv2.cvtColor(cv2.resize(p, (1280, 720)), cv2.COLOR_RGB2BGR) for p in data["pictures"][: 40 * 6 : 5].reshape(-1, 180, 320, 3)[:120]]
    room, voice = (data["sounds"][:20, k].reshape(-1) for k in (0, 1))
    if free_gb() < FREE_GB + 3:
        raise SystemExit(f"only {free_gb():.0f} GB free")
    eyes, ears, lines = Watching(), RoomEars(namer=fetched() and NamerWorker(fetched())), LineReader(*a.lines)
    words, sight = a.words and QuickWords(a.words), None if a.without else LookReader(a.paths[1], a.python or sys.executable)
    eyes.start()
    for sense in (ears, lines, words, sight):
        if sense:
            await sense.start()
    late, landed, asked, heard, read = [], [], 0, 0, 0
    try:
        async with asyncio.timeout(180):
            while eyes.engine is None or ears.fault or lines.fault or words and words.fault or sight and sight.fault:
                await asyncio.sleep(.1)
        for sense in (eyes, ears, lines, words, sight):
            if sense:
                sense.took.clear() if hasattr(sense, "took") else None
        gpu = gpu_seconds(sight.process.pid) if sight else 0
        begin = due = time.monotonic()
        work = np.random.default_rng(0).normal(size=(256, 256)).astype(np.float32)
        tick = 0
        while time.monotonic() - begin < a.seconds:  # Play's one writer
            due, tick = due + .02, tick + 1
            await asyncio.sleep(max(0, due - time.monotonic()))
            now = time.monotonic()
            late.append(now - due)
            np.tanh(work @ work[0])
            pcm, own = (x[(k := tick * 320 % (len(x) - 320)) : k + 320] for x in (room, voice))
            for sense in (ears, words, sight):
                if sense:
                    sense.hear(pcm.tobytes(), now)
                    sense.played(own / 32768, now + .1, 16000)
            if tick % 3 == 0:  # a camera of 16 pictures a second, whose pictures are .4 s old
                frame = frames[tick // 3 % len(frames)]
                eyes.offer_frame(frame, received_at=now, taken_at=now - .4)
                if sight:  # the head sways, and looks elsewhere every six seconds
                    sight.see(frame, now - .4, (3 * np.sin(tick / 30), 0., 4 * np.sin(tick / 40) + 25 * (tick // 300 % 2), *(0.,) * 6))
            if tick % 12 == 0:  # a new word
                asked += lines.ask("a", own=False, words=" ".join(["Loopy, guess what happened to me at the market"] * (1 + tick // 12 % 3)), over=False) is not False
            if tick % 4 == 0:
                heard += len(lines.answers())
                landed += [now - at - .4 for at, _ in sight.answers()] if sight else []
                ears.harks()
                read += len(words.lines()) if words else 0
        report = dict(seconds=a.seconds, load=round(os.getloadavg()[0], 1), free_gb=round(free_gb(), 1), loop_late=spread(late), loop_over_10ms=round(float(np.mean(np.array(late) > .01)), 4),
                      eyes=spread(eyes.took), lines=spread(lines.took), names=ears.namer and spread(np.array(ears.namer.took) / 1000), words=words and dict(spread(np.array(words.took) / 1000) or {}, read=read), ears_lost=ears.lost, ears_behind=round(time.monotonic() - ears.last, 2), lines_read=heard)
        if sight:
            pid, n = sight.process.pid, len(landed)
            report |= dict(looks=spread(sight.took), looks_a_second=round(n / a.seconds, 2), landed_after=spread(landed),
                           gpu_ms_a_look=round(1e3 * (gpu_seconds(pid) - gpu) / max(n, 1), 1), looks_gb=footprint_gb(pid))
        print(json.dumps(report))
    finally:
        for sense in (ears, lines, words, sight):
            if sense:
                await sense.close()
        eyes.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("looks", "agree", "play"))
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--reader", type=Path, help="folder that ``train_context fit`` left, for ``looks``")
    p.add_argument("--count", type=int, default=640)
    p.add_argument("--python", type=Path, help="Python with mlx-vlm for the look reader. Default this one")
    p.add_argument("--lines", type=Path, nargs=2, metavar=("MODEL", "PYTHON"))
    p.add_argument("--words", type=Path, metavar="PYTHON", help="Python with mlx-audio, to run the quick words too")
    p.add_argument("--without", action="store_true")
    p.add_argument("--seconds", type=float, default=90.0)
    a = p.parse_args()
    asyncio.run(play(a)) if a.mode == "play" else dict(looks=looks, agree=agree)[a.mode](a)


if __name__ == "__main__":
    main()
