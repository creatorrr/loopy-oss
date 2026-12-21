"""Secondary probes. Replay overlapping dialogue through Gemma and branch after a joke."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from loopy.motion.body import Pose

from .evaluate import label, step, stream, trace
from .panel import (
    NEUTRAL,
    audio,
    cases,
    initial,
    mac_worker,
    observations,
    request,
    window,
)
from .runtime import Trial

JOKE = "own-31-0-oppose-no"
BRANCH = 6.0


def branch_audio(out, c, laugh):
    pair = np.zeros((160000, 2), np.float32)
    own = audio(c)
    pair[: len(own), 1] = own
    if laugh:
        x = audio(dict(id="laughter", path=out / "laughter.wav"))[:43200].copy()
        x[-1200:] *= np.linspace(1, 0, 1200)
        i = round(BRANCH * 16000)
        pair[i : i + len(x), 0] = x
    return pair


def run(out):
    torch.set_num_threads(1)
    origin = initial()
    rgb = np.zeros((6, 180, 320, 3), np.uint8)
    catalog = list(cases())
    room = [audio(c)[round(c["on"] * 16000) :] for c in catalog if c["role"] == "room"]
    audit = json.loads((out / "audit.json").read_text())
    trial = Trial(out / "trial", "AB")
    calls = []
    with mac_worker() as proc:
        try:
            if proc.stdout.readline() != b"READY\n":
                raise RuntimeError("Mac startup")

            def worker(meta, pair, end):
                return request(
                    proc, meta, window(pair[:, 0], end), window(pair[:, 1], end), rgb
                )

            for idx, (c, r) in enumerate(zip(catalog, audit, strict=True)):
                if c["role"] != "own" or not r["arms"]["v62"]["started"]:
                    continue
                assert c["id"] == r["id"]
                x = audio(c)
                pair = stream(c, x)
                end = round(r["start"] * 16000)
                sample = room[idx % len(room)]
                n = min(end, 9600, len(sample))
                pair[end - n : end, 0] = sample[:n]
                a = {}
                for t, meta in observations(c, x, origin, 10.0 + 40 * idx):
                    if round(t * 16000) > end:
                        break
                    now = round(t * 16000)
                    if now > end - n:
                        meta.update(
                            sound_direction=[1.0, 1.0, 0.0, 0.0],
                            listener_turn_age=(now - end + n) / 16000,
                        )
                    a = worker(meta, pair, now)
                    if a["count"]:
                        break
                item = dict(
                    id=c["id"],
                    now=now / 16000,
                    action=a,
                    act=label(a),
                    decision=step(trial, pair, now, a),
                )
                calls.append(item)
                print(c["id"], item["act"], item["decision"], flush=True)
            branches = {}
            c = next(k for k in catalog if k["id"] == JOKE)
            first = np.load(out / "traces" / (JOKE + "-v62.npz"))["measured"]
            onset = next(row["start"] for row in audit if row["id"] == JOKE)
            for index, laugh in enumerate((False, True)):
                tag = "laughter" if laugh else "silence"
                pair = branch_audio(out, c, laugh)
                start = 4000.0 + 40 * index
                history = []
                for delta in range(1, 15):
                    t = BRANCH + 0.24 * delta
                    stamp = start + t

                    def pose(age, t=t):
                        return first[
                            np.clip(round((t - age - onset) * 50), 0, len(first) - 1)
                        ].tolist()

                    meta = dict(
                        origin,
                        time=[stamp],
                        issued=[start - 5],
                        exposure=[stamp - 0.25 * j for j in reversed(range(6))],
                        state=pose(0),
                        poses=[pose(0.25 * j) for j in reversed(range(6))],
                    )
                    if laugh and delta <= 11:
                        meta.update(
                            sound_direction=[1.0, 1.0, 0.0, 0.0],
                            listener_turn_age=0.24 * delta,
                        )
                    end = round(t * 16000)
                    a = worker(meta, pair, end)
                    choice = step(trial, pair, end, a)
                    p, risk = trial.forecast()
                    item = dict(
                        t=t,
                        act=label(a),
                        action=a,
                        decision=choice,
                        room=float(p[0, 0]),
                        gaze_shift=risk,
                    )
                    history.append(item)
                    if a["count"] and item["act"]:
                        for arm in ("v62", "AB"):
                            if arm == "AB" and choice != "pass":
                                continue
                            try:
                                path, b, _ = Trial(out / "trial", arm).proposal(
                                    a, Pose(*pose(0)), Pose(*NEUTRAL)
                                )
                                measured, ctrl = trace(path, b)
                                np.savez_compressed(
                                    out / "traces" / (tag + "-" + arm + ".npz"),
                                    controls=ctrl,
                                    measured=measured,
                                    path=path,
                                )
                                item[arm] = "started"
                            except ValueError as exc:
                                item[arm] = str(exc)
                        break
                branches[tag] = history
                print(tag, len(history), item["act"], choice, flush=True)
        finally:
            proc.stdin.close()
            proc.wait(timeout=45)
    (out / "probes.json").write_text(
        json.dumps(dict(overlap=calls, branches=branches), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
