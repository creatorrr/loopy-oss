"""Offline playback: library episodes through the real reachy_moves / reachy_motion writer.

    python research/motion-library/playback_sim.py [--episodes 10154 4046 8801 2674 9488] [--realtime]

Nothing here talks to a robot. Two checks per episode:

1. Stepped: the real ``Motion`` (``libraries={"massive": Library}``) plays the
   clip through ``_play_spec`` -> ``MoveTake`` -> ``Motion.step`` on a
   simulated 50 Hz clock, once as published (scale 1, speed 1) and once
   fitted (ear retarget + MoveSpec scale/speed). The commanded poses are
   compared with the ideal path and with the numpy emulation used to
   screen the whole library.
2. ``--realtime``: the real async ``Motion.run`` writer drives a FakeMini that
   only records ``set_target`` calls; the recorded head matrices, antennas
   and body yaw are decomposed and compared with the dataset episode, so the
   whole chain (parquet state -> recorded-move dict -> MoveTake -> writer ->
   SDK call) is checked for units, order and sign.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))

import motion_library as ml  # noqa: E402

from loopy.motion.expression import FIELDS  # noqa: E402
from loopy.motion.motion import Motion  # noqa: E402
from loopy.motion.moves import MoveSpec  # noqa: E402

DT = ml.WRITER_DT
DEFAULT_EPISODES = (10154, 4046, 8801, 2674, 9488, 650)


def settled_motion(lib: ml.Library, start: float = 10.0) -> Motion:
    motion = Motion(track=False, libraries={ml.LIBRARY_NAME: lib})
    motion.expression.ease.value = 1
    motion.step(start, DT)
    for _ in range(150):
        motion.step(motion.now + DT, DT)
    return motion


def play_stepped(lib: ml.Library, ep: int, *, fitted: bool, tail_s: float = 1.0) -> dict:
    states = ml.prepare_states(lib.episode(ep)) if fitted else lib.episode(ep)
    rel = ml.relative_offsets(states)
    prof = ml.fit_take(rel) if fitted else {"scale": 1.0, "speed": 1.0}
    name = str(ep)
    spec = MoveSpec(ml.LIBRARY_NAME, name, scale=prof["scale"], speed=prof["speed"], keep_gaze=True, auto=False)
    if not fitted:
        # The published clip, no retarget: bypass Library.get's retarget for this run.
        from reachy_mini.motion.recorded_move import RecordedMove
        clip = RecordedMove(ml.episode_to_move(states, lib.fps, lib.rows[ep]["prompt"]))
        library = type("Raw", (), {"get": staticmethod(lambda _n: clip)})()
    else:
        library = lib
    motion = settled_motion(lib)
    motion.libraries = {ml.LIBRARY_NAME: library}
    origin = np.array([getattr(motion.pose, f) for f in FIELDS])
    start = motion.now
    result = motion._play_spec(spec, 1.0, start)
    if motion.take is None:
        raise RuntimeError(f"take did not start: {result}")
    wall = (len(rel) - 1) / lib.fps / spec.speed
    poses = [np.array([getattr(motion.pose, f) for f in FIELDS])]
    ticks = int(math.ceil((wall + tail_s) / DT))
    for _ in range(ticks):
        pose = motion.step(motion.now + DT, DT)
        poses.append(np.array([getattr(pose, f) for f in FIELDS]))
    real = np.array(poses)
    emu = ml.emulate_take(rel, lib.fps, origin=origin, k=spec.scale * 1.0 * motion.expression.expressiveness,
                          speed=spec.speed, tail_s=tail_s)
    # Compare over the clip itself. After it, Motion hands the held pose to the
    # expression layer (hold_offsets), which settles the ears on its own.
    n = min(len(real), len(emu["played"]), int(wall / DT) + 1)
    tail = np.abs(np.array(poses)[n:n + int(tail_s / DT)] - emu["played"][n:n + int(tail_s / DT)])
    real, played, ideal = real[:n], emu["played"][:n], emu["ideal"][:n]
    return {"episode": ep, "fitted": fitted, "scale": round(spec.scale, 3), "speed": round(spec.speed, 3),
            "ticks": n, "origin": dict(zip(FIELDS, np.round(origin, 3).tolist(), strict=True)),
            "real_vs_emulator_max": dict(zip(FIELDS, np.round(np.abs(real - played).max(0), 4).tolist(), strict=True)),
            "handoff_tail_vs_hold_max": dict(zip(FIELDS, np.round(tail.max(0), 2).tolist(), strict=True)) if len(tail) else {},
            "real_vs_ideal": ml.distortion({"played": real, "ideal": ideal}),
            "peak_ideal": dict(zip(FIELDS, np.round(np.abs(ideal - origin).max(0), 2).tolist(), strict=True)),
            "peak_commanded": dict(zip(FIELDS, np.round(np.abs(real - origin).max(0), 2).tolist(), strict=True)),
            "authored_peak": dict(zip(FIELDS, np.round(np.abs(ml.relative_offsets(lib.episode(ep))).max(0), 2)
                                      .tolist(), strict=True))}


class FakeMini:
    """Receives the real writer's set_target calls (like feasibility e07's FakeMini) and keeps them."""

    def __init__(self):
        self.calls = []

    def set_target(self, **kw):
        self.calls.append((time.monotonic(), kw))


async def play_realtime(lib: ml.Library, ep: int) -> dict:
    """Published clip at scale 1 / speed 1 through Motion.run; compare the SDK calls with the dataset."""
    states = lib.episode(ep)
    from reachy_mini.motion.recorded_move import RecordedMove
    clip = RecordedMove(ml.episode_to_move(states, lib.fps, lib.rows[ep]["prompt"]))
    motion = Motion(track=False, libraries={ml.LIBRARY_NAME: type("Raw", (), {"get": staticmethod(lambda _n: clip)})()})
    motion.expression.ease.value = 1
    t = time.monotonic() - 4.0
    motion.step(t, DT)
    for _ in range(150):
        motion.step(motion.now + DT, DT)
    motion.now = time.monotonic()
    origin = np.array([getattr(motion.pose, f) for f in FIELDS])
    mini = FakeMini()
    spec = MoveSpec(ml.LIBRARY_NAME, str(ep), keep_gaze=True, auto=False)
    motion._play_spec(spec, 1.0, motion.now)
    started = motion.now
    duration = (len(states) - 1) / lib.fps
    task = asyncio.create_task(motion.run(mini))
    await asyncio.sleep(duration + 0.8)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    times = np.array([c[0] for c in mini.calls])
    heads = np.array([c[1]["head"] for c in mini.calls])
    ants = np.degrees(np.array([c[1]["antennas"] for c in mini.calls]))
    body = np.degrees(np.array([c[1]["body_yaw"] for c in mini.calls]))
    # Motion adds the clip's Euler offsets to its origin's Euler angles, so compare in that space.
    rpy = Rotation.from_matrix(heads[:, :3, :3]).as_euler("xyz", degrees=True)
    sent = np.column_stack([rpy, body, ants, heads[:, :3, 3]]) - origin
    # Dataset path on the call times, through the writer's own emulation (for the slew/clamp bend).
    rel = ml.relative_offsets(states)
    elapsed = times - started
    emu = ml.emulate_take(rel, lib.fps, origin=origin, tail_s=1.0)
    emu = {**emu, "played": emu["played"] - origin, "ideal": emu["ideal"] - origin}
    exp_played = np.column_stack([np.interp(elapsed, emu["t"], emu["played"][:, j]) for j in range(9)])
    exp_ideal = np.column_stack([np.interp(elapsed, emu["t"], emu["ideal"][:, j]) for j in range(9)])
    inside = elapsed <= duration
    corr = {f: round(float(np.corrcoef(sent[inside, i], exp_ideal[inside, i])[0, 1]), 3)
            for i, f in enumerate(FIELDS)
            if np.ptp(exp_ideal[inside, i]) > (0.001 if f in ml.LINEAR else 1.0)}
    gaps = np.diff(times) * 1000
    return {"episode": ep, "calls": len(mini.calls), "call_period_ms_p50": round(float(np.median(gaps)), 2),
            "call_period_ms_p95": round(float(np.percentile(gaps, 95)), 2),
            "antennas_unit": "radians in set_target, [right, left]",
            "sent_vs_emulated_max_during_clip": dict(zip(FIELDS, np.round(np.abs(sent[inside] - exp_played[inside])
                                                                        .max(0), 3).tolist(), strict=True)),
            "corr_sent_vs_dataset_during_clip": corr}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, nargs="+", default=list(DEFAULT_EPISODES))
    ap.add_argument("--realtime", action="store_true", help="also run Motion.run into a FakeMini (real time)")
    args = ap.parse_args(argv)
    lib = ml.load_library()
    out = []
    for ep in args.episodes:
        for fitted in (False, True):
            r = play_stepped(lib, ep, fitted=fitted)
            out.append(r)
            d = r["real_vs_ideal"]
            print(f"ep {ep:5d} {'fitted' if fitted else 'raw   '} scale {r['scale']:.2f} speed {r['speed']:.2f} | "
                  f"writer bend head {d['head_deg']:5.1f} deg, ears {d['ears_deg']:5.1f}, body {d['body_deg']:4.1f}, "
                  f"xyz {d['xyz_mm']:4.1f} mm | real-vs-emulator max "
                  f"{max(v for k, v in r['real_vs_emulator_max'].items() if k not in ml.LINEAR):.4f} deg | "
                  f"pitch authored {r['authored_peak']['pitch']:.0f} ideal {r['peak_ideal']['pitch']:.0f} "
                  f"commanded {r['peak_commanded']['pitch']:.0f} | {lib.rows[ep]['prompt'][:40]}")
    if args.realtime:
        for ep in args.episodes[:2]:
            r = asyncio.run(play_realtime(lib, ep))
            out.append(r)
            print(json.dumps(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
