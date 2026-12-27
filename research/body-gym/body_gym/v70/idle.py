"""Minutes in which nobody needs Loopy: what it did second by second, and how much of the time it moved at all.

Here it sees the room as in Play. ``Eyes`` draws what its camera would, about once a second, and ``perception.curios`` finds what there is to
look at in that. Nothing tells it where the things are, or that one of them moves.

    python -m body_gym.v70.idle OUT --seeds 20100-20107 [--beside] [--seconds 240]
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from loopy.perception.curios import Curios
from loopy.perception.fusion import Calibration

from .contract import DELAYS, HZ, MOTION_EVERY
from .episodes import assets, named, play
from .perceived import Perception
from .situation import own_time
from .stage import Stage, pose_at

FAST_DPS, CLEAR_DEG, ONE_S = 7.0, 7.0, 1.2  # a head this fast that gets this far has made a clear movement, and pauses shorter than this do not end it
STILL_DPS, EARS_DPS = 2.0, 12.0  # and any slower nobody sees that it moves


class Eyes:
    """``perceived`` and what there is to look at, from drawn pictures. For ``arena.run(perceive=)``. With ``contact`` it also knows who looks into
    its eyes: whoever does not work at that moment."""

    def __init__(self, situation, contact=False):
        self.works = {a.id: [(b, e) for b, e, name in a.actions if name == "away"] for a in situation.actors if a.kind == "person"} if contact else {}
        self.stage = Stage(situation)
        self.stage.residents = []  # whoever is painted on the wall is no company
        self.see = Perception(situation, self.stage)
        mount = np.eye(4)
        mount[:3, :3], mount[:3, 3] = self.stage.mount[:3, :3], self.stage.mount[:3, 3]
        self.curios, self.taken = Curios(Calibration(self.stage.K, None, *self.stage.size, mount)), 0

    def __call__(self, situation, t, poses):
        scene = self.see.at(t, poses)
        people = [SimpleNamespace(id=s.id, bearing=s.bearing, elevation=s.elevation, distance=s.distance, seen_at=t - s.ago) for s in scene.sights if s.kind == "person"]
        while self.taken / 15 <= t - DELAYS.sight:
            at, self.taken = self.taken / 15, self.taken + 1
            if at >= self.curios.next - 0.1:
                self.curios.see(at, self.stage.picture(at, poses)[..., ::-1], tuple(pose_at(poses, at)), people)
        for s in scene.sights:
            if s.moves and (spells := self._spells(s)):
                s.moves["contact"] = 0.0 if any(b <= t - DELAYS.sight < e for b, e in spells) else t - DELAYS.sight - max((e for _, e in spells if e <= t - DELAYS.sight), default=-2.0)
        return replace(scene, sights=[s for s in scene.sights if s.kind == "person"], spots=self.curios.spots, light=self.curios.light, window=self.curios.window)


    def _spells(self, s):
        """When whoever is seen there works. There is nobody else beside them."""
        return next(iter(self.works.values()), None) if s.kind == "person" else None


def movements(trace):
    """[(from, to, degrees, name)] of every clear movement of the head, and the share of time in which nothing moved."""
    pose = np.stack([np.convolve(np.pad(x, 4, "edge"), np.ones(9) / 9, "valid") for x in trace.poses.T], 1)
    speed = np.abs(np.gradient(pose, 1 / HZ, axis=0))
    fast = np.flatnonzero(speed[:, :3].max(1) > FAST_DPS)
    spans = []
    for i in fast.tolist():
        if spans and i - spans[-1][1] < ONE_S * HZ:
            spans[-1][1] = i
        else:
            spans.append([i, i])
    out = []
    for a, b in spans:
        far = float(np.ptp(pose[a:b + 1, :3], axis=0).max())
        if far >= CLEAR_DEG:
            playing = max((r for r in trace.doing if r["t"] <= b / HZ), key=lambda r: r["t"], default=dict(skill="still"))["skill"]
            out.append((round(a / HZ, 1), round(b / HZ, 1), round(far, 1), playing))
    still = (speed[:, :3].max(1) < STILL_DPS) & (speed[:, 4:6].max(1) < EARS_DPS)
    return out, float(still.mean())


def told(trace):
    """One line for everything the body began by itself."""
    return [f"{r['t']:6.1f}  {r['skill']:11} {'' if r['bearing'] is None else format(r['bearing'], '+.0f'):>4}  {r['about']:10} {r['mood']:10} size {r['intensity']:.2f} hold {r['hold_s']:4.1f}  {r['note']}"
            for r in trace.issued if r["phase"] == "start"]


def watch(seed, beside, seconds, controller="body_gym.v70.watch:RulesController", out=None, works=(18, 50), contact=False):
    situation = own_time("train", seed, assets()[0], beside, seconds, works)
    judge = named(controller)()
    _, _, trace = play(situation, judge, perceive=Eyes(situation, contact))
    moves, still = movements(trace)
    minutes = seconds / 60
    ears = np.abs(np.diff(trace.poses[::MOTION_EVERY, 4:6], axis=0)).max(1) * HZ / MOTION_EVERY > 40
    row = dict(seed=seed, beside=beside, persona=situation.persona, moves=round(len(moves) / minutes, 2), still=round(still, 3),
               busiest=max(sum(a <= m[0] < a + 60 for m in moves) for a in range(0, max(1, int(seconds) - 59), 5)),
               ear_strokes=round(float((np.diff(ears.astype(int)) > 0).sum()) / minutes, 1),
               kinds={k: sum(r["skill"] == k and r["phase"] == "start" for r in trace.issued) for k in sorted({r["skill"] for r in trace.issued})})
    if out:
        import pickle

        name = Path(out) / f"{seed}{'b' * beside}"
        name.with_suffix(".pkl").write_bytes(pickle.dumps((situation, trace)))
        name.with_suffix(".txt").write_text("\n".join([json.dumps(row), *told(trace), *(f"moved {m}" for m in moves)]) + "\n")
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", default="20100-20107")
    p.add_argument("--beside", action="store_true", help="with somebody who works and looks up now and then")
    p.add_argument("--works", type=float, nargs=2, default=(18, 50), help="seconds for which they work before they look up again")
    p.add_argument("--contact", action="store_true", help="it can tell when they look into its eyes")
    p.add_argument("--seconds", type=float, default=240.0)
    p.add_argument("--controller", default="body_gym.v70.watch:RulesController")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    first, _, last = a.seeds.partition("-")
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(partial(watch, beside=a.beside, seconds=a.seconds, controller=a.controller, out=a.out, works=tuple(a.works), contact=a.contact), range(int(first), int(last or first) + 1)))
    for row in rows:
        print(json.dumps(row))
    for key in ("moves", "still", "busiest", "ear_strokes"):
        x = np.array([r[key] for r in rows], float)
        half = 1.96 * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else 0.0
        print(f"{key:12} {x.mean():.2f} +- {half:.2f}  ({x.min():.2f} to {x.max():.2f}, {len(x)} scenes)")


if __name__ == "__main__":
    main()
