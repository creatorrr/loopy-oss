"""Stress archived conversations with synthetic writer timing. Never connects to a robot."""

import json
import sys
from dataclasses import astuple
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from loopy.motion.body import Pose
from loopy.motion.body_policy import BodyPolicy
from loopy.motion.reach import WriterCheck

from ..runtime import RATE, rehearse
from .linkage import controls, initialized
from .motion_check import pilot
from .writer_curve import checked


def schedules(n, rng):
    # One unperturbed start and twelve settling ticks, just like linkage.replay.
    steps = np.arange(n + 13, dtype=float) * 0.02
    yield "nominal", steps
    for ms in (1, 3):
        y = steps.copy()
        y[1:n] += rng.uniform(-ms, ms, n - 1) * 0.001
        yield f"jitter-{ms}", y
    yield "miss-one", np.delete(steps, n // 2)


def jerk(trace, times, scale=1):
    """Use divided differences about their actual midpoints, including the edges."""
    y = np.pad(trace / scale, ((3, 3), (0, 0)), mode="edge")
    t = np.r_[[-0.06, -0.04, -0.02], times, times[-1] + np.array([0.02, 0.04, 0.06])]
    for _ in range(3):
        y = np.diff(y, axis=0) / np.diff(t)[:, None]
        t = (t[1:] + t[:-1]) / 2
    return float(np.sqrt(np.mean(y**2)))


def run_writer(path, times):
    w = initialized(Pose(*path[0]))
    w.motion.reach = WriterCheck("refined")
    # Use the actual elapsed-time sampler. The archived observations are always
    # fresh in this isolated path test; no new choices happen while it plays.
    policy = SimpleNamespace(
        samples=tuple(Pose(*r) for r in path),
        active=lambda: True,
        precise_request=object(),
        started=0.6,
        effect=None,
        request_owns_body=lambda: False,
        can_follow_face=lambda now: False,
    )
    policy.sample = lambda now, hold: BodyPolicy.sample(policy, now, hold)
    w.motion.body_policy = policy
    # Writer.step uses 20 ms internally. Interpose the same production method
    # with the simulated elapsed interval and keep all its linkage calculations.
    step = w.motion.step
    dt = 0.02
    w.motion.step = lambda now, _: step(now, dt)
    cmd = [astuple(w.motion.pose)]
    positions = [astuple(w.measured)]
    joints = [controls(w)]
    for now, interval in zip(times[1:], np.diff(times), strict=True):
        dt = float(interval)
        w.step(float(0.6 + now))
        cmd.append(astuple(w.motion.pose))
        positions.append(astuple(w.measured))
        joints.append(controls(w))
    return np.array(cmd), np.array(positions), np.array(joints)


def run(out, prior):
    rng = np.random.default_rng(1061)
    options = json.loads((out / "selection.json").read_bytes())["args"]
    check = WriterCheck("refined")
    rows = {}
    for key, pose, action in pilot(prior):
        x, packet = rehearse(action, pose, pose, check)
        y, _ = checked(x, packet, pose, check, **options)
        for name, ts in schedules(len(x), rng):
            base, candidate = [run_writer(p, ts) for p in (x, y)]
            ratios = {
                k: jerk(b, ts, scale) / jerk(a, ts, scale)
                for k, a, b, scale in zip(
                    ("command", "writer", "servo"),
                    base,
                    candidate,
                    (RATE, RATE, 1),
                    strict=True,
                )
            }
            rows.setdefault(name, []).append(dict(key=key, **ratios))
    summary = {
        k: {
            j: dict(
                median=float(np.median([r[j] for r in v])),
                improved=sum(r[j] < 1 for r in v),
                maximum=max(r[j] for r in v),
            )
            for j in ("command", "writer", "servo")
        }
        for k, v in rows.items()
    }
    ref = json.loads((out / "motion-archive.json").read_bytes())
    for a, b in zip(ref, rows["nominal"], strict=True):
        assert a["key"] == b["key"]
        for field in ("command", "writer", "servo"):
            np.testing.assert_allclose(a[field], b[field], atol=1e-6)
    (out / "jitter.json").write_text(
        json.dumps(dict(summary=summary, rows=rows), allow_nan=False, indent=2)
    )
    print(summary)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
