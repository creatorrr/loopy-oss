"""Offline off-vs-on comparison for the body-yaw gaze assist (reachy_assist). No robot I/O.

    python research/measurements/body_assist_sim.py [--json OUT] [--compare REV]

Drives the real writer (Motion.step at 50 Hz) with simulated face detections, an
embodied look and an object track, once with ``body_assist`` off and once on, and
reports time to face, body travel, body motions and reversals, and the minimum
predicted head-shell clearance (reachy_reach) over every command, against this tick's
body and against the body as commanded 0.25 s earlier (the lagged-body model).

``--compare REV`` also runs the flag-off scenarios on the code at git revision REV
(default origin/main) in a subprocess and checks the commanded paths are identical.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DT = .02
T0 = 10.0
STEP_AT = 1.0  # seconds after the start at which a step target appears


def _motion(assist: bool | None):
    """assist None: construct without the keyword, for revisions that predate it."""
    from loopy.perception.attention import GazeFollower
    from loopy.motion.motion import Motion

    motion = Motion(sway=False) if assist is None else Motion(sway=False, body_assist=assist)
    motion.gaze_follower = GazeFollower(max_speed=18)  # loopy_app's default --tracking-speed
    motion.object_follower = GazeFollower(max_speed=18)
    motion.expression.ease.value = 1
    permitted = set()
    motion.effect_permitted = lambda effect: effect is None or effect.id in permitted
    motion.step(T0, DT)
    return motion, permitted


def _effect(ident):
    from loopy.runtime.runtime import Channel, Effect, Scope, Source

    return Effect(ident, Scope(1, 0), Source.EMBODIED, Channel.MOTION, "look_at", 1e9)


def _face_step(motion, t, yaw, pitch):
    from loopy.perception.attention import Candidate, Observation

    now = motion.now + DT
    if round(now / DT) % 5 == 0:
        motion.observation = Observation(round(now * 1000), now, (Candidate(.4, .3, .2, .3, .9, yaw, pitch),))
    return motion.step(now, DT)


def _step_target(yaw, pitch, seconds=8.0):
    def target(t):
        return (0.0, pitch) if t < STEP_AT else (yaw, pitch)
    return target


SCENARIOS = {
    # name: (kind, target(t) -> (yaw, pitch), seconds, tolerance for "faced")
    "face 45 level": ("face", _step_target(45, 0), 8.0, 2.5),
    "face 60 level": ("face", _step_target(60, 0), 8.0, 2.5),
    "face 45 pitch 10": ("face", _step_target(45, 10), 8.0, 2.5),
    "face 60 pitch 10": ("face", _step_target(60, 10), 8.0, 2.5),
    "face -60 pitch 10": ("face", _step_target(-60, 10), 8.0, 2.5),
    "ER look 60 pitch 10 (6 s hold)": ("look", _step_target(60, 10), 6.0, .5),
    "ER look 45 level (6 s hold)": ("look", _step_target(45, 0), 6.0, .5),
    "ER look 60 pitch 10 (1.5 s hold, app default)": ("look1.5", _step_target(60, 10), 8.0, .5),
    "track 60 pitch 5": ("track", _step_target(60, 5), 8.0, .5),
    "sweep 0>60>-60>0 at 10 deg/s": ("face", lambda t: (_sweep(t), 0.0), 26.0, 2.5),
    "hover 29+-2.5 level": ("face", lambda t: (0.0 if t < STEP_AT else 29 + 2.5 * math.sin(2 * math.pi * .4 * t), 0.0),
                            25.0, None),
    "hover 16+-2.5 pitch 10": ("face", lambda t: (0.0 if t < STEP_AT else 16 + 2.5 * math.sin(2 * math.pi * .4 * t),
                                                  10.0), 25.0, None),
    "out 60 then back to 0": ("face", lambda t: (0.0 if t < STEP_AT or t >= 9 else 60.0, 0.0), 16.0, None),
}


def _sweep(t):
    t = max(0.0, t - STEP_AT)
    if t < 6:
        return 10 * t
    if t < 18:
        return 60 - 10 * (t - 6)
    return min(0.0, -60 + 10 * (t - 18))


def run(name, assist):
    """One scenario: the commanded path and the target at each tick."""
    kind, target, seconds, _tol = SCENARIOS[name]
    motion, permitted = _motion(assist)
    poses, targets = [], []
    effect = None
    for i in range(round(seconds / DT)):
        t = (i + 1) * DT
        yaw, pitch = target(t)
        if kind == "face":
            pose = _face_step(motion, t, yaw, pitch)
        else:
            if effect is None and t >= STEP_AT:
                effect = _effect(f"sim-{kind}")
                permitted.add(effect.id)
                if kind.startswith("look"):
                    motion.look_at(yaw, pitch, effect=effect, ttl=float(kind[4:] or 6))
                else:
                    motion.track_at(yaw, pitch, effect=effect, ttl=seconds)
            if kind == "track" and effect is not None:
                motion.update_track(effect, yaw, pitch, motion.now)
            pose = _face_step(motion, t, 0.0, 0.0)  # a face straight ahead, which the look supersedes
        poses.append(tuple(getattr(pose, f) for f in ("roll", "pitch", "yaw", "body", "x", "y", "z")))
        targets.append((yaw, pitch))
    return poses, targets


def metrics(name, poses, targets):
    from loopy.motion.assist import BODY_LAG_S
    from loopy.motion.reach import head_clearance

    _kind, _target, _seconds, tol = SCENARIOS[name]
    clearance = [head_clearance(*p) for p in poses]
    body = [p[3] for p in poses]
    # Against the body as commanded BODY_LAG_S earlier (the lagged-body model, cross-review S4).
    lag = round(BODY_LAG_S / DT)
    lagged = [head_clearance(*p[:3], body[max(0, i - lag)], *p[4:]) for i, p in enumerate(poses)]
    v = [(b - a) / DT for a, b in zip(body, body[1:], strict=False)]
    moving = [abs(x) > .5 for x in v]
    motions = sum(1 for i, m in enumerate(moving) if m and (i == 0 or not moving[i - 1]))
    signs = [math.copysign(1, x) for x, m in zip(v, moving, strict=True) if m]
    out = {
        "min_clearance_mm": round(min(clearance), 2),
        "min_clearance_lagged_body_mm": round(min(lagged), 2),
        "body_travel_deg": round(sum(abs(x) * DT for x in v), 1),
        "body_motions": motions,
        "body_reversals": sum(1 for a, b in zip(signs, signs[1:], strict=False) if a != b),
        "max_body_deg": round(max(abs(b) for b in body), 1),
        "max_body_speed": round(max((abs(x) for x in v), default=0.0), 1),
        "max_body_accel": round(max((abs(b - a) / DT for a, b in zip(v, v[1:], strict=False)), default=0.0), 1),
        "final_yaw": round(poses[-1][2], 1),
        "final_body": round(poses[-1][3], 1),
        "final_pitch": round(poses[-1][1], 1),
    }
    if tol is not None:
        yaw, pitch = targets[-1]
        err = [abs(p[2] - yaw) for p in poses]
        start = round(STEP_AT / DT)
        faced = next((i for i in range(start, len(poses)) if err[i] <= tol), None)
        out["time_to_face_s"] = None if faced is None else round((faced - start + 1) * DT, 2)
        out["faced_s"] = round(sum(e <= tol for e in err) * DT, 2)
        out["final_yaw_error"] = round(err[-1], 1)
        out["final_pitch_error"] = round(abs(poses[-1][1] - pitch), 1)
    if name.startswith("sweep"):
        errs = [abs(p[2] - t[0]) for p, t in zip(poses, targets, strict=True)]
        out["sweep_mean_yaw_error"] = round(sum(errs) / len(errs), 1)
        out["sweep_max_yaw_error"] = round(max(errs), 1)
        del out["time_to_face_s"], out["final_yaw_error"], out["final_pitch_error"], out["faced_s"]
    return out


def tick_cost(assist):
    motion, _ = _motion(assist)
    start = time.perf_counter()
    for i in range(500):
        _face_step(motion, i * DT, 60.0 if i > 50 else 0.0, 5.0)
    return (time.perf_counter() - start) / 500 * 1000


def _paths_off(names):
    return {name: run(name, None)[0] for name in names}


def compare(rev: str) -> dict:
    """Flag-off paths here vs the writer at ``rev``, tick for tick."""
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.run(["git", "-C", str(ROOT), "archive", rev], check=True, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", tmp], input=archive, check=True)
        code = ("import json, sys; sys.path.insert(0, sys.argv[1]); sys.path.insert(1, sys.argv[2]); "
                "import body_assist_sim as s; print(json.dumps(s._paths_off(list(s.SCENARIOS))))")
        result = subprocess.run([sys.executable, "-c", code, tmp, str(Path(__file__).parent)],
                                check=True, capture_output=True, text=True, cwd=tmp)
    theirs = json.loads(result.stdout)
    ours = {name: run(name, False)[0] for name in SCENARIOS}
    worst = max(abs(a - b) for name in SCENARIOS for pa, pb in zip(ours[name], theirs[name], strict=True)
                for a, b in zip(pa, pb, strict=True))
    return {"revision": rev, "scenarios": len(SCENARIOS), "max_abs_difference": worst,
            "identical": all(len(ours[n]) == len(theirs[n]) for n in SCENARIOS) and worst == 0.0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path, help="write the results here")
    parser.add_argument("--compare", nargs="?", const="origin/main", help="check flag-off against a git revision")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT / "src"))
    import loopy.motion.assist as ra

    results = {"parameters": {k: getattr(ra, k) for k in (
        "GAZE_YAW_MAX", "LEAD_DEG", "LEAD_S", "COMFORT_DEG", "RETURN_DWELL_S", "SPEED", "ACCEL", "BODY_MAX", "REL_MAX")},
        "tracking_speed_deg_s": 18, "scenarios": {}}
    for name in SCENARIOS:
        row = {}
        for label, assist in (("off", False), ("on", True)):
            poses, targets = run(name, assist)
            row[label] = metrics(name, poses, targets)
        results["scenarios"][name] = row
    results["tick_ms"] = {"off": round(tick_cost(False), 3), "on": round(tick_cost(True), 3)}
    if args.compare:
        results["flag_off_vs"] = compare(args.compare)
    cols = ("time_to_face_s", "faced_s", "final_yaw_error", "final_pitch_error", "body_travel_deg", "body_motions",
            "body_reversals", "max_body_deg", "min_clearance_mm", "min_clearance_lagged_body_mm")
    print("| scenario | assist | " + " | ".join(cols) + " |")
    print("|---|---|" + "---|" * len(cols))
    for name, row in results["scenarios"].items():
        for label in ("off", "on"):
            m = row[label]
            print(f"| {name} | {label} | " + " | ".join(str(m.get(c, "")) for c in cols) + " |")
    for name, row in results["scenarios"].items():
        if name.startswith("sweep"):
            print(name, {k: (row["off"][k], row["on"][k]) for k in ("sweep_mean_yaw_error", "sweep_max_yaw_error")})
    print("tick ms", results["tick_ms"])
    if args.compare:
        print("flag off vs", results["flag_off_vs"])
    if args.json:
        args.json.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
