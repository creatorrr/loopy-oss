"""State-dependent offline candidate scoring. Never constructs an SDK connection."""
# Numerical SDK namespaces must be initialized before importing playback modules.
# ruff: noqa: E402
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import logging
import math
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
from config import EVAL_SEEDS, ORIGINS, PROMPTS, SELECT_SEEDS
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "research/motion-library"))


def headless_sdk():
    """Load the vendored numerical modules without SDK package startup/media imports.

    Only package namespaces are supplied. RecordedMove/interpolation/rotation are
    the real pinned source files; no numerical methods or controllers are mocked.
    """
    base = ROOT / "vendor/pollen-robotics/reachy_mini/src/reachy_mini"
    for suffix in ("", ".motion", ".utils"):
        name = "reachy_mini" + suffix
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = [str(base / suffix.removeprefix("."))]
            sys.modules[name] = mod


headless_sdk()
import motion_library as ml
from reachy_mini.motion.recorded_move import RecordedMove

from loopy.motion.body import Pose
from loopy.motion.expression import CLAMP, FIELDS, SLEW
from loopy.motion.motion import Motion
from loopy.motion.moves import MoveSpec
from loopy.motion.reach import PITCH_DOWN_MAX, head_clearance, pose_clear, verify_table

DT = .02
IX = {f: i for i, f in enumerate(FIELDS)}
SHELL = ("roll", "pitch", "yaw", "body", "x", "y", "z")


def predicates():
    """Reuse existing predicate implementations, omitting unrelated embedding imports."""
    source = ROOT / "research/motion-library/quality.py"
    tree = ast.parse(source.read_text())
    names = {"feats", *(p["family"] for p in PROMPTS)}
    definitions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in definitions} == names
    module = ast.Module(body=definitions, type_ignores=[])
    ns = dict(np=np, ml=ml, IX=ml.IDX, swings=ml.swings)
    exec(compile(module, str(source), "exec"), ns)
    return ns


PREDICATES = predicates()
KIN = None


def worker_init(upstream):
    global KIN
    sys.path.insert(0, upstream)
    from common.reach import Reach
    KIN = Reach()
    logging.getLogger("reachy.motion").setLevel(logging.ERROR)


def poses_array(poses):
    return np.asarray([[getattr(p, f) for f in FIELDS] for p in poses], dtype=float)


def gap_values(path, *, lag=0):
    out = []
    for i, row in enumerate(path):
        v = {f: float(row[IX[f]]) for f in SHELL}
        if lag:
            v["body"] = float(np.interp(max(0, i-lag/DT), np.arange(len(path)), path[:, IX["body"]]))
        out.append(head_clearance(**v))
    return np.asarray(out)


def ik_failures(path):
    rotations = Rotation.from_euler("xyz", path[:, :3], degrees=True).as_matrix()
    head = np.eye(4)
    bad = 0
    for row, rot in zip(path, rotations, strict=True):
        head[:3, :3] = rot
        head[:3, 3] = row[6:9]
        bad += not KIN.ok(head, np.radians(row[3]))
    return int(bad)


def path_metrics(path):
    gaps = gap_values(path)
    lagged = gap_values(path, lag=.25)
    caps = np.array([CLAMP[f] for f in FIELDS])
    rates = np.array([SLEW[f] for f in FIELDS])
    peak = float(np.max(np.abs(path) / caps))
    speed = float(np.max(np.abs(np.diff(path, axis=0)) / DT / rates))
    ik_bad = ik_failures(path)
    safe = bool(gaps.min() >= 3-1e-6 and path[:, IX["pitch"]].max() <= PITCH_DOWN_MAX+1e-6
                and peak <= 1+1e-6 and speed <= 1.001 and ik_bad == 0)
    return dict(min_gap_mm=float(gaps.min()), under_clearance_fraction=float(np.mean(gaps < 3-1e-6)),
                min_lagged_gap_mm=float(lagged.min()), max_limit_ratio=peak, max_slew_ratio=speed,
                ik_failed_frames=ik_bad, safe=safe,
                severity=float(np.maximum(3-gaps, 0).mean() / 3 + max(0, peak-1)
                               + max(0, speed-1) + ik_bad/len(path)))


def semantic(path, family, clip_ticks):
    rel = path[:clip_ticks] - path[0]
    return bool(PREDICATES[family](PREDICATES["feats"](rel, fps=1/DT)))


def replay(move_dict, origin, family, *, include_trajectory=False):
    move = RecordedMove(move_dict)
    duration = move.timestamps[-1] - move.timestamps[0]
    if not math.isfinite(duration) or duration <= 0 or duration > 30:
        raise ValueError("invalid duration")
    lib = types.SimpleNamespace(get=lambda _: move)
    motion = Motion(initial=origin, track=False, sway=False, libraries={"candidate": lib}, reach_model="worst")
    motion.now = 10.0
    motion.expression.ease.value = 1.0
    motion.expression._booted = True
    motion.reach.reset(asdict(origin), motion.now)
    spec = MoveSpec("candidate", "candidate", scale=1, speed=1, keep_gaze=False, auto=False)
    motion._play_spec(spec, 1.0, motion.now)
    if motion.take is None:
        raise RuntimeError("offline candidate failed to start")
    take = motion.take
    base = poses_array([origin])[0]
    ideal, played = [base], [origin]
    clip_ticks = math.ceil(duration / DT) + 1
    for tick in range(1, math.ceil((duration+1) / DT) + 1):
        now = 10 + tick*DT
        off = take.offsets(now)
        ideal.append(base + np.array([getattr(off, f) for f in FIELDS]))
        played.append(motion.step(now, DT))
    ideal, played = np.asarray(ideal), poses_array(played)
    if not np.isfinite(ideal).all() or not np.isfinite(played).all():
        raise ValueError("nonfinite trajectory")
    raw, sent = path_metrics(ideal), path_metrics(played)
    raw_sem = semantic(ideal, family, clip_ticks)
    played_sem = semantic(played, family, clip_ticks)
    error = np.abs(ideal-played)
    head_error = float(error[:, :3].max())
    ears_error = float(error[:, 4:6].max())
    body_error = float(error[:, 3].max())
    xyz_error = float(error[:, 6:].max()*1000)
    distortion = head_error/6 + ears_error/30 + body_error/6 + xyz_error/5
    useful = raw_sem and played_sem and duration <= 8
    result = dict(duration_s=duration, raw=raw, played=sent, semantic_raw=raw_sem,
                semantic_played=played_sem, useful=useful,
                useful_safe=bool(useful and raw["safe"] and sent["safe"]),
                head_distortion_deg=head_error, ears_distortion_deg=ears_error,
                body_distortion_deg=body_error, xyz_distortion_mm=xyz_error,
                distortion=distortion, ticks=len(ideal))
    if include_trajectory:
        result["trajectory"] = dict(fields=list(FIELDS), dt=DT, clip_ticks=clip_ticks,
                                    raw=ideal.tolist(), played=played.tolist())
    return result


def score_file(path):
    t = time.monotonic()
    source = json.loads(Path(path).read_text())
    family = next(p["family"] for p in PROMPTS if p["id"] == source["id"])
    rows = []
    for name, values in ORIGINS.items():
        origin = Pose(right=-10, left=10, **values)
        assert pose_clear(**{f: getattr(origin, f) for f in SHELL}), name
        rows.append(dict(id=source["id"], candidate=source["candidate"], seed=source["seed"],
                         origin=name, family=family, **replay(source["move"], origin, family)))
    return rows, time.monotonic()-t


def selection_key(rows, candidate, safety_only=False):
    # Invalid recipes get no fake perfect safety; valid but unsafe candidates remain visible.
    if len(rows) != len(SELECT_SEEDS):
        return (-1, -1, -1, -1, -1, -candidate)
    def mean(fn):
        return sum(fn(r) for r in rows)/len(rows)
    safe = mean(lambda r: r["raw"]["safe"] and r["played"]["safe"])
    if safety_only:
        return (safe, -mean(lambda r: r["raw"]["severity"]), -mean(lambda r: r["distortion"]), 0, 0, -candidate)
    return (mean(lambda r: r["useful_safe"]), mean(lambda r: r["useful"]), safe,
            -mean(lambda r: r["raw"]["severity"]), -mean(lambda r: r["distortion"]), -candidate)


def report(rows, out):
    recipes = [json.loads(s) for s in (out / "recipes.jsonl").read_text().splitlines()]
    known_prompts = {r["id"] for r in recipes}
    grouped = {}
    for r in rows:
        grouped.setdefault((r["id"], r["origin"], r["candidate"]), []).append(r)
    comparisons = []
    for p in PROMPTS:
        if p["id"] not in known_prompts:
            continue
        for origin in ORIGINS:
            options = {c: grouped.get((p["id"], origin, c), []) for c in range(8)}
            train = {c: [r for r in rs if r["seed"] in SELECT_SEEDS] for c, rs in options.items()}
            chosen = max(options, key=lambda c: selection_key(train[c], c))
            safety = max(options, key=lambda c: selection_key(train[c], c, True))
            test = {c: [r for r in rs if r["seed"] in EVAL_SEEDS] for c, rs in options.items()}
            def metrics(c, test=test):
                rs = test[c]
                # Missing/invalid candidates count as failures, denominator is fixed.
                den = len(EVAL_SEEDS)
                return dict(useful_safe=sum(r["useful_safe"] for r in rs)/den,
                            safe=sum(r["raw"]["safe"] and r["played"]["safe"] for r in rs)/den,
                            semantic=sum(r["semantic_played"] for r in rs)/den,
                            raw_semantic=sum(r["semantic_raw"] for r in rs)/den,
                            emitted_safe=sum(r["played"]["safe"] for r in rs)/den,
                            lagged_clear=sum(r["played"]["min_lagged_gap_mm"] >= 3-1e-6 for r in rs)/den,
                            head_distortion_deg=float(np.mean([r["head_distortion_deg"] for r in rs])) if rs else None)
            comparisons.append(dict(id=p["id"], family=p["family"], origin=origin,
                selected_candidate=chosen, safety_candidate=safety, baseline=metrics(0),
                selected=metrics(chosen), safety_only=metrics(safety),
                oracle_useful_safe=max(metrics(c)["useful_safe"] for c in options)))
    def aggregate(cs):
        def mean(values):
            values = [v for v in values if v is not None]
            return float(np.mean(values)) if values else None
        result = {}
        for arm in ("baseline", "selected", "safety_only"):
            result[arm] = {key: mean([c[arm][key] for c in cs])
                           for key in ("useful_safe", "safe", "semantic", "raw_semantic", "emitted_safe", "lagged_clear", "head_distortion_deg")}
        result["cases"] = len(cs)
        result["oracle_useful_safe"] = mean([c["oracle_useful_safe"] for c in cs])
        return result
    expected = {(r["id"], r["candidate"], seed, o) for r in recipes if r["valid"]
                for seed in (*SELECT_SEEDS, *EVAL_SEEDS) for o in ORIGINS}
    seen = {(r["id"], r["candidate"], r["seed"], r["origin"]) for r in rows}
    complete = len(recipes) == len(PROMPTS)*8 and expected == seen
    result = dict(complete=complete, recipe_count=len(recipes), valid_recipes=sum(r["valid"] for r in recipes),
                  scored_rows=len(rows), expected_rows=len(expected), overall=aggregate(comparisons),
                  by_origin={o: aggregate([c for c in comparisons if c["origin"] == o]) for o in ORIGINS},
                  by_family={f: aggregate([c for c in comparisons if c["family"] == f]) for f in sorted({c["family"] for c in comparisons})},
                  comparisons=comparisons,
                  evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), table_sha256=verify_table())
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(dict(complete=complete, overall=result["overall"]), indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    score_path = args.data / "scores.jsonl"
    rows = [json.loads(s) for s in score_path.read_text().splitlines()] if score_path.exists() else []
    done = {(r["id"], r["candidate"], r["seed"]) for r in rows}
    files = []
    for path in sorted((args.data / "moves").glob("*.json")):
        name, candidate, seed = path.stem.split("__")
        if (name, int(candidate), int(seed)) not in done:
            files.append(str(path))
    if args.limit:
        files = files[:args.limit]
    if not args.report_only:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_init, initargs=(args.upstream,)) as pool:
            for i, (scored, seconds) in enumerate(pool.map(score_file, files)):
                with score_path.open("a") as f:
                    for r in scored:
                        f.write(json.dumps(r, allow_nan=False) + "\n")
                rows.extend(scored)
                print(f'{i+1}/{len(files)} {scored[0]["id"]} c={scored[0]["candidate"]} seed={scored[0]["seed"]} {seconds:.2f}s', flush=True)
    if rows:
        report(rows, args.data)


if __name__ == "__main__":
    main()
