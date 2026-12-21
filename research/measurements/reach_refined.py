"""The refined head-shell clearance model: a servo model fitted to recorded sessions, and its table.

No robot. Offline analysis, fitting and tables only (coal and mujoco from the app's .venv, as
head_reach.py):

    .venv/bin/python research/measurements/reach_refined.py grid      # mesh gaps over physical poses (cached, ~30 min)
    .venv/bin/python research/measurements/reach_refined.py table     # writes assets/reach/head_clearance_refined.npz
    .venv/bin/python research/measurements/reach_refined.py fit       # servo model fit + held-out residuals (JSON report)
    .venv/bin/python research/measurements/reach_refined.py replay    # every recorded session through the refined model
    .venv/bin/python research/measurements/reach_refined.py reach     # recovered reach vs worst case and b6104c6

The worst-case table (head_reach.py, ``assets/reach/head_clearance.npz``) takes, for every
command, the smallest mesh gap over one fixed set of physical poses (pitch 2-6 deg deeper, z
0.7-3 mm lower, x 0-6 mm back, yaw +-7 deg). The refined model instead follows the writer's own
command history (``reachy_servo.ServoModel``) to a *box* of physical poses the head may be in
now, per axis, and asks this table for the smallest mesh gap over that box.

The table is in physical units and model-agnostic: each node is the smallest raw-mesh gap over a
fixed window of physical poses around it (``WINDOWS``), lowered wherever interpolating between
nodes would read more than that on the fine grid in between. Yaw is indexed by the box's outer
edge (the side away from the body, after mirroring), with the window reaching back toward the
body; the other axes by the box's centre. A box wider than a window is split (reachy_reach).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import sys
from datetime import UTC, datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))

import head_reach as hr  # noqa: E402 - the mesh model and its cache live there

OUT = ROOT / "assets" / "reach" / "head_clearance_refined.npz"
# Physical poses measured with the mesh (turning the other way is the mirror image, roll flipped).
GRID = {
    "rel_yaw": np.arange(0, 82.1, 1.0),
    "pitch": np.arange(-42, 34.1, 1.0),
    "roll": np.arange(-20, 20.1, 5.0),
    "z_mm": np.arange(-18, 0.1, 1.0),
    "x_mm": np.arange(-32, 28.1, 2.0),
}


def _grid_key(scene: Path) -> str:
    from importlib.metadata import PackageNotFoundError, version
    try:
        sdk = version("reachy-mini")
    except PackageNotFoundError:
        sdk = "unknown"
    blob = json.dumps({"axes": {k: v.tolist() for k, v in GRID.items()}, "sdk": sdk, "scene": scene.name,
                       "head_z": hr.HEAD_Z, "model": "raw visual meshes, xl_330 vs body_top_3dprint, coal"})
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _grid_row(ij: tuple[int, int]) -> tuple[int, int, np.ndarray]:
    i, j = ij
    rel, pitch = float(GRID["rel_yaw"][i]), float(GRID["pitch"][j])
    out = np.empty((len(GRID["roll"]), len(GRID["z_mm"]), len(GRID["x_mm"])), np.float32)
    for a, roll in enumerate(GRID["roll"]):
        for b, z in enumerate(GRID["z_mm"]):
            for c, x in enumerate(GRID["x_mm"]):
                out[a, b, c] = hr._model(hr.pose(x=float(x), z=float(z), roll=float(roll), pitch=pitch, yaw=rel)) * 1000
    return i, j, out


def phys_grid(jobs: int = 31, *, refresh: bool = False) -> np.ndarray:
    """Mesh gap (mm) over GRID: (yaw - body, pitch, roll, z, x) of the physical pose. Cached (~55k CPU-s)."""
    scene = hr.mjcf()
    path = hr.CACHE / f"phys-grid-{_grid_key(scene)}.npz"
    if path.exists() and not refresh:
        with np.load(path) as data:
            return np.asarray(data["gap_mm"])
    shape = tuple(len(a) for a in GRID.values())
    grid = np.full(shape, np.nan, np.float32)
    tasks = list(itertools.product(range(shape[0]), range(shape[1])))
    with Pool(jobs, initializer=hr._init, initargs=(scene,)) as pool:
        for n, (i, j, row) in enumerate(pool.imap_unordered(_grid_row, tasks, chunksize=2), 1):
            grid[i, j] = row
            if n % 250 == 0 or n == len(tasks):
                print(f"  phys grid {n}/{len(tasks)}", flush=True)
    assert not np.isnan(grid).any()
    hr.CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, gap_mm=grid, **{f"axis_{k}": v for k, v in GRID.items()})
    return grid


def grid_cmd(args) -> int:
    grid = phys_grid(args.jobs, refresh=args.refresh)
    print(f"phys grid {grid.shape}: min {grid.min():.2f} max {grid.max():.2f} mm")
    return 0


# ----- the servo model fit: yaw envelope, per-pitch sets of the other axes, held out by session ---------

# The servo model's structure, fixed from the exploratory analysis of every session (the note says so):
# - the deadband from the data at its limit (7.4 deg in the sweep, 7.65 after an overshoot in the
#   auditions); it alone decides straight down and centring, so it is not traded against the rest;
# - re-seating from any motion of the other axes: gating it to fast motion (20 deg/s) leaves a
#   5 deg drift in 20260927T125029Z (pitch at ~12 deg/s) outside the box;
# - overshoot 1 deg + 0.03 deg per deg/s of the run's peak speed, at most 4.5.
# Cross-validation (two folds of sessions) then fits the tail on one fold and tests the other.
# - the writer's box spans each axis over the last 0.05 s: the axes share the command-to-physical delay
#   (0.18-0.22 s for yaw, pitch and body in the auditions), so a sample reflects one tick's joint box;
#   with no span at all the recorded gaps are still never under the prediction (the note).
GRID_PARAMS = {"band": (7.7,), "relax": (0.2,), "relax_speed": (0.0,), "overshoot0": (1.0,),
               "overshoot_per_dps": (0.03,), "overshoot_max": (4.5,), "window_s": (0.05,)}
PITCH_BINS = np.arange(-35, 25.1, 5.0)  # commanded pitch bins for the other axes' sets
SET_AXES = ("pitch", "z", "x", "roll", "y")
MIN_BIN_SAMPLES, MIN_BIN_SESSIONS = 200, 4
STATIC_SPEED = 30.0     # deg/s: the approach speed the static reach assumes (face pursuit and the sweep are slower)


def _params(**kw):
    from loopy.motion.servo import ServoParams
    return ServoParams(**kw)


def _replay(args):
    name, kw = args
    import servo_data as sd
    s = _SESSIONS[name]
    boxes = sd.replay_boxes(s, _params(**{"tail": 0.0, **kw}))
    r = sd.yaw_residuals(s, boxes)
    hulls = {a: sd.axis_hull(s, boxes, a) for a in ("pitch", "roll", "z", "x", "y")}
    return name, kw, r, hulls


_SESSIONS: dict = {}


def _load_sessions():
    import servo_data as sd
    global _SESSIONS
    if not _SESSIONS:
        _SESSIONS = {s.name: s for s in sd.sessions(exclude=())}
    return _SESSIONS


def replay_all(combos: list[dict], names: list[str], jobs: int) -> dict:
    """(session, params key) -> (yaw residuals, commanded hulls), replayed in parallel."""
    _load_sessions()
    tasks = [(n, kw) for kw in combos for n in names]
    with Pool(jobs) as pool:
        out = pool.map(_replay, tasks, chunksize=1)
    return {(n, json.dumps(kw, sort_keys=True)): (r, h) for n, kw, r, h in out}


def pitch_bin(p: np.ndarray) -> np.ndarray:
    return np.clip(np.digitize(p, PITCH_BINS) - 1, 0, len(PITCH_BINS) - 2)


def fit_sets(names: list[str], replays: dict, key: str) -> dict:
    """Per commanded-pitch bin and axis: the measured error range past the commanded hull (min below, max above)."""
    S = _load_sessions()
    acc = {a: {b: [] for b in range(len(PITCH_BINS) - 1)} for a in SET_AXES}
    for n in names:
        s = S[n]
        _r, hulls = replays[(n, key)]
        bins = pitch_bin(hulls["pitch"][1])
        for a in SET_AXES:
            lo, hi = hulls[a]
            below, above = s.m[a] - lo, s.m[a] - hi
            for k in np.flatnonzero(s.use):
                acc[a][bins[k]].append((below[k], above[k], n))
    out = {}
    for a in SET_AXES:
        rows = []
        for b in range(len(PITCH_BINS) - 1):
            v = acc[a][b]
            if v:
                arr = np.array([(x, y) for x, y, _ in v])
                rows.append({"bin": [float(PITCH_BINS[b]), float(PITCH_BINS[b + 1])], "n": len(v),
                             "sessions": len({n for *_, n in v}), "lo": float(arr[:, 0].min()),
                             "hi": float(arr[:, 1].max()),
                             "lo_p001": float(np.percentile(arr[:, 0], 0.1)), "hi_p999": float(np.percentile(arr[:, 1], 99.9))})
            else:
                rows.append({"bin": [float(PITCH_BINS[b]), float(PITCH_BINS[b + 1])], "n": 0, "sessions": 0,
                             "lo": None, "hi": None, "lo_p001": None, "hi_p999": None})
        out[a] = rows
    return out


def choose(names: list[str], replays: dict, combos: list[dict]) -> tuple[dict, float, dict]:
    """The yaw parameters with the smallest outward allowance at wide holds, the tail set to cover every residual.

    Replays are with no tail; the tail is added to the overshoot (capped by the band), so the
    fitted tail is the largest outward residual that is not already at the deadband limit, and
    the deadband itself must hold (no residual past it).
    """
    S = _load_sessions()
    best = None
    table = []
    for kw in combos:
        key = json.dumps(kw, sort_keys=True)
        out, allow, at_band = [], [], []
        for n in names:
            s = S[n]
            r, _h = replays[(n, key)]
            u = s.c["yaw"][s.tick]
            y = s.m["yaw"]
            edge = np.where(y > 0, np.isclose(r["hi"], u + kw["band"], atol=1e-6),
                            np.isclose(r["lo"], u - kw["band"], atol=1e-6))
            out.append(r["outward"][s.use & ~edge])
            at_band.append(r["outward"][s.use & edge])
            wide = s.use & (np.abs(u) > 5)
            allow.append(np.minimum(r["allowance"][wide], kw["band"]))
        out, allow, at_band = np.concatenate(out), np.concatenate(allow), np.concatenate(at_band)
        tail = float(out.max()) if len(out) else 0.0
        past_band = float(at_band.max()) if len(at_band) else 0.0
        cost = float(np.median(np.minimum(allow + tail, kw["band"]))) + (np.inf if past_band > 0 else 0.0)
        table.append({**kw, "tail": round(tail, 2), "past_band": round(past_band, 2),
                      "median_allowance": round(float(np.median(allow)), 2), "cost": round(cost, 2),
                      "outward_p999": round(float(np.percentile(out, 99.9)), 2) if len(out) else 0.0})
        if best is None or cost < best[0]:
            best = (cost, kw, tail)
    return best[1], best[2], {"grid": table}


def residual_report(names: list[str], replays: dict, key: str, tail: float, sets: dict | None = None) -> dict:
    """Held-out residuals: yaw beyond the envelope (+tail), and the other axes beyond the fitted sets, per regime."""
    import servo_data as sd
    S = _load_sessions()
    out = {"yaw_outward": {}, "yaw_inward": {}, "sets": {a: {} for a in SET_AXES}}
    parts = {"yaw_out": [], "yaw_in": [], "regime": [], "sess": []}
    per_axis = {a: [] for a in SET_AXES}
    for n in names:
        s = S[n]
        r, hulls = replays[(n, key)]
        reg = sd.regimes(s)
        label = np.where(reg["reversal"], "reversal", np.where(reg["hold"], "hold", "transition"))
        u = s.use
        parts["yaw_out"].append(np.maximum(r["outward"][u] - tail, 0.0))
        parts["yaw_in"].append(np.maximum(r["inward"][u] - tail, 0.0))
        parts["regime"].append(label[u])
        parts["sess"] += [n] * int(u.sum())
        if sets is not None:
            bins = pitch_bin(hulls["pitch"][1])[u]
            for a in SET_AXES:
                lo_h, hi_h = hulls[a][0][u], hulls[a][1][u]
                lo_s = np.array([sets[a][b]["lo"] if sets[a][b]["lo"] is not None else -np.inf for b in bins])
                hi_s = np.array([sets[a][b]["hi"] if sets[a][b]["hi"] is not None else np.inf for b in bins])
                meas = s.m[a][u]
                per_axis[a].append(np.maximum(meas - (hi_h + hi_s), 0.0) + np.maximum((lo_h + lo_s) - meas, 0.0))
    yo, yi = np.concatenate(parts["yaw_out"]), np.concatenate(parts["yaw_in"])
    regime = np.concatenate(parts["regime"])

    def summary(v):
        return {"n": int(len(v)), "frac_outside": round(float(np.mean(v > 0)), 4) if len(v) else None,
                "p99": round(float(np.percentile(v, 99)), 2) if len(v) else None,
                "p999": round(float(np.percentile(v, 99.9)), 2) if len(v) else None,
                "max": round(float(v.max()), 2) if len(v) else None}

    for name in ("hold", "transition", "reversal", "all"):
        sel = np.ones(len(yo), bool) if name == "all" else regime == name
        out["yaw_outward"][name] = summary(yo[sel])
        out["yaw_inward"][name] = summary(yi[sel])
        for a in SET_AXES:
            if sets is not None:
                v = np.concatenate(per_axis[a])
                out["sets"][a][name] = summary(v[sel])
    return out


def fit(args) -> int:
    """Two-fold cross-validation by session, then the final fit on every session.

    In each fold the yaw parameters and the tail are chosen on the training sessions, then the
    held-out sessions are replayed with exactly those (tail included) and their residuals kept.
    The other axes' per-pitch-bin ranges are fitted the same way (for the report and the table's
    looking-up pitch floor).
    """
    S = _load_sessions()
    names = [n for n in sorted(S) if "153042Z" not in n]  # the first audition jammed on the shell (replay only)
    folds = [names[0::2], names[1::2]]
    keys = list(GRID_PARAMS)
    combos = [dict(zip(keys, v, strict=True)) for v in itertools.product(*GRID_PARAMS.values())]
    print(f"{len(names)} sessions, {sum(S[n].use.sum() for n in names)} usable samples; {len(combos)} yaw parameter sets")
    replays = replay_all(combos, names, args.jobs)
    report = {"sessions": names, "folds": folds, "cv": []}
    for k, (train, test) in enumerate(((folds[0], folds[1]), (folds[1], folds[0]))):
        kw, tail, grid = choose(train, replays, combos)
        sets = fit_sets(train, replays, json.dumps(kw, sort_keys=True))
        exact = {**kw, "tail": round(math.ceil(tail * 100) / 100, 2)}
        held_replays = replay_all([exact], test, args.jobs)
        held = residual_report(test, held_replays, json.dumps(exact, sort_keys=True), 0.0, sets)
        report["cv"].append({"train": train, "test": test, "params": exact, "held_out": held, "grid": grid["grid"]})
        print(f"fold {k}: trained on {len(train)} sessions: {exact}")
        for regime, v in held["yaw_outward"].items():
            print(f"   held-out yaw outward past the envelope, {regime:10}: {v}")
        for a in SET_AXES:
            print(f"   held-out {a:5} past the training ranges (all): {held['sets'][a]['all']}")
    kw, tail, grid = choose(names, replays, combos)
    # The tail: every residual seen, in-sample and held out (a fold's own tail plus what its held-out
    # sessions needed beyond it). Then the smallest band (0.1 deg steps) that no sample passes with it.
    held = max(c["params"]["tail"] + c["held_out"]["yaw_outward"]["all"]["max"] for c in report["cv"])
    final_tail = round(math.ceil(max(tail, held) * 10 - 1e-9) / 10, 1)
    # The smallest band, then the smallest tail at or above that, with no sample outside anywhere. The tail
    # only ever widens the box, so a sample still outside sits past the deadband: that needs the band.
    final = None
    for band in np.round(np.arange(kw["band"], kw["band"] + 1.01, 0.1), 1):
        combos_bt = [{**kw, "band": float(band), "tail": round(final_tail + 0.2 * i, 1)} for i in range(6)]
        results = replay_all(combos_bt, names, args.jobs)
        for c in combos_bt:
            key = json.dumps(c, sort_keys=True)
            in_sample = residual_report(names, results, key, 0.0)
            if in_sample["yaw_outward"]["all"]["max"] <= 0.0:
                final, final_tail = c, c["tail"]
                break
        if final is not None:
            break
    assert final is not None, "no band within 1 deg of the fitted one covers every sample"
    report["final"] = {"params": {k: v for k, v in final.items() if k != "tail"}, "tail": final_tail,
                       "tail_in_sample": tail, "tail_held_out": held,
                       "sets": fit_sets(names, replays, json.dumps(kw, sort_keys=True)),
                       "in_sample": in_sample, "grid": grid["grid"]}
    report["final"]["pitch_floor"] = pitch_floor(names, folds, final, args.jobs)
    print(f"final: {final} (in-sample tail {tail:.2f}; largest held-out residual {held:.2f})")
    pf = report["final"]["pitch_floor"]
    print(f"pitch floor: margin {pf['margin']} (held-out excess near the rim {pf['held_out_excess_near_rim']}, "
          f"elsewhere {pf['held_out_excess_elsewhere']})")
    for regime, v in in_sample["yaw_outward"].items():
        print(f"   all sessions, yaw outward past the final envelope, {regime:10}: {v}")
    path = Path(args.out)
    path.write_text(json.dumps(report, indent=1, default=float) + "\n")
    print(f"wrote {path}")
    return 0


# ----- the refined table -------------------------------------------------------------------------

FIT_JSON = HERE / "reach-refined-fit-2026-09-28.json"
YAW_WINDOW = 12          # deg: each node covers physical yaw from its outer edge this far back toward the body
QUERY_STEPS = {"pitch": 4.0, "roll": 5.0, "z": 2.3, "x": 6.0}  # widths of the baked sets: query spacing over a hull
DEEP_PITCH = hr.SAG_PITCH_DEG[1]   # deg deeper than commanded, as the worst-case table (gap-validated, see fit)


NEAR_RIM_PITCH = -22.0  # measured pitch (deg) above which the back rim (contact near -33) is within ~11 deg


def _floor_pairs(names: list[str], replays: dict, key: str) -> tuple[np.ndarray, np.ndarray]:
    S = _load_sessions()
    lo, meas = [], []
    for n in names:
        s = S[n]
        _r, hulls = replays[(n, key)]
        lo.append(hulls["pitch"][0][s.use])
        meas.append(s.m["pitch"][s.use])
    return np.concatenate(lo), np.concatenate(meas)


def _envelope(lo: np.ndarray, meas: np.ndarray, at) -> np.ndarray:
    """The most-up measured pitch over every sample commanded at or below (deeper than) each ``at``."""
    order = np.argsort(-lo)
    cummin = np.minimum.accumulate(meas[order])
    k = np.searchsorted(-lo[order], -np.asarray(at, dtype=float), side="right") - 1
    return np.where(k >= 0, cummin[np.clip(k, 0, None)], np.inf)


def pitch_floor(names: list[str], folds: list[list[str]], params: dict, jobs: int) -> dict:
    """Commanded pitch (FINE, 1 deg) -> the lowest physical pitch (the head higher than commanded).

    E(u): the most-up pitch measured for any usable sample whose commanded hull reached no higher
    than u, so it is monotone and says nothing past the data. Its margin is the largest held-out
    excess (E fitted on one fold of sessions, tested on the other) among samples measured above
    NEAR_RIM_PITCH, where the floor decides the gap. Elsewhere the held-out excess is reported but
    carries no margin: those samples sat at least ~11 deg off the back-rim contact, where the mesh
    reads several mm (the gap-space replay checks it). Never above the worst-case table's floor
    (2 deg deeper than commanded).
    """
    key = json.dumps(params, sort_keys=True)
    replays = replay_all([params], names, jobs)
    near = far = 0.0
    for train, test in ((folds[0], folds[1]), (folds[1], folds[0])):
        lo_a, m_a = _floor_pairs(train, replays, key)
        lo_b, m_b = _floor_pairs(test, replays, key)
        excess = _envelope(lo_a, m_a, lo_b) - m_b
        ok = np.isfinite(excess)
        near = max(near, float(excess[ok & (m_b < NEAR_RIM_PITCH)].max(initial=0.0)))
        far = max(far, float(excess[ok & (m_b >= NEAR_RIM_PITCH)].max(initial=0.0)))
    margin = max(0.5, math.ceil(near * 2 - 1e-9) / 2)
    lo, meas = _floor_pairs(names, replays, key)
    fine = hr.FINE["pitch"]
    env = _envelope(lo, meas, fine)
    env = np.where(np.isfinite(env), env, np.nanmin(np.where(np.isfinite(env), env, np.nan)))
    value = [min(u + hr.SAG_PITCH_DEG[0], e - margin) for u, e in zip(fine, env, strict=True)]
    floor = np.minimum.accumulate(np.array(value)[::-1])[::-1]  # the lowest over this command and every deeper one
    return {"commanded": fine.tolist(), "physical_min": floor.tolist(), "envelope": env.tolist(), "margin": margin,
            "near_rim_pitch": NEAR_RIM_PITCH, "held_out_excess_near_rim": round(near, 2),
            "held_out_excess_elsewhere": round(far, 2)}


def pitch_low(fit_final: dict) -> dict:
    return fit_final["pitch_floor"]


def refined_gap(grid: np.ndarray, low: dict, window: int = YAW_WINDOW) -> np.ndarray:
    """Smallest mesh gap (mm) for every FINE command, the yaw axis being the outer edge of the physical yaw box."""
    from numpy.lib.stride_tricks import sliding_window_view as windows

    G = GRID
    assert np.allclose(np.diff(G["rel_yaw"]), 1) and np.allclose(np.diff(G["pitch"]), 1)
    signed = np.concatenate([grid[:0:-1, :, ::-1], grid], axis=0)  # yaw -82..82: the mirror image, roll flipped
    zero = len(G["rel_yaw"]) - 1
    win = windows(signed, window + 1, axis=0).min(axis=-1)  # win[j] = min over signed yaw j..j+window
    edges = hr.FINE["rel_yaw"]
    gap = win[zero + edges.astype(int) - window]              # (edge, pitch, roll, z, x) over physical pitch/z/x
    # pitch: commanded u covers physical [physical_min(u), u + DEEP_PITCH]
    p0 = int(G["pitch"][0])
    out_p = []
    for u, floor in zip(low["commanded"], low["physical_min"], strict=True):
        a = int(math.floor(floor + 1e-9)) - p0
        b = int(math.ceil(u + DEEP_PITCH - 1e-9)) - p0 + 1
        assert a >= 0 and b <= len(G["pitch"]), (u, floor)
        out_p.append(gap[:, a:b].min(axis=1))
    gap = np.stack(out_p, axis=1)
    # roll: exact (commanded), the grid's own 5-deg nodes
    assert np.allclose(G["roll"], hr.AXES["roll"])
    # z: commanded node covers physical [u - 3, u - 0.7] (every whole mm in it, and the lower end)
    zs = []
    for u in hr.AXES["z_mm"]:
        rows = [i for i, z in enumerate(G["z_mm"]) if u + hr.SAG_Z_MM[0] - 1e-9 <= z <= u + hr.SAG_Z_MM[1] + 1e-9]
        zs.append(gap[:, :, :, rows].min(axis=3))
    gap = np.stack(zs, axis=3)
    # x: commanded (2 mm, FINE) covers physical [u - 6, u]
    xs = []
    for u in hr.FINE["x_mm"]:
        rows = [i for i, x in enumerate(G["x_mm"]) if u + hr.SAG_X_MM[0] - 1e-9 <= x <= u + hr.SAG_X_MM[1] + 1e-9]
        xs.append(gap[:, :, :, :, rows].min(axis=4))
    gap = np.stack(xs, axis=4)
    assert gap.shape == tuple(len(a) for a in hr.FINE.values()), gap.shape
    return gap


def table(args) -> int:
    fit_report = json.loads(FIT_JSON.read_text())
    final = fit_report["final"]
    low = pitch_low(final)
    grid = phys_grid(args.jobs)
    nodes, stats = hr.build(refined_gap(grid, low))
    servo = {**final["params"], "tail": final["tail"]}
    meta = {"servo": servo, "yaw_window_deg": YAW_WINDOW, "static_speed_dps": STATIC_SPEED,
            "goal_speed_dps": STATIC_SPEED, "query_steps": QUERY_STEPS, "deep_pitch_deg": DEEP_PITCH,
            "sag_z_mm": list(hr.SAG_Z_MM), "sag_x_mm": list(hr.SAG_X_MM), "pitch_low": low,
            "interpolation": stats,
            "provenance": f"research/measurements/reach_refined.py table, {datetime.now(UTC):%Y-%m-%d}; reachy_mini "
                          "1.10.0 MJCF raw visual meshes, head vs body_top_3dprint, coal; servo fit "
                          f"{FIT_JSON.name}"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, gap_decimm=np.round(nodes * 10).astype(np.int16), **hr.AXES,
                        sag_pitch_deg=np.array(hr.SAG_PITCH_DEG), sag_z_mm=np.array(hr.SAG_Z_MM),
                        sag_x_mm=np.array(hr.SAG_X_MM), backlash_deg=np.array(0.0), model_json=np.array(json.dumps(meta)))
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"wrote {OUT.relative_to(ROOT)}: {nodes.shape}, {OUT.stat().st_size} bytes, sha256 {digest}")
    print(f"interpolation vs the model on the 1 deg / 2 mm grid: {json.dumps(stats)}")
    print("Update the refined checksum line in assets/reach/README.md (reachy_reach refuses a mismatch).")
    return 0


# ----- the mesh over a model box: validate, lifecycle ---------------------------------------------

def _phys_min(pitch: float) -> float:
    """The refined table's lowest physical pitch for a commanded pitch (its looking-up floor)."""
    import loopy.motion.reach as reachy_reach
    low = reachy_reach.refined().meta["pitch_low"]
    u, f = np.asarray(low["commanded"]), np.asarray(low["physical_min"])
    if pitch < u[0]:
        return float(pitch + (f[0] - u[0]))
    if pitch > u[-1]:
        return float(pitch + (f[-1] - u[-1]))
    return float(np.interp(pitch, u, f))


def _points(lo: float, hi: float, step: float) -> list[float]:
    if hi - lo <= 1e-9:
        return [lo]
    n = max(1, int(math.ceil((hi - lo) / step - 1e-9)))
    return [lo + (hi - lo) * i / n for i in range(n + 1)]


def box_poses(box, fine: bool = True) -> list[tuple]:
    """Physical poses (x, y, z mm; roll, pitch, yaw deg; body frame) spanning a refined box on the mesh's grid.

    Fine: 1 deg in yaw and pitch, 1 mm in z, 2 mm in x, 2.5 deg in roll, both ends of y. Coarse: the ends
    (and the middle of yaw and the deep end of pitch).
    """
    import loopy.motion.reach as reachy_reach
    meta = reachy_reach.refined().meta
    deep = meta["deep_pitch_deg"]
    z_lo, z_hi = meta["sag_z_mm"]
    x_lo, x_hi = meta["sag_x_mm"]
    yaw = box.yaw
    pitch = (_phys_min(box.pitch[0]), box.pitch[1] + deep)
    z = (min(box.z[0], 0.0) + z_lo, min(box.z[1], 0.0) + z_hi)
    x = (box.x[0] + x_lo, box.x[1] + x_hi)
    if fine:
        yaws, pitches = _points(*yaw, 1.0), _points(*pitch, 1.0)
        zs, xs, rolls = _points(*z, 1.0), _points(*x, 2.0), _points(*box.roll, 2.5)
    else:
        yaws = sorted({yaw[0], 0.5 * (yaw[0] + yaw[1]), yaw[1]})
        pitches = sorted({pitch[0], max(pitch[0], pitch[1] - (deep - hr.SAG_PITCH_DEG[0])), pitch[1]})
        zs, xs, rolls = [z[0]], sorted({x[0], x[1]}), sorted({box.roll[0], box.roll[1]})
    ys = sorted({box.y[0], box.y[1]})
    return [(xx, yy, zz, rr, pp, ww) for ww in yaws for pp in pitches for rr in rolls for zz in zs for xx in xs for yy in ys]


def box_truth(model, box, fine: bool = True) -> float:
    """Smallest raw-mesh gap (mm) over a refined box."""
    return min(model(hr.pose(x=x, y=y, z=z, roll=r, pitch=p, yaw=w)) for x, y, z, r, p, w in box_poses(box, fine)) * 1000


def _truth(box) -> float:
    return box_truth(hr._model, box, True)


def refined_samples(n: int, seed: int, edge: float) -> list[tuple[dict, object]]:
    """Commanded poses (head_reach.samples under the refined model) and their static boxes, plus
    one in four a random moving box: a hull of recent commands around the pose."""
    import loopy.motion.reach as reachy_reach
    from loopy.motion.servo import Box

    reachy_reach.use_model("refined")
    table = reachy_reach.refined()
    rng = np.random.default_rng(seed + 1)
    out = []
    for s in hr.samples(n, seed, edge):
        v = {"roll": s["roll"], "pitch": s["pitch"], "yaw": s["yaw"], "body": s["body"],
             "x": s["x"] / 1000, "y": s["y"] / 1000, "z": s["z"] / 1000}
        box = table._static.static_box(v, table.static_speed)
        if rng.random() < 0.25:  # a moving box: widen every axis toward where the command came from
            spread = {"yaw": rng.uniform(0, 12), "pitch": rng.uniform(0, 8), "roll": rng.uniform(0, 6),
                      "z": rng.uniform(0, 4), "x": rng.uniform(0, 6), "y": rng.uniform(0, 3)}
            shift = {k: float(rng.choice([-1.0, 1.0])) * v for k, v in spread.items()}
            box = Box(*((min(getattr(box, k)[0], getattr(box, k)[0] + shift[k]),
                         max(getattr(box, k)[1], getattr(box, k)[1] + shift[k]))
                        for k in ("yaw", "pitch", "roll", "z", "x", "y")))
        out.append((v, box))
    return out


def validate(args) -> int:
    """The refined table (reachy_reach.RefinedTable.box_gap) against the raw mesh over the same boxes."""
    import loopy.motion.reach as reachy_reach

    pairs = refined_samples(args.n, args.seed, args.edge)
    table = reachy_reach.refined()
    gaps = np.array([table.box_gap(b) for _v, b in pairs])
    clear = np.array([v["pitch"] <= reachy_reach.PITCH_DOWN_MAX + 1e-6 and g >= reachy_reach.CLEARANCE_MM - 1e-6
                      for (v, _b), g in zip(pairs, gaps, strict=True)])
    with Pool(args.jobs, initializer=hr._init, initargs=(hr.mjcf(),)) as pool:
        truth = np.array(pool.map(_truth, [b for _v, b in pairs], chunksize=2))
    near = (truth > 0) & (truth < 10)
    bad = clear & (truth < reachy_reach.CLEARANCE_MM - 1e-6)
    print(f"{len(pairs)} refined boxes ({args.edge:.0%} of the commands within a few degrees of their yaw edge, "
          f"a quarter widened as if moving), seed {args.seed}; refined table {table.sha256[:12]}")
    print(f"  the table says clear: {clear.sum()}; mesh gap over the box there: min {truth[clear].min():.2f} mm, "
          f"p0.5 {np.percentile(truth[clear], .5):.2f} mm")
    print(f"  table - mesh where 0 < mesh < 10 mm: median {np.median((gaps - truth)[near]):+.2f}, "
          f"max {(gaps - truth)[near].max():+.2f} mm (positive = optimistic)")
    print(f"  mesh-clear (>= {reachy_reach.CLEARANCE_MM} mm) boxes the table rejects: "
          f"{((truth >= reachy_reach.CLEARANCE_MM) & ~clear).sum()}")
    print(f"  table says clear but the mesh over the box reads under {reachy_reach.CLEARANCE_MM} mm: {bad.sum()}")
    for i in np.flatnonzero(bad)[:10]:
        print("    ", pairs[i][1], f"table {gaps[i]:.2f} mesh {truth[i]:.2f}")
    print("PASS" if not bad.any() else "FAIL")
    return 1 if bad.any() else 0


def _box_score(model, pose, box, coarse: bool) -> float:
    if box is None:
        return hr._worst_pose(model, pose, coarse)
    return box_truth(model, box, fine=not coarse)


def _lifecycle_one(args):
    name, every, fine = args
    import loopy.motion.reach as reachy_reach
    reachy_reach.use_model("refined")
    scenario = hr.lifecycle_scenarios()[name]
    return name, hr.lifecycle_check(scenario(), hr._model, every=every, coarse=not fine, score=_box_score)


def lifecycle(args) -> int:
    """head_reach's wake and sleep scenarios through the refined writer, scored by the mesh over its boxes."""
    names = list(hr.lifecycle_scenarios())
    with Pool(min(len(names), args.jobs), initializer=hr._init, initargs=(hr.mjcf(),)) as pool:
        results = pool.map(_lifecycle_one, [(n, args.every, args.fine) for n in names])
    worst = hr.PASS
    for name, report in results:
        worst = hr.FAIL if report["verdict"] == hr.FAIL else worst
        print(f"{name:24} {report['verdict']:5} " + "  ".join(
            f"{ph} min {mn:.1f} ({a:.1f}->{b:.1f})" for ph, (mn, a, b) in report["phases"].items()))
        for problem in report["problems"]:
            print(f"    {problem}")
    print(f"lifecycle (refined): {worst}")
    return hr.EXIT[worst]


# ----- replay: every recorded session through the refined check and the refined writer ------------

def _check_session(name: str) -> dict:
    """The recorded commands through the refined check (servo model + table), against the measured poses."""
    import servo_data as sd

    import loopy.motion.reach as reachy_reach

    reachy_reach.use_model("refined")
    table = reachy_reach.refined()
    s = _load_sessions()[name]
    boxes = sd.replay_boxes(s, table.params)
    gap = np.array([table.box_gap(b) for b in boxes])
    worst = np.array([reachy_reach.worst_clearance(**s.pose(i)) for i in range(len(boxes))])
    # A sample reflects one of the ticks sent 0.10-0.35 s before it: the prediction is the lowest of their
    # readings, and a contact would have been allowed only if the highest reads clear.
    at = sd._union(gap, s, True)
    # Each measured contact came from one of the ticks sent 0.10-0.35 s before it: the ones whose modelled
    # box holds the measured pose. It would have been allowed if any of those read clear. A contact in no
    # tick's box (the shell had displaced the head, or the model missed) is judged by the ticks at the
    # nominal delay (0.15-0.25 s) instead, and counted apart.
    meta = table.meta
    allowed = outside_model = allowed_outside = 0
    worst_seen = -math.inf
    for k in np.flatnonzero(s.contact):
        candidates = []
        for i in range(s.first[k], s.tick[k] + 1):
            b = boxes[i]
            if (b.yaw[0] - 1e-6 <= s.m["yaw"][k] <= b.yaw[1] + 1e-6
                    and _phys_min(b.pitch[0]) <= s.m["pitch"][k] <= b.pitch[1] + meta["deep_pitch_deg"]
                    and min(b.z[0], 0.0) + meta["sag_z_mm"][0] <= s.m["z"][k] <= min(b.z[1], 0.0) + meta["sag_z_mm"][1]
                    and b.x[0] + meta["sag_x_mm"][0] <= s.m["x"][k] <= b.x[1] + meta["sag_x_mm"][1]):
                candidates.append(gap[i])
        if candidates:
            worst_seen = max(worst_seen, max(candidates))
            allowed += max(candidates) >= reachy_reach.CLEARANCE_MM
        else:
            outside_model += 1
            t = s.m["t"][k]
            near = [gap[i] for i in range(s.first[k], s.tick[k] + 1) if 0.15 <= t - s.c["t"][i] <= 0.25]
            allowed_outside += bool(near) and max(near) >= reachy_reach.CLEARANCE_MM
    awake = s.cmd_raw[:, 7] >= -12.5
    return {"session": name, "commands": int(awake.sum()),
            "refused_refined": int(((gap < reachy_reach.CLEARANCE_MM) & awake).sum()),
            "refused_worst": int(((worst < reachy_reach.CLEARANCE_MM) & awake).sum()),
            "contact_samples": int(s.contact.sum()),
            "contact_refined_max": float(worst_seen) if np.isfinite(worst_seen) else None,
            "contact_allowed": int(allowed), "contact_outside_model": int(outside_model),
            "contact_allowed_outside": int(allowed_outside),
            "measured": s.gap.tolist(), "predicted": at.tolist(), "worst": sd._union(worst, s, True).tolist(),
            "pitch": s.c["pitch"][s.tick].tolist(),
            "yaw": np.abs(s.c["yaw"][s.tick]).tolist(), "use": s.use.tolist(), "post": s.post.tolist(),
            "seat": s.seat.tolist()}


def _writer_session(name: str) -> dict:
    """Recorded commands as goals for the refined writer: every command it sends, read by the table and the mesh."""
    import loopy.motion.reach as reachy_reach
    from loopy.motion.body import Pose
    from loopy.motion.expression import Offsets
    from loopy.motion.motion import Motion

    reachy_reach.use_model("refined")
    table = reachy_reach.refined()
    s = _load_sessions()[name]
    awake = s.cmd_raw[:, 7] >= -12.5
    segments, start = [], None
    for i, a in enumerate(awake):
        if a and start is None:
            start = i
        if (not a or i == len(awake) - 1) and start is not None:
            end = i + 1 if a else i
            if s.c["t"][end - 1] - s.c["t"][start] >= 2.0:
                segments.append((start, end))
            start = None
    sent, boxes, escape = 0, [], 0
    for a, b in segments:
        first = s.pose(a)
        motion = Motion(Pose(roll=first["roll"], pitch=first["pitch"], yaw=first["yaw"], body=first["body"],
                             x=first["x"], y=first["y"], z=first["z"]), track=False, sway=False, expressiveness=0.0,
                        reach_model="refined")
        motion.step(s.c["t"][a], 0.02)
        for i in range(a + 1, b):
            v = s.pose(i)
            now = s.c["t"][i]
            motion.expression.hold_offsets(Offsets(roll=v["roll"], pitch=v["pitch"], yaw=v["yaw"], body=v["body"],
                                                   x=v["x"], y=v["y"], z=v["z"]), now)
            unclear = motion.unclear_start is not None
            motion.step(now, max(now - s.c["t"][i - 1], 1e-3))
            sent += 1
            if unclear or motion.unclear_start is not None:
                escape += 1  # an unclear start (a segment begins mid-wake, no history): only widening moves
                continue
            boxes.append(motion.reach.last_box)
    gaps = np.array([table.box_gap(b) for b in boxes]) if boxes else np.array([])
    tight = [boxes[i] for i in np.argsort(gaps)[:60]] if len(gaps) else []
    return {"session": name, "sent": sent, "below_3mm_by_table": int((gaps < reachy_reach.CLEARANCE_MM - 1e-6).sum()),
            "min_table_gap": float(gaps.min()) if len(gaps) else None, "escape": escape, "tight_boxes": tight}


def _tight_truth(box) -> float:
    return box_truth(hr._model, box, fine=True)


def replay(args) -> int:
    """(a) The recorded commands through the refined check, against measured contact and gaps; (b) the same
    commands as goals for the refined writer, every command it sends read by the table, the tightest by the mesh."""
    import loopy.motion.reach as reachy_reach

    reachy_reach.use_model("refined")
    S = _load_sessions()
    names = sorted(S)
    with Pool(min(args.jobs, len(names))) as pool:
        checks = pool.map(_check_session, names)
        writers = pool.map(_writer_session, names)
    print("(a) recorded commands through the refined check (servo model of the recorded command history):")
    print(f"  {'session':34} {'awake cmds':>10} {'refused refined':>15} {'refused worst':>13} {'contact':>7} "
          f"{'in no box':>9} {'refined reading at contact, max':>31} allowed")
    allowed = 0
    for c in checks:
        mx = "-" if c["contact_refined_max"] is None else f"{c['contact_refined_max']:.2f}"
        print(f"  {c['session'][:34]:34} {c['commands']:10d} {c['refused_refined']:15d} {c['refused_worst']:13d} "
              f"{c['contact_samples']:7d} {c['contact_outside_model']:9d} {mx:>31} "
              f"{c['contact_allowed'] + c['contact_allowed_outside']}")
        allowed += c["contact_allowed"] + c["contact_allowed_outside"]
    g = np.concatenate([c["measured"] for c in checks])
    pred = np.concatenate([c["predicted"] for c in checks])
    worst_pred = np.concatenate([c["worst"] for c in checks])
    pitch = np.concatenate([c["pitch"] for c in checks])
    yaw = np.concatenate([c["yaw"] for c in checks])
    free = ~np.concatenate([np.array(c["seat"]) for c in checks]) & (g > 1.5) & ~np.concatenate(
        [np.array(c["post"]) for c in checks])
    print("  measured mesh gap minus the prediction (the lowest over the ticks each sample may reflect), free samples "
          "with a prediction under 10 mm:")
    bad = 0
    for model, p_ in (("refined", pred), ("worst", worst_pred)):
        for label, sel in (("looking up (commanded pitch < -5)", pitch < -5), ("level or down", pitch >= -5),
                           ("level or down, |yaw - body| >= 12", (pitch >= -5) & (yaw >= 12)), ("all", pitch == pitch)):
            near = sel & free & (p_ < 10)
            d = (g - p_)[near]
            if len(d):
                print(f"    {model:7} {label:36} n {near.sum():5d}  min {d.min():+6.2f}  p0.1 {np.percentile(d, .1):+6.2f}"
                      f"  median {np.median(d):+5.2f}  negative {int((d < 0).sum())}")
                bad += int((d < 0).sum()) if (label == "all" and model == "refined") else 0
    print(f"  measured contact samples the refined check would have allowed (predicted >= 3 mm): {allowed}")
    print("(b) the same commands as goals for the refined writer:")
    tight = []
    for w in writers:
        print(f"  {w['session'][:34]:34} sent {w['sent']:6d}  escaping an unclear start {w['escape']:4d}  "
              f"otherwise under 3 mm by the table {w['below_3mm_by_table']}  closest {w['min_table_gap'] or 0:.2f} mm")
        tight += w["tight_boxes"]
    tight = sorted(tight, key=lambda b: reachy_reach.refined().box_gap(b))[:args.tight]
    with Pool(args.jobs, initializer=hr._init, initargs=(hr.mjcf(),)) as pool:
        truth = np.array(pool.map(_tight_truth, tight, chunksize=1))
    table_gaps = np.array([reachy_reach.refined().box_gap(b) for b in tight])
    print(f"  the {len(tight)} tightest boxes the writer sent, by the mesh over each box: min {truth.min():.2f} mm "
          f"(table there {table_gaps[np.argmin(truth)]:.2f}); under 3 mm: {int((truth < 3 - 1e-6).sum())}")
    under = sum(w["below_3mm_by_table"] for w in writers)
    ok = allowed == 0 and under == 0 and not (truth < 3 - 1e-6).any() and bad == 0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


# ----- what it gives back: reach, sulk, nods and the audition keepers ----------------------------

PITCHES = (-30, -25, -20, -15, -10, -5, 0, 5, 10, 15, 17)
KEEPERS = ("tail_chase", "felting_counter", "tether_pull", "over_shoulder")
RATED = ("20260927T154206Z-motion-audition", "20260927T154524Z-motion-audition", "20260927T163139Z-motion-audition")


def _b6104c6():
    """reachy_reach as merged at b6104c6 (before the worst case), from git, with its own table."""
    import importlib.util
    import subprocess
    import tempfile

    root = Path(tempfile.mkdtemp(prefix="reach-b6104c6-"))
    (root / "assets" / "reach").mkdir(parents=True)
    for name, dest in (("src/loopy/motion/reach.py", root / "reachy_reach_b6104c6.py"),
                       ("assets/reach/head_clearance.npz", root / "assets" / "reach" / "head_clearance.npz")):
        dest.write_bytes(subprocess.run(["git", "-C", str(ROOT), "show", f"b6104c6:{name}"], capture_output=True,
                                        check=True).stdout)
    spec = importlib.util.spec_from_file_location("reachy_reach_b6104c6", root / "reachy_reach_b6104c6.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _settled(model: str):
    from loopy.motion.motion import Motion
    motion = Motion(sway=False, reach_model=model)
    motion.expression.ease.value = 1
    for i in range(100):
        motion.step(10 + i * 0.02, 0.02)
    return motion


def _advance(motion, n: int) -> list:
    return [motion.step(motion.now + 0.02, 0.02) for _ in range(n)]


def _sulk_and_nod(model: str) -> dict:
    import loopy.motion.reach as reachy_reach
    reachy_reach.use_model(model)
    motion = _settled(model)
    motion.express("sulk")
    _advance(motion, 250)
    sulk = motion.pose
    motion.submit("nod", 12)
    path = _advance(motion, 150)
    out = {"sulk": {"yaw": round(sulk.yaw, 1), "pitch": round(sulk.pitch, 1), "z_mm": round(sulk.z * 1000, 1)},
           "nod_from_sulk": round(max(p.pitch for p in path) - min(p.pitch for p in path), 1), "nod_at_yaw": {}}
    from loopy.motion.expression import Offsets
    for yaw in (0, 5, 10, 15, 20, 25):
        motion = _settled(model)
        motion.expression.hold_offsets(Offsets(yaw=yaw), motion.now)
        _advance(motion, 150)
        held = motion.pose.yaw
        motion.submit("nod", 12)
        path = _advance(motion, 150)
        out["nod_at_yaw"][yaw] = {"held_yaw": round(held, 1),
                                  "nod": round(max(p.pitch for p in path) - min(p.pitch for p in path), 1)}
    return out


def _clips(model: str) -> dict:
    """Per audition clip, the share of its recorded commands the model's check would refuse (< 3 mm)."""
    import servo_data as sd

    import loopy.motion.reach as reachy_reach

    reachy_reach.use_model(model)
    out = {}
    for name in RATED:
        session = sd.SESSIONS / name
        events = [json.loads(line) for line in (session / "events.jsonl").open()]
        loaded = sd.load_raw(session)
        cmd = loaded[0]
        s = sd.Session(name, cmd, loaded[1], np.zeros(len(loaded[1])))
        if model == "refined":
            table = reachy_reach.refined()
            gap = np.array([table.box_gap(b) for b in sd.replay_boxes(s, table.params)])
        else:
            gap = np.array([reachy_reach.worst_clearance(**s.pose(i)) for i in range(len(cmd))])
        refused = (gap < reachy_reach.CLEARANCE_MM) | (cmd[:, 2] > reachy_reach.PITCH_DOWN_MAX)
        starts = {}
        for e in events:
            if e.get("kind") == "clip_start":
                starts[e["label"]] = e["t"]
            elif e.get("kind") == "clip_end" and e["label"] in starts:
                a, b = np.searchsorted(cmd[:, 0], starts.pop(e["label"])), np.searchsorted(cmd[:, 0], e["t"])
                family = e["label"].split(" ", 1)[1]
                if b > a:
                    out.setdefault(family, []).append(float(refused[a:b].mean()))
    return {k: round(100 * float(np.mean(v))) for k, v in sorted(out.items())}


def reach(args) -> int:
    """Recovered reach and what it gives back, worst case vs refined vs b6104c6 (before the worst case)."""
    import loopy.motion.reach as reachy_reach

    old = _b6104c6()
    rows = {"b6104c6": {p: old.reach_yaw(p) for p in PITCHES}}
    caps = {"b6104c6": old.PITCH_DOWN_MAX}
    for model in ("worst", "refined"):
        reachy_reach.use_model(model)
        rows[model] = {p: reachy_reach.reach_yaw(p) for p in PITCHES}
        caps[model] = reachy_reach.pitch_reach()
    print("max |yaw - body| (deg) for a neutral head, by commanded pitch; the refined reach is for a head that came")
    print(f"out from the body at up to {STATIC_SPEED:g} deg/s (the servo model's static box):")
    print("  pitch    " + " ".join(f"{p:>6}" for p in PITCHES) + "   straight-down cap")
    for model in ("b6104c6", "worst", "refined"):
        print(f"  {model:8} " + " ".join(f"{rows[model][p]:6.1f}" for p in PITCHES) + f"   {caps[model]:.1f}")
    report = {"reach": rows, "cap": caps}
    for model in ("worst", "refined"):
        report[model] = _sulk_and_nod(model)
        report[model]["clips"] = _clips(model)
    reachy_reach.use_model("worst")
    for model in ("worst", "refined"):
        r = report[model]
        print(f"\n{model}: sulk held at yaw {r['sulk']['yaw']} pitch {r['sulk']['pitch']} z {r['sulk']['z_mm']} mm "
              f"(authored 25 / 6 / -3); a 12 deg nod from it: {r['nod_from_sulk']} deg")
        print("  12 deg nod from a level head held at yaw: " + ", ".join(
            f"{y}: {v['nod']} (held {v['held_yaw']})" for y, v in r["nod_at_yaw"].items()))
        print("  audition clips, share of recorded commands the check refuses (%): " + ", ".join(
            f"{k} {v}" for k, v in r["clips"].items() if k in KEEPERS))
        untouched = [k for k, v in r["clips"].items() if v == 0]
        print(f"  untouched clips: {len(untouched)} of {len(r['clips'])}: {', '.join(untouched)}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1, default=float) + "\n")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grid")
    g.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    g.add_argument("--refresh", action="store_true")
    f = sub.add_parser("fit")
    f.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    f.add_argument("--out", default=str(FIT_JSON))
    t = sub.add_parser("table")
    t.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    v = sub.add_parser("validate", help="the refined table against the mesh over its boxes, edge-heavy")
    v.add_argument("-n", type=int, default=4000)
    v.add_argument("--seed", type=int, default=7)
    v.add_argument("--edge", type=float, default=0.75)
    v.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    lc = sub.add_parser("lifecycle", help="wake and sleep from the extremes through the refined writer, vs the mesh")
    lc.add_argument("--every", type=int, default=hr.LIFECYCLE_SAMPLE)
    lc.add_argument("--fine", action="store_true")
    lc.add_argument("--jobs", type=int, default=8)
    rp = sub.add_parser("replay", help="every recorded session through the refined check and the refined writer")
    rp.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    rp.add_argument("--tight", type=int, default=300, help="boxes read by the mesh: the tightest the writer sent")
    rc = sub.add_parser("reach", help="recovered reach, sulk, nods and audition clips: worst vs refined vs b6104c6")
    rc.add_argument("--json", help="write the numbers here")
    args = p.parse_args(argv)
    return {"grid": grid_cmd, "fit": fit, "table": table, "validate": validate,
            "lifecycle": lifecycle, "replay": replay, "reach": reach}[args.cmd](args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
