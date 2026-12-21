"""Head-to-shell clearance from the SDK's own meshes: regenerate Loopy's reach table, check sessions.

No robot. Needs coal (non-convex mesh distance) and mujoco. Both are in the app's .venv
through reachy-mini[all] (coal is placo's dependency; ``import placo`` itself fails there,
``import coal`` does not):

    .venv/bin/python research/measurements/head_reach.py table     # writes assets/reach/head_clearance.npz
    .venv/bin/python research/measurements/head_reach.py check ~/loopy-data/sessions/<id> [...]  # PASS/FAIL/INCONCLUSIVE
    .venv/bin/python research/measurements/head_reach.py validate  # the runtime table vs the model, edge-heavy
    .venv/bin/python research/measurements/head_reach.py rise      # the looking-up rise from every recorded session
    .venv/bin/python research/measurements/head_reach.py replay    # every recorded measured pose vs the table

If coal ever goes missing there, use a scratch venv and leave the app's alone:
``uv venv ~/.cache/loopy-coal-venv && uv pip install --python ~/.cache/loopy-coal-venv/bin/python
coal==3.0.3 mujoco==3.3.0 numpy scipy``; the MJCF is still read from the app's .venv.

The model. The SDK's MJCF (reachy_mini/descriptions/reachy_mini/mjcf, read from the app's
.venv) places every head part on body ``xl_330`` and the shell (``body_top_3dprint``) on
the body that turns with ``yaw_body``. The head's pose is the MJCF ``head`` site, 177 mm
above the SDK head frame, as in the SDK's MuJoCo backend. The distance is between the raw
visual triangle meshes (coal BVH), not the collision colliders: MuJoCo collides meshes as
convex hulls, and its head collider is one hull that closes the head's open underside
(the sleep pose, where the head rests on the shell, reads 8 mm of penetration there).
The raw meshes read 0.5 mm at the sleep pose, 0.0 at stage B's stall, 1.0 at the sweep's
confirmed contact and 0.0-0.6 mm on the audition clips the user said hit; the numpy/KD-tree
cross-check (dense surface samples) agrees within 0.1 mm.

The table is in commanded units and worst case (2026-09-28, the user's call after the
cross-review): each cell is the smallest gap over every physical pose the servos may hold
for that command. From the reach sweep's 19 holds (2026-09-27): pitch up to 6 deg deeper
(``SAG_PITCH_DEG[1]``), z 0.7-3 mm lower (``SAG_Z_MM``), x 0-6 mm back (``SAG_X_MM``) and head
yaw within 7 deg either side of the command relative to the body (``BACKLASH_DEG``). From
every recorded session (the ``rise`` command): the head may also sit *higher* than commanded,
up to ``RISE_UP_DEG`` when the command looks up and ``RISE_LEVEL_DEG`` level or down (``rise()``).
The gap is not monotone in any of them (looking up a higher head is worse, looking down a deeper
one), so the worst case is a minimum over the whole set, from a 1 deg / 2 mm grid of mesh distances.
The stored nodes are then lowered wherever interpolating between them would read more
than that worst case on the 1 deg / 2 mm grid in between, so the table is never
optimistic there. Axes: |yaw - body|, pitch, roll signed toward the turn (the model is
mirror-symmetric to 0.06 mm at the 99th percentile), z and x. y is a linear bound in
reachy_reach.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
from datetime import UTC, datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "assets" / "reach" / "head_clearance.npz"
CACHE = Path(os.environ.get("LOOPY_REACH_CACHE", Path.home() / ".cache" / "loopy-reach"))
HEAD_Z = 0.177              # SDK head frame -> MJCF "head" site (MujocoBackend.get_mj_present_head_pose)
# Physical - commanded, worst case over the reach sweep's holds (2026-09-27; tracker design note,
# "Reach recalibration"): pitch +2.3..+2.9 from above, +4.4..+5.8 from below; z -0.7..-3.1 mm;
# x -1.9..-5.8 mm; yaw +7.4, -6.6, +6.5, -7.1 on returns to centre.
SAG_PITCH_DEG = (2.0, 6.0)  # deeper (positive pitch looks down); the worst case uses the deep end, the
                            # shallow end is replaced by the rise below (reach_refined keeps both)
SAG_Z_MM = (-3.0, -0.7)     # lower
SAG_X_MM = (-6.0, 0.0)      # back
BACKLASH_DEG = 7.0          # head yaw relative to the body, either way
# Physical pitch *above* (more negative than) the command, from every recorded session (2026-09-28,
# ``rise``): the most measured, 11.04 deg looking up and 5.24 level or down, plus the largest held-out
# excess (two folds of sessions, 2.45 -> 2.5), rounded up to the mesh grid's whole degree. Flat over
# every looking-up command, so past -25 (115 samples) it is not trusted to shrink. Linear between -1
# and 0 commanded.
RISE_UP_DEG = 14.0          # commanded pitch -1 deg or further up
RISE_LEVEL_DEG = 8.0        # commanded pitch 0 or further down
AXES = {                    # the runtime table, commanded units
    "rel_yaw": np.arange(0, 70.1, 5),
    "pitch": np.arange(-30, 20.1, 2),
    "roll": np.arange(-20, 20.1, 5),
    "z_mm": np.arange(-12, 0.1, 3),
    "x_mm": np.arange(-20, 20.1, 4),  # x in the body frame reaches 12 * sqrt(2) with the body turned
}
# Commanded poses the worst case is computed on: every node, and 1 deg / 2 mm between them
# along yaw, pitch and x, where the interpolation check runs.
FINE = {"rel_yaw": np.arange(0, 70.1, 1), "pitch": np.arange(-30, 20.1, 1), "roll": AXES["roll"],
        "z_mm": AXES["z_mm"], "x_mm": np.arange(-20, 20.1, 2)}


def rise(pitch: float) -> float:
    """How far (deg) the head may sit above a commanded pitch: RISE_UP_DEG at -1 and up, RISE_LEVEL_DEG at 0
    and down, linear between (so the physical floor, pitch - rise, is linear between whole degrees)."""
    return RISE_UP_DEG + min(max(pitch + 1.0, 0.0), 1.0) * (RISE_LEVEL_DEG - RISE_UP_DEG)


def pitch_set(pitch: float, step: float | None = 1.0) -> np.ndarray:
    """Physical pitches (deg) the worst case takes for a command: from ``rise`` above it to SAG_PITCH_DEG[1]
    below, every ``step`` and both ends (``step=None``: just the ends and the command itself)."""
    low, high = pitch - rise(pitch), pitch + SAG_PITCH_DEG[1]
    if step is None:
        return np.array([low, pitch, high])
    return np.unique(np.append(np.arange(low, high, step), high))


# Physical poses measured with the mesh: everything FINE's worst case needs. Turning the other
# way is the mirror image (roll flipped), so only non-negative yaw is measured.
BASE = {"rel_yaw": np.arange(0, FINE["rel_yaw"][-1] + BACKLASH_DEG + 0.1, 1),
        "pitch": np.arange(FINE["pitch"][0] - RISE_UP_DEG, FINE["pitch"][-1] + SAG_PITCH_DEG[1] + 0.1, 1),
        "roll": AXES["roll"],
        "z_mm": np.array([z + dz for z in AXES["z_mm"] for dz in SAG_Z_MM]),
        "x_mm": np.arange(FINE["x_mm"][0] + SAG_X_MM[0], FINE["x_mm"][-1] + SAG_X_MM[1] + 0.1, 2)}
CONTACT_MM = 1.5            # model gap at or below which a measured pose counts as touching


def mjcf() -> Path:
    """The SDK's MJCF scene: $REACHY_MINI_MJCF, an importable reachy_mini, or the app's .venv."""
    if os.environ.get("REACHY_MINI_MJCF"):
        return Path(os.environ["REACHY_MINI_MJCF"])
    try:
        from importlib.resources import files

        import reachy_mini
        return Path(str(files(reachy_mini).joinpath("descriptions/reachy_mini/mjcf/scenes/empty.xml")))
    except ImportError:
        pass
    roots = [ROOT]
    try:  # a linked worktree: the app's .venv lives in the main checkout
        common = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, check=True).stdout.strip()
        roots.append(Path(common).parent)
    except (OSError, subprocess.CalledProcessError):
        pass
    for root in roots:
        found = sorted(root.glob(".venv/lib/python3*/site-packages/reachy_mini/descriptions/"
                                 "reachy_mini/mjcf/scenes/empty.xml"))
        if found:
            return found[-1]
    raise SystemExit("reachy_mini's MJCF not found: set REACHY_MINI_MJCF or install the app's .venv")


def pose(x=0.0, y=0.0, z=0.0, roll=0.0, pitch=0.0, yaw=0.0) -> np.ndarray:
    """SDK head pose; mm and degrees (as create_head_pose)."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [roll, pitch, yaw], degrees=True).as_matrix()
    T[:3, 3] = [x / 1000, y / 1000, z / 1000]
    return T


def _T(pos, quat) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(quat, scalar_first=True).as_matrix()
    T[:3, 3] = pos
    return T


class MeshClearance:
    """Distance (m) between the head's and the shell's raw meshes for an SDK head pose."""

    def __init__(self, scene: Path | None = None):
        import coal
        import mujoco

        self.coal = coal
        m = mujoco.MjModel.from_xml_path(str(scene or mjcf()))
        d = mujoco.MjData(m)
        head = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "xl_330")
        shell = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "body_down_3dprint")
        site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "head")
        self.site_to_head = np.linalg.inv(_T(m.site_pos[site], m.site_quat[site]))
        mujoco.mj_kinematics(m, d)
        self.shell0 = np.eye(4)
        self.shell0[:3, :3] = d.xmat[shell].reshape(3, 3)
        self.shell0[:3, 3] = d.xpos[shell]

        def meshes(parent: int, keep) -> tuple[np.ndarray, np.ndarray]:
            verts, faces, n = [], [], 0
            for g in range(m.ngeom):
                if m.geom_bodyid[g] != parent or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                    continue
                mesh = m.geom_dataid[g]
                if not keep(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, mesh)):
                    continue
                va, vn = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
                fa, fn = m.mesh_faceadr[mesh], m.mesh_facenum[mesh]
                T = _T(m.geom_pos[g], m.geom_quat[g])
                verts.append(m.mesh_vert[va:va + vn].astype(float) @ T[:3, :3].T + T[:3, 3])
                faces.append(m.mesh_face[fa:fa + fn] + n)
                n += vn
            return np.vstack(verts), np.vstack(faces)

        # Every visual part on the head (shells, lenses, antenna holders, ball studs); not the hull collider.
        self.head = self._bvh(*meshes(head, lambda name: "collider" not in name))
        self.shell = self._bvh(*meshes(shell, lambda name: name == "body_top_3dprint"))
        self.request, self.result = coal.DistanceRequest(), coal.DistanceResult()

    def _bvh(self, verts, faces):
        model = self.coal.BVHModelOBBRSS()
        model.beginModel(len(faces), len(verts))
        model.addVertices(verts)
        model.addTriangles(faces.astype(np.int64))
        model.endModel()
        return model

    def __call__(self, head_pose: np.ndarray, body_yaw: float = 0.0) -> float:
        T = np.array(head_pose, dtype=float)
        T[2, 3] += HEAD_Z
        head = T @ self.site_to_head
        shell = self.shell0 @ _T([0, 0, 0], Rotation.from_euler("z", body_yaw).as_quat(scalar_first=True))
        self.result.clear()
        gap = self.coal.distance(self.head, self.coal.Transform3s(head[:3, :3], head[:3, 3]),
                                 self.shell, self.coal.Transform3s(shell[:3, :3], shell[:3, 3]),
                                 self.request, self.result)
        return max(float(gap), 0.0)


_model: MeshClearance | None = None


def _init(scene: Path):
    global _model
    _model = MeshClearance(scene)


def _base_row(ij: tuple[int, int]) -> tuple[int, int, np.ndarray]:
    """Mesh gaps (mm) for one physical (yaw - body, pitch) over BASE's roll, z and x."""
    i, j = ij
    rel, pitch = float(BASE["rel_yaw"][i]), float(BASE["pitch"][j])
    out = np.empty((len(BASE["roll"]), len(BASE["z_mm"]), len(BASE["x_mm"])), np.float32)
    for a, roll in enumerate(BASE["roll"]):
        for b, z in enumerate(BASE["z_mm"]):
            for c, x in enumerate(BASE["x_mm"]):
                out[a, b, c] = _model(pose(x=float(x), z=float(z), roll=float(roll), pitch=pitch, yaw=rel)) * 1000
    return i, j, out


def _base_key(scene: Path) -> str:
    from importlib.metadata import PackageNotFoundError, version
    try:
        sdk = version("reachy-mini")
    except PackageNotFoundError:
        sdk = "unknown"
    blob = json.dumps({"axes": {k: v.tolist() for k, v in BASE.items()}, "sdk": sdk, "scene": scene.name,
                       "head_z": HEAD_Z, "model": "raw visual meshes, xl_330 vs body_top_3dprint, coal"})
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def base_grid(jobs: int = 16, *, refresh: bool = False) -> np.ndarray:
    """Mesh gap (mm) over BASE: (yaw - body, pitch, roll, z, x) of the physical pose. Cached (~26k CPU-s)."""
    scene = mjcf()
    path = CACHE / f"base-grid-{_base_key(scene)}.npz"
    if path.exists() and not refresh:
        with np.load(path) as data:
            return np.asarray(data["gap_mm"])
    shape = tuple(len(a) for a in BASE.values())
    grid = np.full(shape, np.nan, np.float32)
    tasks = list(itertools.product(range(shape[0]), range(shape[1])))
    with Pool(jobs, initializer=_init, initargs=(scene,)) as pool:  # resolve once, in the parent
        for n, (i, j, row) in enumerate(pool.imap_unordered(_base_row, tasks, chunksize=4), 1):
            grid[i, j] = row
            if n % 200 == 0 or n == len(tasks):
                print(f"  base grid {n}/{len(tasks)}", flush=True)
    assert not np.isnan(grid).any()
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, gap_mm=grid, **{f"axis_{k}": v for k, v in BASE.items()})
    return grid


def worst_case(base: np.ndarray) -> np.ndarray:
    """Worst-case gap (mm) for every FINE command: the minimum over its physical poses."""
    from numpy.lib.stride_tricks import sliding_window_view as windows
    from scipy.ndimage import minimum_filter1d

    assert base.shape == tuple(len(a) for a in BASE.values()), base.shape

    back = int(BACKLASH_DEG)
    assert np.allclose(np.diff(BASE["rel_yaw"]), 1) and BACKLASH_DEG == back
    # Signed yaw -77..77: turning the other way is the mirror image, roll flipped.
    signed = np.concatenate([base[:0:-1, :, ::-1], base], axis=0)
    zero = len(BASE["rel_yaw"]) - 1
    signed = minimum_filter1d(signed, size=2 * back + 1, axis=0, mode="nearest")
    gap = signed[zero + int(FINE["rel_yaw"][0]):zero + int(FINE["rel_yaw"][-1]) + 1]
    # Pitch: every whole degree from ``rise`` above the command to SAG_PITCH_DEG[1] below it.
    assert np.allclose(np.diff(BASE["pitch"]), 1)
    p0 = int(BASE["pitch"][0])
    spans = [(int(math.floor(u - rise(u) + 1e-9)) - p0, int(math.ceil(u + SAG_PITCH_DEG[1] - 1e-9)) - p0 + 1)
             for u in FINE["pitch"]]
    assert all(a >= 0 and b <= len(BASE["pitch"]) for a, b in spans), spans
    gap = np.stack([gap[:, a:b].min(axis=1) for a, b in spans], axis=1)
    # z: either end of SAG_Z_MM.
    gap = gap.reshape(*gap.shape[:3], len(AXES["z_mm"]), len(SAG_Z_MM), gap.shape[-1]).min(axis=4)
    # x: every 2 mm from SAG_X_MM[0] to [1].
    span = int(round((SAG_X_MM[1] - SAG_X_MM[0]) / 2)) + 1
    gap = windows(gap, span, axis=4).min(axis=-1)
    assert gap.shape == tuple(len(a) for a in FINE.values()), gap.shape
    return gap


def _upsample(nodes: np.ndarray, factors: dict[int, int]) -> np.ndarray:
    """Multilinear interpolation of ``nodes`` onto a grid ``factor`` times finer along each given axis."""
    out = nodes
    for axis, factor in factors.items():
        n = out.shape[axis]
        k = np.arange((n - 1) * factor + 1)
        i = np.minimum(k // factor, n - 2)
        t = ((k - i * factor) / factor).reshape([-1 if a == axis else 1 for a in range(out.ndim)])
        out = np.take(out, i, axis=axis) * (1 - t) + np.take(out, i + 1, axis=axis) * t
    return out


def build(worst: np.ndarray) -> tuple[np.ndarray, dict]:
    """Table nodes (mm) from the FINE worst case, lowered until interpolating them is never optimistic there."""
    from numpy.lib.stride_tricks import sliding_window_view as windows

    steps = {0: 5, 1: 2, 4: 2}  # FINE points per node step: yaw 5 deg / 1, pitch 2 / 1, x 4 mm / 2
    nodes = worst[::5, ::2, :, :, ::2].astype(np.float64)
    assert nodes.shape == tuple(len(a) for a in AXES.values()), nodes.shape
    optimism = np.maximum(_upsample(nodes, steps) - worst, 0.0)
    before = float(optimism.max())
    cube = optimism
    for axis, factor in steps.items():  # the most optimistic FINE point in each cell of the node grid
        cube = np.moveaxis(np.moveaxis(windows(cube, factor + 1, axis=axis), axis, -2)[..., ::factor, :]
                           .max(axis=-1), -1, axis)
    lower = cube
    for axis in steps:  # each node drops by the worst cell it is a corner of
        pad = [(1, 1) if a == axis else (0, 0) for a in range(lower.ndim)]
        padded = np.pad(lower, pad)
        lower = np.maximum(np.take(padded, np.arange(padded.shape[axis] - 1), axis=axis),
                           np.take(padded, np.arange(1, padded.shape[axis]), axis=axis))
    nodes = nodes - lower
    nodes = np.floor(nodes * 10 + 1e-9) / 10  # round down to storage (int16 0.1 mm; may be negative)
    after = float(np.max(_upsample(nodes, steps) - worst))
    assert after <= 1e-9, after
    stats = {"optimism_before_mm": round(before, 2), "nodes_lowered": int((lower > 0).sum()),
             "most_lowered_mm": round(float(lower.max()), 2), "optimism_after_mm": round(max(after, 0.0), 3)}
    return nodes, stats


def table(args) -> None:
    base = base_grid(args.jobs, refresh=args.refresh)
    nodes, stats = build(worst_case(base))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT, gap_decimm=np.round(nodes * 10).astype(np.int16),
        sag_pitch_deg=np.array(SAG_PITCH_DEG), sag_z_mm=np.array(SAG_Z_MM), sag_x_mm=np.array(SAG_X_MM),
        backlash_deg=np.array(BACKLASH_DEG), rise_deg=np.array([RISE_UP_DEG, RISE_LEVEL_DEG]), **AXES,
        provenance=np.array(f"research/measurements/head_reach.py table, {datetime.now(UTC):%Y-%m-%d}; "
                            "reachy_mini 1.10.0 MJCF raw visual meshes, head vs body_top_3dprint, coal; "
                            "worst case over sag, rise (pitch from rise_deg above the command, up / level, "
                            "to sag_pitch_deg[1] below) and yaw backlash; nodes lowered against "
                            f"interpolation optimism ({json.dumps(stats)})"))
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"wrote {OUT.relative_to(ROOT)}: {nodes.shape}, {OUT.stat().st_size} bytes, sha256 {digest}")
    print(f"interpolation vs the worst case on the 1 deg / 2 mm grid: {json.dumps(stats)}")
    print("Update the SHA-256 in assets/reach/README.md (reachy_reach refuses a table that does not match).")


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def _measured(value: dict) -> tuple[np.ndarray, float]:
    h = value["head_pose"]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [h["roll"], h["pitch"], h["yaw"]]).as_matrix()
    T[:3, 3] = [h["x"], h["y"], h["z"]]
    return T, float(value.get("body_yaw") or 0.0)


def _describe(T: np.ndarray, body: float) -> str:
    roll, pitch, yaw = Rotation.from_matrix(T[:3, :3]).as_euler("xyz", degrees=True)
    return (f"pitch {pitch:5.1f} yaw-body {yaw - math.degrees(body):6.1f} roll {roll:5.1f} "
            f"x {T[0, 3] * 1000:5.1f} y {T[1, 3] * 1000:5.1f} z {T[2, 3] * 1000:5.1f}")


# ----- session analysis (measured poses): PASS / FAIL / INCONCLUSIVE ---------------------------

PASS, FAIL, INCONCLUSIVE = "PASS", "FAIL", "INCONCLUSIVE"
EXIT = {PASS: 0, FAIL: 1, INCONCLUSIVE: 2}
SEVERITY = (PASS, INCONCLUSIVE, FAIL)


def worse(a: str, b: str) -> str:
    """The more severe verdict: FAIL over INCONCLUSIVE over PASS."""
    return max(a, b, key=SEVERITY.index)
SEATED_Z_MM = -25.0         # measured z below this: the head is down in the shell (the sleep seat), not at the rim
TELEMETRY_S = 0.1           # recorders poll /api/state/full at 10 Hz
MAX_GAP_S = 0.5             # a longer telemetry gap inside a span leaves it unobserved
MIN_COVERAGE = 0.9          # share of a span that must be observed
MIN_MM = 1.0                # testing-todo A1/A2: measured-pose mesh clearance at or above this passes
SEATING_PHASES = ("wake", "sleep", "recovery")  # lifecycle spans that start or end in the shell on purpose


def _span(label: str, phase: str, t0: float, t1: float, note: str = "") -> dict:
    return {"label": label, "phase": phase, "t0": float(t0), "t1": float(max(t1, t0)), "note": note}


def session_spans(session: Path, states: list[dict]) -> tuple[list[dict], list[str], str]:
    """The spans a session should have observed, in time order, and what is missing.

    Sweeps (steps.jsonl): the wake, every step from its start to the next (transition and hold),
    any abort's hold and recovery, the closing centre and the tuck. Auditions (events.jsonl with
    clip markers): the wake, every clip (to 1 s after its end), and the sleep. Anything else: the
    whole session. Lifecycle spans (wake, sleep, recovery) are reported apart from the rest.
    """
    missing: list[str] = []
    end_of_data = states[-1]["t"] if states else 0.0
    start_of_data = states[0]["t"] if states else 0.0
    steps = _rows(session / "steps.jsonl")
    events = _rows(session / "events.jsonl")
    clips = [e for e in events if e.get("kind") in ("clip_start", "clip_end")]
    if steps:
        rows, kind = steps, "sweep"
    elif clips:
        rows, kind = events, "audition"
    else:
        return ([_span("session", "session", start_of_data, end_of_data)] if states else [],
                [] if states else ["telemetry"], "session")
    rows = sorted(rows, key=lambda r: r["t"])
    marks = [r["t"] for r in rows]

    def next_mark(t: float) -> float:
        later = [m for m in marks if m > t]
        return later[0] if later else end_of_data

    spans: list[dict] = []
    first = {}
    for r in rows:
        first.setdefault(r["kind"], r)
    if "wake_body" in first:
        awake = first.get("awake")
        if awake is None:
            missing.append("wake: no 'awake' mark")
        spans.append(_span("wake", "wake", first["wake_body"]["t"], (awake or first["wake_body"])["t"]
                           if awake else next_mark(first["wake_body"]["t"])))
    else:
        missing.append("wake: no 'wake_body' mark")
    if kind == "sweep":
        plan = next((r for r in rows if r["kind"] == "plan"), None)
        started = {r["n"]: r for r in rows if r["kind"] == "step"}
        held = {r["n"] for r in rows if r["kind"] == "hold"}
        expected = list(range(1, len(plan["steps"]) + 1)) if plan else sorted(started)
        if plan is None:
            missing.append("plan: not logged (older sweep); expected spans are the steps that started")
        for n in expected:
            if n not in started:
                label = plan["steps"][n - 1] if plan else str(n)
                missing.append(f"step #{n} {label}: never started")
                continue
            r = started[n]
            spans.append(_span(f"#{n} {r['label']}", "sweep", r["t"], next_mark(r["t"]),
                               "" if n in held else "no hold (cut short)"))
        for r in rows:
            if r["kind"] == "abort":
                spans.append(_span(f"held after abort: {r.get('reason', '')}"[:60], "held", r["t"], next_mark(r["t"])))
            elif r["kind"] == "recover":
                spans.append(_span("recovery", "recovery", r["t"], next_mark_kind(rows, r["t"], "asleep", end_of_data)))
            elif r["kind"] == "wind_down":
                last_step = max((s["t"] for s in rows if s["kind"] in ("hold", "step") and s["t"] < r["t"]),
                                default=None)
                if last_step is not None:
                    tail = max((s["t"] for s in rows if s["kind"] == "hold" and s["t"] < r["t"]), default=last_step)
                    spans.append(_span("centre", "sweep", tail, r["t"]))
                spans.append(_span("sleep", "sleep", r["t"], next_mark_kind(rows, r["t"], "asleep", end_of_data)))
    else:
        starts = {}
        for r in rows:
            if r["kind"] == "clip_start":
                starts[r["label"]] = r["t"]
            elif r["kind"] == "clip_end" and r["label"] in starts:
                spans.append(_span(r["label"], "clip", starts.pop(r["label"]), r["t"] + 1.0))
        for label, t in starts.items():
            missing.append(f"clip {label}: no clip_end")
            spans.append(_span(label, "clip", t, next_mark(t), "no clip_end"))
        for r in rows:
            if r["kind"] == "wind_down":
                spans.append(_span("sleep", "sleep", r["t"], next_mark_kind(rows, r["t"], "asleep", end_of_data)))
    if not any(s["phase"] == "sleep" for s in spans):
        missing.append("sleep: no 'wind_down' mark")
    return sorted(spans, key=lambda s: s["t0"]), missing, kind


def next_mark_kind(rows: list[dict], t: float, kind: str, default: float) -> float:
    return next((r["t"] for r in rows if r["kind"] == kind and r["t"] > t), default)


def evaluate_span(span: dict, states: list[dict], model, min_mm: float = MIN_MM) -> dict:
    """Measured-pose clearance over one span, with coverage, the largest telemetry gap and every exclusion."""
    t0, t1 = span["t0"], span["t1"]
    inside = [r for r in states if t0 <= r["t"] <= t1]
    excluded: dict[str, int] = {}
    valid = []
    for r in inside:
        value = r.get("value") or {}
        if r.get("error") or not isinstance(value.get("head_pose"), dict):
            reason = f"read failed ({r['error']})" if r.get("error") else "no head_pose"
            excluded[reason] = excluded.get(reason, 0) + 1
        else:
            valid.append(r)
    times = [t0, *(r["t"] for r in valid), t1]
    gaps = np.diff(times) if len(times) > 1 else np.array([t1 - t0])
    duration = max(t1 - t0, 1e-9)
    unobserved = float(np.sum(np.maximum(gaps - 2 * TELEMETRY_S, 0.0)))
    out = {**span, "samples": len(valid), "max_gap_s": round(float(gaps.max()), 3) if len(gaps) else None,
           "coverage": round(max(0.0, 1.0 - unobserved / duration), 3), "excluded": excluded,
           "min_mm": None, "at": "", "near_s": 0.0, "seated": 0}
    seating = span["phase"] in SEATING_PHASES
    measured = []
    for r in valid:
        T, body = _measured(r["value"])
        z_mm = T[2, 3] * 1000
        gap = model(T, body) * 1000
        if z_mm < SEATED_Z_MM:
            out["seated"] += 1
            if seating:
                continue  # the intended seat: reported as "seated", not scored as the rim
        measured.append((gap, T, body))
    if measured:
        gap, T, body = min(measured, key=lambda m: m[0])
        out["min_mm"] = round(gap, 2)
        out["at"] = _describe(T, body)
        out["near_s"] = round(sum(g <= CONTACT_MM for g, _, _ in measured) * TELEMETRY_S, 1)
    problems = []
    if out["seated"] and not seating:
        problems.append((FAIL, f"{out['seated']} samples seated in the shell (z < {SEATED_Z_MM:g} mm) outside a lifecycle phase"))
    if out["min_mm"] is not None and out["min_mm"] < min_mm:
        where = "above the seat (rim)" if seating else "measured"
        problems.append((FAIL, f"{where} clearance {out['min_mm']:.2f} mm < {min_mm:g} mm"))
    if not valid:
        problems.append((INCONCLUSIVE, "no telemetry"))
    elif out["max_gap_s"] > MAX_GAP_S:
        problems.append((INCONCLUSIVE, f"telemetry gap {out['max_gap_s']:.2f} s > {MAX_GAP_S:g} s"))
    if valid and out["coverage"] < MIN_COVERAGE:
        problems.append((INCONCLUSIVE, f"coverage {out['coverage']:.0%} < {MIN_COVERAGE:.0%}"))
    if span.get("note"):
        problems.append((INCONCLUSIVE, span["note"]))
    verdicts = [v for v, _ in problems]
    out["verdict"] = FAIL if FAIL in verdicts else INCONCLUSIVE if INCONCLUSIVE in verdicts else PASS
    out["why"] = "; ".join(why for _, why in problems)
    return out


def analyze_session(session: Path, model=None, min_mm: float = MIN_MM) -> dict:
    """PASS / FAIL / INCONCLUSIVE for a session's measured head poses against the shell mesh."""
    model = model or MeshClearance()
    rows = _rows(session / "robot_state.jsonl")
    states = sorted(rows, key=lambda r: r["t"])
    spans, missing, kind = session_spans(session, states)
    results = [evaluate_span(span, states, model, min_mm) for span in spans]
    covered = [r for r in rows if any(s["t0"] <= r["t"] <= s["t1"] for s in spans)]
    verdicts = [r["verdict"] for r in results]
    verdict = (FAIL if FAIL in verdicts else INCONCLUSIVE if (INCONCLUSIVE in verdicts or missing or not results)
               else PASS)
    return {"session": session.name, "kind": kind, "verdict": verdict, "spans": results, "missing": missing,
            "telemetry_rows": len(rows), "rows_outside_spans": len(rows) - len(covered), "min_mm": min_mm}


def print_report(report: dict, out=print) -> None:
    out(f"== {report['session']} ({report['kind']}): {report['verdict']}  "
        f"(measured-pose mesh clearance >= {report['min_mm']:g} mm; lifecycle seat z < {SEATED_Z_MM:g} mm "
        "reported apart)")
    order = ("wake", "sweep", "clip", "session", "held", "recovery", "sleep")
    for phase in order:
        rows = [r for r in report["spans"] if r["phase"] == phase]
        if not rows:
            continue
        out(f"  -- {phase}: {len(rows)} span(s), "
            f"{sum(r['verdict'] == PASS for r in rows)} pass, {sum(r['verdict'] == FAIL for r in rows)} fail, "
            f"{sum(r['verdict'] == INCONCLUSIVE for r in rows)} inconclusive")
        for r in sorted(rows, key=lambda r: (r["min_mm"] if r["min_mm"] is not None else -1)):
            mm = f"{r['min_mm']:5.2f}" if r["min_mm"] is not None else "  n/a"
            excl = ", ".join(f"{k}: {v}" for k, v in r["excluded"].items())
            seat = f", seated {r['seated']}" if r["seated"] else ""
            out(f"    {r['label'][:40]:40} {r['verdict']:12} min {mm} mm  {r['near_s']:4.1f} s <= {CONTACT_MM:g} mm  "
                f"n {r['samples']:4d}  cover {r['coverage']:.0%}  gap {r['max_gap_s'] or 0:.2f} s"
                f"{seat}{'  excluded ' + excl if excl else ''}")
            if r["why"]:
                out(f"      why: {r['why']}")
            if r["at"] and r["verdict"] == FAIL:
                out(f"      at: {r['at']}")
    for m in report["missing"]:
        out(f"  missing: {m}")
    out(f"  telemetry rows {report['telemetry_rows']}, outside every span {report['rows_outside_spans']}")
    out(f"  verdict: {report['verdict']}")


def check(args) -> int:
    """PASS / FAIL / INCONCLUSIVE per session; exit 0 only when every session passes (1 FAIL, 2 INCONCLUSIVE)."""
    model = MeshClearance()
    worst = PASS
    for session in map(Path, args.sessions):
        session = session.expanduser()
        report = analyze_session(session, model, args.min_mm)
        print_report(report)
        if args.json:
            with Path(args.json).open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(report) + "\n")
        worst = worse(worst, report["verdict"])
    return EXIT[worst]


def _worst_sample(s: dict) -> float:
    """Worst-case mesh gap (mm) for one commanded pose, straight from the model (no table)."""
    b = math.radians(s["body"])
    xb = s["x"] * math.cos(b) + s["y"] * math.sin(b)
    yb = -s["x"] * math.sin(b) + s["y"] * math.cos(b)
    rel = s["yaw"] - s["body"]
    worst = math.inf
    for drel in np.arange(-BACKLASH_DEG, BACKLASH_DEG + 1e-9, 1.0):
        for pitch in pitch_set(s["pitch"]):
            for dz in SAG_Z_MM:
                for dx in np.arange(SAG_X_MM[0], SAG_X_MM[1] + 1e-9, 2.0):
                    gap = _model(pose(x=xb + dx, y=yb, z=s["z"] + dz, roll=s["roll"], pitch=pitch,
                                      yaw=rel + drel)) * 1000
                    worst = min(worst, gap)
    return worst


def samples(n: int, seed: int, edge: float = 0.75) -> list[dict]:
    """Commanded poses: ``edge`` of them within a few degrees of the envelope's yaw edge, the rest uniform."""
    sys.path.insert(0, str(ROOT / "src"))
    import loopy.motion.reach as reachy_reach

    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        s = dict(body=float(rng.choice([0.0, rng.uniform(-45, 45)])), pitch=rng.uniform(-30, reachy_reach.PITCH_DOWN_MAX),
                 roll=rng.uniform(-20, 20), x=rng.uniform(-12, 12), y=rng.uniform(-12, 12), z=rng.uniform(-12, 12))
        if rng.random() < edge:  # toward the edges: poses near their own reach, where the guarantee is tight
            side = float(rng.choice([-1.0, 1.0]))
            reach = reachy_reach.rel_reach(s["roll"], s["pitch"], s["body"], s["x"] / 1000, s["y"] / 1000,
                                           s["z"] / 1000, side, 50)
            if reach <= 0:
                s["roll"], s["x"], s["y"], s["z"] = (v * rng.uniform(0, .5) for v in (s["roll"], s["x"], s["y"], s["z"]))
                s["pitch"] = min(s["pitch"], rng.uniform(-10, 12))
                reach = reachy_reach.rel_reach(s["roll"], s["pitch"], s["body"], s["x"] / 1000, s["y"] / 1000,
                                               s["z"] / 1000, side, 50)
            s["yaw"] = s["body"] + side * max(0.0, reach + rng.uniform(-2.0, 1.0))
        else:
            s["yaw"] = s["body"] + rng.uniform(-65, 65)
        out.append(s)
    return out


def validate(args) -> int:
    """The runtime table (reachy_reach) against the worst-case mesh model; exit 1 if it is ever optimistic."""
    sys.path.insert(0, str(ROOT / "src"))
    import loopy.motion.reach as reachy_reach

    poses = samples(args.n, args.seed, args.edge)
    table_gap = np.array([reachy_reach.head_clearance(s["roll"], s["pitch"], s["yaw"], s["body"],
                                                      s["x"] / 1000, s["y"] / 1000, s["z"] / 1000) for s in poses])
    clear = np.array([reachy_reach.pose_clear(s["roll"], s["pitch"], s["yaw"], s["body"],
                                              s["x"] / 1000, s["y"] / 1000, s["z"] / 1000) for s in poses])
    with Pool(args.jobs, initializer=_init, initargs=(mjcf(),)) as pool:
        truth = np.array(pool.map(_worst_sample, poses, chunksize=4))
    near = (truth > 0) & (truth < 10)
    bad = clear & (truth < reachy_reach.CLEARANCE_MM - 1e-6)
    print(f"{len(poses)} commanded poses ({args.edge:.0%} within a few degrees of their yaw edge), seed {args.seed}; "
          f"table {reachy_reach.TABLE.sha256[:12]}")
    print(f"  the table says clear: {clear.sum()}; worst-case model gap there: min {truth[clear].min():.2f} mm, "
          f"p0.5 {np.percentile(truth[clear], .5):.2f} mm")
    print(f"  table - model where 0 < model < 10 mm: median {np.median((table_gap - truth)[near]):+.2f}, "
          f"max {(table_gap - truth)[near].max():+.2f} mm (positive = optimistic)")
    print(f"  model-clear (>= {reachy_reach.CLEARANCE_MM} mm) poses the table rejects: "
          f"{((truth >= reachy_reach.CLEARANCE_MM) & ~clear).sum()}")
    print(f"  table says clear but the worst-case model reads under {reachy_reach.CLEARANCE_MM} mm: {bad.sum()}")
    for i in np.flatnonzero(bad)[:10]:
        print("    ", {k: round(v, 2) for k, v in poses[i].items()}, f"table {table_gap[i]:.2f} model {truth[i]:.2f}")
    print("PASS" if not bad.any() else "FAIL")
    return 1 if bad.any() else 0


# ----- lifecycle paths (wake, sleep, recovery) against the mesh ----------------------------------

TRAVEL_NOISE_MM = 0.2       # mesh gap wiggle along a straight path that is not a trend
LIFECYCLE_SAMPLE = 3        # score every 3rd writer tick (60 ms)


def _worst_pose(model, p, coarse: bool = True) -> float:
    """Worst-case mesh gap (mm) for a commanded writer Pose (degrees, metres)."""
    b = math.radians(p.body)
    xb = (p.x * math.cos(b) + p.y * math.sin(b)) * 1000
    yb = (-p.x * math.sin(b) + p.y * math.cos(b)) * 1000
    pitches = pitch_set(p.pitch, None if coarse else 1.0)
    yaws = (-BACKLASH_DEG, 0.0, BACKLASH_DEG) if coarse else np.arange(-BACKLASH_DEG, BACKLASH_DEG + 1e-9, 1.0)
    return min(model(pose(x=xb + dx, y=yb, z=p.z * 1000 + dz, roll=p.roll, pitch=pitch,
                          yaw=p.yaw - p.body + dy)) * 1000
               for pitch in pitches for dz in SAG_Z_MM for dx in SAG_X_MM for dy in yaws)


def lifecycle_scenarios() -> dict:
    """Name -> callable(dt) returning [(phase, Pose), ...]: wake and sleep through the real writer, from the extremes."""
    sys.path.insert(0, str(ROOT / "src"))
    from loopy.perception.attention import Candidate, GazeFollower, Observation
    from loopy.motion.body import SLEEP, BodyState, Pose
    from loopy.motion.expression import Offsets
    from loopy.motion.motion import Motion
    from loopy.runtime.runtime import Channel, Effect, Scope, Source

    dt = 0.02

    def rig(initial=None, assist=False, enabled=True):
        motion = Motion(initial, sway=False, body_assist=assist, enabled=enabled)
        motion.gaze_follower = GazeFollower(max_speed=18)
        motion.expression.ease.value = 1
        motion.effect_permitted = lambda effect: effect is None or effect.id == "look"
        motion.step(10.0, dt)
        return motion

    def run(motion, until, limit=900, face=None):
        out = []
        for _ in range(limit):
            now = motion.now + dt
            if face is not None and round(now / dt) % 5 == 0:
                motion.observation = Observation(round(now * 1000), now, (Candidate(.4, .3, .2, .3, .9, *face),))
            out.append((motion.body.phase, motion.step(now, dt), motion.reach.last_box))
            if until(motion):
                break
        return out

    def asleep(m):
        return m.body.state == BodyState.ASLEEP

    def awake(m):
        return m.body.state == BodyState.AWAKE

    def hold_pose(motion, offsets, ticks=150):
        motion.expression.hold_offsets(offsets, motion.now)
        run(motion, lambda m: False, ticks)

    def sleep_then_wake(motion):
        motion.wind_down()
        path = run(motion, asleep)
        motion.wake_body()
        return path + run(motion, awake)

    def turned_body():  # the body assist turned out to a wide face, then goodnight
        motion = rig(assist=True)
        run(motion, lambda m: False, 400, face=(55.0, 0.0))
        assert motion.pose.body > 25
        return sleep_then_wake(motion)

    def turned_body_look_low():  # a pinned look low and wide with the assist, then goodnight
        motion = rig(assist=True)
        effect = Effect("look", Scope(1, 0), Source.EMBODIED, Channel.MOTION, "look_at", 1e9)
        motion.look_at(45.0, 10.0, effect=effect, ttl=6)
        run(motion, lambda m: False, 300)
        return sleep_then_wake(motion)

    def low_head_turned():  # held low, rolled and turned (the writer keeps it at the envelope edge)
        motion = rig()
        hold_pose(motion, Offsets(roll=6, pitch=14, yaw=-20, z=-.006))
        return sleep_then_wake(motion)

    def sulk():
        motion = rig()
        motion.express("sulk")
        run(motion, lambda m: False, 250)
        return sleep_then_wake(motion)

    def fault_hold_jammed():  # a fault holds a pose already on the rim (as measured at stage B's stall)
        jammed = Pose(roll=2.0, pitch=18.0, yaw=30.0, x=0.0, z=-0.004)
        motion = rig(jammed)
        motion.hold_body()
        run(motion, lambda m: False, 50)
        return sleep_then_wake(motion)

    def fault_hold_turned_wake():  # held turned and low, then woken (not slept) from the hold
        motion = rig(Pose(roll=-4.0, pitch=12.0, yaw=40.0, body=25.0, z=-0.003))
        motion.hold_body()
        run(motion, lambda m: False, 50)
        motion.wake_body()
        return run(motion, awake)

    def reseed_jammed():  # an outage recovery re-seeds from a measured pose on the rim, then lifts
        motion = rig(enabled=False)
        motion.reseed(Pose(roll=0.0, pitch=16.0, yaw=-26.0, body=0.0, z=-0.005))
        assert motion.unclear_start is not None
        motion.enabled = True
        motion.wake_body()
        return run(motion, awake)

    def from_sleep():  # the ordinary wake from the shell, then back to sleep
        motion = rig(SLEEP)
        motion.hold_body()
        motion.wake_body()
        path = run(motion, awake)
        motion.wind_down()
        return path + run(motion, asleep)

    return {f.__name__: f for f in (turned_body, turned_body_look_low, low_head_turned, sulk, fault_hold_jammed,
                                     fault_hold_turned_wake, reseed_jammed, from_sleep)}


def lifecycle_check(path: list, model, every: int = LIFECYCLE_SAMPLE, coarse: bool = True, score=None) -> dict:
    """Score a writer path's lifecycle phases against the mesh (worst case of sag and backlash).

    Travel (every phase but the tuck and the rest) may start too close (a hold on the rim, the
    seat itself) but must then only open the gap until it is clear, and must never come back
    within CONTACT_MM once it was clear: that would be the rim. The tuck must close the gap
    monotonically onto the seat: a dip then a rise on the way down is a rim crossing, not the
    intended seating.

    ``score(model, pose, box, coarse)`` reads a path entry's mesh gap (default: the worst case
    of sag and backlash around the command; reach_refined passes the refined model's box).
    """
    runs: list[tuple[str, list[float]]] = []  # contiguous phases in order, a phase may recur
    for i, (phase, p, *box) in enumerate(path):
        if i % every and i != len(path) - 1:
            continue
        if not runs or runs[-1][0] != phase:
            runs.append((phase, []))
        runs[-1][1].append(_worst_pose(model, p, coarse) if score is None else score(model, p, box[0], coarse))
    problems = []
    seated = ("tuck", "asleep")
    segment: list[float] = []
    for phase, gaps in [*runs, ("tuck", [])]:  # a sentinel closes the last travel segment
        if phase not in seated:
            segment += gaps
            continue
        # A travel segment: it may start too close (a hold on the rim, the seat) but then only
        # opens the gap until clear (>= 3 mm), and once clear never comes back to CONTACT_MM.
        best = -math.inf
        for g in segment:
            if best >= 3.0 and g <= CONTACT_MM:
                problems.append(f"travel came back to {g:.2f} mm after being clear: rim")
                break
            if -math.inf < best < 3.0 and g < best - TRAVEL_NOISE_MM:
                problems.append(f"travel closed from {best:.2f} to {g:.2f} mm while too close")
                break
            best = max(best, g)
        segment = []
        if phase == "tuck" and gaps:
            # The tuck closes onto the seat: touching and then opening again is a rim crossing.
            low = math.inf
            for g in gaps:
                if low <= CONTACT_MM and g > low + TRAVEL_NOISE_MM:
                    problems.append(f"tuck touched ({low:.2f} mm) and opened to {g:.2f} mm: rim crossing")
                    break
                low = min(low, g)
    summary: dict[str, tuple[float, float, float]] = {}
    for phase, gaps in runs:
        label = phase if phase not in summary else f"{phase}#{sum(ph == phase for ph, _ in runs)}"
        summary[label] = (round(min(gaps), 2), round(gaps[0], 2), round(gaps[-1], 2))
    return {"phases": summary, "problems": problems, "verdict": FAIL if problems else PASS}


def lifecycle(args) -> int:
    model = MeshClearance()
    worst = PASS
    for name, scenario in lifecycle_scenarios().items():
        report = lifecycle_check(scenario(), model, every=args.every, coarse=not args.fine)
        worst = FAIL if report["verdict"] == FAIL else worst
        print(f"{name:24} {report['verdict']:5} " + "  ".join(
            f"{ph} min {mn:.1f} ({a:.1f}->{b:.1f})" for ph, (mn, a, b) in report["phases"].items()))
        for problem in report["problems"]:
            print(f"    {problem}")
    print(f"lifecycle: {worst}")
    return EXIT[worst]


# ----- the rise: how far above its command the head sits, from every recorded session -------------

RISE_FIT = ROOT / "research" / "measurements" / "worst-rise-fit-2026-09-28.json"
JAMMED = "153042Z"          # the first audition jammed on the shell from clip 5: replayed, never fitted


def _recorded(exclude=(JAMMED,)) -> list:
    """servo_data's sessions (every 2026-09-27 session with the writer's targets and telemetry, re-timed)."""
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT)]
    import servo_data as sd
    return sd.sessions(exclude=exclude)


def rise_samples(sessions) -> dict[str, np.ndarray]:
    """Per usable sample (servo_data flags): the lowest commanded pitch over the ticks it may reflect (u),
    the measured pitch, and the x and z deviation from the tick that best fits them (x back, z low)."""
    import servo_data as sd

    cols: dict[str, list] = {k: [] for k in ("u", "u_hi", "pitch", "hold", "session", "dx", "dz", "rise_at_xz")}
    for s in sessions:
        hold = sd.regimes(s)["hold"]
        u = sd._union(s.c["pitch"], s, True)
        for k in np.flatnonzero(s.use):
            a, b = s.first[k], s.tick[k] + 1
            dx = s.m["x"][k] - s.c["x"][a:b]
            dz = s.m["z"][k] - np.minimum(s.c["z"][a:b], 0.0)
            j = int(np.argmin(np.maximum(SAG_X_MM[0] - dx, 0) + np.maximum(SAG_Z_MM[0] - dz, 0)))
            for key, value in (("u", u[k]), ("u_hi", s.c["pitch"][a:b].max()), ("pitch", s.m["pitch"][k]),
                               ("hold", hold[k]), ("session", s.name), ("dx", dx[j]), ("dz", dz[j]),
                               ("rise_at_xz", s.c["pitch"][a + j] - s.m["pitch"][k])):
                cols[key].append(value)
    return {k: np.array(v) for k, v in cols.items()}


def rise_model(u: np.ndarray, measured: np.ndarray) -> tuple[float, float]:
    """(looking up, level or down): the largest rise (commanded minus measured pitch) with the command below 0,
    and above -1 (the model is linear between -1 and 0, so both ends cover that degree)."""
    up = u - measured
    return float(up[u < 0].max(initial=0.0)), float(up[u > -1].max(initial=0.0))


def _rise_between(u: np.ndarray, up: float, level: float) -> np.ndarray:
    return up + np.clip(u + 1.0, 0.0, 1.0) * (level - up)


def rise_fit(args) -> int:
    """The rise from every recorded session: per commanded pitch, the model, its held-out margin, x and z."""
    sessions = _recorded()
    d = rise_samples(sessions)
    names = sorted({s.name for s in sessions})
    u, meas, hold = d["u"], d["pitch"], d["hold"].astype(bool)
    up, level = rise_model(u, meas)
    report: dict = {"sessions": names, "samples": int(len(u)), "in_sample": {"up": round(up, 2), "level": round(level, 2)},
                    "bins": [], "held_out": {}}
    print(f"{len(names)} sessions, {len(u)} usable samples (servo_data: no contact, 3 s after one, or seat)")
    print("rise = commanded (lowest over the ticks a sample may reflect) minus measured pitch; positive: higher")
    print(f"  {'commanded':>11} {'n':>6} {'holds':>6} {'max rise hold':>13} {'transition':>10} {'median':>6} "
          f"{'most-up measured':>16}")
    for lo in np.arange(math.floor(u.min() / 2.5) * 2.5, u.max(), 2.5):
        sel = (u >= lo) & (u < lo + 2.5)
        if not sel.any():
            continue
        r = (u - meas)[sel]
        h, t = r[hold[sel]], r[~hold[sel]]
        row = {"commanded": [float(lo), float(lo + 2.5)], "n": int(sel.sum()), "holds": int(len(h)),
               "max_rise_hold": round(float(h.max()), 2) if len(h) else None,
               "max_rise_transition": round(float(t.max()), 2) if len(t) else None,
               "median_rise": round(float(np.median(r)), 2), "most_up_measured": round(float(meas[sel].min()), 1)}
        report["bins"].append(row)
        fmt = lambda v: f"{v:6.2f}" if v is not None else "     -"  # noqa: E731
        print(f"  {lo:5.1f}..{lo + 2.5:5.1f} {row['n']:6d} {row['holds']:6d} {fmt(row['max_rise_hold']):>13} "
              f"{fmt(row['max_rise_transition']):>10} {row['median_rise']:6.2f} {row['most_up_measured']:16.1f}")
    # Held out: two folds of sessions (as reach_refined's fit), and each session left out.
    splits = {"two_folds": [(names[1::2], names[0::2]), (names[0::2], names[1::2])],
              "leave_one_out": [([m for m in names if m != n], [n]) for n in names]}
    for kind, pairs in splits.items():
        worst = (-math.inf, "", 0.0)
        for train, test in pairs:
            a = np.isin(d["session"], train)
            b = np.isin(d["session"], test)
            fu, fl = rise_model(u[a], meas[a])
            excess = (u[b] - meas[b]) - _rise_between(u[b], fu, fl)
            i = int(np.argmax(excess))
            if excess[i] > worst[0]:
                worst = (float(excess[i]), str(d["session"][b][i]), float(u[b][i]))
        report["held_out"][kind] = {"max_excess": round(worst[0], 2), "session": worst[1], "commanded": round(worst[2], 1)}
        print(f"held out ({kind}): largest rise past the model fitted without it {worst[0]:+.2f} deg "
              f"({worst[1]}, commanded {worst[2]:.1f})")
    margin = max(0.5, math.ceil(max(v["max_excess"] for v in report["held_out"].values()) * 2 - 1e-9) / 2)
    need = (math.ceil(up + margin - 1e-9), math.ceil(level + margin - 1e-9))
    ok = RISE_UP_DEG >= need[0] and RISE_LEVEL_DEG >= need[1]
    report["margin"] = margin
    report["required"] = {"up": need[0], "level": need[1]}
    report["constants"] = {"RISE_UP_DEG": RISE_UP_DEG, "RISE_LEVEL_DEG": RISE_LEVEL_DEG, "cover": ok}
    print(f"model: up {up:.2f} + {margin} -> {need[0]} deg (RISE_UP_DEG {RISE_UP_DEG:g}); level or down "
          f"{level:.2f} + {margin} -> {need[1]} deg (RISE_LEVEL_DEG {RISE_LEVEL_DEG:g}): {'covered' if ok else 'NOT covered'}")
    # x and z, looking up against level and down (the tick that best fits them), and whether they co-occur
    # with a rise.
    regimes = {"looking up (every command < -5)": d["u_hi"] < -5, "level (-5..3)": (u >= -5) & (d["u_hi"] < 3),
               "down (>= 3)": u >= 3}
    report["x_z"] = {}
    for label, sel in regimes.items():
        dx, dz, r = d["dx"][sel], d["dz"][sel], d["rise_at_xz"][sel]
        back, low = dx < SAG_X_MM[0], dz < SAG_Z_MM[0]
        row = {"n": int(sel.sum()), "x_back_min": round(float(dx.min()), 2), "x_forward_max": round(float(dx.max()), 2),
               "x_past_set": int(back.sum()), "x_past_set_holds": int((back & hold[sel]).sum()),
               "z_low_min": round(float(dz.min()), 2), "z_past_set": int(low.sum()),
               "z_past_set_holds": int((low & hold[sel]).sum()),
               "largest_rise_with_x_past_set": round(float(r[back].max()), 2) if back.any() else None,
               "x_back_min_with_rise_over_5": round(float(dx[r > 5].min()), 2) if (r > 5).any() else None}
        report["x_z"][label] = row
        print(f"{label}: n {row['n']}; x {row['x_back_min']:+.2f}..{row['x_forward_max']:+.2f} mm, past "
              f"{SAG_X_MM[0]:g} {row['x_past_set']} ({row['x_past_set_holds']} holds), the head then at most "
              f"{row['largest_rise_with_x_past_set']} deg above its command; with a rise over 5 deg x >= "
              f"{row['x_back_min_with_rise_over_5']}; z down to {row['z_low_min']:+.2f} mm, past {SAG_Z_MM[0]:g} "
              f"{row['z_past_set']} ({row['z_past_set_holds']} holds)")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
        print(f"wrote {args.out}")
    return 0 if ok else 1


# ----- replay: every recorded measured pose against the worst-case table ---------------------------

REGIMES = (("looking up (commanded pitch < -5)", -math.inf, -5.0), ("level (-5 to 5)", -5.0, 5.0 + 1e-9),
           ("looking down (> 5)", 5.0 + 1e-9, math.inf))


def in_worst_set(s, ticks: np.ndarray, k: int) -> np.ndarray:
    """Which commands (``ticks``) have measured sample ``k`` inside their worst-case physical set (pitch, z, x
    and yaw relative to the body; roll and y are left to the margin)."""
    u = s.c["pitch"][ticks]
    zc = np.minimum(s.c["z"][ticks], 0.0)
    return ((u - np.array([rise(v) for v in u]) - 1e-6 <= s.m["pitch"][k])
            & (s.m["pitch"][k] <= u + SAG_PITCH_DEG[1] + 1e-6)
            & (zc + SAG_Z_MM[0] - 1e-6 <= s.m["z"][k]) & (s.m["z"][k] <= zc + SAG_Z_MM[1] + 1e-6)
            & (s.c["x"][ticks] + SAG_X_MM[0] - 1e-6 <= s.m["x"][k]) & (s.m["x"][k] <= s.c["x"][ticks] + SAG_X_MM[1] + 1e-6)
            & (np.abs(s.m["yaw"][k] - s.c["yaw"][ticks]) <= BACKLASH_DEG + 1e-6))


NOMINAL_DELAY_S = (0.15, 0.25)  # command to telemetry, the common delay (0.18-0.22 s in the auditions)


def replay_session(s) -> dict:
    """One session's commands through the worst-case table: per measured sample, the prediction (the lowest
    reading over the ticks it may reflect) and its flags; per contact, whether the table would have let through
    a command that led to it.

    Each contact came from one of the commands sent 0.10-0.35 s before it: those whose worst-case set holds
    the measured pose. It would have been allowed if any of them reads clear. A contact in no command's set
    (the shell had displaced the head, or it moved outside the model) is judged by the commands at the
    nominal delay instead, and counted apart."""
    import servo_data as sd

    import loopy.motion.reach as reachy_reach

    reading = np.array([reachy_reach.worst_clearance(**s.pose(i)) for i in range(len(s.c["t"]))])
    clear = (reading >= reachy_reach.CLEARANCE_MM - 1e-6) & (s.c["pitch"] <= reachy_reach.PITCH_DOWN_MAX + 1e-6)
    pred = sd._union(reading, s, True)
    allowed, outside, allowed_outside = [], 0, []
    for k in np.flatnonzero(s.contact):
        ticks = np.arange(s.first[k], s.tick[k] + 1)
        held = ticks[in_worst_set(s, ticks, k)]
        if len(held):
            allowed += [int(k)] if clear[held].any() else []
            continue
        outside += 1
        lag = s.m["t"][k] - s.c["t"][ticks]
        nominal = ticks[(lag >= NOMINAL_DELAY_S[0]) & (lag <= NOMINAL_DELAY_S[1])]
        allowed_outside += [int(k)] if clear[nominal].any() else []
    return {"session": s.name, "measured": s.gap, "predicted": pred, "pitch": s.c["pitch"][s.tick],
            "free": ~s.seat & ~s.contact & ~s.post, "contact": int(s.contact.sum()), "contact_allowed": allowed,
            "contact_outside": outside, "contact_allowed_outside": allowed_outside,
            "at": [_describe_sample(s, k) for k in (allowed + allowed_outside)[:3]]}


def _describe_sample(s, k: int) -> str:
    return (f"t {s.m['t'][k]:.2f} measured pitch {s.m['pitch'][k]:.1f} yaw-body {s.m['yaw'][k]:.1f} "
            f"gap {s.gap[k]:.2f} mm")


def replay(args) -> int:
    """Every recorded measured pose against the worst-case table (reachy_reach, the table on disk)."""
    sessions = _recorded(exclude=())
    import loopy.motion.reach as reachy_reach

    with Pool(min(args.jobs, len(sessions))) as pool:
        results = pool.map(replay_session, sessions)
    g = np.concatenate([r["measured"] for r in results])
    p = np.concatenate([r["predicted"] for r in results])
    pitch = np.concatenate([r["pitch"] for r in results])
    free = np.concatenate([r["free"] for r in results])
    print(f"table {reachy_reach.TABLE.sha256[:12]}; {len(sessions)} sessions, {len(g)} measured samples, {free.sum()} "
          "free (no contact, 3 s after one, or seat)")
    print("measured mesh gap minus the prediction (the lowest table reading over the ticks a sample may reflect):")
    bad = 0
    out = {"table": reachy_reach.TABLE.sha256, "regimes": {}}
    for label, lo, hi in REGIMES:
        for scope, sel in (("all", free), ("prediction < 10 mm", free & (p < 10))):
            sel = sel & (pitch >= lo) & (pitch < hi)
            dv = (g - p)[sel]
            if not len(dv):
                continue
            row = {"n": int(sel.sum()), "min": round(float(dv.min()), 2), "p0.1": round(float(np.percentile(dv, .1)), 2),
                   "median": round(float(np.median(dv)), 2), "negative": int((dv < 0).sum()),
                   "closest_measured": round(float(g[sel].min()), 2)}
            out["regimes"][f"{label}, {scope}"] = row
            bad += row["negative"] if scope == "all" else 0
            print(f"  {label:34} {scope:18} n {row['n']:6d}  min {row['min']:+6.2f}  p0.1 {row['p0.1']:+6.2f}  "
                  f"median {row['median']:+6.2f}  negative {row['negative']}  closest measured {row['closest_measured']:.2f}")
    contacts = sum(r["contact"] for r in results)
    outside = sum(r["contact_outside"] for r in results)
    allowed = sum(len(r["contact_allowed"]) + len(r["contact_allowed_outside"]) for r in results)
    print(f"recorded contact samples (mesh <= {CONTACT_MM} mm): {contacts}; {contacts - outside} lie in the worst-case "
          f"set of a command sent 0.10-0.35 s before, {outside} in none (judged by the commands "
          f"{NOMINAL_DELAY_S[0]}-{NOMINAL_DELAY_S[1]} s before)")
    print(f"  contacts the table would have allowed (a command that led to them reads clear): {allowed}")
    for r in results:
        if r["contact_allowed"] or r["contact_allowed_outside"]:
            print(f"    {r['session']}: {len(r['contact_allowed'])} + {len(r['contact_allowed_outside'])} outside, "
                  f"e.g. {r['at'][0]}")
    out.update(contacts=contacts, contact_outside_every_set=outside, contact_allowed=allowed)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n")
    ok = bad == 0 and allowed == 0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("--jobs", type=int, default=os.cpu_count() or 16)
    t.add_argument("--refresh", action="store_true", help="re-measure the cached base grid")
    c = sub.add_parser("check")
    c.add_argument("sessions", nargs="+")
    c.add_argument("--min-mm", type=float, default=MIN_MM, help="measured-pose clearance that passes (mm)")
    c.add_argument("--json", help="append each session's report as a JSON line here")
    v = sub.add_parser("validate")
    v.add_argument("-n", type=int, default=4000)
    v.add_argument("--seed", type=int, default=7)
    v.add_argument("--edge", type=float, default=0.75, help="share of samples at the envelope's yaw edge")
    v.add_argument("--jobs", type=int, default=os.cpu_count() or 16)
    v.add_argument("--model", choices=("worst", "refined"), default="worst",
                   help="refined: reach_refined.py validate (the refined table vs the mesh over its boxes)")
    lc = sub.add_parser("lifecycle", help="wake and sleep from the extremes through the real writer, vs the mesh")
    lc.add_argument("--every", type=int, default=LIFECYCLE_SAMPLE, help="score every Nth writer tick")
    lc.add_argument("--fine", action="store_true", help="1 deg / every sag step instead of the ends")
    lc.add_argument("--model", choices=("worst", "refined"), default="worst",
                    help="refined: the refined writer, scored by the mesh over its servo model's boxes")
    lc.add_argument("--jobs", type=int, default=8)
    r = sub.add_parser("rise", help="how far above its command the head sits, from every recorded session")
    r.add_argument("--out", default=str(RISE_FIT), help="write the fit here ('' for nowhere)")
    rp = sub.add_parser("replay", help="every recorded measured pose against the worst-case table")
    rp.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    rp.add_argument("--json", help="write the numbers here")
    args = p.parse_args(argv)
    if getattr(args, "model", "worst") == "refined":
        import reach_refined
        return {"validate": reach_refined.validate, "lifecycle": reach_refined.lifecycle}[args.cmd](args) or 0
    return {"table": table, "check": check, "validate": validate, "lifecycle": lifecycle, "rise": rise_fit,
            "replay": replay}[args.cmd](args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
