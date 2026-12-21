"""Offline ER pitch/yaw calibration check (research/testing-todo.md item 11). No robot I/O.

Reads recorded sessions under ~/loopy-data/sessions (camera frames, measured head pose in
robot_state.jsonl, commanded targets in targets.jsonl, the ER websocket logs and the ER
receipt trace) and writes JSON artefacts under ~/loopy-data/analysis/pitch-calibration-2026-09-28.
Nothing here writes into a session folder or the repo.

    python research/measurements/pitch_calibration.py dwells    # still-head dwells (measured pose), a frame each
    python research/measurements/pitch_calibration.py pairs     # SIFT + RANSAC matches between nearby dwells
    python research/measurements/pitch_calibration.py fit       # intrinsics from rotation-only pairs
    python research/measurements/pitch_calibration.py looks     # executed ER looks, from the images
    python research/measurements/pitch_calibration.py summary   # before/after residuals, reach effect
    python research/measurements/pitch_calibration.py lag       # frame receipt vs commanded and measured pose

Run them in that order (lag needs nothing but the sessions). ``fit`` leaves out every dwell
within an executed look's window, so the looks are held out. For a new attended run, score it
against the saved fit: ``looks --trace RUN_TRACE.jsonl --sessions SESSION --tag -run`` and then
``summary`` with the same three flags. Uses the repo's .venv (numpy,
scipy, opencv with SIFT, the reachy_mini SDK). Method and numbers:
research/measurements/pitch-calibration-2026-09-28.md.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
SESSIONS = Path.home() / "loopy-data/sessions"
OUT = Path.home() / "loopy-data/analysis/pitch-calibration-2026-09-28"
W, H = 1280, 720
# Camera optical axes in the head frame (x forward, y left, z up), as the SDK's CAD transform.
R_HEAD_CAM = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
T_HEAD_CAM = np.array([0.0437, 0.0, 0.0512])

CAMERA_SESSIONS = (
    "20260927T080742Z-e00-baseline", "20260927T082525Z-e00-baseline-2", "20260927T083301Z-er-shadow",
    "20260927T085731Z-er-shadow-2", "20260927T090653Z-objects-800ms", "20260927T092004Z-er-gate-fixed",
    "20260927T093720Z-er-on", "20260927T120157Z-retest-fixes", "20260927T123925Z-er-audio-direction",
    "20260927T125029Z-antenna-check", "20260927T130654Z-antenna-recheck", "20260927T131416Z-retest-merged",
    "20260927T134621Z-er-tuned-B", "20260927T140134Z-er-tuned-B2", "20260927T141831Z-er-tuned-B3",
    "20260927T151317Z-tracker-A-shadow", "20260927T151709Z-tracker-B-on", "20260927T152132Z-evening",
    "20260927T163809Z-night", "20260927T172151Z-night-fixes",
)


def jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except ValueError:
                continue


def sdk_intrinsics() -> tuple[np.ndarray, np.ndarray]:
    """The K and D loopy_app's Calibration gets for the wireless camera's 1280x720 stream."""
    sys.path.insert(0, str(ROOT / "src"))
    from reachy_mini.media.camera_constants import (
        CameraResolution,
        ReachyMiniWirelessCamSpecs,
    )
    from reachy_mini.media.camera_utils import scale_intrinsics
    specs = ReachyMiniWirelessCamSpecs()
    full = CameraResolution.R3840x2592at30fps.value
    res = CameraResolution.R1280x720at30fps.value
    K = scale_intrinsics(np.asarray(specs.K, float), (full[0], full[1]), (res[0], res[1]), res[3])
    return K, np.asarray(specs.D, float)


def head_rotation(roll, pitch, yaw) -> np.ndarray:
    """World-from-head rotation for the SDK's extrinsic xyz Euler angles, degrees; vectorised."""
    return Rotation.from_euler("xyz", np.stack([np.atleast_1d(roll), np.atleast_1d(pitch),
                                                np.atleast_1d(yaw)], -1), degrees=True).as_matrix()


class Session:
    def __init__(self, name: str):
        self.name, self.root = name, SESSIONS / name
        cam = [(d["received_at"], d["file"]) for d in jsonl(self.root / "camera.jsonl")]
        self.cam_t = np.array([c[0] for c in cam])
        self.cam_file = [c[1] for c in cam]

    def frame_index(self, t: float) -> int:
        i = int(np.searchsorted(self.cam_t, t))
        if i > 0 and (i == len(self.cam_t) or abs(self.cam_t[i - 1] - t) <= abs(self.cam_t[i] - t)):
            i -= 1
        return i

    def image(self, i: int, gray: bool = False):
        import cv2
        return cv2.imread(str(self.root / self.cam_file[i]), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)

    @cached_property
    def measured(self) -> dict[str, np.ndarray]:
        """Daemon head_pose (fk of present motor angles): t, roll, pitch, yaw, body in degrees; x, y, z m.

        Sample time is the poll's receipt minus half its round trip; polls slower than 0.25 s
        are dropped (their sample time is uncertain)."""
        return self._measured(.25)

    @cached_property
    def measured_all(self) -> dict[str, np.ndarray]:
        """``measured`` with the ~1 s stalled polls kept, for still-head lookups only (``bridge``)."""
        return self._measured(5.0)

    def _measured(self, max_latency: float) -> dict[str, np.ndarray]:
        rows = []
        for d in jsonl(self.root / "robot_state.jsonl"):
            v = d.get("value") or {}
            hp = v.get("head_pose")
            if not hp:
                continue
            lat = d.get("latency_s") or 0.0
            if lat > max_latency:
                continue
            rows.append((d["t"] - lat / 2, *(math.degrees(hp[k]) for k in ("roll", "pitch", "yaw")),
                         math.degrees(v.get("body_yaw") or 0.0), hp["x"], hp["y"], hp["z"]))
        a = np.array(rows, float).reshape(-1, 8)
        order = np.argsort(a[:, 0])
        a = a[order]
        return dict(zip(("t", "roll", "pitch", "yaw", "body", "x", "y", "z"), a.T, strict=True))

    @cached_property
    def commanded(self) -> dict[str, np.ndarray]:
        """set_target head pose as sent by the writer: same fields as ``measured``."""
        rows = []
        for d in jsonl(self.root / "targets.jsonl"):
            h = d.get("head")
            if h is None:
                continue
            m = np.asarray(h, float)
            r, p, y = Rotation.from_matrix(m[:3, :3]).as_euler("xyz", degrees=True)
            rows.append((d["t"], r, p, y, math.degrees(d.get("body_yaw") or 0.0), *m[:3, 3]))
        a = np.array(rows, float).reshape(-1, 8)
        return dict(zip(("t", "roll", "pitch", "yaw", "body", "x", "y", "z"), a.T, strict=True))

    @staticmethod
    def interp(series: dict[str, np.ndarray], t, max_gap: float = .3, bridge: float = 0.0,
               still_deg: float = .3):
        """Interpolated fields at t (array); NaN outside coverage or across gaps.

        A gap up to ``bridge`` seconds is bridged when the head is still across it (yaw and pitch
        on both sides within ``still_deg``): the daemon poll stalls for about 1 s now and then."""
        t = np.atleast_1d(np.asarray(t, float))
        ts = series["t"]
        out = {k: np.interp(t, ts, v) for k, v in series.items() if k != "t"}
        if len(ts) < 2:
            for v in out.values():
                v[:] = np.nan
            return out
        i = np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)
        gap = ts[i] - ts[i - 1]
        still = (np.abs(series["yaw"][i] - series["yaw"][i - 1]) <= still_deg) & \
            (np.abs(series["pitch"][i] - series["pitch"][i - 1]) <= still_deg)
        bad = (t < ts[0]) | (t > ts[-1]) | ((gap > max_gap) & ~((gap <= bridge) & still))
        for v in out.values():
            v[bad] = np.nan
        return out


def dump(name: str, obj) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(obj, indent=1, default=float))
    return path


def load(name: str):
    return json.loads((OUT / name).read_text())


# ----- dwells ------------------------------------------------------------------------------

def find_dwells(s: Session, *, min_s: float = 1.0, tol_deg: float = .2, tol_m: float = .001,
                settle_s: float = .6) -> list[dict]:
    """Intervals where the measured head is still, with one camera frame from each.

    The frame is the one nearest the dwell's middle, at least ``settle_s`` after the head
    stopped (the camera trails the measured pose) and inside the dwell."""
    m = s.measured
    t = m["t"]
    ang = np.stack([m["roll"], m["pitch"], m["yaw"]], 1)
    pos = np.stack([m["x"], m["y"], m["z"]], 1)
    out, i, n = [], 0, len(t)
    while i < n:
        lo_a, hi_a, lo_p, hi_p = ang[i].copy(), ang[i].copy(), pos[i].copy(), pos[i].copy()
        j = i
        while j + 1 < n and t[j + 1] - t[j] < .3:
            a2, p2 = np.minimum(lo_a, ang[j + 1]), np.maximum(hi_a, ang[j + 1])
            q2, r2 = np.minimum(lo_p, pos[j + 1]), np.maximum(hi_p, pos[j + 1])
            if np.any(p2 - a2 > 2 * tol_deg) or np.any(r2 - q2 > 2 * tol_m):
                break
            lo_a, hi_a, lo_p, hi_p = a2, p2, q2, r2
            j += 1
        if t[j] - t[i] >= min_s:
            lo, hi = t[i] + settle_s, t[j]
            if hi - lo > .1:
                k = s.frame_index(min((lo + hi) / 2, lo + 2.0))
                if lo <= s.cam_t[k] <= hi:
                    sel = slice(i, j + 1)
                    out.append({"session": s.name, "start": float(t[i]), "end": float(t[j]), "frame": k,
                                "frame_t": float(s.cam_t[k]), "file": s.cam_file[k],
                                **{f: float(np.median(m[f][sel])) for f in
                                   ("roll", "pitch", "yaw", "body", "x", "y", "z")}})
            i = j + 1
        else:
            i += 1
    return out


def cmd_dwells(args) -> None:
    rows = []
    for name in args.sessions or CAMERA_SESSIONS:
        s = Session(name)
        d = find_dwells(s)
        # The commanded pose at the frame's receipt, to set the dwells' telemetry against the command.
        c = s.commanded
        if len(c["t"]):
            ci = Session.interp(c, [r["frame_t"] for r in d])
            for k, r in enumerate(d):
                r["cmd"] = {f: float(ci[f][k]) for f in ("roll", "pitch", "yaw", "body", "x", "y", "z")}
        rows += d
        print(f"{name}: {len(d)} dwells")
    print(dump("dwells.json", rows), len(rows))


# ----- pairs -------------------------------------------------------------------------------

def rel_angle(a: dict, b: dict) -> float:
    """Angle in degrees between two measured head orientations."""
    ra, rb = head_rotation(a["roll"], a["pitch"], a["yaw"])[0], head_rotation(b["roll"], b["pitch"], b["yaw"])[0]
    return float(np.degrees(Rotation.from_matrix(ra.T @ rb).magnitude()))


def select_pairs(dwells: list[dict], *, max_dt: float = 120.0, lo: float = 2.0, hi: float = 35.0,
                 per_dwell: int = 4) -> list[tuple[int, int]]:
    by_session: dict[str, list[int]] = {}
    for i, d in enumerate(dwells):
        by_session.setdefault(d["session"], []).append(i)
    pairs = []
    for idx in by_session.values():
        idx.sort(key=lambda i: dwells[i]["frame_t"])
        for a_pos, a in enumerate(idx):
            taken = 0
            for b in idx[a_pos + 1:]:
                if dwells[b]["frame_t"] - dwells[a]["frame_t"] > max_dt or taken >= per_dwell:
                    break
                if lo <= rel_angle(dwells[a], dwells[b]) <= hi:
                    pairs.append((a, b))
                    taken += 1
    return pairs


_SIFT = None


def match(img0, img1, *, ratio: float = .75, ransac_px: float = 3.0, min_inliers: int = 40):
    """SIFT + ratio test + RANSAC homography; (p0, p1, H) inliers, or None."""
    import cv2
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create(nfeatures=4000)
    k0, d0 = _SIFT.detectAndCompute(img0, None)
    k1, d1 = _SIFT.detectAndCompute(img1, None)
    if d0 is None or d1 is None or len(k0) < min_inliers or len(k1) < min_inliers:
        return None
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d0, d1, k=2)
    good = [m for m, n in (x for x in knn if len(x) == 2) if m.distance < ratio * n.distance]
    if len(good) < min_inliers:
        return None
    p0 = np.float32([k0[m.queryIdx].pt for m in good])
    p1 = np.float32([k1[m.trainIdx].pt for m in good])
    Hm, mask = cv2.findHomography(p0, p1, cv2.USAC_MAGSAC, ransac_px, maxIters=5000, confidence=.999)
    if Hm is None or mask is None or int(mask.sum()) < min_inliers:
        return None
    keep = mask.ravel().astype(bool)
    return p0[keep], p1[keep], Hm


def _pair_job(job):
    import cv2
    a, b, fa, fb = job
    i0 = cv2.imread(fa, cv2.IMREAD_GRAYSCALE)
    i1 = cv2.imread(fb, cv2.IMREAD_GRAYSCALE)
    if i0 is None or i1 is None:
        return a, b, None
    return a, b, match(i0, i1)


def cmd_pairs(args) -> None:
    from multiprocessing import Pool
    dwells = load("dwells.json")
    pairs = select_pairs(dwells)
    print(len(pairs), "candidate pairs")
    jobs = [(a, b, str(SESSIONS / dwells[a]["session"] / dwells[a]["file"]),
             str(SESSIONS / dwells[b]["session"] / dwells[b]["file"])) for a, b in pairs]
    out = {"a": [], "b": [], "n": [], "H": []}
    pts = []
    with Pool(args.jobs) as pool:
        for k, (a, b, res) in enumerate(pool.imap_unordered(_pair_job, jobs, chunksize=4)):
            if res is None:
                continue
            p0, p1, Hm = res
            out["a"].append(a)
            out["b"].append(b)
            out["n"].append(len(p0))
            out["H"].append(Hm.tolist())
            pts.append(np.concatenate([p0, p1], 1))
            if k % 200 == 0:
                print(k, len(out["a"]))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "pairs.npz", a=np.array(out["a"]), b=np.array(out["b"]), n=np.array(out["n"]),
                        H=np.array(out["H"]), pts=np.concatenate(pts, 0) if pts else np.zeros((0, 4)))
    print(len(out["a"]), "matched pairs,", sum(out["n"]), "inliers")


# ----- rotation-only intrinsics fit ----------------------------------------------------------

def normalise(p: np.ndarray, K: np.ndarray, D: np.ndarray | None) -> np.ndarray:
    """Pixels (N, 2) to normalised undistorted image coordinates (N, 2)."""
    if D is None or not np.any(D):
        return np.stack([(p[:, 0] - K[0, 2]) / K[0, 0], (p[:, 1] - K[1, 2]) / K[1, 1]], 1)
    import cv2
    return cv2.undistortPoints(p.reshape(-1, 1, 2).astype(np.float64), K, D).reshape(-1, 2)


def project(rays: np.ndarray, K: np.ndarray, D: np.ndarray | None) -> np.ndarray:
    """Camera-frame rays (N, 3) to pixels (N, 2)."""
    z = rays[:, 2:3]
    xy = rays[:, :2] / np.where(np.abs(z) < 1e-9, 1e-9, z)
    if D is None or not np.any(D):
        return np.stack([K[0, 0] * xy[:, 0] + K[0, 2], K[1, 1] * xy[:, 1] + K[1, 2]], 1)
    import cv2
    pts = np.concatenate([xy, np.ones((len(xy), 1))], 1)
    out, _ = cv2.projectPoints(pts.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)
    return out.reshape(-1, 2)


def make_K(fx, fy, cx, cy) -> np.ndarray:
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def camera_rotations(poses: dict[str, np.ndarray], mount: np.ndarray | None = None) -> np.ndarray:
    """World-from-camera rotations (N, 3, 3) for head poses, with an optional mount rotation vector."""
    Rh = head_rotation(poses["roll"], poses["pitch"], poses["yaw"])
    Rc = Rh @ R_HEAD_CAM
    if mount is not None:
        Rc = Rc @ Rotation.from_rotvec(mount).as_matrix()
    return Rc


class PairData:
    """Dwell pairs with their inlier correspondences, capped per pair so no pair dominates."""

    def __init__(self, *, cap: int = 120, seed: int = 0, pose: str = "measured"):
        self.dwells = load("dwells.json")
        z = np.load(OUT / "pairs.npz")
        a, b, n, pts = z["a"], z["b"], z["n"], z["pts"]
        rng = np.random.default_rng(seed)
        starts = np.concatenate([[0], np.cumsum(n)[:-1]])
        pair_idx, p0, p1 = [], [], []
        for k, (st, cnt) in enumerate(zip(starts, n, strict=True)):
            sel = np.arange(st, st + cnt)
            if cnt > cap:
                sel = rng.choice(sel, cap, replace=False)
            pair_idx.append(np.full(len(sel), k))
            p0.append(pts[sel, :2])
            p1.append(pts[sel, 2:])
        self.pair = np.concatenate(pair_idx)
        self.p0, self.p1 = np.concatenate(p0).astype(float), np.concatenate(p1).astype(float)
        self.a, self.b, self.n = a, b, n
        self.session = np.array([self.dwells[i]["session"] for i in a])
        self.set_pose(pose)

    def set_pose(self, pose: str) -> None:
        """Which head pose defines each dwell's rotation: measured, or commanded at the frame."""
        def fields(i):
            d = self.dwells[i] if pose == "measured" else self.dwells[i].get("cmd") or {}
            return [d.get(f, np.nan) for f in ("roll", "pitch", "yaw")]
        A = np.array([fields(i) for i in self.a], float)
        B = np.array([fields(i) for i in self.b], float)
        self.pose_a = dict(zip(("roll", "pitch", "yaw"), A.T, strict=True))
        self.pose_b = dict(zip(("roll", "pitch", "yaw"), B.T, strict=True))
        self.valid = np.isfinite(A).all(1) & np.isfinite(B).all(1)

    def subset(self, pairs: np.ndarray) -> np.ndarray:
        """Point mask for a boolean pair mask."""
        return pairs[self.pair]


def residuals(theta, data: PairData, mask: np.ndarray, *, D, fit_c: bool, fit_mount: bool):
    """Pixel residuals (2N) of p1 against p0 carried through the rotation-only model."""
    fx, fy = theta[0], theta[1]
    k = 2
    cx, cy = (theta[k], theta[k + 1]) if fit_c else (data.cx, data.cy)
    k += 2 if fit_c else 0
    mount = theta[k:k + 3] if fit_mount else None
    k += 3 if fit_mount else 0
    K = make_K(fx, fy, cx, cy)
    pa, pb = data.pose_a, data.pose_b
    Ra, Rb = camera_rotations(pa, mount), camera_rotations(pb, mount)
    Rrel = np.einsum("nji,njk->nik", Rb, Ra)  # Rb^T Ra: camera a to camera b
    idx = np.flatnonzero(mask)
    xy = normalise(data.p0[idx], K, D)
    rays = np.concatenate([xy, np.ones((len(xy), 1))], 1)
    rays_b = np.einsum("nij,nj->ni", Rrel[data.pair[idx]], rays)
    pred = project(rays_b, K, D)
    return (pred - data.p1[idx]).ravel()


def fit_intrinsics(data: PairData, pairs_mask: np.ndarray, *, D, fit_c=False, fit_mount=False,
                   x0=None, f_scale=3.0):
    """K through the dwells' own head poses (the rotation is the telemetry's, not free)."""
    from scipy.optimize import least_squares
    K0, _ = sdk_intrinsics()
    data.cx, data.cy = K0[0, 2], K0[1, 2]
    theta0 = [K0[0, 0], K0[0, 0]] if x0 is None else list(x0[:2])
    if fit_c:
        theta0 += [K0[0, 2], K0[1, 2]]
    if fit_mount:
        theta0 += [0.0, 0.0, 0.0]
    mask = data.subset(pairs_mask & data.valid)
    r = least_squares(residuals, theta0, args=(data, mask), kwargs=dict(D=D, fit_c=fit_c, fit_mount=fit_mount),
                      loss="soft_l1", f_scale=f_scale, x_scale="jac")
    J = r.jac
    try:  # robust-loss-weighted Gauss-Newton covariance, scaled by the residual variance
        cov = np.linalg.inv(J.T @ J) * np.median(r.fun ** 2) / .4549
        se = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        se = np.full(len(r.x), np.nan)
    return r.x, se, r


def pair_rms(theta, data: PairData, pairs_mask: np.ndarray, **kw) -> np.ndarray:
    """Per-pair median absolute point residual (px) under theta."""
    mask = data.subset(pairs_mask & data.valid)
    res = residuals(theta, data, mask, **kw).reshape(-1, 2)
    err = np.hypot(res[:, 0], res[:, 1])
    pid = data.pair[mask]
    return np.array([np.median(err[pid == k]) if np.any(pid == k) else np.nan for k in range(len(data.a))])


def self_calibrate(data: PairData, pairs_mask: np.ndarray, *, D=None, f0=(667.0, 667.0), fit_c=True,
                   f_scale=3.0):
    """Rotation-only bundle adjustment: K plus a free rotation per pair (no head pose used).

    The focal length is fixed by the homographies' perspective terms, not by any pose, so
    comparing each pair's fitted rotation with the measured one checks the telemetry's scale."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    K0, _ = sdk_intrinsics()
    pairs = np.flatnonzero(pairs_mask & data.valid)
    remap = -np.ones(len(data.a), int)
    remap[pairs] = np.arange(len(pairs))
    mask = data.subset(pairs_mask & data.valid)
    idx = np.flatnonzero(mask)
    pid = remap[data.pair[idx]]
    Ra, Rb = camera_rotations(data.pose_a), camera_rotations(data.pose_b)
    Rrel0 = np.einsum("nji,njk->nik", Rb, Ra)[pairs]
    rv0 = Rotation.from_matrix(Rrel0).as_rotvec()
    ng = 4 if fit_c else 2

    def unpack(theta):
        fx, fy = theta[:2]
        cx, cy = (theta[2], theta[3]) if fit_c else (K0[0, 2], K0[1, 2])
        return make_K(fx, fy, cx, cy), theta[ng:].reshape(-1, 3)

    def fun(theta):
        K, rv = unpack(theta)
        R = Rotation.from_rotvec(rv).as_matrix()
        xy = normalise(data.p0[idx], K, D)
        rays = np.concatenate([xy, np.ones((len(xy), 1))], 1)
        pred = project(np.einsum("nij,nj->ni", R[pid], rays), K, D)
        return (pred - data.p1[idx]).ravel()

    sparsity = lil_matrix((2 * len(idx), ng + 3 * len(pairs)), dtype=int)
    rows = np.arange(2 * len(idx))
    sparsity[:, :ng] = 1
    for j in range(3):
        sparsity[rows, ng + 3 * np.repeat(pid, 2) + j] = 1
    theta0 = np.concatenate([[f0[0], f0[1]] + ([K0[0, 2], K0[1, 2]] if fit_c else []), rv0.ravel()])
    r = least_squares(fun, theta0, jac_sparsity=sparsity, loss="soft_l1", f_scale=f_scale, x_scale="jac",
                      method="trf")
    K, rv = unpack(r.x)
    return K, pairs, rv, rv0, r


# ----- executed ER looks ---------------------------------------------------------------------

TRACE = SESSIONS / "er-shadow-trace-20260927.jsonl"  # the ER receipt trace of every 2026-09-27 run
LAG_MEASURED = .38  # frame receipt trails the measured pose (`lag`: 0.34-0.42 s on three sessions)


def session_ranges(sessions=CAMERA_SESSIONS) -> dict[str, tuple[float, float]]:
    out = {}
    for name in sessions:
        rows = list(jsonl(SESSIONS / name / "camera.jsonl"))
        out[name] = (rows[0]["received_at"], rows[-1]["received_at"])
    return out


def executed_looks(trace: Path = TRACE, sessions=CAMERA_SESSIONS) -> list[dict]:
    """look_at_point calls the writer executed as one-shot looks (commanded, directly or after deferral)."""
    rows = list(jsonl(trace))
    deferred = {r["call"]: r for r in rows if r["kind"] == "deferred_look"}
    tracked = {r["call"] for r in rows if r["kind"] in ("track_start", "track_seed")}
    ranges = session_ranges(sessions)
    looks = []
    for r in rows:
        if r["kind"] != "tool_call" or r.get("name") != "look_at_point" or r["call"] in tracked:
            continue
        outcome, t_cmd = r["outcome"], r["t"]
        if outcome == "deferred" and r["call"] in deferred:
            outcome, t_cmd = deferred[r["call"]]["outcome"], deferred[r["call"]]["t"]
        if outcome != "commanded":
            continue
        name = next((n for n, (a, b) in ranges.items() if a - 5 <= r["t"] <= b + 5), None)
        if name is None:
            continue
        args = r["args"]
        looks.append({"session": name, "call": r["call"], "t_call": r["t"], "t_cmd": t_cmd,
                      "frame": int(args["frame"]), "y": float(args["y"]), "x": float(args["x"]),
                      "label": r.get("label", ""), "yaw": r["yaw"], "pitch": r["pitch"]})
    return looks


def look_windows(pad: tuple[float, float] = (-3.0, 5.0)) -> list[tuple[str, float, float]]:
    return [(lk["session"], lk["t_call"] + pad[0], lk["t_cmd"] + pad[1]) for lk in executed_looks()]


def ray_angles(r: np.ndarray) -> tuple[float, float]:
    """Camera-frame ray to (yaw, pitch) degrees the head must still turn: +yaw left, +pitch down."""
    x, y, z = r
    return math.degrees(-math.atan2(x, z)), math.degrees(math.atan2(y, math.hypot(x, z)))


def ray(K: np.ndarray, p, D=None) -> np.ndarray:
    xy = normalise(np.asarray(p, float).reshape(1, 2), K, D)[0]
    v = np.array([xy[0], xy[1], 1.0])
    return v / np.linalg.norm(v)


def fit_rotation(p0: np.ndarray, p1: np.ndarray, K: np.ndarray, rv0=None) -> tuple[np.ndarray, float]:
    """Rotation (camera 0 to camera 1) best mapping p0 onto p1 through K; robust; median px error."""
    from scipy.optimize import least_squares
    xy = normalise(p0, K, None)
    rays = np.concatenate([xy, np.ones((len(xy), 1))], 1)

    def fun(rv):
        return (project(rays @ Rotation.from_rotvec(rv).as_matrix().T, K, None) - p1).ravel()
    r = least_squares(fun, np.zeros(3) if rv0 is None else rv0, loss="soft_l1", f_scale=2.0)
    err = np.hypot(*r.fun.reshape(-1, 2).T)
    return Rotation.from_rotvec(r.x).as_matrix(), float(np.median(err))


def hold_segment(s: Session, look: dict, tol: float = 1.5) -> tuple[float, float, dict] | None:
    """Where the writer held the look: the commanded samples within ``tol`` of the look target."""
    c = s.commanded
    sel = (c["t"] >= look["t_cmd"] - .05) & (c["t"] <= look["t_cmd"] + 6)
    idx = np.flatnonzero(sel)
    if not len(idx):
        return None
    d = np.hypot(c["yaw"][idx] - look["yaw"], c["pitch"][idx] - look["pitch"])
    near = d <= tol
    if not near.any():  # clamped by reach or composed with another layer: hold where it stopped moving
        speed = np.hypot(np.gradient(c["yaw"][idx], c["t"][idx]), np.gradient(c["pitch"][idx], c["t"][idx]))
        start = int(np.argmin(d))
        near = np.zeros_like(d, bool)
        j = start
        while j < len(d) and speed[j] < 3.0:
            near[j] = True
            j += 1
        if not near.any():
            return None
    first = int(np.argmax(near))
    last = first
    while last + 1 < len(near) and near[last + 1]:
        last += 1
    seg = idx[first:last + 1]
    held = {f: float(np.median(c[f][seg])) for f in ("roll", "pitch", "yaw", "body", "x", "y", "z")}
    return float(c["t"][seg[0]]), float(c["t"][seg[-1]]), held


def settled_frame(s: Session, h0: float, h1: float, *, lag: float = .52, still_px: float = 1.5,
                  run: int = 3) -> int | None:
    """The last frame of the hold whose image had stopped moving (``run`` still frame steps).

    Stillness comes from the images (phase correlation between consecutive frames), not the
    daemon poll, which stalls for about a second at a time. Receipts are shifted by the camera's
    lag behind the commanded pose, so the frames are from the hold and not from the release."""
    import cv2
    lo, hi = s.frame_index(h0 + lag + .3), s.frame_index(h1 + lag)
    if hi - lo < run + 1:
        return None
    width = 320
    prev, still, best, win = None, 0, None, None
    for i in range(lo, hi + 1):
        img = s.image(i, gray=True)
        if img is None:
            prev, still = None, 0
            continue
        g = cv2.resize(img, (width, width * H // W), interpolation=cv2.INTER_AREA).astype(np.float32)
        if win is None:
            win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
        if prev is not None:
            (dx, dy), _ = cv2.phaseCorrelate(prev, g, win)
            still = still + 1 if math.hypot(dx, dy) * W / width < still_px else 0
            if still >= run:
                best = i
        prev = g
    return best


def pose_of(d: dict | None) -> dict:
    return {k: np.array([d[k]]) for k in ("roll", "pitch", "yaw")} if d is not None else None


def frame_rotation(s: Session, i0: int, i1: int, K: np.ndarray, *, direct_min: int = 40):
    """Camera rotation from frame i0 to frame i1, from the images alone.

    Directly when the two frames share enough background; otherwise chained through the
    frames in between (large looks leave too little overlap), composing each step."""
    res = match(s.image(i0, gray=True), s.image(i1, gray=True), min_inliers=direct_min)
    if res is not None:
        R, px = fit_rotation(res[0].astype(float), res[1].astype(float), K)
        return R, px, int(len(res[0])), "direct"
    R, worst, total, k = np.eye(3), 0.0, 0, i0
    prev = s.image(i0, gray=True)
    while k < i1:
        for step in (3, 2, 1):  # the longest hop that still matches, to keep the chain short
            j = min(k + step, i1)
            img = s.image(j, gray=True)
            res = match(prev, img, min_inliers=30)
            if res is not None:
                break
        else:
            return None, None, 0, "chain_broken"
        Rk, px = fit_rotation(res[0].astype(float), res[1].astype(float), K)
        R = Rk @ R
        worst, total, k, prev = max(worst, px), total + len(res[0]), j, img
    return R, worst, total, "chain"


def analyse_look(look: dict, fits: dict) -> dict:
    """Where the head actually pointed after one executed look, from the images themselves."""
    s = Session(look["session"])
    cloud = {r["sequence"]: r for r in jsonl(s.root / "cloud_frames.jsonl")}
    fr = cloud.get(look["frame"])
    out = dict(look)
    if fr is None:
        return {**out, "skip": "no_cloud_frame"}
    stored = dict(zip(("roll", "pitch", "yaw", "body", "right", "left", "x", "y", "z"), fr["pose"]["values"],
                      strict=True))
    i0 = s.frame_index(fr["captured_at"])
    if abs(s.cam_t[i0] - fr["captured_at"]) > 1e-3:
        return {**out, "skip": "er_frame_not_recorded"}
    from loopy.perception.fusion import Calibration
    K_sdk, D_sdk = sdk_intrinsics()
    pose9 = tuple(fr["pose"]["values"])
    gaze_sdk = Calibration(K_sdk, D_sdk, W, H).gaze(pose9, look["y"], look["x"])
    if look["yaw"] is None:  # a deferred look: the trace logs its gaze when it is admitted
        look = dict(look, yaw=gaze_sdk[0], pitch=gaze_sdk[1])
        out.update(yaw=gaze_sdk[0], pitch=gaze_sdk[1])
    hold = hold_segment(s, look)
    if hold is None:
        return {**out, "skip": "no_hold"}
    h0, h1, held = hold
    i1 = settled_frame(s, h0, h1)
    if i1 is None:
        return {**out, "skip": "never_settled"}
    m = s.measured_all
    e1 = s.cam_t[i1] - LAG_MEASURED
    a1 = Session.interp(m, [e1], bridge=2.5, still_deg=.5)
    meas1 = None if np.isnan(a1["yaw"][0]) else {f: float(a1[f][0]) for f in ("roll", "pitch", "yaw", "body", "x", "y", "z")}
    e0 = fr["captured_at"] - LAG_MEASURED
    a0 = Session.interp(m, [e0], bridge=2.5, still_deg=.5)
    meas0 = None if np.isnan(a0["yaw"][0]) else {f: float(a0[f][0]) for f in ("roll", "pitch", "yaw", "body", "x", "y", "z")}
    K_img = np.asarray(fits["K_image"])
    R01, med_px, inliers, how = frame_rotation(s, i0, i1, K_img)
    if R01 is None:
        return {**out, "skip": "no_match", "settled_frame": s.cam_file[i1]}
    p0 = np.array([look["x"] / 1000 * W, look["y"] / 1000 * H])
    r0 = ray(K_img, p0)
    r1 = R01 @ r0
    p1 = project(r1[None], K_img, None)[0]
    need = ray_angles(r0)
    miss = ray_angles(r1)

    def predicted_miss(pa: dict, pb: dict, scale: float = 1.0):
        """The target's angles after the head turns from pose a to pose b (image scale ``scale``)."""
        Ra, Rb = camera_rotations(pose_of(pa))[0], camera_rotations(pose_of(pb))[0]
        rv = Rotation.from_matrix(Rb.T @ Ra).as_rotvec() * scale
        return ray_angles(Rotation.from_rotvec(rv).as_matrix() @ r0)

    k = fits["image_per_measured"]
    cmd_exact = predicted_miss(stored, held, k)
    # Held-out intrinsics check: carry p0 through the measured head rotation with each K and
    # compare with where the images put the target (pixels).
    p1_pred = {}
    if meas0 is not None and meas1 is not None:
        Ra, Rb = camera_rotations(pose_of(meas0))[0], camera_rotations(pose_of(meas1))[0]
        Rm = Rb.T @ Ra
        K_sdk, D_sdk = sdk_intrinsics()
        for name, K, D, scale in (("sdk", K_sdk, D_sdk, 1.0), ("K_command", np.asarray(fits["K_command"]), None, 1.0),
                                  ("K_image", K_img, None, k)):
            Rs = Rotation.from_rotvec(Rotation.from_matrix(Rm).as_rotvec() * scale).as_matrix()
            q = project((Rs @ ray(K, p0, D))[None], K, D)[0]
            p1_pred[name] = (q - p1).tolist()
    meas_pred = predicted_miss(meas0, meas1, k) if meas0 is not None and meas1 is not None else (None, None)
    after = {}
    sdk_cal = Calibration(K_sdk, D_sdk, W, H)
    variants = {"K_command": Calibration(np.asarray(fits["K_command"]), None, W, H),
                "K_image": Calibration(np.asarray(fits["K_image"]), None, W, H),
                # What --er-calibration ships (loopy_fusion.MEASURED_FOCAL_720P).
                "measured": sdk_cal.with_measured_focal("measured"),
                "measured-pitch": sdk_cal.with_measured_focal("measured-pitch")}
    for name, cal in variants.items():
        g = cal.gaze(pose9, look["y"], look["x"])
        held2 = dict(held, yaw=held["yaw"] + g[0] - gaze_sdk[0], pitch=held["pitch"] + g[1] - gaze_sdk[1])
        exact2 = predicted_miss(stored, held2, k)
        after[name] = {"gaze": g, "cmd_exact_miss": exact2,
                       "miss": tuple(o - c + e for o, c, e in zip(miss, cmd_exact, exact2, strict=True))}
    return {**out, "er_frame": s.cam_file[i0], "settled_frame": s.cam_file[i1], "settled_exposure": e1,
            "hold": [h0, h1], "held_cmd": held, "stored_pose": stored, "meas_exposure": meas0, "meas_settled": meas1,
            "gaze_sdk_recomputed": gaze_sdk, "inliers": inliers, "rot_fit_px": med_px, "rotation_from": how,
            "p0": p0.tolist(), "p1": p1.tolist(),
            "need": need, "miss": miss, "cmd_exact_miss": cmd_exact, "meas_pred_miss": meas_pred,
            "p1_pred_error_px": p1_pred,
            "cmd_move": (held["yaw"] - stored["yaw"], held["pitch"] - stored["pitch"]),
            "meas_move": None if meas0 is None or meas1 is None else (meas1["yaw"] - meas0["yaw"],
                                                                      meas1["pitch"] - meas0["pitch"]),
            "after": after}


# ----- commands ------------------------------------------------------------------------------

def _excluded(data: PairData, windows) -> np.ndarray:
    """Pairs with either frame inside an executed look's window, so the looks stay held out."""
    bad = np.zeros(len(data.a), bool)
    for k, (a, b) in enumerate(zip(data.a, data.b, strict=True)):
        for i in (a, b):
            d = data.dwells[i]
            if any(d["session"] == w[0] and w[1] <= d["frame_t"] <= w[2] for w in windows):
                bad[k] = True
    return bad


def image_vs_pose(data: PairData, pairs: np.ndarray, rv: np.ndarray, pose: str = "measured") -> dict:
    """Through-origin gains of the image-implied head yaw/pitch change on the pose change."""
    data.set_pose(pose)
    Rrel = Rotation.from_rotvec(rv).as_matrix()
    pa = {k: v[pairs] for k, v in data.pose_a.items()}
    pb = {k: v[pairs] for k, v in data.pose_b.items()}
    Ra = head_rotation(pa["roll"], pa["pitch"], pa["yaw"])
    Rb_img = Ra @ R_HEAD_CAM @ np.transpose(Rrel, (0, 2, 1)) @ R_HEAD_CAM.T
    e = Rotation.from_matrix(Rb_img).as_euler("xyz", degrees=True)
    out = {}
    for j, axis in ((1, "pitch"), (2, "yaw")):
        x, y = pb[axis] - pa[axis], e[:, j] - pa[axis]
        m = np.isfinite(x) & np.isfinite(y) & (np.abs(x) > 1.0)
        g = float(np.sum(x[m] * y[m]) / np.sum(x[m] ** 2))
        out[axis] = {"n": int(m.sum()), "gain": g, "resid_sd_deg": float(np.std(y[m] - g * x[m]))}
    data.set_pose("measured")
    return out


def cmd_fit(args) -> None:
    K_sdk, D_sdk = sdk_intrinsics()
    data = PairData()
    held_out = _excluded(data, look_windows())
    use = ~held_out
    print(f"{len(data.a)} pairs, {held_out.sum()} overlap executed looks and are left out")
    K_img, pairs, rv, rv0, r = self_calibrate(data, use)
    err = np.hypot(*r.fun.reshape(-1, 2).T)
    gains = {"measured": image_vs_pose(data, pairs, rv, "measured"),
             "commanded": image_vs_pose(data, pairs, rv, "commanded")}
    k = float(np.mean([gains["measured"][a]["gain"] for a in ("pitch", "yaw")]))
    x, se, _ = fit_intrinsics(data, use, D=None, fit_c=True)
    K_cmd = make_K(*x)
    xs, ses, _ = fit_intrinsics(data, use, D=None)
    # Leave one session out: the held-out session's pairs through its measured poses.
    folds = []
    for name in sorted(set(data.session[use])):
        test = use & (data.session == name)
        train = use & (data.session != name)
        if test.sum() < 5:
            continue
        Ki, _, _, _, _ = self_calibrate(data, train)
        xi, _, _ = fit_intrinsics(data, train, D=None, fit_c=True)
        data.cx, data.cy = K_sdk[0, 2], K_sdk[1, 2]
        before = pair_rms([K_sdk[0, 0], K_sdk[1, 1]], data, test, D=D_sdk, fit_c=False, fit_mount=False)
        after = pair_rms(list(xi), data, test, D=None, fit_c=True, fit_mount=False)
        folds.append({"session": name, "pairs": int(test.sum()), "K_image_f": [Ki[0, 0], Ki[1, 1]],
                      "K_command": list(xi), "median_px_sdk": float(np.nanmedian(before)),
                      "median_px_fit": float(np.nanmedian(after))})
        print(folds[-1])
    fits = {"K_sdk": K_sdk.tolist(), "D_sdk": D_sdk.tolist(), "K_image": K_img.tolist(),
            "self_cal_point_px": {"median": float(np.median(err)), "p90": float(np.percentile(err, 90))},
            "pairs_used": int(use.sum()), "points_used": int(data.subset(use).sum()),
            "image_vs_pose": gains, "image_per_measured": k,
            "K_command": K_cmd.tolist(), "K_command_se": se.tolist(),
            "K_command_fixed_c": {"f": xs.tolist(), "se": ses.tolist()},
            "folds": folds}
    print(json.dumps({k: v for k, v in fits.items() if k != "folds"}, indent=1, default=float))
    print(dump("fits.json", fits))


def cmd_looks(args) -> None:
    fits = load("fits.json")
    sys.path.insert(0, str(ROOT / "src"))
    rows = []
    for look in executed_looks(args.trace, args.sessions or CAMERA_SESSIONS):
        r = analyse_look(look, fits)
        rows.append(r)
        if "skip" in r:
            print(r["session"][16:], r["call"][-6:], "skip", r["skip"])
            continue
        print(f"{r['session'][16:]:<22} {r['label'][:18]:<18} need {r['need'][0]:6.1f} {r['need'][1]:6.1f} "
              f"miss {r['miss'][0]:6.1f} {r['miss'][1]:6.1f} | cmd-exact {r['cmd_exact_miss'][0]:6.1f} "
              f"{r['cmd_exact_miss'][1]:6.1f} | after {r['after']['K_command']['miss'][0]:6.1f} "
              f"{r['after']['K_command']['miss'][1]:6.1f}  inl {r['inliers']} {r['rot_fit_px']:.1f}px")
    print(dump(f"looks{args.tag}.json", rows))


def _stats(v) -> dict | None:
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(v):
        return None
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)),
            "rms": float(np.sqrt(np.mean(v ** 2))), "mae": float(np.mean(np.abs(v))), "sd": float(v.std())}


def _gain(x, y) -> float | None:
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    return float(np.sum(x[m] * y[m]) / np.sum(x[m] ** 2)) if m.sum() else None


def loo_scale(need: np.ndarray, moved: np.ndarray, offset: bool) -> tuple[np.ndarray, list]:
    """Leave-one-out residuals of need ~ a * moved (+ b): the end-to-end scale a look needed."""
    res, params = [], []
    for i in range(len(need)):
        m = np.arange(len(need)) != i
        A = np.stack([moved[m]] + ([np.ones(m.sum())] if offset else []), 1)
        c = np.linalg.lstsq(A, need[m], rcond=None)[0]
        pred = c[0] * moved[i] + (c[1] if offset else 0.0)
        res.append(need[i] - pred)
        params.append(c.tolist())
    return np.array(res), params


def cmd_summary(args) -> None:
    rows = load(f"looks{args.tag}.json")
    ok = [r for r in rows if "skip" not in r]
    skipped = {}
    for r in rows:
        if "skip" in r:
            skipped[r["skip"]] = skipped.get(r["skip"], 0) + 1
    out = {"looks_executed": len(rows), "looks_analysed": len(ok), "skipped": skipped,
           "sessions": sorted({r["session"] for r in ok})}
    axes = {}
    for j, axis in enumerate(("yaw", "pitch")):
        need = np.array([r["need"][j] for r in ok])
        miss = np.array([r["miss"][j] for r in ok])
        moved = need - miss
        cmd = np.array([r["cmd_move"][j] for r in ok])
        meas = np.array([np.nan if r["meas_move"] is None else r["meas_move"][j] for r in ok])
        exact = np.array([r["cmd_exact_miss"][j] for r in ok])
        big = np.abs(need) >= 5
        a = {"miss_before": _stats(miss), "miss_before_big": _stats(miss[big]),
             "cmd_exact_miss_before": _stats(exact),
             "pipeline_cmd_per_need": _gain(need, cmd), "image_move_per_need": _gain(need, moved),
             "measured_per_commanded": _gain(cmd, meas), "image_per_measured": _gain(meas, moved),
             "servo_and_lag_term": _stats(miss - exact)}
        for name in ("K_command", "K_image", "measured", "measured-pitch"):
            after = np.array([r["after"][name]["miss"][j] for r in ok])
            a[f"miss_after_{name}"] = _stats(after)
            a[f"miss_after_{name}_big"] = _stats(after[big])
        # The end-to-end scale the looks themselves ask for, held out one look at a time.
        for offset in (False, True):
            res, params = loo_scale(need, moved, offset)
            key = "loo_scale_offset" if offset else "loo_scale"
            a[key] = {"residual": _stats(res), "scale_median": float(np.median([p[0] for p in params])),
                      "offset_median": float(np.median([p[1] for p in params])) if offset else 0.0}
        # Intrinsics alone, on the look frames (never in the fit): the target's predicted spot in
        # the settled frame from the measured head poses, minus where the image put it.
        pred = np.array([np.nan if r["meas_pred_miss"][0] is None else r["meas_pred_miss"][j] for r in ok])
        a["heldout_measured_pose_prediction_error"] = _stats(pred - miss)
        for name in ("sdk", "K_command", "K_image"):
            a[f"heldout_p1_error_px_{name}"] = _stats([r["p1_pred_error_px"][name][j] for r in ok
                                                      if r.get("p1_pred_error_px")])
        axes[axis] = a
    out["axes"] = axes
    # Reach: ER calls whose gaze is inside the worst-case envelope, SDK K vs corrected K.
    out["reach"] = reach_effect(args.trace, args.sessions or CAMERA_SESSIONS)
    print(json.dumps(out, indent=1, default=float))
    print(dump(f"summary{args.tag}.json", out))


def reach_effect(trace: Path = TRACE, sessions=CAMERA_SESSIONS) -> dict:
    sys.path.insert(0, str(ROOT / "src"))
    from loopy.perception.fusion import Calibration
    from loopy.motion.reach import reachable
    K_sdk, D_sdk = sdk_intrinsics()
    sdk = Calibration(K_sdk, D_sdk, W, H)
    cals = {"sdk": sdk, "measured": sdk.with_measured_focal("measured"),
            "measured-pitch": sdk.with_measured_focal("measured-pitch")}
    rows = list(jsonl(trace))
    ranges = session_ranges(sessions)
    cloud_cache: dict[str, dict] = {}
    counts = {k: {"reachable": 0, "pitch_down_beyond_16": 0, "total": 0} for k in cals}
    pitches = {k: [] for k in cals}
    for r in rows:
        if r["kind"] != "tool_call" or r.get("name") != "look_at_point":
            continue
        name = next((n for n, (a, b) in ranges.items() if a - 5 <= r["t"] <= b + 5), None)
        if name is None:
            continue
        if name not in cloud_cache:
            cloud_cache[name] = {c["sequence"]: c for c in jsonl(SESSIONS / name / "cloud_frames.jsonl")}
        fr = cloud_cache[name].get(int(r["args"]["frame"]))
        if fr is None or not fr.get("pose"):
            continue
        pose = tuple(fr["pose"]["values"])
        for k, cal in cals.items():
            yaw, pitch = cal.gaze(pose, float(r["args"]["y"]), float(r["args"]["x"]))
            counts[k]["total"] += 1
            counts[k]["reachable"] += bool(reachable(yaw, pitch, pose[3]))
            counts[k]["pitch_down_beyond_16"] += pitch > 16.3
            pitches[k].append(pitch - pose[1])
    for k in cals:
        counts[k]["pitch_offset_abs_median"] = float(np.median(np.abs(pitches[k])))
    return counts


def frame_shifts(s: Session, t0: float, t1: float, width: int = 320) -> list[tuple[float, float, float, float]]:
    """(t_prev, t, dx, dy) global image shift between consecutive frames, in 1280-wide pixels."""
    import cv2
    out, prev, win = [], None, None
    for i in range(s.frame_index(t0), s.frame_index(t1) + 1):
        img = s.image(i, gray=True)
        if img is None:
            prev = None
            continue
        g = cv2.resize(img, (width, width * H // W), interpolation=cv2.INTER_AREA).astype(np.float32)
        if win is None:
            win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
        if prev is not None:
            (dx, dy), resp = cv2.phaseCorrelate(prev, g, win)
            if resp > .08:
                out.append((s.cam_t[i - 1], s.cam_t[i], dx * W / width, dy * W / width))
        prev = g
    return out


def cmd_lag(args) -> None:
    """How far each frame's receipt trails the commanded and the measured head pose."""
    looks = executed_looks()
    result = {}
    for name in args.sessions:
        s = Session(name)
        rows = []
        for lk in (x for x in looks if x["session"] == name):
            rows += frame_shifts(s, lk["t_call"] - 1.0, lk["t_cmd"] + 4.0)
        a = np.array(rows)
        t0, t1, dx, dy = a.T
        per = {}
        for label, series in (("commanded", s.commanded), ("measured", s.measured)):
            best = {}
            for lag in np.arange(0.0, 1.0, .02):
                p0, p1 = Session.interp(series, t0 - lag), Session.interp(series, t1 - lag)
                dyaw, dpitch = p1["yaw"] - p0["yaw"], p1["pitch"] - p0["pitch"]
                m = np.isfinite(dyaw) & np.isfinite(dpitch)
                if m.sum() < 30:
                    continue
                A = np.stack([dyaw[m], dpitch[m]], 1)
                for axis, target, col in (("yaw", dx, 0), ("pitch", dy, 1)):
                    g = np.linalg.lstsq(A, target[m], rcond=None)[0]
                    r2 = 1 - np.var(target[m] - A @ g) / np.var(target[m])
                    if axis not in best or r2 > best[axis]["r2"]:
                        best[axis] = {"lag_s": round(float(lag), 2), "r2": float(r2),
                                      "px_per_deg": float(abs(g[col])), "n": int(m.sum())}
            per[label] = best
        result[name] = per
        print(name, json.dumps(per))
    print(dump("lag.json", result))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("lag")
    p.add_argument("--sessions", nargs="*", default=["20260927T093720Z-er-on", "20260927T131416Z-retest-merged",
                                                     "20260927T141831Z-er-tuned-B3"])
    p.set_defaults(func=cmd_lag)
    p = sub.add_parser("dwells")
    p.add_argument("--sessions", nargs="*")
    p.set_defaults(func=cmd_dwells)
    p = sub.add_parser("fit")
    p.set_defaults(func=cmd_fit)
    p = sub.add_parser("looks")
    p.add_argument("--trace", type=Path, default=TRACE, help="ER receipt trace (--er-trace of the runs)")
    p.add_argument("--sessions", nargs="*", help="session folder names; default: the 2026-09-27 ones")
    p.add_argument("--tag", default="", help="suffix for looks<tag>.json, to keep runs apart")
    p.set_defaults(func=cmd_looks)
    p = sub.add_parser("summary")
    p.add_argument("--trace", type=Path, default=TRACE)
    p.add_argument("--sessions", nargs="*")
    p.add_argument("--tag", default="")
    p.set_defaults(func=cmd_summary)
    p = sub.add_parser("pairs")
    p.add_argument("--jobs", type=int, default=24)
    p.set_defaults(func=cmd_pairs)
    args = parser.parse_args()
    args.func(args)
