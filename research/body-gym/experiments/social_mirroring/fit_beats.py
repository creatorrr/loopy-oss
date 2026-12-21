"""Compare waypoint MSE with a phase-aware robust loss on identical rehearsals."""

import argparse
import json
from pathlib import Path

import numpy as np
from body_gym.social_gestures import FAMILIES, SocialGestures
from body_gym.waypoint_timing import rehearses
from scipy.optimize import minimize


def descriptors(family):
    # Values in the trajectory table are degrees, degrees, mm and seconds.
    # A one-unit error here corresponds to an independently readable change.
    tolerances = {
        "nod": [2.0, 2.0, 1.5, 0.06],
        "happy": [2.0, 2.0, 1.0, 0.06],
        "wave": [2.0, 1.5, 1.0, 0.06],
        "defer": [2.0, 2.0, 1.5, 0.06],
    }
    # Linear descriptors let the same gradients train the deployed 4x4 readout.
    basis = np.eye(16).reshape(16, 4, 4) / tolerances[family]
    shape = np.diff(basis[:, :, :3], axis=1)
    release = basis[:, -1, :3]
    beats = basis[:, :, 3].cumsum(axis=1)
    return np.column_stack(
        (basis.reshape(16, 16), shape.reshape(16, 9), release, beats)
    )


def fit_phase_loss(x, y, start, ridge, family):
    basis = descriptors(family)
    # Whiten the feature and output coordinates for optimization. The
    # Huber terms and regularizer are still evaluated in physical units.
    vx, ux = np.linalg.eigh(x.T @ x + ridge * np.eye(x.shape[1]))
    vd, ud = np.linalg.eigh(basis @ basis.T)
    left = ux / np.sqrt(vx)
    right = ud / np.sqrt(vd)

    def objective(flat):
        w = start + left @ flat.reshape(start.shape) @ right.T
        err = (x @ w - y) @ basis
        absolute = np.abs(err)
        huber = np.where(absolute <= 1, 0.5 * err**2, absolute - 0.5)
        gradient = x.T @ (np.clip(err, -1, 1) @ basis.T) + ridge * w
        return huber.sum() + 0.5 * ridge * (w * w).sum(), (
            left.T @ gradient @ right
        ).ravel()

    solver = minimize(
        objective,
        np.zeros(start.size),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 1500, "ftol": 1e-10},
    )
    if not solver.success:
        raise RuntimeError(solver.message)
    return start + left @ solver.x.reshape(start.shape) @ right.T


def fit(data, fine):
    weights = []
    for kind, family in enumerate(FAMILIES):
        sel = (data["kind"] == kind) & data["admitted"]
        x, y = data["x"][sel], data["y"][sel]
        ridge = 0.3
        start = np.linalg.solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ y)
        if fine and family != "defer":
            start = fit_phase_loss(x, y, start, ridge, family)
        weights.append(start)
    return np.stack(weights)


def evaluate(model, data):
    metrics = {}
    for kind, family in enumerate(FAMILIES[1:], 1):
        selected = data["kind"] == kind
        valid = selected & data["admitted"]
        truth = data["y"][valid].reshape(-1, 4, 4)
        pred = (data["x"][valid] @ model.weights[kind]).reshape(-1, 4, 4)
        err = pred - truth
        passed = 0
        for i in np.flatnonzero(selected):
            state = data["state"][i]
            action = model.propose(
                family, state, data["style"][i], data["modes"][i], data["tempo"][i]
            )
            if action is not None and rehearses(action, state):
                passed += 1
        metrics[family] = dict(
            path_admissions=passed,
            attempts=int(selected.sum()),
            labeled=int(valid.sum()),
            waypoint_mae=np.abs(err).mean((0, 1)).tolist(),
            reversal_mae=np.abs(np.diff(err[:, :, :3], axis=1)).mean((0, 1)).tolist(),
            endpoint_mae=np.abs(err[:, -1, :3]).mean(0).tolist(),
            beat_time_mae_ms=float(np.abs(err[:, :, 3].cumsum(1)).mean() * 1000),
        )
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demonstrations", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = {}
    for name in ("baseline", "fine"):
        with np.load(args.demonstrations / "train.npz") as data:
            weights = fit(data, name == "fine")
        file = args.output / (name + ".npz")
        np.savez(file, weights=weights)
        model = SocialGestures(file)
        result[name] = {}
        for split in ("dev", "held", "reserve"):
            with np.load(args.demonstrations / (split + ".npz")) as data:
                result[name][split] = evaluate(model, data)
        print(name, result[name]["held"]["wave"], flush=True)
    (args.output / "results.json").write_text(json.dumps(result, indent=2))
