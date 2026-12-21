"""Measure solver convergence and MuJoCo settling from identical motor traces."""

import argparse
import json
from importlib.resources import files
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from loopy.motion.body import Pose
from loopy.motion.reach import WriterCheck

from ..runtime import jerk, rehearse
from .jitter import run_writer, schedules
from .linkage import initialized
from .motion_check import pilot
from .writer_curve import checked


class Physics:
    """Use the same XML, joints and solver as the video. No robot connection."""

    def __init__(self):
        import mujoco

        self.mj = mujoco
        xml = files("reachy_mini") / "descriptions/reachy_mini/mjcf/scenes/empty.xml"
        self.model = m = mujoco.MjModel.from_xml_path(str(xml))
        self.step = m.opt.timestep
        self.ticks = round(0.02 / self.step)
        assert m.nu == 9 and np.isclose(self.ticks * self.step, 0.02)
        self.addresses = m.jnt_qposadr[m.actuator_trnid[:, 0]]

    def run(self, controls, times=None, *, warmup=200):
        m, mj = self.model, self.mj
        data = mj.MjData(m)
        data.ctrl[:] = controls[0]
        data.qpos[self.addresses] = data.ctrl
        mj.mj_forward(m, data)
        mj.mj_step(m, data, nstep=warmup)
        site = data.site("head")
        xyz = []
        rot = []
        actual = []

        def record():
            xyz.append(site.xpos.copy())
            rot.append(site.xmat.copy().reshape(3, 3))
            actual.append(
                np.rad2deg(data.qpos[self.addresses[[0, 7, 8]]]) * [1, -1, -1]
            )

        if times is None:
            times = np.arange(len(controls)) * 0.02
        # A zero-order hold between updates. For the irregular stress test the
        # clock is quantized to MuJoCo substeps; observations remain at 50 Hz.
        ticks = np.rint(times / self.step).astype(int)
        assert (
            len(controls) == len(ticks) and ticks[0] == 0 and np.all(np.diff(ticks) > 0)
        )
        assert ticks[-1] % self.ticks == 0
        # Each control becomes available at its own timestamp and remains in
        # force until the next. Sample at t+20 ms, including the final hold.
        next_sample = self.ticks
        end_ticks = np.r_[ticks[1:], ticks[-1] + self.ticks]
        for c, start, end in zip(controls, ticks, end_ticks, strict=True):
            data.ctrl[:] = c
            while next_sample <= end:
                mj.mj_step(m, data, nstep=int(next_sample - start))
                record()
                start = next_sample
                next_sample += self.ticks
            if end > start:
                mj.mj_step(m, data, nstep=int(end - start))
        angles = Rotation.from_matrix(np.array(rot)).as_euler("xyz", degrees=True)
        path = np.column_stack((angles, actual, xyz))
        if not np.isfinite(path).all():
            raise ValueError("Nonfinite simulated state")
        return path


def fk(control, initial):
    w = initialized(Pose(*initial))
    states = []
    for frame in control[1:]:
        m = w.kin.forward_kinematics(frame[1:7].tolist(), float(frame[0]))
        states.append(np.array(m)[:3, :3])
    return Rotation.from_matrix(np.array(states)).as_euler("xyz", degrees=True)


def angles(a, b):
    r = Rotation.from_euler("xyz", a[..., :3], degrees=True)
    q = Rotation.from_euler("xyz", b[..., :3], degrees=True)
    return np.rad2deg((r.inv() * q).magnitude())


def stops(root, folder, arms):
    physics = Physics()
    output = {}
    for arm in arms:
        path = root / folder
        selected = json.loads((path / f"results-{arm}.json").read_bytes())["rows"]
        entries = []
        for r in selected:
            if r["case"] != "cut":
                continue
            at = r["tick"]
            with np.load(path / arm / (r["key"] + ".npz")) as archive:
                u = archive["controls"]
                measured = archive["measured"]
                cmd = archive["commands"]
            repeated = fk(u, cmd[0])
            same = np.max(abs(repeated - measured[1:, :3]))
            if same > 1e-7:
                raise ValueError("Could not reproduce stateful forward kinematics")
            drift = float(np.max(abs(u[at:] - u[at - 1])))
            a = physics.run(u)
            after = a[at - 1 :]
            tail = after[-1]
            coast = angles(after, after[0])
            gap = angles(after, tail)
            errors = np.maximum(gap, np.max(abs(after[:, 4:6] - tail[4:6]), axis=1))
            bad = np.flatnonzero(errors > 0.5)
            discrepancy = angles(measured[at - 1 :], measured[at - 1])
            entries.append(
                dict(
                    key=r["key"],
                    target=r["target"],
                    frame=at,
                    moving_setpoints=bool(drift > 1e-7),
                    setpoint_change_rad=drift,
                    solver_reproduction_deg=float(same),
                    solver_estimate_change_deg=float(discrepancy.max()),
                    head_travel_deg=float(coast.max()),
                    antenna_travel_deg=float(
                        np.max(abs(after[:, 4:6] - after[0, 4:6]))
                    ),
                    head_gap_at_200ms_deg=float(gap[min(10, len(gap) - 1)]),
                    settling_ms=(int(bad[-1] + 1) * 20 if len(bad) else 0),
                )
            )
        output[arm] = entries
        print(
            arm,
            len(entries),
            sum(e["moving_setpoints"] for e in entries),
            {
                k: np.round(
                    np.percentile([e[k] for e in entries], [50, 100]), 4
                ).tolist()
                for k in (
                    "solver_reproduction_deg",
                    "solver_estimate_change_deg",
                    "head_travel_deg",
                    "antenna_travel_deg",
                    "head_gap_at_200ms_deg",
                    "settling_ms",
                )
            },
            flush=True,
        )
    (root / folder / "settling.json").write_text(
        json.dumps(output, indent=2, allow_nan=False)
    )


def stress(root, prior):
    rng = np.random.default_rng(1061)
    opt = json.loads((root / "projected/selection.json").read_bytes())["args"]
    physics = Physics()
    rows = {}
    check = WriterCheck("refined")
    for key, pose, action in pilot(prior):
        x, packet = rehearse(action, pose, pose, check)
        y, _ = checked(x, packet, pose, check, **opt)
        for name, ts in schedules(len(x), rng):
            motion = []
            for path in (x, y):
                _, _, joints = run_writer(path, ts)
                # Settle the model before measuring jerk on a short isolated
                # path. A cold renderer's start-up transient can dominate it.
                motion.append(physics.run(joints, ts, warmup=1500))
            a, b = motion
            rows.setdefault(name, []).append(
                dict(
                    key=key,
                    ratio=jerk(b) / jerk(a),
                    before=jerk(a),
                    after=jerk(b),
                    head_change=float(angles(a, b).max()),
                )
            )
    summary = {
        name: dict(
            n=len(r),
            better=sum(e["ratio"] < 1 for e in r),
            median=float(np.median([e["ratio"] for e in r])),
            maximum=max(e["ratio"] for e in r),
        )
        for name, r in rows.items()
    }
    (root / "projected/physics.json").write_text(
        json.dumps(dict(summary=summary, rows=rows), indent=2, allow_nan=False)
    )
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--prior", type=Path)
    p.add_argument("--stops")
    p.add_argument("--arms", nargs="+")
    args = p.parse_args()
    if args.stops:
        stops(args.root, args.stops, args.arms)
    if args.prior:
        stress(args.root, args.prior)
