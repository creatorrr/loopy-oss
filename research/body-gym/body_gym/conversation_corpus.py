"""Generate and verify conversation demonstrations with the production writer and linkage."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict, astuple
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.io import wavfile

from loopy.motion.body import Pose
from loopy.motion.expression import CLAMP, SLEW
from loopy.motion.pose_goals import ConversationalGoals

from .actions import empty_action, json_action
from .controller import FIELDS, Writer, body_matrix, pack
from .conversation import (
    AXES,
    FACTOR,
    FIELD,
    RATE,
    metadata,
    specification,
    write_json,
)
from .waypoint_timing import retime

CAPS = np.array([CLAMP[k] for k in FIELDS])
SPEED = np.array([SLEW[k] for k in FIELDS])
TOL = np.array([1.4, 1.4, 1.4, 1.4, 3, 3, 0.001, 0.001, 0.001])


def check_path(writer, poses, previous_body):
    if not np.isfinite(poses).all() or (abs(poses) > CAPS + 1e-6).any():
        raise ValueError("range")
    if (abs(np.diff(poses, axis=0)) * 50 > SPEED * 1.002).any():
        raise ValueError("slew")
    body = list(previous_body)
    for row in poses:
        pose = Pose(*row)
        current = asdict(pose)
        body.append(pose.body)
        if not writer.motion.reach.clear(current) or not writer.motion.reach.clear(
            {**current, "body": body[max(0, len(body) - 14)]}
        ):
            raise ValueError("clearance")
        matrix = body_matrix(pose)
        matrix[2, 3] += writer.z
        if not np.isfinite(
            writer.kin.inverse_kinematics(matrix.tolist(), np.deg2rad(pose.body))
        ).all():
            raise ValueError("IK")


@lru_cache(maxsize=12)
def load_curve(path):
    with np.load(path) as data:
        return data["trajectory"].copy()


def residual(env, folder, kind, t):
    axis = 1 if kind == "nod" else 2
    curve = load_curve(folder / f"{kind}-{(13, 37)[env.spec['group'] % 2]}.npz")
    native = curve[:, [3, 4, 5, 8, 6, 7, 0, 1, 2]].copy()
    native[:, :6] = np.rad2deg(native[:, :6])
    native -= native[0].copy()
    duration = 72 if kind == "nod" else 88
    if hasattr(env, "shape_residual"):
        native, duration = env.shape_residual(native, duration)
    raw = np.stack(
        [
            np.interp(
                np.linspace(0, 1, duration + 1), np.linspace(0, 1, len(native)), col
            )
            for col in native.T
        ],
        axis=1,
    )
    if kind == "shake" and (raw[:, axis].min() > -3 or raw[:, axis].max() < 3):
        raise ValueError("missing shake")
    if kind == "nod" and raw[:, axis].max() < 4:
        raise ValueError("missing nod")
    raw += np.asarray(astuple(env.writer.measured))
    check_path(env.writer, raw, env.pose_history[-13:])
    extrema = [raw[:, axis].argmax()]
    if kind == "shake":
        extrema.append(raw[:, axis].argmin())
    ticks = sorted({round(i / 2) * 2 for i in extrema} | {duration})
    prev = 0
    goals = []
    for k in ticks:
        if k <= prev:
            continue
        values = raw[k, FIELD] * FACTOR
        goals.append(
            (
                {axis: float(x) for axis, x in zip(AXES, values, strict=True)},
                (k - prev) / 50,
                0.0,
            )
        )
        prev = k
    return pack(goals, ConversationalGoals)


def verify(env, action, tick):
    # Copy the live writer's internal command history while isolating the FK solver.
    w = Writer(asdict(env.writer.measured), goal_type=ConversationalGoals)
    for j in range(24):
        w.step(j / 50)
    w.measured = env.writer.measured
    w.motion = deepcopy(env.writer.motion)
    w.submit(action)
    start = list(astuple(w.measured))
    raw, sent, measured = [start], [list(astuple(w.motion.pose))], [start]
    for j in range(w.remaining):
        measured.append(w.step((tick + j + 1) / 50))
        raw.append([w.reference[k] for k in FIELDS])
        sent.append(list(astuple(w.motion.pose)))
    for trajectory in (raw, sent):
        check_path(w, np.array(trajectory), env.pose_history[-13:])
    if (abs(np.asarray(measured) - raw) > TOL).any():
        raise ValueError("motion not tracked")
    return w.plan


def verified_target(env, t, candidates, receipt=None):
    action = env.target(t)
    if not action["count"]:
        return action, [], "continue"
    kind, _ = env.beats[t]
    options = []
    if receipt is not None:
        receipt["attempts"] = []
    rejected = []
    if kind in ("nod", "shake") and env.state(t)["kind"] != "hold":
        if receipt is not None:
            receipt["raw_candidate"] = f"{kind}-{(13, 37)[env.spec['group'] % 2]}.npz"
        try:
            options.append(("residual-500", residual(env, candidates, kind, t)))
        except ValueError as err:
            rejected.append(["residual-500", str(err)])
            if receipt is not None:
                receipt["attempts"].append(dict(source="residual-500", error=str(err)))
    options.append(("recipe", action))
    # Retime the complete path when slew limits require more travel time.
    duration_scale = 1.0 if "profile" in env.spec else 1.5
    slower = retime(action, env.writer.measured, duration_scale)
    if slower is not None:
        options.append(("retimed recipe", slower))
    if hasattr(env, "fallback"):
        base = env.fallback(t)
        options.append(("fallback base", base))
        slower_base = retime(base, env.writer.measured, 1.0)
        if slower_base is not None:
            options.append(("retimed fallback base", slower_base))
        if kind in ("listen", "scan", "explore", "ear", "uncertain", "startle"):
            origin = np.asarray(astuple(env.writer.measured))[FIELD] * FACTOR
            origin /= np.array(list(ConversationalGoals.limits.values()))
            for scale in (0.75, 0.5):
                reduced = deepcopy(action)
                reduced["target"] = np.where(
                    reduced["axes"],
                    origin + scale * (reduced["target"] - origin),
                    0,
                ).astype(np.float32)
                fitted = retime(reduced, env.writer.measured, 1.0)
                if fitted is not None:
                    options.append((f"reduced recipe {scale:g}", fitted))
    for name, proposal in options:
        attempt = (
            dict(source=name, projected=json_action(proposal))
            if receipt is not None
            else None
        )
        if attempt is not None:
            receipt["attempts"].append(attempt)
        try:
            admitted = verify(env, proposal, t)
            return admitted, rejected, name
        except ValueError as err:
            rejected.append([name, str(err)])
            if attempt is not None:
                attempt["error"] = str(err)
    return empty_action(9), rejected, "blocked"


def build(job):
    spec, bakes, voices, candidates, root = job
    cv2.setNumThreads(1)
    from .personas import name, world

    dest = root / spec["split"] / name(spec)
    if (dest / "episode.json").exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    e = world(spec, bakes, voices)
    rows, decisions, trace = [], [], []
    with TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "episode"
        path.mkdir()
        for t in range(e.ticks):
            if not t % 50:
                e.expose(t)
                cv2.imwrite(str(path / f"{t}.png"), e.exposures[-1][1][:, :, ::-1])
            if not t % 12:
                obs = e.observe(t)
                receipt = {}
                action, rejected, source = verified_target(e, t, candidates, receipt)
                rows.append(
                    dict(tick=t, observation=metadata(obs), action=json_action(action))
                )
                if t in e.beats:
                    decisions.append(
                        dict(
                            tick=t,
                            kind=e.beats[t][0],
                            source=source,
                            rejections=rejected,
                            recipe=json_action(e.target(t)),
                            **receipt,
                            admitted=json_action(action),
                        )
                    )
                e.writer.submit(action)
            trace.append(e.writer.step((t + 1) / 50))
            e.pose_history.append(e.writer.measured.body)
        trace = np.asarray(trace)
        for i, event in enumerate(decisions):
            start = event["tick"]
            end = min(
                start + 100,
                decisions[i + 1]["tick"] if i + 1 < len(decisions) else len(trace),
            )
            motion = trace[start:end]
            event["measured_range"] = (motion.max(0) - motion.min(0)).round(5).tolist()
            event["measured_end"] = motion[-1].round(5).tolist()
            e.notes.append(
                dict(
                    tick=end - 1,
                    request_tick=start,
                    source="simulator telemetry",
                    text="Measured head roll %.1f°, pitch %.1f°, yaw %.1f°. Pitch excursion %.1f°, yaw excursion %.1f°."
                    % (*motion[-1, :3], *np.ptp(motion[:, 1:3], axis=0)),
                )
            )
        for key, pcm in (("audio", e.room), ("own_audio", e.own)):
            wavfile.write(path / f"{key}.wav", RATE, pcm)
        if e.original_playback is not None:
            start, pcm = e.original_playback
            wavfile.write(path / "queued.wav", RATE, pcm)
            spec = dict(spec, playback_start=start, interrupt_at=e.interrupt_at)
        np.save(path / "measured.npy", trace)
        write_json(
            path / "teacher.json",
            dict(
                audio=e.events,
                requests=e.directives,
                decisions=decisions,
                notes=e.notes,
            ),
        )
        write_json(path / "episode.json", dict(**spec, steps=rows))
        path.rename(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("bakes", "voices", "candidates", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--groups", type=int, default=192)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    jobs = [
        (specification(g, v), a.bakes, a.voices, a.candidates, a.output)
        for g in range(a.groups)
        for v in range(4)
    ]
    with ProcessPoolExecutor(a.workers) as pool:
        for i, _ in enumerate(pool.map(build, jobs)):
            if i % 32 == 0:
                print(i + 1, len(jobs), flush=True)


if __name__ == "__main__":
    main()
