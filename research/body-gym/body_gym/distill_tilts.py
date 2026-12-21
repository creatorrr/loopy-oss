"""Extract supervised tilt examples from completed legacy simulator trials."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.io import wavfile

from loopy.motion.body import Pose
from loopy.motion.pose_goals import AXES, AXIS_LIMITS, FPS, PoseGoals

from .actions import empty_action, json_action
from .audio import RATE
from .controller import pack
from .corpus import serialize
from .env import BodyGym
from .scene import ROOMS


def teacher_plans(trial, origin):
    if trial["arm"] not in ("intent", "pose_goals") or trial["case"] not in (
        "tilt_left",
        "tilt_right",
    ):
        raise ValueError("unsupported teacher trial")
    receipts = {entry["state"]: entry for entry in trial["receipts"]}
    if (
        not trial["passed"]
        or not {"first_writer_output", "admitted", "completed"} <= receipts.keys()
    ):
        raise ValueError("trial did not complete and hold the requested tilt")
    if trial["arm"] == "pose_goals":
        goals = trial["goals"]
        for entry in trial["receipts"]:
            goals = entry.get("accepted", goals)
        parsed = PoseGoals.parse(
            {
                "goals": [
                    dict(
                        g,
                        target=[dict(axis=k, value=v) for k, v in g["target"].items()],
                    )
                    for g in goals
                ]
            }
        )
        plans = []
        for w, (_, _, _, target) in zip(
            parsed.waypoints, parsed.schedule(origin), strict=True
        ):
            axes = {k: target[AXES[k][0]] * AXES[k][2] for k, _ in w.target}
            if any(abs(v) > AXIS_LIMITS[k] for k, v in axes.items()):
                raise ValueError("accepted goal outside student limits")
            plans.append((axes, w.travel / FPS, w.hold / FPS))
        if len(plans) > 4 or sum(m + h for _, m, h in plans) > 2:
            raise ValueError("accepted plan exceeds student horizon")
        return {0: pack(plans)}, {"method": "accepted_pose_goals"}

    # The older intent planner can take six seconds for one tilt. Sample its
    # measured curve in successive one-second chunks on the gym decision clock.
    trace = np.asarray(trial["measured"])
    if tuple(trial["measured_fields"]) != ("t", *Pose.__dataclass_fields__):
        raise ValueError("unrecognized pose trace")
    if not np.isfinite(trace).all() or not np.all(np.diff(trace[:, 0]) > 0):
        raise ValueError("invalid measured timeline")
    elapsed = trace[:, 0] - receipts["first_writer_output"]["at"]
    origin_array = np.array([origin[k] for k in Pose.__dataclass_fields__])
    duration = receipts["completed"]["at"] - receipts["first_writer_output"]["at"]
    playing = (elapsed >= 0) & (elapsed <= duration)
    deviation = np.abs(trace[playing, 1:] - origin_array)
    if deviation[:, 1:6].max() > 2 or deviation[:, 6:].max() > 0.002:
        raise ValueError("dense motion also uses other axes")
    if np.max(np.abs(trace[:, 1])) > AXIS_LIMITS["roll_deg"]:
        raise ValueError("roll exceeds student limits")
    if elapsed[0] > 0 or elapsed[-1] < duration or not 0 < duration <= 16:
        raise ValueError("incomplete measured movement")
    plans = {}
    for second in range(int(np.ceil(duration))):
        mid, end = np.interp([second + 0.48, second + 1], elapsed, trace[:, 1])
        plans[4 * second] = pack(
            [({"roll_deg": mid}, 0.48, 0.0), ({"roll_deg": end}, 0.52, 0.0)]
        )
    return plans, {"method": "sample_measured_roll", "playback_s": duration}


def distill(bakes, scene, trial, output):
    env = BodyGym(bakes, "train", seconds=20)
    if scene["split"] != "train":
        raise ValueError("expected a training scene")
    if scene["room"] not in ROOMS["train"]:
        raise ValueError("held-out rooms cannot supply training examples")
    try:
        options = {k: scene[k] for k in ("family", "room", "perch")}
        # The legacy mockup has a nonzero resting antenna pose. Match those
        # joints before the first exposure at the fixed, level camera perch.
        options["initial_pose"] = {k: trial["start"][k] for k in ("right", "left")}
        obs, _ = env.reset(seed=scene["seed"], options=options)
        env.audio.fill(0)  # The trial delivered a scripted transcript.
        source = obs["rgb"][-1, :, :, ::-1]
        ok, jpg = cv2.imencode(".jpg", source)
        if (
            not ok
            or hashlib.sha256(jpg.tobytes()).hexdigest() != trial["initial_jpeg_sha256"]
        ):
            raise ValueError("teacher and gym initial camera images differ")
        for field, value in asdict(env.writer.measured).items():
            tolerance = 0.001 if field in ("x", "y", "z") else 0.1
            if abs(trial["start"][field] - value) > tolerance:
                raise ValueError("teacher and gym initial poses differ")
        env.instruct(trial["instruction"])
        obs = env.observe()
        plans, provenance = teacher_plans(trial, asdict(env.writer.measured))
        dest = output / trial["arm"] / "train" / f"{scene['seed']}-{trial['case']}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            path = Path(tmp) / "episode"
            path.mkdir()
            saved, rows, measured, stamps = set(), [], [], []
            for i in range(max(plans) + 16):
                for stamp, rgb in zip(obs["exposure"], obs["rgb"], strict=True):
                    tick = round(float(stamp) * 50)
                    if tick >= 0 and tick not in saved:
                        if not cv2.imwrite(str(path / f"{tick}.png"), rgb[:, :, ::-1]):
                            raise OSError("camera frame write failed")
                        saved.add(tick)
                before = serialize(obs)
                before["affect"] = "unspecified"
                action = plans.get(i, empty_action())
                obs, _, _, _, receipt = env.step(action)
                if receipt["invalid"]:
                    raise ValueError("gym rejected waypoint")
                label = receipt["admitted"] if action["count"] else json_action(action)
                rows.append(dict(observation=before, action=label, receipt=receipt))
                measured.append(float(obs["state"][0]))
                stamps.append(float(obs["time"][0]))
            sign = {"tilt_left": -1, "tilt_right": 1}[trial["case"]]
            final = float(trial["final"]["roll"])
            if (
                min(sign * v for v in measured[-5:]) < 6
                or max(abs(final - v) for v in measured[-5:]) > 2
            ):
                raise ValueError("gym did not reproduce the teacher endpoint and hold")
            trace = np.asarray(trial["measured"])
            onset = next(
                r["at"]
                for r in trial["receipts"]
                if r["state"] == "first_writer_output"
            )
            teacher_roll = np.interp(stamps, trace[:, 0] - onset, trace[:, 1])
            errors = np.asarray(measured) - teacher_roll
            provenance.update(
                roll_rmse_deg=float(np.sqrt(np.mean(errors**2))),
                roll_max_error_deg=float(np.max(np.abs(errors))),
            )
            if (
                provenance["roll_rmse_deg"] > 1.5
                or provenance["roll_max_error_deg"] > 3
            ):
                raise ValueError("gym did not reproduce the measured roll trajectory")
            episode = dict(
                seed=scene["seed"],
                split="train",
                room=env.room,
                perch=env.perch,
                initial_pose=options["initial_pose"],
                family=env.family,
                task="tilt",
                seconds=env.seconds,
                teacher=trial["arm"],
                models=trial["models"],
                er_model=trial["er_model"],
                camera_sha256=trial["initial_jpeg_sha256"],
                case=trial["case"],
                **provenance,
                measured_roll_deg=measured,
                teacher_final_roll_deg=final,
                steps=rows,
            )
            wavfile.write(
                path / "audio.wav", RATE, env.audio[: round(stamps[-1] * RATE)]
            )
            (path / "episode.json").write_text(json.dumps(episode))
            path.rename(dest)
        return dict(
            provenance,
            final_roll_deg=measured[-1],
            episode=str(dest.relative_to(output)),
        )
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("bakes", "scene", "trials", "output"):
        ap.add_argument(name, type=Path)
    args = ap.parse_args()
    scene = json.loads(args.scene.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    report = []
    for line in args.trials.read_text().splitlines():
        trial = json.loads(line)
        try:
            result = distill(args.bakes, scene, trial, args.output)
        except ValueError as e:
            result = {"excluded": str(e)}
        report.append(dict(case=trial["case"], arm=trial["arm"], **result))
    (args.output / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
