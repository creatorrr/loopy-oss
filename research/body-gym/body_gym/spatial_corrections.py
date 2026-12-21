"""Collect corrective actions on states visited by the student, with a folded head-array cue."""

import argparse
import json
from dataclasses import astuple
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.io import wavfile

from loopy.contracts.sound_direction import direction_features
from loopy.motion.body_policy import decode_plan

from .actions import empty_action, json_action
from .audio import RATE
from .controller import LIMIT, NAMES, pack
from .corpus import serialize
from .curriculum import Lesson, episode_index, setup, specification
from .policy import Policy, predict

REPEATS = {"train": 8, "validation": 2, "test": 2}
OFFSET = {"train": 510000, "validation": 610000, "test": 710000}
PROMPTS = {
    "train": (
        "Show which side the voice is on with that antenna. Rest both when it is quiet.",
        "Raise the antenna on the side you hear speaking, then relax your antennas in silence.",
    ),
    "validation": (
        "Lift the antenna nearest the voice. Let them rest when speech stops.",
    ),
    "test": (
        "Point out the speaking side with one antenna. Lower both during silence.",
    ),
}


def specs(split, group):
    for i in range(10):
        task = "shake" if i < 6 else "sound_side"
        base = "shake" if i < 6 else "listen"
        repeat = group if split != "train" else (group * 3) % 32
        ep = specification(split, episode_index(split, repeat, base, i if i < 6 else 0))
        ep.update(
            seed=OFFSET[split] + 2 * group + int(i >= 6),
            index=10 * group + i,
            case=i,
            correction_task=task,
        )
        if i >= 6:
            ep.update(
                sound="dialogue",
                instruction=PROMPTS[split][group % len(PROMPTS[split])],
                source_offset_deg=(25 + 8 * (group % 4)) * (1 if i % 2 == 0 else -1),
                behind=i >= 8,
            )
        yield ep


def aim(obs, targets, seconds, *, tolerance=2):
    """Continue when the admitted endpoint and timing already satisfy this leg."""
    fields = {"yaw_deg": 2, "left_antenna_deg": 5, "right_antenna_deg": 4}
    remaining = obs["remaining"][0]
    active = remaining > 0.02
    end = {axis: obs["state"][fields[axis]] for axis in targets}
    if active:
        for mask, values in zip(
            obs["plan"]["axes"][: obs["plan"]["count"]],
            obs["plan"]["target"][: obs["plan"]["count"]],
            strict=True,
        ):
            for axis in targets:
                j = NAMES.index(axis)
                if mask[j]:
                    end[axis] = values[j] * LIMIT[j]
    close = all(abs(end[k] - v) <= tolerance for k, v in targets.items())
    if close and (not active or abs(remaining - seconds) <= 0.22):
        return empty_action()
    travel = min(2, max(0.12, round(seconds * 25) / 25))
    return pack([(targets, travel, 0.0)])


def shake_label(env, lesson, obs):
    if not lesson.program:
        return empty_action()
    elapsed = float(obs["time"][0] - obs["issued"][0])
    for step, action in sorted(lesson.program.items()):
        stop = (round(12.5 * (lesson.start + step)) - round(12.5 * lesson.start)) / 50
        for slot in range(action["count"]):
            stop += float(action["seconds"][slot].sum())
            yaw = float(
                action["target"][slot][NAMES.index("yaw_deg")]
                * LIMIT[NAMES.index("yaw_deg")]
            )
            if stop > elapsed + 0.015:
                return aim(obs, {"yaw_deg": yaw}, stop - elapsed)
    return aim(obs, {"yaw_deg": yaw}, 0.36)


class Trial:
    def __init__(self, bakes, ep, curves):
        self.ep = ep
        self.env = setup(bakes, ep)
        self.lesson = Lesson(self.env, ep, curves)
        self.reading = None
        self.rows = []
        self.rng = np.random.default_rng(ep["seed"] + 132)
        if ep["correction_task"] == "sound_side":
            rad = np.deg2rad(ep["source_offset_deg"])
            self.source = self.env.writer.matrix[:3, :3] @ [
                (-1 if ep["behind"] else 1) * np.cos(rad),
                np.sin(rad),
                0.0,
            ]
        self.measurements = []

    def observe(self, masked=False):
        env, ep = self.env, self.ep
        k = env.decisions
        if ep["correction_task"] == "shake":
            self.lesson.update()
            obs = env.observe()
            return obs, shake_label(env, self.lesson, obs), None
        if k == ep["issue_step"]:
            env.instruct(ep["instruction"], affect=ep["affect"], task="listen")
        obs = env.observe()
        now = float(obs["time"][0])
        noise = self.rng.normal(0, 2)
        # This models the receipt of DSP metadata. Waveforms remain identical in each quartet.
        if (k + ep["seed"] % 17) % 15 not in (4, 5, 6):
            voiced = bool(np.sqrt(np.mean(obs["audio"][-1600:] ** 2)) > 0.012)
            lateral = float(np.clip(self.source @ env.writer.matrix[:3, 1], -1, 1))
            bearing = round(np.clip(np.rad2deg(np.arcsin(lateral)) + noise, -90, 90))
            self.reading = (bearing, voiced, now)
        angle, speech, stamp = self.reading or (None, False, now)
        cue = direction_features(angle, speech, now - stamp)
        obs["sound_direction"] = [0.0] * 4 if masked else cue
        label = empty_action()
        desired = None
        if k >= ep["issue_step"] and cue[0]:
            desired = 1 if cue[2] > 0.18 else -1 if cue[2] < -0.18 else 0
            label = aim(
                obs,
                {
                    "left_antenna_deg": 35.0 if desired == 1 else 0.0,
                    "right_antenna_deg": -35.0 if desired == -1 else 0.0,
                },
                0.32,
            )
        return obs, label, desired

    def act(self, o, teacher, student, desired, folder):
        env = self.env
        teacher = json_action(teacher)
        fitted = decode_plan(teacher, env.writer.measured, env.writer.motion.pose)
        label = fitted[1] if fitted else teacher
        if folder is not None:
            for stamp, frame in zip(o["exposure"], o["rgb"], strict=True):
                path = folder / f"{round(float(stamp) * 50)}.png"
                if (
                    stamp >= 0
                    and not path.exists()
                    and not cv2.imwrite(str(path), frame[:, :, ::-1])
                ):
                    raise IOError(path)
        _, _, _, _, receipt = env.step(student)
        if receipt["invalid"]:
            raise ValueError("invalid student action")
        self.rows.append(
            dict(
                observation=serialize(o),
                action=label,
                proposal=teacher,
                executed_student_action=json_action(student),
                receipt=receipt,
                desired_side=desired,
            )
        )
        self.measurements.append(list(astuple(env.writer.measured)))


def write_trial(trial, folder):
    ep = trial.ep
    wavfile.write(folder / "audio.wav", RATE, trial.env.audio)
    (folder / "episode.json").write_text(
        json.dumps(dict(**ep, steps=trial.rows), separators=(",", ":"), allow_nan=False)
    )


def run(args):
    curves = json.loads((args.corpus / "design.json").read_text())["teacher"]["curves"]
    policy = None if args.teacher else Policy(args.device, args.checkpoint).eval()
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {}
    for split in args.splits:
        dest = args.output / split
        dest.mkdir()
        records = []
        for group in range(REPEATS[split]):
            trials = [Trial(args.bakes, ep, curves) for ep in specs(split, group)]
            try:
                with TemporaryDirectory(dir=dest) as tmp:
                    folders = [Path(tmp) / f"{tr.ep['index']:05d}" for tr in trials]
                    for folder in folders:
                        folder.mkdir()
                    for _ in range(30):
                        batch = [tr.observe(args.mask_direction) for tr in trials]
                        actions = (
                            [x[1] for x in batch]
                            if args.teacher
                            else predict(policy, [x[0] for x in batch])
                        )
                        for tr, (obs, label, side), action, folder in zip(
                            trials, batch, actions, folders, strict=True
                        ):
                            tr.act(
                                obs,
                                label,
                                action,
                                side,
                                None if args.metrics_only else folder,
                            )
                    for tr, folder in zip(trials, folders, strict=True):
                        records.append(
                            dict(
                                index=tr.ep["index"],
                                task=tr.ep["correction_task"],
                                seed=tr.ep["seed"],
                                issue=tr.ep["issue_step"],
                                measured=tr.measurements,
                                side=[r["desired_side"] for r in tr.rows],
                                plans=sum(
                                    bool(r["executed_student_action"]["count"])
                                    for r in tr.rows
                                ),
                                teacher_plans=sum(
                                    bool(r["action"]["count"]) for r in tr.rows
                                ),
                            )
                        )
                        if not args.metrics_only:
                            write_trial(tr, folder)
                            folder.rename(dest / folder.name)
                print(split, group + 1, flush=True)
            finally:
                for tr in trials:
                    tr.env.close()
        summary[split] = records
        (args.output / "summary.json").write_text(json.dumps(summary, allow_nan=False))
    (args.output / "config.json").write_text(
        json.dumps(
            dict(
                checkpoint=str(args.checkpoint),
                backbone=policy.config if policy else "correction teacher",
                masked=args.mask_direction,
                splits=args.splits,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "bakes", "checkpoint", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--splits", nargs="+", choices=REPEATS, default=list(REPEATS))
    p.add_argument("--mask-direction", action="store_true")
    p.add_argument("--metrics-only", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--teacher", action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
