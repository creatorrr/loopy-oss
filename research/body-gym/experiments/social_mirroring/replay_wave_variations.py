"""Compare greetings at matched recorded postures with the v60 motor weights and SDK plant."""

import argparse
import json
import subprocess
from dataclasses import asdict, astuple, replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from body_gym.actions import empty_action
from body_gym.controller import Writer
from body_gym.conversation_contract import IDLE
from body_gym.social_gestures import SocialGestures
from body_gym.wave_variations import expressive_wave
from paired_motor_rows import KnownStyles

from loopy.motion.body import Pose
from loopy.motion.body_policy import decode_plan
from loopy.motion.generated import validate_path
from loopy.motion.pose_goals import ConversationalGoals
from loopy.motion.reach import WriterCheck
from loopy.perception.loopy_model import draw_loopy


def replay(head, bank, measured, command, *, verbal=False):
    recent, motions, results = [], [], []
    for i in range(4):
        obs = dict(
            system=bank.systems[8],
            instruction="Wave back." if verbal else IDLE,
            state=astuple(measured),
            wave_command_origin=astuple(command),
            modes=(0.1, 0.35, 0.2),
            recent_wave_variants=recent[-2:],
            remaining=[0.0],
        )
        if verbal:
            obs.update(system2_directed=True, system2_first_observation=True)
        else:
            obs.update(hand_wave_stamp=10.0 + 3 * i)
        action = head.replace(SimpleNamespace(style_bank=bank), obs, empty_action(9))
        variant = action.get("wave_variant")
        if variant is None:
            raise ValueError("no expressive greeting admitted")
        wire = {k: action[k] for k in ("count", "axes", "target", "seconds")}
        samples, _ = decode_plan(
            wire, measured, command, ConversationalGoals, writer_origin=True
        )
        validate_path(samples, command, WriterCheck(), {})
        plant = Writer(asdict(command))
        for tick in range(50):
            plant.step(tick / 50)
        plant.motion.body_policy = SimpleNamespace(
            can_follow_face=lambda now: False,
            sample=lambda now, hold, path=samples: path[round((now - 1) * 50)],
        )
        trace = np.array([plant.step(1 + t / 50.0) for t in range(len(samples))])
        spans = np.ptp(trace, axis=0)
        results.append(
            dict(
                variant=variant,
                shape=action["wave_shape"],
                duration_s=(len(trace) - 1) / 50.0,
                roll_deg=float(spans[0]),
                pitch_deg=float(spans[1]),
                right_ear_deg=float(spans[4]),
                left_ear_deg=float(spans[5]),
                max_yaw_drift_deg=float(np.max(np.abs(trace[:, 2] - trace[0, 2]))),
                end_error_deg=float(np.abs(trace[-1, :6] - trace[0, :6]).max()),
            )
        )
        motions.append(trace)
        recent.append(variant)
    return results, motions


def preview(path, labels, motions):
    width, height = 960, 352
    titles = dict(peek="Bashful peek", bounce="Bouncy hello", sweep="Broad sweep")
    ff = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        "25",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(ff, stdin=subprocess.PIPE) as proc:
        frames = []
        for trace, label in zip(motions, labels, strict=True):
            pane_frames = []
            for pose in trace[::2]:
                pane = np.full((height, width // 3, 3), (47, 44, 42), np.uint8)
                draw_loopy(pane[26:], pose, azimuth_deg=10.0, elevation_deg=6.0)
                cv2.putText(
                    pane,
                    titles[label],
                    (16, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.71,
                    (240, 242, 247),
                    1,
                    cv2.LINE_AA,
                )
                pane_frames.append(pane)
            frames.append(pane_frames)
        for offset in ([10, 10, 10], [8, 57, 106]):
            for tick in range(
                max(delay + len(seq) for delay, seq in zip(offset, frames, strict=True))
                + 15
            ):
                panels = [
                    seq[max(0, min(len(seq) - 1, tick - delay))]
                    for delay, seq in zip(offset, frames, strict=True)
                ]
                proc.stdin.write(np.hstack(panels).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("preview video encoding failed")


def pose_coverage(head, archive):
    results = {}
    for group in ("wave-probe", "curious-comparison", "reload-continuation"):
        rows = []
        for pose in archive[group]:
            state, modes, tempo = pose["measured"], pose["modes"], pose["tempo"]
            origin = pose["command"]
            base = head.propose(
                "wave", state, pose["style"], modes, tempo, commanded_state=origin
            )
            names, shapes, excursions = [], [], []
            for _ in range(3):
                action = expressive_wave(
                    base, state, modes, tempo, names[-2:], commanded_state=origin
                )
                if action is None:
                    break
                names.append(action["wave_variant"])
                shapes.append(action["wave_shape"])
                wire = {k: action[k] for k in ("count", "axes", "target", "seconds")}
                samples, _ = decode_plan(
                    wire,
                    Pose(*state),
                    Pose(*origin),
                    ConversationalGoals,
                    writer_origin=True,
                )
                axes = np.array([(p.roll, p.pitch, p.yaw) for p in samples])
                roll, pitch, _ = np.ptp(axes, axis=0)
                excursions.append(
                    dict(
                        roll_deg=float(roll),
                        pitch_deg=float(pitch),
                        end_error_deg=float(np.abs(axes[-1] - axes[0]).max()),
                    )
                )
            rows.append(
                dict(
                    legacy_head=base is not None,
                    variants=names,
                    shapes=shapes,
                    excursions=excursions,
                )
            )
        results[group] = rows
    return results


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("trace", type=Path)
    arg.add_argument("weights", type=Path)
    arg.add_argument("styles", type=Path)
    arg.add_argument("out", type=Path)
    arg.add_argument("--pose-archive", type=Path)
    a = arg.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    bank = KnownStyles(json.loads(a.styles.read_text()))
    head = SocialGestures(a.weights)
    rows = [json.loads(line) for line in a.trace.read_text().splitlines()]
    scores = {}
    for cue in (1, 2):
        row = next(
            r for r in rows if r.get("active") and r["hand_wave"]["delivered"] == cue
        )
        command = Pose(**row["command"])
        v = row["measured"]
        measured = replace(
            command,
            **{k: v[k] for k in ("roll", "pitch", "yaw", "body")},
            **{k: v[k + "_mm"] / 1000 for k in ("x", "y", "z")},
        )
        scores[f"visual_{cue}"], traces = replay(head, bank, measured, command)
        if cue == 1:
            preview(
                a.out / "wave-choices.mp4",
                [s["variant"] for s in scores["visual_1"][:3]],
                traces[:3],
            )
        scores[f"verbal_{cue}"], _ = replay(head, bank, measured, command, verbal=True)
    (a.out / "matched-replay.json").write_text(json.dumps(scores, indent=2) + "\n")
    if a.pose_archive:
        coverage = pose_coverage(head, json.loads(a.pose_archive.read_text()))
        (a.out / "physical-pose-coverage.json").write_text(
            json.dumps(coverage, indent=2) + "\n"
        )
    for key, result in scores.items():
        print(
            key,
            [
                (
                    s["variant"],
                    s["shape"],
                    round(s["roll_deg"], 1),
                    round(s["pitch_deg"], 1),
                    round(s["end_error_deg"], 3),
                )
                for s in result
            ],
        )
        assert (
            len({s["variant"] for s in result[:3]}) == 3
            and result[0]["variant"] == result[3]["variant"]
        )


if __name__ == "__main__":
    main()
