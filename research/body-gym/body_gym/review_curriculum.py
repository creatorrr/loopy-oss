"""Render a corpus contact sheet or a verified expert/student comparison with audio."""

import argparse
import json
import subprocess
import textwrap
from dataclasses import astuple
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.io import wavfile

from loopy.perception.loopy_model import draw_loopy

from .audio import RATE
from .corpus import restore
from .curriculum import episode_index, replay_episode
from .scene import ROOMS


def text(image, value, pos, scale=0.5):
    cv2.putText(
        image,
        value,
        pos,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (235, 237, 240),
        1,
        cv2.LINE_AA,
    )


def contact_sheet(root, output):
    samples = []
    for split in ("train", "validation", "test"):
        rooms = {}
        for file in sorted((root / split).glob("*/episode.json")):
            ep = json.loads(file.read_bytes())
            if ep["room"] in rooms:
                continue
            row = ep["steps"][ep["issue_step"] + 3]["observation"]
            _, pcm = wavfile.read(file.parent / "audio.wav")
            obs = restore(file.parent, row, pcm)
            panel = np.full((222, 320, 3), 30, np.uint8)
            panel[:180] = obs["rgb"][-1, :, :, ::-1]
            text(panel, f"{ep['room']}  /  {split}", (7, 198))
            text(
                panel,
                f"{ep['task']}   head roll {obs['state'][0]:+.1f} deg",
                (7, 215),
                0.43,
            )
            rooms[ep["room"]] = panel
            if len(rooms) == len(ROOMS[split]):
                break
        samples.extend(rooms.values())
    sheet = np.vstack([np.hstack(samples[:3]), np.hstack(samples[3:])])
    if not cv2.imwrite(str(output), sheet):
        raise OSError("failed to write contact sheet")


def collect(bakes, ep, curves, prediction=None):
    frames = []

    def capture(env, rgb):
        pose = env.writer.measured
        card = np.full((180, 140, 3), 42, np.uint8)
        draw_loopy(card, astuple(pose))
        image = np.full((225, 460, 3), 28, np.uint8)
        image[:180] = np.hstack([rgb[:, :, ::-1], card])
        text(
            image,
            f"Roll {pose.roll:+.1f}   pitch {pose.pitch:+.1f}   yaw {pose.yaw:+.1f} deg",
            (8, 205),
        )
        frames.append((image, env.instruction))

    args = (
        {}
        if prediction is None
        else {"plans": prediction["plans"], "measured": prediction["measured"]}
    )
    replay_episode(bakes, ep, curves, capture, **args)
    return frames


def comparison(root, bakes, result, output):
    records = {r["index"]: r for r in result["rollouts"]["records"]}
    curves = json.loads((root / "design.json").read_text())["teacher"]["curves"]
    # Fix review cases independently of model performance.
    cases = (
        ("tilt", 0, 0),
        ("tilt", 0, 4),
        ("double_nod", 3, 2),
        ("listen", 3, 0),
        ("pursuit", 0, 3),
        ("attend_person", 3, 1),
    )
    with TemporaryDirectory() as tmp:
        output = output.resolve()
        clips = []
        for j, (task, repeat, condition) in enumerate(cases):
            i = episode_index("test", repeat, task, condition)
            path = root / "test" / f"{i:05d}"
            ep = json.loads((path / "episode.json").read_text())
            left = collect(bakes, ep, curves)
            right = collect(bakes, ep, curves, records[i])
            target = Path(tmp) / f"{j}.mp4"
            cmd = [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                "920x302",
                "-r",
                "12.5",
                "-i",
                "pipe:0",
                "-i",
                str(path / "audio.wav"),
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ar",
                str(RATE),
                "-shortest",
                str(target),
            ]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
                for k, ((a, inst), (b, _)) in enumerate(zip(left, right, strict=True)):
                    panel = np.full((302, 920, 3), 28, np.uint8)
                    text(panel, "Teacher", (8, 22), 0.6)
                    text(panel, "Gemma baseline", (468, 22), 0.6)
                    panel[31:256] = np.hstack([a, b])
                    text(
                        panel,
                        f"{k * 0.08:4.1f} s  |  {ep['room']}  |  {task}",
                        (8, 273),
                        0.45,
                    )
                    text(
                        panel,
                        textwrap.shorten(inst, width=105, placeholder="..."),
                        (8, 294),
                        0.5,
                    )
                    writer.stdin.write(panel.tobytes())
                writer.stdin.close()
                if writer.wait():
                    raise RuntimeError("review video encoding failed")
            clips.append(target)
        concat = Path(tmp) / "clips.txt"
        concat.write_text("".join(f"file '{p.name}'\n" for p in clips))
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(output),
            ],
            check=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episodes", type=Path)
    p.add_argument("bakes", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--predictions", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    if args.predictions:
        comparison(
            args.episodes,
            args.bakes,
            json.loads(args.predictions.read_text()),
            args.output,
        )
    else:
        contact_sheet(args.episodes, args.output)


if __name__ == "__main__":
    main()
