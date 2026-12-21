"""Render matched simulation passes with the SDK robot mesh and the audio heard in the episode."""

import argparse
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import mujoco
import numpy as np
from scipy.io import wavfile

from loopy.motion.body import Pose

from .controller import body_matrix
from .conversation import PACKET, RATE, Conversation, specification

WIDTH, HEIGHT = 320, 222


def title(frame, label, x, y, scale=0.47):
    cv2.putText(
        frame,
        label,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (238, 242, 242),
        1,
        cv2.LINE_AA,
    )


def controls(env, pose):
    matrix = body_matrix(pose)
    matrix[2, 3] += env.writer.z
    yaw = np.deg2rad(pose.body)
    arms = env.writer.kin.inverse_kinematics(matrix.tolist(), yaw)
    return [yaw, *arms, *np.deg2rad([-pose.right, -pose.left])]


def render_clip(job):
    args, example, target = job
    os.environ.setdefault("LP_NUM_THREADS", "4")
    cv2.setNumThreads(1)
    model = mujoco.MjModel.from_xml_path(
        str(files("reachy_mini") / "descriptions/reachy_mini/mjcf/scenes/empty.xml")
    )
    model.vis.quality.shadowsize = 512
    model.vis.quality.offsamples = 2
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 0.66, 160, -14
    camera.lookat[:] = (0, 0, 0.14)
    names = ["Verified teacher", *args.runs]
    with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer:
        video = cv2.VideoWriter(
            str(target),
            cv2.VideoWriter_fourcc(*"mp4v"),
            12.5,
            (WIDTH * len(names), HEIGHT + 246),
        )
        if not video.isOpened():
            raise RuntimeError("video encoder unavailable")
        try:
            if isinstance(example, str):
                from .personas import world

                key = example
                episode = args.corpus / args.split / key
                spec = json.loads((episode / "episode.json").read_bytes())
                spec.pop("steps")
                env = world(spec, args.bakes, args.voices)
                if args.decision:
                    teacher = json.loads((episode / "teacher.json").read_bytes())
                    event = next(
                        d
                        for d in teacher["decisions"]
                        if d["kind"] == args.decision and d.get("admitted")
                    )
                    start = max(0, event["tick"] - 60) // 4 * 4
                    end = min(env.ticks, event["tick"] + 150) // 4 * 4
                    label = f"{spec.get('profile', 'Loopy')} / {args.decision}"
                else:
                    ev = env.events[0]
                    label = f"{ev['act']} / {spec.get('condition', spec['family'])}"
                    start = max(0, ev["at"] - 35) // 4 * 4
                    end = (
                        min(env.ticks, max(ev["end"], ev.get("word_end") or 0) + 130)
                        // 4
                        * 4
                    )
            else:
                g, v, label = example
                env = Conversation(specification(g, v), args.bakes, args.voices)
                key = f"{g:03}-{v}"
                episode = args.corpus / "test" / key
                start = ((303 + env.spec["phase"] - 40) // 4) * 4
                end = start + (320 if g == 103 else 232)
            traces = [
                np.load(episode / "measured.npy"),
                *[np.load(path / f"{key}.npy") for path in args.runs.values()],
            ]
            clock_steps = round(0.02 / model.opt.timestep)
            datas = [mujoco.MjData(model) for _ in traces]
            for data, trace in zip(datas, traces, strict=True):
                data.ctrl[:] = controls(env, Pose(*trace[start]))
                data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]] = data.ctrl
                mujoco.mj_forward(model, data)
                mujoco.mj_step(model, data, nstep=200)
            for t in range(start, end):
                frame = np.full((HEIGHT + 246, WIDTH * len(names), 3), 27, np.uint8)
                for i, (trace, data) in enumerate(zip(traces, datas, strict=True)):
                    pose = Pose(*trace[t])
                    data.ctrl[:] = controls(env, pose)
                    mujoco.mj_step(model, data, nstep=clock_steps)
                    if t % 4:
                        continue
                    x = i * WIDTH
                    renderer.update_scene(data, camera=camera)
                    frame[63 : 63 + HEIGHT, x : x + WIDTH] = renderer.render()[
                        :, :, ::-1
                    ]
                    exposure = t // 50 * 50
                    env.writer.matrix = body_matrix(Pose(*trace[max(0, exposure - 1)]))
                    frame[63 + HEIGHT : 243 + HEIGHT, x : x + WIDTH] = env.frame(
                        exposure
                    )[:, :, ::-1]
                    title(frame, names[i], x + 10, 23, 0.55)
                    title(
                        frame,
                        f"pitch {pose.pitch:+.0f}   yaw {pose.yaw:+.0f}   roll {pose.roll:+.0f}",
                        x + 10,
                        46,
                        0.40,
                    )
                if t % 4 == 0:
                    title(
                        frame,
                        label + "   " + f"{t / 50:.1f}s",
                        12,
                        HEIGHT + 90,
                        0.52,
                    )
                    video.write(frame)
            audio = np.clip(
                env.room[start * PACKET : end * PACKET]
                + env.own[start * PACKET : end * PACKET],
                -1,
                1,
            )
        finally:
            video.release()
    return target, audio


def render(args):
    groups = args.episodes or [
        (7, 0, "Loopy speaking"),
        (7, 1, "Person speaking"),
        (7, 2, "Loopy speaking under a head hold"),
        (103, 0, "Two speakers and repeated noise"),
    ]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        jobs = [(args, group, root / f"{i}.mp4") for i, group in enumerate(groups)]
        with ProcessPoolExecutor(len(jobs)) as pool:
            clips = list(pool.map(render_clip, jobs))
        (root / "video.txt").write_text(
            "".join(f"file {path.name}\n" for path, _ in clips)
        )
        audio = np.concatenate([samples for _, samples in clips])
        wavfile.write(root / "audio.wav", RATE, (audio * 32767).astype("<i2"))
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-i",
                str(root / "video.txt"),
                "-i",
                str(root / "audio.wav"),
                "-c:v",
                "libx264",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
                "-shortest",
                str(args.out),
            ],
            check=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus", "bakes", "voices", "out"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--run",
        nargs=2,
        action="append",
        required=True,
        metavar=("LABEL", "TRACE_DIRECTORY"),
    )
    p.add_argument(
        "--episodes", nargs="+", help="Render the provided speech corpus episode IDs"
    )
    p.add_argument(
        "--decision",
        help="center each explicit episode clip on its first admitted teacher decision of this kind",
    )
    p.add_argument("--split", default="test", choices=("train", "validation", "test"))
    args = p.parse_args()
    args.runs = {k: Path(v) for k, v in args.run}
    render(args)
