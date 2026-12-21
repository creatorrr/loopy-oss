"""Re-enact admitted demonstrations and encode each 12.5 Hz head-camera stream with episode audio."""

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from .env import BodyGym
from .scene import H, W


class RecordingGym(BodyGym):
    def capture(self):
        super().capture()
        if self.tick < round(self.seconds * 50):
            self.stream.stdin.write(self.frame.tobytes())


def record(job):
    bakes, path, dest = job
    name = path.parent.name
    split = path.parent.parent.name
    final = dest / split / (name + ".mp4")
    if final.exists():
        return
    cv2.setNumThreads(1)
    ep = json.loads(path.read_text())
    with NamedTemporaryFile(dir=final.parent, suffix=".mp4") as tmp:
        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-filter_threads",
            "1",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{W}x{H}",
            "-framerate",
            "12.5",
            "-i",
            "pipe:0",
            "-i",
            str(path.parent / "audio.wav"),
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            "-shortest",
            tmp.name,
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as video:
            try:
                if "issue_step" in ep:
                    from .curriculum import replay_episode

                    design = json.loads((path.parents[2] / "design.json").read_text())
                    replay_episode(
                        bakes,
                        ep,
                        design["teacher"]["curves"],
                        lambda env, rgb: video.stdin.write(rgb.tobytes()),
                    )
                else:
                    env = RecordingGym(
                        bakes,
                        split if split in ("validation", "test") else "train",
                        seconds=ep.get("seconds", 6),
                    )
                    env.stream = video
                    env.reset(
                        seed=ep["seed"],
                        options={
                            k: ep[k]
                            for k in ("family", "room", "perch", "initial_pose")
                            if k in ep
                        },
                    )
                    if ep.get("task") == "tilt":
                        env.instruct(ep["steps"][0]["observation"]["instruction"])
                    for row in ep["steps"]:
                        a = row.get("executed_student_action", row["action"])
                        action = dict(
                            count=a["count"],
                            axes=np.asarray(a["axes"], np.int8),
                            target=np.asarray(a["target"], np.float32),
                            seconds=np.asarray(a["seconds"], np.float32),
                        )
                        _, _, _, _, actual = env.step(action)
                        np.testing.assert_allclose(
                            actual["measured"],
                            row["receipt"]["measured"],
                            rtol=0,
                            atol=1e-5,
                        )
            finally:
                video.stdin.close()
            if video.wait():
                raise RuntimeError("video encoder failed")
        # Keep NamedTemporaryFile ownership of its inode while publishing the completed clip.
        import os

        os.link(tmp.name, final)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bakes", type=Path)
    ap.add_argument("episodes", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    paths = sorted(args.episodes.glob("*/*/episode.json"))
    for split in {p.parent.parent.name for p in paths}:
        (args.output / split).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(
            pool.map(record, [(args.bakes, p, args.output) for p in paths]), 1
        ):
            if i % 64 == 0:
                print(i, flush=True)
