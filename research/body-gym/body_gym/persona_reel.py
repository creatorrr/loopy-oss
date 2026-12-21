"""Compare all eight verified performances against identical speech, including a held head."""

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.io import wavfile

from loopy.perception.loopy_model import draw_loopy

from .conversation import PACKET, RATE
from .personas import PROFILES

W, H = 272, 242
HEADER = 42


def panel(job):
    folder, group, profile, clips, traces, target = job
    cv2.setNumThreads(1)
    video = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), 12.5, (W, H))
    if not video.isOpened():
        raise RuntimeError("video encoder unavailable")
    try:
        for v, start, end, _ in clips:
            key = f"{group:03d}-{v}-{profile}-v-high-a-low"
            trace = np.load(
                traces / (key + ".npy") if traces else folder / key / "measured.npy"
            )
            for t in range(start, end, 4):
                image = np.full((H, W, 3), (37, 34, 32), np.uint8)
                draw_loopy(image[24:-16], trace[t])
                cv2.putText(
                    image,
                    PROFILES[profile].name,
                    (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.54,
                    (235, 232, 228),
                    1,
                    cv2.LINE_AA,
                )
                pose = trace[t]
                cv2.putText(
                    image,
                    f"roll {pose[0]:+.0f}   ears {pose[4]:+.0f} / {pose[5]:+.0f}",
                    (9, H - 7),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (205, 204, 200),
                    1,
                    cv2.LINE_AA,
                )
                video.write(image)
    finally:
        video.release()
    return target


def render(root, out, traces=None, split="test"):
    group = 7 if split == "test" else 6
    folder = root / split
    example = folder / f"{group:03d}-0-astromech-v-high-a-low"
    events = json.loads((example / "teacher.json").read_bytes())["audio"]
    heard = events[0]["at"] // 4 * 4 - 16
    yes = (
        next(e for e in events if e["role"] == "self" and e["act"] == "yes")["at"]
        // 4
        * 4
        - 16
    )
    clips = [
        (0, heard, heard + 180, "A person starts speaking"),
        (0, yes, yes + 216, "Loopy agrees"),
        (2, yes, yes + 216, "Loopy agrees under a head hold"),
    ]
    with TemporaryDirectory() as temp:
        tmp = Path(temp)
        jobs = [
            (folder, group, k, clips, traces, tmp / f"{i}.mp4")
            for i, k in enumerate(PROFILES)
        ]
        with ProcessPoolExecutor(8) as pool:
            paths = list(pool.map(panel, jobs))
        caps = [cv2.VideoCapture(str(path)) for path in paths]
        video = cv2.VideoWriter(
            str(tmp / "grid.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            12.5,
            (4 * W, 2 * H + HEADER),
        )
        if not video.isOpened():
            raise RuntimeError("video encoder unavailable")
        pcm = []
        try:
            for variant, start, end, label in clips:
                base = folder / f"{group:03d}-{variant}-astromech-v-high-a-low"
                samples = sum(
                    wavfile.read(base / file)[1][start * PACKET : end * PACKET]
                    for file in ("audio.wav", "own_audio.wav")
                )
                pcm.append(np.clip(samples, -1, 1))
                for t in range(start, end, 4):
                    frame = np.full((HEADER + 2 * H, 4 * W, 3), 26, np.uint8)
                    cv2.putText(
                        frame,
                        f"{label}    {t / 50:.1f} s",
                        (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.74,
                        (248, 246, 240),
                        1,
                        cv2.LINE_AA,
                    )
                    for i, cap in enumerate(caps):
                        ok, img = cap.read()
                        if not ok:
                            raise ValueError("short persona panel")
                        y, x = HEADER + i // 4 * H, i % 4 * W
                        frame[y : y + H, x : x + W] = img
                    video.write(frame)
        finally:
            video.release()
            for cap in caps:
                cap.release()
        wavfile.write(
            tmp / "audio.wav", RATE, (np.concatenate(pcm) * 32767).astype("<i2")
        )
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(tmp / "grid.mp4"),
                "-i",
                str(tmp / "audio.wav"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
                "-shortest",
                str(out),
            ],
            check=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--traces", type=Path)
    p.add_argument("--split", choices=("validation", "test"), default="test")
    args = p.parse_args()
    render(args.root, args.output, traces=args.traces, split=args.split)
