"""Film a scene for a person to judge: what Loopy saw, what its body did, what was heard and what it says it did.

The head camera and the robot are both drawn from the measured pose, at normal speed. The sound is the
room as the microphone heard it plus Loopy's own voice.

    python -m body_gym.v70.demo OUT.mp4 --split dev --seed 3 --branch 0 --controller body_gym.v70.watch:RulesController

``--silent`` leaves out what Loopy says it is doing, for a viewer who should judge from the movement alone.
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.io import wavfile

from loopy.perception import loopy_model

from .contract import HZ, RATE, TRACK_FPS, Situation
from .episodes import assets, named, play
from .stage import Stage

WIDE, HIGH, FPS = 1280, 720, 25
EYE, SIDE, EDGE = (752, 423), (456, 504), 24  # camera picture, robot panel with room for raised antennas, margin
DARK, PANEL, INK, FAINT = (24, 26, 28), (38, 41, 44), (240, 238, 232), (150, 155, 160)  # BGR
SHOWN_S = 2.5  # how long a label stays up when the trace does not say what was playing


@lru_cache(maxsize=1)
def robot_model():
    """Prefer the pinned checkout. A matching installed SDK also includes the exterior meshes."""
    if not (loopy_model.URDF / "robot.urdf").exists():
        from loopy.perception.figure import parts
        loopy_model.URDF = parts()
    return loopy_model.draw_loopy


def label_at(trace, t) -> tuple[str, str]:
    """The skill Loopy reports at ``t`` and its note, or stillness."""
    said = max((r for r in trace.labels if r["t"] <= t), key=lambda r: r["t"], default=None)
    playing = max((r for r in trace.doing if r["t"] <= t), key=lambda r: r["t"], default=None)
    if said is None or (playing["skill"] == "still" if playing else t - said["t"] > SHOWN_S):
        return "still", ""
    return said["skill"].replace("_", " "), said["note"]


def _write(canvas, text, x, y, size, colour, weight=1):
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, weight, cv2.LINE_AA)


def _body(pose):
    panel = np.full((SIDE[1], SIDE[0], 3), PANEL, np.uint8)
    robot_model()(panel, pose)
    return panel


def _bodies(poses, workers):
    """The robot takes 0.1 s to draw. Without workers it is drawn here."""
    if not workers:
        yield from map(_body, poses)
        return
    with ProcessPoolExecutor(workers) as pool:
        yield from pool.map(_body, poses, chunksize=8)


def frames(situation: Situation, trace, workers=3, silent=False, span=None):
    """BGR pictures, ``FPS`` a second. ``silent`` keeps Loopy's own label and note out of them, and ``span`` shows (from, to) only."""
    stage, poses, seen, eye = Stage(situation, size=EYE), trace.poses, -1, None
    left, below = EDGE + EYE[0] + EDGE, EDGE + EYE[1]
    begin, end = span or (0.0, situation.seconds)
    times = np.arange(int(begin * FPS), int(end * FPS)) / FPS
    for t, body in zip(times.tolist(), _bodies(poses[np.round(times * HZ).astype(int)], workers), strict=True):
        exposure = int(t * TRACK_FPS + 1e-6)
        if exposure != seen:
            seen, eye = exposure, stage.picture(exposure / TRACK_FPS, poses)[..., ::-1]
        canvas = np.full((HIGH, WIDE, 3), DARK, np.uint8)
        canvas[EDGE:below, EDGE : EDGE + EYE[0]] = eye
        # As in a mirror. Next to the picture from its own eyes Loopy would otherwise seem to turn away from what it
        # looks at, and to lean the opposite way when it leans with somebody.
        canvas[EDGE : EDGE + SIDE[1], left : left + SIDE[0]] = body[:, ::-1]
        if not silent:
            skill, note = label_at(trace, t)
            _write(canvas, skill, EDGE, below + 86, 2.0, INK if skill != "still" else FAINT, 3)
            _write(canvas, note, EDGE, below + 136, 1.1, FAINT, 2)
        asked = max((d for d in situation.directives if d.t <= t < d.t + 6 and d.text), key=lambda d: d.t, default=None)
        if asked:
            _write(canvas, f"Asked: {asked.text}", EDGE, below + 220, 0.9, INK)
        _write(canvas, f"{t:.1f} s", WIDE - EDGE - 90, below + 220, 0.9, FAINT)
        yield canvas


def film(situation: Situation, trace, audio, path, *, silent=False, workers=3, span=None) -> Path:
    """Write one MP4 with sound."""
    sound = audio.room.astype(np.float32) + audio.own
    sound *= min(4.0, 0.9 * 32767 / max(1.0, np.abs(sound).max()))
    if span:
        sound = sound[int(span[0] * FPS) * RATE // FPS : int(span[1] * FPS) * RATE // FPS]
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "sound.wav"
        wavfile.write(wav, RATE, sound.astype(np.int16))
        ffmpeg = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WIDE}x{HIGH}", "-r", str(FPS), "-i", "-",
                                   "-i", str(wav), "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
                                   "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        for picture in frames(situation, trace, workers, silent, span):
            ffmpeg.stdin.write(picture.tobytes())
        ffmpeg.stdin.close()
        if ffmpeg.wait():
            raise RuntimeError(f"ffmpeg could not write {path}")
    return Path(path)


def main():
    from .situation import generate

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--split", choices=("train", "dev"), default="dev")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--branch", type=int, default=0)
    p.add_argument("--controller", default="body_gym.v70.watch:RulesController", help="module:name of an arena controller")
    p.add_argument("--silent", action="store_true", help="leave out what Loopy says it is doing")
    a = p.parse_args()
    situation = generate(a.split, a.seed, assets()[0])[a.branch]
    audio, _, trace = play(situation, named(a.controller)())
    print(film(situation, trace, audio, a.out, silent=a.silent), situation.family, f"{situation.seconds} s")


if __name__ == "__main__":
    main()
