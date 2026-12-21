"""Generate room-disjoint replay episodes and reconstruct exact policy examples."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.io import wavfile

from .actions import json_action
from .audio import RATE
from .env import FAMILIES, BodyGym
from .scene import room_splits
from .teacher import demonstration

SPLITS = dict(
    pilot=(1000, 64), train=(10000, 512), validation=(20000, 64), test=(30000, 128)
)


def serialize(obs):
    return {
        k: json_action(v) if k == "plan" else np.asarray(v).tolist()
        for k, v in obs.items()
        if k not in ("rgb", "audio", "hud", "hud_age")
    }


def generate(job, student=None):
    split, i, bakes, root = job
    seed = (40000 if split == "corrections" else SPLITS[split][0]) + i
    family = FAMILIES[i % len(FAMILIES)]
    final = root / split / str(seed)
    if (final / "episode.json").exists():
        return
    cv2.setNumThreads(1)
    with TemporaryDirectory(dir=final.parent) as temp:
        path = Path(temp) / str(seed)
        path.mkdir()
        env = BodyGym(bakes, "train" if split in ("pilot", "corrections") else split)
        options = {"family": family}
        if (bakes / "room-splits.json").is_file():
            rooms = env.rooms[env.split]
            setting = i // len(FAMILIES)
            options["room"] = rooms[(setting + i % len(FAMILIES)) % len(rooms)]
            options["perch"] = ("room", "room-offset")[setting // len(rooms) % 2]
        obs, _ = env.reset(seed=seed, options=options)
        records, saved = [], set()
        while True:
            for stamp, img in zip(obs["exposure"], obs["rgb"], strict=True):
                tick = round(float(stamp) * 50)
                if tick >= 0 and tick not in saved:
                    if not cv2.imwrite(str(path / f"{tick}.png"), img[:, :, ::-1]):
                        raise OSError("frame write failed")
                    saved.add(tick)
            action = demonstration(env, obs)
            row = dict(observation=serialize(obs), action=json_action(action))
            executed = action if student is None else student(obs)
            if student is not None:
                row["executed_student_action"] = json_action(executed)
            obs, reward, _, done, info = env.step(executed)
            if info["invalid"] and student is None:
                raise ValueError(f"invalid teacher action for {seed}")
            row.update(reward=reward, receipt=info)
            records.append(row)
            if done:
                break
        wavfile.write(path / "audio.wav", RATE, env.audio)
        (path / "episode.json").write_text(
            json.dumps(
                dict(
                    seed=seed,
                    family=family,
                    room=env.room,
                    perch=env.perch,
                    split=split,
                    steps=records,
                ),
                separators=(",", ":"),
            )
        )
        path.rename(final)


def restore(path, meta, audio):
    obs = meta.copy()
    stamps = obs["exposure"]
    first = next(s for s in stamps if s >= 0)
    images = {}
    for s in stamps:
        tick = round((s if s >= 0 else first) * 50)
        if tick not in images:
            images[tick] = cv2.cvtColor(
                cv2.imread(str(path / f"{tick}.png")), cv2.COLOR_BGR2RGB
            )
    obs["rgb"] = np.stack(
        [images[round((s if s >= 0 else first) * 50)] for s in stamps]
    )
    end = round(float(obs["time"][0]) * 50) * RATE // 50
    clip = audio[max(0, end - 2 * RATE) : end]
    obs["audio"] = np.pad(clip, (2 * RATE - len(clip), 0))
    return obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bakes", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    if (args.bakes / "room-splits.json").is_file():
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / "room-splits.json"
        rooms = room_splits(args.bakes)
        if path.exists() and room_splits(args.out) != rooms:
            raise ValueError("Room split manifest differs from the existing corpus")
        if not path.exists() and any(args.out.glob("*/*/episode.json")):
            raise ValueError("Use a fresh directory for a new room split manifest")
        path.write_text(json.dumps(rooms, indent=2))
    elif (args.out / "room-splits.json").exists():
        raise ValueError("This corpus was generated with a custom room split manifest")
    for split in args.splits:
        (args.out / split).mkdir(parents=True, exist_ok=True)
        jobs = [
            (split, i, args.bakes, args.out)
            for i in range(min(SPLITS[split][1], args.limit or 10000))
        ]
        with ProcessPoolExecutor(args.workers) as pool:
            for n, _ in enumerate(pool.map(generate, jobs), 1):
                if n % 32 == 0 or n == len(jobs):
                    print(split, n, flush=True)


if __name__ == "__main__":
    main()
