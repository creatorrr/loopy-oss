"""Materialize independent simulator episodes, measured receipts and source media."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from scipy.io import wavfile

from .actions import json_action
from .audio import RATE
from .corpus import serialize
from .curriculum import GROUPS, TASKS, Lesson, setup, specification, teacher_curves


def write_episode(args):
    bakes, root, split, index, curves = args
    spec = specification(split, index)
    dest = root / split / f"{index:05d}"
    if (dest / "episode.json").is_file():
        return
    cv2.setNumThreads(1)
    env = setup(bakes, spec)
    try:
        lesson = Lesson(env, spec, curves)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            path = Path(tmp) / "episode"
            path.mkdir()
            saved, rows = set(), []
            for _ in range(30):
                lesson.update()
                obs = env.observe()
                for stamp, rgb in zip(obs["exposure"], obs["rgb"], strict=True):
                    tick = round(float(stamp) * 50)
                    if tick >= 0 and tick not in saved:
                        if not cv2.imwrite(
                            str(path / f"{tick}.png"),
                            rgb[:, :, ::-1],
                            [cv2.IMWRITE_PNG_COMPRESSION, 1],
                        ):
                            raise OSError("failed to save exposure")
                        saved.add(tick)
                action = lesson.action(obs)
                _, _, _, done, receipt = env.step(action)
                if receipt["invalid"]:
                    raise ValueError(
                        f"invalid teacher action in {split}/{index} {lesson.task}: {json_action(action)}"
                    )
                # "Continue" must not silently become the previously admitted plan.
                label = receipt["admitted"] if action["count"] else json_action(action)
                rows.append(
                    dict(
                        observation=serialize(obs),
                        action=label,
                        proposal=json_action(action),
                        receipt=receipt,
                    )
                )
            assert done
            wavfile.write(path / "audio.wav", RATE, env.audio)
            episode = dict(
                **spec,
                family=spec["task"],
                seconds=env.seconds,
                events=lesson.events,
                steps=rows,
            )
            (path / "episode.json").write_text(
                json.dumps(episode, separators=(",", ":"), allow_nan=False)
            )
            path.rename(dest)
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bakes", type=Path)
    p.add_argument("traces", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = teacher_curves(args.traces)
    metadata = dict(
        version=1,
        room_bakes=str(args.bakes),
        teacher=source,
        groups=GROUPS,
        tasks=TASKS,
    )
    file = args.output / "design.json"
    if file.exists() and json.loads(file.read_text()) != json.loads(
        json.dumps(metadata)
    ):
        raise ValueError("existing corpus uses different inputs")
    file.write_text(json.dumps(metadata, indent=2))
    with ProcessPoolExecutor(args.workers) as pool:
        for split, groups in GROUPS.items():
            (args.output / split).mkdir(exist_ok=True)
            count = groups * len(TASKS) * 6
            if args.limit:
                count = min(count, args.limit)
            jobs = (
                (args.bakes, args.output, split, i, source["curves"])
                for i in range(count)
            )
            for i, _ in enumerate(pool.map(write_episode, jobs, chunksize=2), 1):
                if i % 126 == 0 or i == count:
                    print(split, i, count, flush=True)


if __name__ == "__main__":
    main()
