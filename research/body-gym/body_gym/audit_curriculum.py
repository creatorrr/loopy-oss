"""Audit every episode, supervised action and referenced media file in a curriculum."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.io import wavfile

from loopy.motion.pose_goals import AXES

from .audio import RATE
from .controller import FIELDS, LIMIT, NAMES
from .curriculum import (
    GESTURES,
    GROUPS,
    SPLITS,
    TASKS,
    Lesson,
    episode_index,
    setup,
    specification,
)
from .scene import ROOMS, H, W


def measured_error(action, measured):
    errors = {}
    for slot in range(action["count"]):
        for j, axis in enumerate(NAMES):
            if action["axes"][slot][j]:
                name, _, factor = AXES[axis]
                target = action["target"][slot][j] * LIMIT[j]
                errors[axis] = abs(
                    float(target) - float(measured[FIELDS.index(name)]) * factor
                )
    return errors


def audit_one(job):
    root, split, index = job
    cv2.setNumThreads(1)
    path = root / split / f"{index:05d}"
    file = path / "episode.json"
    raw = file.read_bytes()
    episode = json.loads(raw)
    spec = specification(split, index)
    assert all(episode[k] == v for k, v in spec.items())
    assert episode["room"] in ROOMS[split] and len(episode["steps"]) == 30
    audio_file = path / "audio.wav"
    rate, pcm = wavfile.read(audio_file, mmap=True)
    assert (
        rate == RATE
        and pcm.shape == (round(episode["seconds"] * rate),)
        and pcm.dtype == np.float32
    )
    assert np.isfinite(pcm).all() and np.max(np.abs(pcm)) <= 1
    if spec["sound"] == "quiet":
        assert not np.any(pcm)
    aud_hash = hashlib.sha256(audio_file.read_bytes()).hexdigest()
    file_hash = hashlib.sha256(raw)
    file_hash.update(bytes.fromhex(aud_hash))
    files = {int(p.stem): p for p in path.glob("*.png")}
    first_hash = None
    for tick, png in sorted(files.items()):
        image_raw = png.read_bytes()
        image = cv2.imdecode(np.frombuffer(image_raw, np.uint8), cv2.IMREAD_COLOR)
        assert image.shape == (H, W, 3)
        file_hash.update(str(tick).encode() + hashlib.sha256(image_raw).digest())
        if tick == 0:
            first_hash = hashlib.sha256(image_raw).hexdigest()
    assert first_hash
    ids = set()
    previous = None
    positions = {}
    counts = Counter()
    limits = 0
    pending = 0
    changes = 0
    instruction = None
    target = None
    scheduled = {}
    for e in episode["events"]:
        scheduled[e["step"]] = e["instruction"]
    previous_epoch = 0
    for i, row in enumerate(episode["steps"]):
        o, a, receipt = row["observation"], row["action"], row["receipt"]
        at = float(o["time"][0])
        assert abs(at - round(i * 12.5) / 50) < 1e-5 and o["issued"][0] <= at + 1e-6
        if i in scheduled:
            assert (
                o["instruction"] == scheduled[i]
                and o["epoch"] == previous_epoch + 1
                and abs(o["issued"][0] - at) < 1e-5
            )
            instruction = o["instruction"]
        elif previous is not None:
            assert o["instruction"] == instruction and o["epoch"] == previous_epoch
        instruction = o["instruction"]
        previous_epoch = o["epoch"]
        assert (
            not receipt["invalid"]
            and np.isfinite(receipt["measured"]).all()
            and np.isfinite(receipt["commanded"]).all()
        )
        if previous is not None:
            assert np.allclose(o["state"], previous, atol=5e-6, rtol=1e-6)
        previous = receipt["measured"]
        stamps = np.asarray(o["exposure"])
        assert (
            len(stamps) == 6
            and np.all(np.diff(stamps) >= 0)
            and np.max(stamps) <= at + 1e-5
        )
        for s, pose in zip(stamps, o["poses"], strict=True):
            if s >= 0:
                stamp = round(float(s) * 50)
                ids.add(stamp)
                assert stamp in files and len(pose) == 9 and np.isfinite(pose).all()
                if stamp in positions:
                    assert positions[stamp] == pose
                positions[stamp] = pose
        n = a["count"]
        counts[n] += 1
        mask = np.asarray(a["axes"])
        seconds = np.asarray(a["seconds"])
        target_arr = np.asarray(a["target"])
        assert 0 <= n <= 4 and mask.shape == (4, 7) and seconds.shape == (4, 2)
        assert (
            np.isin(mask, [0, 1]).all()
            and target_arr.shape == (4, 7)
            and np.isfinite(target_arr).all()
        )
        assert not mask[n:].any() and (mask[:n].any(1)).all()
        assert not target_arr[mask == 0].any() and np.max(np.abs(target_arr)) <= 1.00001
        assert (
            (seconds >= 0).all()
            and np.all(seconds[:n, 0] >= 0.03999)
            and seconds[:n].sum() <= 2.00001
        )
        assert not seconds[n:].any()
        if n:
            assert a == receipt["admitted"]
            target = a
        elif o["remaining"][0] > 0:
            pending += 1
        changes += int(a != row["proposal"])
        limits += receipt["writer_limited_ticks"]
    assert ids == set(files)
    endpoint = (
        measured_error(target, previous)
        if target and spec["task"] in GESTURES
        else None
    )
    return dict(
        split=split,
        seed=spec["seed"],
        index=index,
        task=spec["task"],
        pair_input=first_hash + aud_hash,
        room=spec["room"],
        perch=spec["perch"],
        tempo=spec["tempo"],
        sign=spec["sign"],
        amount=spec["amount"],
        affect=spec["affect"],
        sound=spec["sound"],
        hz=spec["hz"],
        frames=len(files),
        steps=len(episode["steps"]),
        counts=dict(counts),
        pending=pending,
        changes=changes,
        limited_ticks=limits,
        endpoint=endpoint,
        prompts=[e["instruction"] for e in episode["events"]],
        signature=file_hash.hexdigest(),
    )


def replay_sample(bakes, root, design):
    checked = 0
    for split in SPLITS:
        for task_id, task in enumerate(TASKS):
            # Exercise a different variant of every behavior in each split.
            i = episode_index(split, 0, task, (task_id + SPLITS.index(split)) % 6)
            path = root / split / f"{i:05d}"
            ep = json.loads((path / "episode.json").read_bytes())
            env = setup(bakes, ep)
            try:
                _, pcm = wavfile.read(path / "audio.wav")
                np.testing.assert_array_equal(pcm, env.audio)
                lesson = Lesson(env, ep, design["teacher"]["curves"])
                for row in ep["steps"]:
                    lesson.update()
                    obs = env.observe()
                    t = round(float(obs["exposure"][-1]) * 50)
                    np.testing.assert_array_equal(
                        cv2.imread(str(path / f"{t}.png"))[:, :, ::-1], obs["rgb"][-1]
                    )
                    a = lesson.action(obs)
                    for k, v in a.items():
                        np.testing.assert_allclose(v, row["proposal"][k], atol=1e-6)
                    obs, _, _, _, receipt = env.step(a)
                    np.testing.assert_allclose(
                        receipt["measured"], row["receipt"]["measured"], atol=1e-5
                    )
                checked += 1
            finally:
                env.close()
    return checked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episodes", type=Path)
    p.add_argument("bakes", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()
    design = json.loads((args.episodes / "design.json").read_text())
    report = {}
    vocab = {}
    seeds = {}
    for split in SPLITS:
        count = GROUPS[split] * len(TASKS) * 6
        paths = list((args.episodes / split).glob("*/episode.json"))
        assert len(paths) == count
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(
                pool.map(
                    audit_one,
                    ((args.episodes, split, i) for i in range(count)),
                    chunksize=8,
                )
            )
        vocab[split] = {p for r in rows for p in r["prompts"]}
        seeds[split] = {r["seed"] for r in rows}
        by_seed = defaultdict(set)
        for r in rows:
            by_seed[r["seed"]].add(r["pair_input"])
        assert all(len(v) == 1 for v in by_seed.values())
        endpoints = defaultdict(list)
        for r in rows:
            if r["endpoint"]:
                endpoints[r["task"]].append(
                    all(
                        v <= (1.5 if k == "height_mm" else 4.0)
                        for k, v in r["endpoint"].items()
                    )
                )
        total_counts = Counter()
        for r in rows:
            total_counts.update(r["counts"])
        report[split] = dict(
            episodes=count,
            decisions=sum(r["steps"] for r in rows),
            unique_seeds=len(seeds[split]),
            exposures=sum(r["frames"] for r in rows),
            issued_texts=len(vocab[split]),
            action_counts=dict(total_counts),
            active_continuations=sum(r["pending"] for r in rows),
            writer_limited_ticks=sum(r["limited_ticks"] for r in rows),
            adjusted_proposals=sum(r["changes"] for r in rows),
            teacher_endpoint_pass={k: float(np.mean(v)) for k, v in endpoints.items()},
            coverage={
                k: dict(Counter(r[k] for r in rows))
                for k in (
                    "task",
                    "room",
                    "perch",
                    "tempo",
                    "sign",
                    "amount",
                    "affect",
                    "hz",
                    "sound",
                )
            },
            corpus_sha256=hashlib.sha256(
                "".join(r["signature"] for r in rows).encode()
            ).hexdigest(),
        )
        print(split, report[split]["episodes"], report[split]["decisions"], flush=True)
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1 :]:
            assert (
                not seeds[a] & seeds[b]
                and not vocab[a] & vocab[b]
                and not set(ROOMS[a]) & set(ROOMS[b])
            )
    report["fully_replayed_episodes"] = replay_sample(args.bakes, args.episodes, design)
    args.report.write_text(json.dumps(report, indent=2))
    print("verified", args.report, flush=True)


if __name__ == "__main__":
    main()
