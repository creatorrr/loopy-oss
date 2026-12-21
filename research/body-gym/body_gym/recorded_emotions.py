"""Build paired, writer-checked behavior episodes from pinned Reachy performances."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import cv2
import numpy as np
from scipy.io import wavfile
from scipy.spatial.transform import Rotation

from loopy.motion.pose_goals import ConversationalGoals

from .actions import empty_action, json_action
from .controller import pack
from .conversation import Conversation, metadata, write_json
from .conversation_contract import AXES, FACTOR, FIELD, RATE
from .conversation_corpus import verify
from .scene import room_splits
from .waypoint_timing import fit_packet_time

REPO = "Anne-Charlotte/new-emotions"
REVISION = "f4ff49c51da612b1680816725dc0a181a11a5693"
# A split owns the complete source, including related performances and all room views.
REQUESTS = {
    "nodding": ("train", "Nod in agreement.", "Show me a little yes nod."),
    "no-way": ("train", "Show your disbelief.", "Give me a 'no way' reaction."),
    "surprise": ("train", "Look surprised.", "Show me your surprised reaction."),
    "discovering": (
        "train",
        "Act like you just discovered something.",
        "Show curiosity about a discovery.",
    ),
    "waiting": (
        "train",
        "Show me how you look while waiting.",
        "Look expectant for a moment.",
    ),
    "chill": ("train", "Settle into a relaxed pose.", "Look relaxed for a moment."),
    "dazed": ("train", "Look a bit dazed.", "Show me a dazed reaction."),
    "looking-around": ("train", "Look around the room.", "Glance around for a moment."),
    "looking-above": ("train", "Look up.", "Glance overhead."),
    "looking-down": ("train", "Look down.", "Glance downwards."),
    "looking-left": ("train", "Look to your left.", "Glance left."),
    "looking-right": ("train", "Look to your right.", "Glance right."),
    "calling": (
        "validation",
        "Try to get my attention.",
        "Show me a little call for attention.",
    ),
    "calling-for-attention": (
        "validation",
        "Call for my attention with your body.",
        "Motion to get my attention.",
    ),
    "hanging-out": (
        "test",
        "Act like you're hanging out.",
        "Show me how you move while hanging out.",
    ),
    "pick-a-boo": (
        "test",
        "Play peekaboo with me.",
        "Give me a little peekaboo gesture.",
    ),
}
DIRECTION = {
    "looking-above": (1, -1),
    "looking-down": (1, 1),
    "looking-left": (2, 1),
    "looking-right": (2, -1),
}
NEW_REQUEST = {
    "nodding": "Give me an affirmative nod.",
    "no-way": "Let me see how you'd react to something unbelievable.",
    "surprise": "Give me a startled expression.",
    "discovering": "Show me the moment you find something interesting.",
    "waiting": "Act as though you're waiting for something.",
    "chill": "Take a moment to unwind.",
    "dazed": "Act a little disoriented.",
    "looking-around": "Have a look about the place.",
    "looking-above": "Turn your gaze toward the ceiling.",
    "looking-down": "Drop your gaze toward the table.",
    "looking-left": "Turn your gaze over to your left.",
    "looking-right": "Turn your gaze over to your right.",
}
# Perceptible scales in writer order (degrees and metres).
SALIENCE = np.array([10, 10, 16, 18, 38, 38, 0.015, 0.015, 0.012])


def inventory(source):
    with urlopen(
        f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/data", timeout=20
    ) as response:
        tree = json.load(response)
    records = {}
    for file in tree:
        basename = Path(file["path"])
        if basename.suffix != ".json":
            continue
        raw = (source / basename.name).read_bytes()
        oid = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if oid != file["oid"]:
            raise ValueError(f"{basename} differs from the pinned source")
        name = basename.stem
        reason = None
        if name not in REQUESTS:
            if "sleep" in name or "wake" in name:
                reason = "lifecycle routine"
            elif name.startswith("etourdi"):
                reason = "similar dizziness routine reserved for review"
            else:
                reason = "sound-dependent performance reserved for review"
        records[name] = dict(
            path=file["path"],
            sha256=hashlib.sha256(raw).hexdigest(),
            split=REQUESTS[name][0] if name in REQUESTS else None,
            excluded=reason,
        )
    if missing := REQUESTS.keys() - records.keys():
        raise ValueError(f"missing performances {sorted(missing)}")
    return records


def source_phrase(path):
    recording = json.loads(path.read_bytes())
    times = np.asarray(recording["time"])
    rows = recording["set_target_data"]
    if len(times) != len(rows) or len(rows) < 5 or np.any(np.diff(times) < 0):
        raise ValueError(f"invalid source clock in {path.name}")
    head = np.array([row["head"] for row in rows])
    rot = head[:, :3, :3]
    if not np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), atol=0.002) or np.any(
        np.linalg.det(rot) <= 0
    ):
        raise ValueError(f"invalid head rotation in {path.name}")
    angles = np.unwrap(Rotation.from_matrix(rot).as_euler("xyz"), axis=0)
    motor = np.column_stack(
        (
            np.rad2deg(angles),
            np.rad2deg(np.unwrap([row["body_yaw"] for row in rows])),
            np.rad2deg([row["antennas"] for row in rows]),
            head[:, :3, 3],
        )
    )
    if not np.isfinite(motor).all() or not np.isfinite(times).all():
        raise ValueError(f"nonfinite recording {path.name}")
    keep = np.r_[np.diff(times) > 0, True]  # last command at each repeated timestamp
    grid = np.arange(times[0], times[-1] + 0.001, 0.04)
    motion = np.column_stack(
        [np.interp(grid, times[keep], col[keep]) for col in motor.T]
    )
    n = min(len(grid), 56)
    if path.stem in DIRECTION:
        axis, sign = DIRECTION[path.stem]
        end = np.argmax(sign * (motion[:, axis] - motion[0, axis])) + 1
        start, stop = 0, max(5, end)
    else:
        start = max(
            range(len(grid) - n + 1),
            key=lambda i: np.linalg.norm(np.ptp(motion[i : i + n], axis=0) / SALIENCE),
        )
        stop = start + n
    phrase = motion[start:stop] - motion[start]
    duration = grid[start:stop] - grid[start]
    indices = [0, len(phrase) - 1]
    # Retain the most informative coordinated changes relative to linear interpolation.
    while len(indices) < min(5, len(phrase)):
        linear = np.column_stack(
            [np.interp(duration, duration[indices], col[indices]) for col in phrase.T]
        )
        error = np.linalg.norm((phrase - linear) / SALIENCE, axis=1)
        error[indices] = -1
        indices = sorted([*indices, int(np.argmax(error))])
    return (
        duration[indices],
        phrase[indices],
        [float(grid[start]), float(grid[stop - 1])],
    )


def project(env, timing, phrase, tick, intensity):
    origin = np.array(astuple(env.writer.measured))
    limits = np.array(list(ConversationalGoals.limits.values()))
    move_times = np.diff(timing) / timing[-1] * np.clip(timing[-1], 0.60, 1.56)
    errors = []
    for scale in (1.0, 0.8, 0.6, 0.45, 0.32, 0.22, 0.15):
        values = (origin + phrase[1:] * scale * intensity)[:, FIELD] * FACTOR
        if np.any(np.abs(values) > limits):
            errors.append("waypoint range")
            continue
        goals = [
            (dict(zip(AXES, row, strict=True)), max(0.08, float(travel)), 0.0)
            for row, travel in zip(values, move_times, strict=True)
        ]
        proposal = fit_packet_time(
            pack(goals, ConversationalGoals), env.writer.measured
        )
        if proposal is None:
            errors.append("packet duration")
            continue
        try:
            admitted = verify(env, proposal, tick)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        return admitted, scale * intensity, errors
    return None, None, errors


def build(job):
    name, variant, source, bakes, root, sha, new_context = job
    cv2.setNumThreads(1)
    split, *instructions = REQUESTS[name]
    index = sorted(REQUESTS).index(name)
    seed = (710000 if new_context else 610000) + 1000 * index + variant
    if new_context:
        split = "test"
        instructions = [NEW_REQUEST[name]]
    rooms = room_splits(bakes)[split]
    rng = np.random.default_rng(seed)
    cue = 48 + 12 * (variant % 3)
    spec = dict(
        group=seed,
        variant=variant,
        split=split,
        family="recorded_emotion",
        room=rooms[(index + variant) % len(rooms)],
        perch=("room", "room-offset")[(variant // 2) % 2],
        duration=4,
        phase=0,
        side=1,
        yaw=int(rng.integers(-12, 13)),
        preview=0,
        personality=(variant // 2) % 2,
        valence=float(rng.uniform(-0.25, 0.65)),
        arousal=float(rng.uniform(0.25, 0.75)),
        request_tick=cue,
        request=instructions[variant % len(instructions)],
        source=name,
        source_sha256=sha,
        source_revision=REVISION,
        camera_fps=4,
    )
    env = Conversation(spec, bakes, root)
    timing, phrase, window = source_phrase(source / (name + ".json"))
    rows, frames, trace = [], {}, []
    for tick in range(env.ticks):
        if tick == 0 or tick * 4 // 50 > (tick - 1) * 4 // 50:
            env.expose(tick)
            frames[tick] = env.exposures[-1][1]
        if tick % 12 == 0:
            obs = metadata(env.observe(tick))
            obs.update(
                system2_first_observation=tick == cue,
                directive_elapsed=max(0, tick - cue) / 50,
            )
            action = empty_action(9)
            if tick == cue:
                action, scale, errors = project(
                    env, timing, phrase, tick, 0.8 + 0.3 * spec["arousal"]
                )
                if action is None:
                    return dict(
                        source=name, split=split, variant=variant, rejected=errors
                    )
                spec["request_action"] = json_action(action)
            rows.append(dict(tick=tick, observation=obs, action=json_action(action)))
            env.writer.submit(action)
        trace.append(env.writer.step((tick + 1) / 50))
        env.pose_history.append(env.writer.measured.body)
    trace = np.asarray(trace)
    actual = trace[cue - 1 :] - trace[cue - 1]
    span = np.ptp(actual, axis=0)
    if name in DIRECTION:
        axis, sign = DIRECTION[name]
        visible = sign * actual[-1, axis] >= 4
    elif name == "nodding":
        peak = actual[:, 1].argmax()
        visible = actual[peak, 1] >= 3 and actual[peak, 1] - actual[peak:, 1].min() >= 3
    else:
        visible = span[:4].max() >= 3 or span[4:6].max() >= 9 or span[6:].max() >= 0.003
    if not visible:
        return dict(
            source=name,
            split=split,
            variant=variant,
            rejected=[*errors, "measured amplitude"],
        )
    path = root / split / f"{name}-{variant:02d}"
    path.mkdir(parents=True)
    for tick, frame in frames.items():
        if not cv2.imwrite(str(path / f"{tick}.png"), frame[:, :, ::-1]):
            raise OSError("camera frame write failed")
    wavfile.write(path / "audio.wav", RATE, env.room)
    wavfile.write(path / "own_audio.wav", RATE, env.own)
    np.save(path / "measured.npy", trace)
    write_json(path / "episode.json", dict(**spec, steps=rows))
    return dict(
        source=name,
        split=split,
        variant=variant,
        room=spec["room"],
        perch=spec["perch"],
        window_s=window,
        scale=round(scale, 4),
        earlier_rejections=errors,
        measured_span=span.round(6).tolist(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("bakes", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--variants", type=int, default=8)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument(
        "--new-context",
        action="store_true",
        help="evaluate trained performances in held-out rooms",
    )
    a = p.parse_args()
    if a.out.exists() or not 1 <= a.variants <= 1000:
        p.error("choose a new output directory and 1–1000 variants")
    records = inventory(a.source)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=a.out.parent) as tmp:
        root = Path(tmp) / "episodes"
        root.mkdir()
        jobs = [
            (name, v, a.source, a.bakes, root, records[name]["sha256"], a.new_context)
            for name in (NEW_REQUEST if a.new_context else REQUESTS)
            for v in range(a.variants)
        ]
        with ProcessPoolExecutor(a.jobs) as pool:
            outcomes = list(pool.map(build, jobs))
        write_json(
            root / "manifest.json",
            dict(
                source_repo=REPO,
                revision=REVISION,
                source_license="apache-2.0",
                sources=records,
                room_inputs={
                    str(file): hashlib.sha256((a.bakes / file).read_bytes()).hexdigest()
                    for file in sorted(
                        {
                            Path(row["room"]) / (row["perch"] + suffix)
                            for row in outcomes
                            if "room" in row
                            for suffix in (".png", ".json")
                        }
                    )
                },
                variants=a.variants,
                new_context=a.new_context,
                outcomes=outcomes,
            ),
        )
        root.rename(a.out)
    for split in ("train", "validation", "test"):
        print(split, len(list((a.out / split).glob("*/episode.json"))))


if __name__ == "__main__":
    main()
