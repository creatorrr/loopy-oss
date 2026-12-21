"""Closed-loop, room-disjoint comparisons and synchronized MP4 review clips."""

import argparse
import json
import subprocess
from dataclasses import astuple
from pathlib import Path

import cv2
import numpy as np
from scipy.io import wavfile

from .actions import empty_action
from .audio import RATE
from .controller import pack
from .env import FAMILIES, BodyGym, centroid
from .scene import H, W
from .teacher import demonstration


def pixel_follow(obs, tracking):
    """Residual controller for the 4 Hz assisted comparison, using only RGB."""
    command = obs["instruction"].lower()
    if not any(word in command for word in ("red", "blue", "both")):
        return empty_action()
    image = obs["rgb"][-1].astype(np.int16)
    red, green, blue = image.transpose(2, 0, 1)
    mask = np.zeros_like(red, dtype=bool)
    if "red" in command or "both" in command:
        mask |= (red > 125) & (red > 2.7 * green) & (red > 2.7 * blue)
    if "blue" in command or "both" in command:
        mask |= (blue > 130) & (blue > 2.9 * red) & (blue > 1.7 * green)
    count, _, stats, centers = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), 8
    )
    ids = [i for i in range(1, count) if 6 <= stats[i, 4] <= 1800]
    from loopy.perception.track import PatchTracker

    gray = cv2.cvtColor(obs["rgb"][-1], cv2.COLOR_RGB2GRAY)
    stamp = float(obs["exposure"][-1])
    xy = None
    if ids:
        xy = np.average(centers[ids], axis=0, weights=stats[ids, 4])
    previous = tracking.get("tracker")
    if (
        previous is not None
        and tracking["epoch"] == obs["epoch"]
        and tracking["stamp"] != stamp
    ):
        ok, _ = previous.update(gray)
        if ok and (xy is None or np.linalg.norm(previous.center - xy) < 20):
            xy = previous.center
        else:
            previous = None
    else:
        previous = None
    if xy is None:
        tracking.clear()
        return empty_action()
    if previous is None:
        previous = PatchTracker(box=24)
        if not previous.start(gray, float(xy[0]), float(xy[1])):
            previous = None
    tracking.update(tracker=previous, epoch=obs["epoch"], stamp=stamp)
    p = obs["poses"][-1]
    return pack(
        [
            (
                {
                    "yaw_deg": p[2] - np.degrees(np.arctan((xy[0] - 158.82) / 166.82)),
                    "pitch_deg": p[1] + np.degrees(np.arctan((xy[1] - 92.24) / 139.10)),
                },
                0.20,
                0.0,
            )
        ]
    )


def clip(out, captures, audio):
    from loopy.perception.loopy_model import draw_loopy

    out.parent.mkdir(parents=True, exist_ok=True)
    audio_path = out.with_suffix(".wav")
    wavfile.write(audio_path, RATE, audio)
    images = []
    for stamp, rgb, pose, command in captures:
        left = cv2.resize(rgb[:, :, ::-1], (480, 270))
        right = np.full((270, 240, 3), (50, 44, 39), np.uint8)
        draw_loopy(right, pose)
        view = cv2.vconcat(
            [cv2.hconcat([left, right]), np.zeros((34, 720, 3), np.uint8)]
        )
        cv2.putText(
            view,
            f"{stamp:4.2f}s   {command}",
            (10, 293),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        images.append(view)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "bgr24",
            "-video_size",
            "720x304",
            "-framerate",
            "12.5",
            "-i",
            "pipe:0",
            "-i",
            str(audio_path),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            "-movflags",
            "+faststart",
            str(out),
        ],
        input=np.stack(images).tobytes(),
        check=True,
    )
    audio_path.unlink()


class ReviewGym(BodyGym):
    def capture(self):
        super().capture()
        found = [centroid(self.mask, (i,)) for i in (1, 2)]
        bearings = [
            float(
                np.degrees(
                    np.arctan(
                        np.hypot(
                            (c[0] - self.scene.K[0, 2]) / self.scene.K[0, 0],
                            (c[1] - self.scene.K[1, 2]) / self.scene.K[1, 1],
                        )
                    )
                )
            )
            if c
            else None
            for c in found
        ]
        self.telemetry.append(
            (
                self.tick / 50,
                bearings,
                self.primary,
                self.writer.measured.pitch,
                self.epoch,
                self.phase,
            )
        )
        if self.captures is not None:
            self.captures.append(
                (
                    self.tick / 50,
                    self.frame.copy(),
                    astuple(self.writer.measured),
                    self.instruction,
                )
            )


def evaluate(args, mode, policy):
    from .policy import predict

    scorebook = []
    for start in range(0, args.episodes, args.batch):
        envs, obs, stats = [], [], []
        for i in range(start, min(start + args.batch, args.episodes)):
            e = ReviewGym(
                args.bakes,
                args.split,
                camera_hz=1 if mode == "one_fps" else None,
                miniature=mode == "miniature",
                hud=mode == "hud",
                procedural=args.procedural,
            )
            e.telemetry = []
            e.captures = [] if i in args.record and mode == args.record_mode else None
            family = args.family or FAMILIES[i % len(FAMILIES)]
            seed = (30000 if args.split == "test" else 20000) + i
            o, _ = e.reset(
                seed=seed,
                options={
                    "family": family,
                    "mirror": mode == "mirror",
                    "fast": {"fast": True, "slow_speech": False}.get(mode),
                },
            )
            envs.append(e)
            obs.append(o)
            stats.append(
                dict(
                    seed=seed,
                    family=family,
                    reward=0.0,
                    visible=0,
                    centered=0,
                    invalid=0,
                    frames=0,
                    epoch_response_s=None,
                    yaw_path_deg=0.0,
                    hidden_frames=0,
                    reacquired=0,
                    writer_limited_ticks=0,
                )
            )
        trackers = [{} for _ in envs]
        for k in range(24):
            call = mode not in ("hold", "teacher", "slow", "assisted", "delayed") or (
                mode in ("slow", "assisted", "delayed") and k % args.stride == 0
            )
            if call:
                views = obs
                if mode == "shuffle_pose":
                    views = [
                        dict(o, state=obs[j - 1]["state"], poses=obs[j - 1]["poses"])
                        for j, o in enumerate(obs)
                    ]
                actions = predict(
                    policy,
                    views,
                    {"no_audio": "audio", "no_vision": "vision"}.get(mode),
                )
                if mode in ("slow", "assisted", "delayed"):
                    for e, o, a in zip(envs, obs, actions, strict=True):
                        e.schedule(a, o["epoch"], args.delays[k % len(args.delays)])
                    actions = [
                        pixel_follow(o, trackers[j])
                        if mode == "assisted"
                        else empty_action()
                        for j, o in enumerate(obs)
                    ]
            elif mode == "teacher":
                actions = [demonstration(e, o) for e, o in zip(envs, obs, strict=True)]
            elif mode == "assisted":
                actions = [pixel_follow(o, trackers[j]) for j, o in enumerate(obs)]
            else:
                actions = [empty_action() for o in obs]
            for j, (e, a, st) in enumerate(zip(envs, actions, stats, strict=True)):
                prev = float(obs[j]["state"][2])
                was_visible = e.center is not None
                obs[j], r, _, _, info = e.step(a)
                st["reward"] += float(r) / e.seconds
                st["invalid"] += int(info["invalid"])
                st["writer_limited_ticks"] += int(info["writer_limited_ticks"])
                st["frames"] += 1
                st["yaw_path_deg"] += abs(float(obs[j]["state"][2]) - prev)
                if e.center is not None:
                    st["visible"] += 1
                    centered = (
                        np.hypot((e.center[0] - W / 2) / W, (e.center[1] - H / 2) / H)
                        < 0.15
                    )
                    st["centered"] += int(centered)
                    st["reacquired"] += int(not was_visible)
                    if e.epoch and st["epoch_response_s"] is None:
                        if (e.stopped and abs(e.writer.motion.vel.yaw) < 1) or (
                            not e.stopped and centered
                        ):
                            st["epoch_response_s"] = (e.tick - e.issued) / 50
                else:
                    st["hidden_frames"] += 1
        for e, st in zip(envs, stats, strict=True):
            if e.captures:
                clip(
                    args.out / f"{mode}-{st['family']}-{st['seed']}.mp4",
                    e.captures,
                    e.audio,
                )
            measured_metrics(e, st)
            e.close()
            scorebook.append(st)
    return scorebook


def measured_metrics(env, stats):
    visible, angular, both, preferred, reacquisition = [], [], [], [], []
    lost = None
    for t, bearings, target, _pitch, _epoch, phase in env.telemetry:
        if phase not in ("pursuit", "switch", "occlude", "interrupt", "group", "demo"):
            continue
        error = bearings[target]
        visible.append(error is not None)
        both.append(all(v is not None for v in bearings))
        if error is not None:
            angular.append(error)
            if lost is not None:
                reacquisition.append(t - lost)
                lost = None
        elif lost is None:
            lost = t
        if both[-1] and phase != "group":
            preferred.append(int(bearings[1 - target] + 3 < error))
    stats.update(
        stale_discarded=env.stale,
        correct_target_visible=float(np.mean(visible)) if visible else None,
        angular_error_deg=float(np.mean(angular)) if angular else None,
        both_visible=float(np.mean(both)) if both else None,
        distractor_closer_fraction=float(np.mean(preferred)) if preferred else None,
        identity_switches=sum(
            a != b for a, b in zip(preferred, preferred[1:], strict=False)
        ),
        reacquisition_s=reacquisition,
    )
    if env.family in ("listen", "demo"):
        speech = np.flatnonzero(np.abs(env.audio) > 0.025)
        end = speech[-1] / RATE if speech.size else 0.0
        onset = next(
            (
                t
                for t, _, _, pitch, _, phase in env.telemetry
                if phase == "listen" and t >= end and pitch >= 2
            ),
            None,
        )
        stats["ack_after_speech_s"] = onset - end if onset is not None else None


def main():
    from .policy import Policy

    ap = argparse.ArgumentParser()
    ap.add_argument("bakes", type=Path)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument(
        "--modes",
        nargs="+",
        default=["hold", "teacher", "model", "no_audio", "no_vision"],
    )
    ap.add_argument("--episodes", type=int, default=128)
    ap.add_argument("--split", choices=["validation", "test"], default="test")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--family", choices=(*FAMILIES, "demo"))
    ap.add_argument("--procedural", action="store_true")
    ap.add_argument(
        "--latencies", type=Path, help="Warm call timings from body_gym.benchmark"
    )
    ap.add_argument("--delay", type=float, default=0.30)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--record", nargs="*", type=int, default=[0, 3, 5, 6])
    ap.add_argument("--record-mode", default="model")
    args = ap.parse_args()
    args.delays = (
        json.loads(args.latencies.read_text())["seconds"]
        if args.latencies
        else [args.delay]
    )
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    policy = (
        Policy("cuda", args.checkpoint).eval()
        if set(args.modes) - {"teacher", "hold"}
        else None
    )
    for mode in args.modes:
        rows = evaluate(args, mode, policy)

        def mean(seq):
            return float(np.mean(seq))

        report = dict(
            mode=mode,
            split=args.split,
            stride=args.stride,
            delay_s=args.delays,
            procedural=args.procedural,
            episodes=len(rows),
            mean_reward=mean([r["reward"] for r in rows]),
            invalid=sum(r["invalid"] for r in rows),
            by_family={
                f: mean([r["reward"] for r in rows if r["family"] == f])
                for f in (*FAMILIES, "demo")
                if any(r["family"] == f for r in rows)
            },
            rows=rows,
        )
        (args.out / f"{mode}.json").write_text(json.dumps(report, indent=2))
        print(mode, report["mean_reward"], report["invalid"], flush=True)


if __name__ == "__main__":
    main()
