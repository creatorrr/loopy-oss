"""Benchmark the file-fed production IPC worker and sample peak resident memory."""

import argparse
import asyncio
import json
import os
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from loopy.motion.body import Pose
from loopy.motion.body_policy import PolicyWorker, decode_plan, empty_plan
from loopy.motion.generated import rehearsal_check, validate_path
from loopy.motion.motion import Motion
from loopy.motion.pose_goals import ConversationalGoals


async def benchmark(args):
    inputs = []
    for role in ("self", "room"):
        with np.load(args.inputs / f"{role}.npz", allow_pickle=False) as f:
            o = json.loads(str(f["metadata"]))
            o.update({k: f[k] for k in ("rgb", "audio", "own_audio")})
        if args.hud:
            import cv2

            from .hud import add_dashboard

            add_dashboard(o, args.hud, args.room, args.perch)
            o["hud_jpeg"] = cv2.imencode(".jpg", o.pop("hud")[:, :, ::-1])[1].tobytes()
            o["hud_age"] = float(o["hud_age"])
        if args.personality:
            o["system"] = args.personality
        inputs.append(o)
    roles = ["self", "room"]
    if args.holds:
        inputs.extend(
            [
                dict(o, instruction="Hold your head still.", issued=list(o["time"]))
                for o in inputs[:2]
            ]
        )
        roles.extend(["hold-self", "hold-room"])
    for instruction in args.command:
        room = inputs[1]
        inputs.append(
            dict(
                room,
                instruction=instruction,
                issued=list(room["time"]),
                remaining=[0.0],
                plan=empty_plan(9),
            )
        )
        roles.append(instruction)
    metrics_dir = TemporaryDirectory()
    metrics_path = Path(metrics_dir.name) / "worker.json"
    os.environ["LOOPY_GYM_WORKER_PROFILE"] = str(metrics_path)
    if args.personality:
        os.environ["LOOPY_BODY_PERSONALITY"] = args.personality
    worker = PolicyWorker(args.checkpoint)
    samples, rows = [], []
    await worker.start()

    async def sample():
        while True:
            rss = subprocess.run(
                ["ps", "-o", "rss=", "-p", str(worker.process.pid)],
                capture_output=True,
                text=True,
            ).stdout.strip()
            if rss:
                samples.append(int(rss))
            await asyncio.sleep(0.06)

    monitor = asyncio.create_task(sample())
    motion = Motion(enabled=False, track=False, expressiveness=0)
    try:
        for i in range(args.calls + 1):
            start = time.perf_counter()
            action = await worker.predict(inputs[i % len(inputs)])
            worker_seconds = time.perf_counter() - start
            origin = Pose(*inputs[i % len(inputs)]["state"])
            motion.reseed(origin)
            error = None
            motion_delta = None
            try:
                decoded = decode_plan(action, origin, origin, ConversationalGoals)
                if decoded is not None:
                    validate_path(decoded[0], origin, rehearsal_check(motion.reach), {})
                    motion_delta = dict(
                        roll_deg=decoded[0][-1].roll - origin.roll,
                        yaw_deg=decoded[0][-1].yaw - origin.yaw,
                        peak_yaw_deg=max(abs(p.yaw - origin.yaw) for p in decoded[0]),
                        duration_s=(len(decoded[0]) - 1) / 50,
                    )
            except ValueError as exc:
                error = str(exc)
            rows.append(
                dict(
                    role=roles[i % len(roles)],
                    seconds=time.perf_counter() - start,
                    count=action["count"],
                    worker_s=worker_seconds,
                    rejection=error,
                    admitted_delta=motion_delta,
                )
            )
    finally:
        monitor.cancel()
        await asyncio.gather(monitor, return_exceptions=True)
        await worker.close()
    times = [r["seconds"] for r in rows[1:]]
    report = dict(
        p50=float(np.median(times)),
        p95=float(np.percentile(times, 95)),
        peak_rss_mib=max(samples) / 1024,
        rows=rows,
    )
    report["role_timings"] = {}
    for role in roles:
        warm = [r["seconds"] for r in rows[1:] if r["role"] == role]
        if warm:
            report["role_timings"][role] = dict(
                samples=len(warm),
                p50=float(np.median(warm)),
                p95=float(np.percentile(warm, 95)),
            )
    if metrics_path.exists():
        report.update(json.loads(metrics_path.read_bytes()))
    metrics_dir.cleanup()
    args.out.write_text(json.dumps(report, indent=2))
    print(report["p50"], report["p95"], report["peak_rss_mib"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "inputs", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--holds", action="store_true")
    p.add_argument("--personality", help="use this system prompt for worker warm-up and all probes")
    p.add_argument(
        "--command",
        action="append",
        default=[],
        help="include an explicit directed movement trial",
    )
    p.add_argument("--calls", type=int, default=16)
    p.add_argument("--hud", type=Path)
    p.add_argument("--room", default="library")
    p.add_argument("--perch", default="room")
    asyncio.run(benchmark(p.parse_args()))
