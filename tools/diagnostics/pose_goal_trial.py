"""Compare ER gesture planners on identical scripted turns in the SDK mockup."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import threading
import time
from dataclasses import asdict, astuple
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from dotenv import dotenv_values
from reachy_mini.daemon.backend.mockup_sim.backend import MockupSimBackend
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

from loopy.contracts.observations import ObservationHub
from loopy.motion.body import BodyState, Pose
from loopy.motion.expression import Offsets
from loopy.motion.generated import GeneratedGestures, GestureWorker, measured_pose
from loopy.motion.motion import Motion
from loopy.motion.outputs import RuntimeOutputs
from loopy.providers.er import Embodied, ErConfig
from loopy.runtime.app import er_transport
from loopy.runtime.runtime import State, Supervisor
from tools.diagnostics.er_experiment import NullAudio, QuietLive

ROOT = Path(__file__).resolve().parents[2]
LOOK = "Loopy, turn just your head to an absolute yaw of 17 degrees and hold it there."
CASES = (
    ("yaw_from_left", Pose(yaw=6), LOOK),
    ("yaw_from_right", Pose(yaw=-8), LOOK),
    ("yaw_from_tilt", Pose(yaw=6, roll=-4, pitch=1, body=3), LOOK),
    ("straighten", Pose(roll=-12, pitch=3, yaw=7), "Loopy, straighten your head and face forward."),
    ("pause", Pose(), "Loopy, nod twice slowly, with a one-second pause between the two nods."),
)
TILTS = tuple(
    (f"tilt_{side}", Pose(), f"Loopy, tilt your head to your {side} and hold it there.")
    for side in ("left", "right")
)


def read_state(sim):
    head = sim.get_present_head_pose()
    angles = Rotation.from_matrix(head[:3, :3]).as_euler("xyz")
    return {"control_mode": sim.get_motor_control_mode().value,
            "head_pose": dict(zip(("roll", "pitch", "yaw", "x", "y", "z"), (*angles, *head[:3, 3]), strict=True)),
            "body_yaw": sim.get_present_body_yaw(), "antennas_position": sim.get_present_antenna_joint_positions()}


def score(case, samples, initial):
    time_s, roll, pitch, yaw, body = np.asarray(samples).T
    final = {"roll": round(roll[-1], 2), "pitch": round(pitch[-1], 2), "yaw": round(yaw[-1], 2)}
    if case.startswith("tilt_"):
        sign = 1 if case == "tilt_right" else -1
        tail = sign * roll[time_s >= time_s[-1] - 1.]
        return dict(final=final, min_requested_roll_last_s=float(tail.min()),
                    passed=bool(time_s[-1] >= 1 and tail.min() >= 6))
    if case.startswith("yaw_"):
        drift = max(max(abs(roll - initial.roll)), max(abs(pitch - initial.pitch)), max(abs(body - initial.body)))
        return dict(final=final, other_axis_drift_deg=round(drift, 2), passed=bool(abs(yaw[-1] - 17) <= .5 and drift <= .5))
    if case == "straighten":
        return dict(final=final, passed=bool(max(map(abs, final.values())) <= .5))
    peaks, _ = find_peaks(pitch, height=3., prominence=3.)
    pause = 0.
    if len(peaks) == 2:
        first, last = peaks
        near_start = abs(pitch[first:last+1] - pitch[0]) <= .5
        indices = np.flatnonzero(near_start)
        runs = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
        pause = max((time_s[first+r[-1]] - time_s[first+r[0]] for r in runs if len(r)), default=0.)
    return dict(final=final, nod_peaks_deg=np.round(pitch[peaks], 2).tolist(), mid_pause_s=round(pause, 2),
                passed=bool(len(peaks) == 2 and .95 <= pause <= 1.4 and abs(pitch[-1]) <= .5))


async def run_case(worker, key, case, initial, words, budget, camera_jpeg=None):
    sim = MockupSimBackend(use_audio=False)
    sim.set_automatic_body_yaw(False)
    thread = threading.Thread(target=sim.run, daemon=True)
    thread.start()
    runtime = Supervisor(QuietLive, initial_epoch=1)
    motion = Motion(initial=initial, track=False)
    outputs = RuntimeOutputs(runtime, NullAudio(), motion)
    hub = ObservationHub()
    er = Embodied(runtime, outputs, hub, motion, er_transport(key), calibration=None,
                  config=ErConfig(mode="on", gestures=True, pose_goals=worker.pose_goals, paid_tier=True,
                                  heartbeat_s=0, daily_budget_usd=budget),
                  budget_path=ROOT / ".loopy-er/budget.json", live_decided=lambda _: True)
    receipts = []
    er.gestures = GeneratedGestures(worker, lambda: read_state(sim), SimpleNamespace(
        motion=motion, outputs=outputs, runtime=runtime),
        lambda _, status, details: receipts.append(dict(state=status, at=time.monotonic(), **details)))
    motion.gesture_listener = er.gestures.writer_event
    motion.expression.behavior_controlled = True
    writer = None
    samples = []
    body_samples = []
    try:
        if not await asyncio.to_thread(sim.ready.wait, 5):
            raise RuntimeError("mockup failed to start")
        runtime.wake()
        await runtime.wait_for(lambda s: s.state == State.ENGAGED)
        motion.body.state = BodyState.AWAKE
        motion.expression.hold_offsets(Offsets(**asdict(initial)), motion.now, keep_gaze=False)
        writer = asyncio.create_task(motion.run(sim))
        sent = None
        settled = None
        tool = None
        calls = []
        frame = camera_jpeg or cv2.imencode(".jpg", np.full((180, 320, 3), 165, np.uint8))[1].tobytes()
        start = time.monotonic()
        while time.monotonic() - start < 55:
            now = time.monotonic()
            if writer.done():
                writer.result()
            er.tick()
            if er.fault:
                raise RuntimeError(er.fault)
            if sent is None and now - start > .5 and er.session and er.session.idle:
                observed = measured_pose(read_state(sim))
                if max(abs(getattr(observed, k) - getattr(initial, k)) for k in ("roll", "pitch", "yaw", "body")) > .5:
                    if now - start > 5:
                        raise RuntimeError(f"mockup starting pose mismatch: {observed}")
                    await asyncio.sleep(.02)
                    continue
                hub.publish_video(frame, captured_at=now)
                er.on_live("user_text", user_utterance="synthetic", utterance="synthetic", at=now, text=words)
                sent = now
            if sent is not None:
                p = measured_pose(read_state(sim))
                samples.append((now-sent, p.roll, p.pitch, p.yaw, p.body))
                if case.startswith("tilt_"):
                    body_samples.append((now-sent, *astuple(p)))
                calls = [e for e in er.trace.events if e["kind"] == "tool_call"]
                if calls:
                    tool = calls[0]["name"]
                terminal = er.gestures.last in ("completed", "expired", "unavailable", "rejected", "interrupted")
                if terminal or (calls and (tool != "perform_gesture" or calls[0]["outcome"] != "queued")):
                    settled = settled or now
                if settled and now - settled >= (2 if tool == "center_pose" or case.startswith("tilt_") else .3):
                    break
            await asyncio.sleep(.02)
        if not samples:
            raise RuntimeError("ER setup or submission timed out")
        result = score(case, samples, initial)
        if case.startswith("tilt_"):
            result.update(instruction=words, start=asdict(observed), models=worker.info,
                          er_model=er.config.model, initial_jpeg_sha256=hashlib.sha256(frame).hexdigest(),
                          measured_fields=("t", *asdict(initial)), measured=body_samples)
        for receipt in receipts:
            receipt["at"] -= sent
        result["passed"] &= bool(er.gestures.last == "completed" or (tool == "center_pose" and er.counts["commanded"]))
        return dict(case=case, arm="pose_goals" if worker.pose_goals else "intent", tool=tool, outcome=calls[0]["outcome"] if calls else "timed_out",
                    reason=calls[0]["reason"] if calls else "", receipts=receipts,
                    goals=next((e["goals"] for e in er.trace.events if e["kind"] == "pose_goals"), None), **result)
    finally:
        if writer:
            writer.cancel()
            await asyncio.gather(writer, return_exceptions=True)
        await er.close()
        await runtime.aclose()
        sim.should_stop.set()
        await asyncio.to_thread(thread.join, 3)


async def run(args):
    camera = args.camera_jpeg.read_bytes() if args.camera_jpeg else None
    if camera is not None and cv2.imdecode(np.frombuffer(camera, np.uint8), cv2.IMREAD_COLOR) is None:
        raise ValueError("Unreadable initial camera image")
    env = dotenv_values(ROOT / ".env")
    key = env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("missing Gemini key in .env")
    for arm in (("pose_goals", "intent") if args.arm == "both" else (args.arm,)):
        worker = GestureWorker(ROOT, pose_goals=arm == "pose_goals")
        try:
            await worker.start()
            for case, initial, words in TILTS if args.tilts else CASES:
                if args.case and args.case != case:
                    continue
                print(json.dumps(await run_case(worker, key, case, initial, words, args.budget_usd, camera)), flush=True)
        finally:
            await worker.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("intent", "pose_goals", "both"), default="both")
    parser.add_argument("--er-paid-tier", action="store_true", required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--case", choices=[case for case, _, _ in CASES])
    group.add_argument("--tilts", action="store_true", help="Run mirrored spoken tilts from level")
    parser.add_argument("--camera-jpeg", type=Path, help="Synthetic initial camera view sent to ER")
    parser.add_argument("--budget-usd", type=float, default=4.)
    asyncio.run(run(parser.parse_args()))
