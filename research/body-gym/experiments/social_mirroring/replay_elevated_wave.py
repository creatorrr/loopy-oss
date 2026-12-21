"""Replay frozen camera cues, motor ownership and moving gaze in the SDK linkage gym."""

import argparse
import json
import subprocess
from dataclasses import asdict, astuple
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from body_gym.actions import empty_action
from body_gym.controller import Writer
from body_gym.conversation_contract import IDLE
from body_gym.social_gestures import SocialGestures
from paired_motor_rows import KnownStyles

from loopy.motion.body import Pose
from loopy.motion.body_policy import BodyPolicy, decode_plan
from loopy.motion.pose_goals import ConversationalGoals
from loopy.perception.attention import Attention, Candidate, GazeFollower, Observation
from loopy.perception.loopy_model import draw_loopy
from loopy.runtime.runtime import Scope


def run(head, bank, camera, points, clock, cues, case):
    w = Writer(
        asdict(Pose(z=-0.003, right=-12, left=12)), goal_type=ConversationalGoals
    )
    for n in range(30):
        w.step(n / 50)
    motion = w.motion
    motion.tracking = motion.expression.tracking = True
    motion.attention = Attention(yaw_band=(2.6, 1.1), responsive=True)
    motion.gaze_follower = GazeFollower(responsive=True, max_speed=28)
    now = 1.0
    host = SimpleNamespace(
        clock=lambda: now,
        outputs=SimpleNamespace(motion_ready=True),
        runtime=SimpleNamespace(is_current=lambda scope: True),
        motion=motion,
    )
    body = BodyPolicy(
        host, SimpleNamespace(uses_conversation=True), lambda: w.measured, camera_fps=4
    )
    body.scope = Scope(1, 0)
    motion.body_policy = body
    policy = SimpleNamespace(style_bank=bank)
    dispatch = {2 * ((cue + 1) // 2): cue for cue in cues}
    first = cues[0]
    events, trace, following = [], [], []
    last = -1
    fx, fy = camera[0][0], camera[1][1]
    for n in range(round(len(points) * 50 / 8)):
        now = 1 + n / 50
        tick = n * 8 // 50
        if tick != last:
            last = tick
            if tick % 2 == 0 and clock[tick]["source_index"] is not None:
                body.frames.append((now, None, None))
            x, y, conf = points[tick, 0]
            yaw, pitch = np.degrees(
                np.arctan([(0.5 - x) * 640 / fx, (y - 0.5) * 360 / fy])
            )
            if case == "move":
                yaw += 12 * np.clip((tick - first - 2) / 8, 0, 1)
            if case == "exit" and first + 4 <= tick < first + 24:
                conf = 0.0
            candidates = ()
            if conf > 0.55:
                xx = 0.5 - fx / 640 * np.tan(np.deg2rad(yaw - w.measured.yaw))
                yy = 0.5 + fy / 360 * np.tan(np.deg2rad(pitch - w.measured.pitch))
                if 0 <= xx <= 1 and 0 <= yy <= 1:
                    candidates = (
                        Candidate(
                            xx - 0.05,
                            yy - 0.05,
                            0.10,
                            0.10,
                            float(conf),
                            yaw,
                            pitch,
                            0.0,
                        ),
                    )
            motion.observation = Observation(
                tick, now, candidates, motion.pose.yaw, w.measured.yaw
            )
            if case == "interrupt" and tick == first + 4:
                body.clear_plan()
                body.hold_until = now + 1.0
            if tick in dispatch:
                cue = dispatch[tick]
                remaining = max(0, body.started + (len(body.samples) - 1) / 50 - now)
                obs = dict(
                    system=bank.systems[8],
                    instruction=IDLE,
                    modes=[0.45, 0.85, 0.90],
                    state=list(astuple(w.measured)),
                    wave_command_origin=list(astuple(motion.pose)),
                    remaining=[remaining],
                    hand_wave_stamp=1 + cue / 8,
                )
                if case in ("hold", "verbal"):
                    obs.update(
                        system2_directed=True,
                        system2_first_observation=True,
                        instruction="Hold your head still."
                        if case == "hold"
                        else "Wave back.",
                    )
                if case == "hold":
                    body.hold_until = now + 2
                wire = (
                    head.replace(policy, obs, empty_action(9))
                    if head
                    else empty_action(9)
                )
                e = dict(tick=cue, dispatch=n, admitted=bool(wire["count"]), stop=n)
                events.append(e)
                if wire["count"]:
                    action = {
                        k: wire[k] for k in ("count", "axes", "target", "seconds")
                    }
                    body.samples, body.plan = decode_plan(
                        action,
                        w.measured,
                        motion.pose,
                        ConversationalGoals,
                        writer_origin=True,
                    )
                    body.started = now
                    e["stop"] = n + len(body.samples) - 1
                    e["origin"] = list(astuple(w.measured))
        trace.append(w.step(now))
        following.append(body.can_follow_face(now) and motion.gaze_follower.active)
    return events, np.stack(trace), np.asarray(following)


def summarize(events, trace, following, baseline):
    for event in events:
        if not event["admitted"]:
            continue
        tick, start, stop = (event[k] for k in ("tick", "dispatch", "stop"))
        motion = trace[start : stop + 1, :2] - event["origin"][:2]
        seen = np.flatnonzero((abs(motion[:, 0]) >= 3) & (abs(motion[:, 1]) >= 1))
        event["visible_s"] = (
            float((start + seen[0]) / 50 - tick / 8) if len(seen) else None
        )
        event["roll_span"] = float(np.ptp(motion[:, 0]))
        event["pitch_span"] = float(np.ptp(motion[:, 1]))
        resumed = np.flatnonzero(following[stop : stop + 201])
        if len(resumed):
            n = stop + resumed[0]
            event["resumed_s"] = float(n / 50 - tick / 8)
            window = slice(n + 25, n + 38)
            error = abs(trace[window, 1:3] - baseline[window, 1:3])
            if len(error):
                event["gaze_error_deg"] = float(error.max())
    return events


def comparison_video(path, base, trained, tick):
    first = max(0, int(tick / 8 * 50) - 30)
    last = min(len(base), first + 175)
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "640x292",
        "-r",
        "25",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for n in range(first, last, 2):
            canvas = np.full((292, 640, 3), (42, 40, 39), np.uint8)
            for col, (title, seq) in enumerate((("v53", base), ("v60", trained))):
                pane = np.ascontiguousarray(canvas[34:, col * 320 : (col + 1) * 320])
                draw_loopy(pane, seq[n], azimuth_deg=12)
                canvas[34:, col * 320 : (col + 1) * 320] = pane
                cv2.putText(
                    canvas,
                    title,
                    (col * 320 + 15, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (238, 238, 238),
                    1,
                    cv2.LINE_AA,
                )
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg did not finish encoding the comparison")


def main(args):
    lib, out = args.library, args.output
    bank = KnownStyles(
        json.loads(
            (
                lib / "loopy-performance-v4/checkpoint-semantic/style-language.json"
            ).read_text()
        )
    )
    camera = json.loads(
        (lib / "loopy-room-expansion-v54/bakes/apartment-dining/room.json").read_text()
    )["camera"]["K"]
    old = lib / "loopy-wave-timing-v56/desk-1204"
    fresh = lib / "loopy-wave-matched-v59"
    scores = json.loads((fresh / "wave-motor-audit/version-scores.json").read_text())[
        "v57"
    ]
    models = {
        "v53": args.baseline,
        "synthetic": out / "synthetic.npz",
        "greeting": out / "greeting.npz",
    }
    chosen = json.loads((out / "selection.json").read_text())["selected"]
    result = {}
    for key, root, name, cues, case in [
        ("desk1", fresh / "desk", "desk1", scores["fresh1"]["ticks"], "visual"),
        ("desk2", fresh / "desk", "desk2", scores["fresh2"]["ticks"], "visual"),
        ("earlier-desk", old, "acceptance", scores["old"]["ticks"], "visual"),
        *(
            (k, fresh / "desk", "desk1", [137, 139] if k == "repeat" else [137], k)
            for k in ("verbal", "hold", "repeat", "move", "exit", "interrupt")
        ),
    ]:
        with np.load(root / "features" / (name + ".npz")) as data:
            points = data["points"]
        clock = json.loads((root / (name + "-clock.json")).read_text())
        if key not in ("desk1", "desk2", "earlier-desk"):
            points = points[:185]
        _, baseline, _ = run(None, bank, camera, points, clock, cues, case)
        traces = {}
        result[key] = {}
        for label, checkpoint in models.items():
            events, tr, follow = run(
                SocialGestures(checkpoint), bank, camera, points, clock, cues, case
            )
            traces[label] = tr
            result[key][label] = summarize(events, tr, follow, baseline)
            if case == "interrupt":
                onset = int(np.ceil((cues[0] + 4) / 8 * 50))
                result[key][label][0]["movement_during_hold_deg"] = float(
                    np.ptp(tr[onset + 3 : onset + 48, :3], axis=0).max()
                )
        if key == "move":
            comparison_video(
                out / "wave-and-follow.mp4", traces["v53"], traces[chosen], cues[0]
            )
        print(
            key,
            {
                k: [
                    (v["admitted"], v.get("visible_s"), v.get("gaze_error_deg"))
                    for v in rows
                ]
                for k, rows in result[key].items()
            },
            flush=True,
        )
    (out / "closed-loop.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    main(parser.parse_args())
