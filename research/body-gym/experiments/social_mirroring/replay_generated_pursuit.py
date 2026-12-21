"""Replay bearings read from fixed synthetic views through the SDK kinematic writer."""

import argparse
import json
from dataclasses import asdict, astuple
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
from body_gym.controller import Writer

from loopy.motion.body import Pose
from loopy.perception.attention import (
    Attention,
    Candidate,
    FaceYawFeedback,
    GazeFollower,
    Observation,
)
from loopy.perception.face_movement import FaceMovement
from loopy.perception.face_pursuit import FacePursuit
from loopy.perception.puppy_tilt import PuppyTilt


def replay(tracks, side, interrupt, weight, intrinsics, prefix):
    start = Pose(z=0.006, right=-12, left=12)
    w = Writer(asdict(start))
    for k in range(40):
        w.step(k / 50)
    m = w.motion
    m.tracking = m.expression.tracking = True
    m.attention = Attention(yaw_band=(2.6, 1.1), responsive=True)
    m.face_yaw_feedback = FaceYawFeedback()
    m.gaze_follower = GazeFollower(responsive=True, max_speed=28)
    if weight:
        m.face_pursuit = FacePursuit(weight)
    m.face_movement = FaceMovement(mirror_distance=True)
    m.puppy_tilt = PuppyTilt("mirror")
    free, held = True, start
    m.body_policy = SimpleNamespace(
        can_follow_face=lambda now: free,
        sample=lambda now, pose: pose if free else held,
        ears_in_motion=lambda now: False,
        decision_requested=Event(),
        visual_yields=lambda now: False,
        pending_cue=None,
        exploration=0.0,
    )
    fx, fy = intrinsics[0][0], intrinsics[1][1]
    rows = []
    for tick, r in enumerate(prefix + tracks, start=-len(prefix)):
        state = w.measured
        if interrupt and tick == 9:
            held = m.pose
        free = not (interrupt and 9 <= tick < 21)
        now = 10 + round(tick * 50 / 8) / 50
        cand, bearing = (), None
        if r["face"] is not None:
            x, y, roll, width = r["face"]
            # The fixed generated view supplies a world bearing. Reproject it into
            # the virtual moving head. Only the bearing/box is reprojected here.
            yaw, pitch = np.degrees(
                np.arctan([side * (0.5 - x) * 640 / fx, (y - 0.5) * 360 / fy])
            )
            xx = 0.5 - fx / 640 * np.tan(np.deg2rad(yaw - state.yaw))
            yy = 0.5 + fy / 360 * np.tan(np.deg2rad(pitch - state.pitch))
            bearing = [yaw, pitch]
            if 0 <= xx <= 1 and 0 <= yy <= 1:
                cand = (
                    Candidate(
                        xx - width / 2,
                        yy - width * 640 / 720,
                        width,
                        width * 640 / 360,
                        0.9,
                        yaw,
                        pitch,
                        side * roll - state.roll,
                    ),
                )
        m.observation = Observation(
            tick + len(prefix), now, cand, m.pose.yaw, state.yaw
        )
        stop = round((tick + 1) * 50 / 8)
        begin = round(tick * 50 / 8)
        for micro in range(begin, stop):
            w.step(10 + micro / 50)
        if tick < 0:
            continue
        rows.append(
            dict(
                tick=tick,
                state=list(astuple(state)),
                target=list(astuple(m.pose)),
                measured=list(astuple(w.measured)),
                duration_s=(stop - begin) / 50,
                bearing_deg=bearing,
                face_in_sim_view=bool(cand),
                allowed=free,
                pursuit_active=bool(m.gaze_follower.active),
                tilt_phase=m.puppy_tilt.phase,
                tilt_status=m.puppy_tilt.status(),
                distance_state=m.face_movement.distance,
            )
        )
    return rows


def run(root, library):
    weight = library / "loopy-face-distill-quant-v53/receipt/pursuit/dagger-all.npz"
    intrinsics = json.loads(
        (
            library / "loopy-room-expansion-v54/bakes/apartment-dining/room.json"
        ).read_text()
    )["camera"]["K"]
    report = []
    with (root / "pursuit-rollouts.jsonl").open("w") as stream:
        for actor in "abcd":
            for clip in ("pursuit", "tilt"):
                tracks = json.loads(
                    (root / "review" / f"{actor}-{clip}.json").read_text()
                )
                for side in (-1, 1):
                    for hold in (False, True):
                        for policy in ("teacher", "v53"):
                            history = json.loads(
                                (root / "review" / f"{actor}-hold.json").read_text()
                            )[:8]
                            for prefix in [[], history] if clip == "tilt" else [[]]:
                                rows = replay(
                                    tracks,
                                    side,
                                    hold,
                                    weight if policy == "v53" else None,
                                    intrinsics,
                                    prefix,
                                )
                                tag = dict(
                                    actor=actor,
                                    split="test" if actor == "d" else "train",
                                    clip=clip,
                                    video=f"videos/{actor}/{clip}.mp4",
                                    horizontal_flip=side < 0,
                                    hold=hold,
                                    policy=policy,
                                    neutral_history_ticks=len(prefix),
                                )
                                stream.write(json.dumps(dict(**tag, steps=rows)) + "\n")
                                active = [
                                    r
                                    for r in rows
                                    if r["face_in_sim_view"] and r["allowed"]
                                ]
                                errors = [
                                    abs(r["bearing_deg"][0] - r["measured"][2])
                                    for r in active
                                ]
                                resumed = next(
                                    (
                                        r["tick"]
                                        for r in rows[21:]
                                        if r["pursuit_active"]
                                    ),
                                    None,
                                )
                                report.append(
                                    dict(
                                        **tag,
                                        median_visible_yaw_error_deg=float(
                                            np.median(errors)
                                        ),
                                        active_during_hold=sum(
                                            r["pursuit_active"] and not r["allowed"]
                                            for r in rows
                                        ),
                                        first_active_tick_after_release=resumed
                                        if hold
                                        else None,
                                        peak_measured_roll_deg=max(
                                            abs(r["measured"][0]) for r in rows
                                        ),
                                        peak_measured_forward_mm=1000
                                        * max(r["measured"][6] for r in rows),
                                    )
                                )
    (root / "pursuit-metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("library", type=Path)
    a = p.parse_args()
    run(a.root, a.library)
