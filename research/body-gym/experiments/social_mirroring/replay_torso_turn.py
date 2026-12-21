"""Replay a stationary fixation from the two missed v60 physical greetings."""

import argparse
import json
import math
import random
from dataclasses import astuple, replace
from pathlib import Path
from types import SimpleNamespace

from body_gym.social_gestures import SocialGestures

from loopy.motion.body import Pose
from loopy.motion.body_policy import decode_plan
from loopy.motion.generated import validate_path
from loopy.motion.idle import IdleMotion
from loopy.motion.motion import Motion
from loopy.motion.pose_goals import ConversationalGoals
from loopy.motion.reach import WriterCheck
from loopy.perception.attention import Attention, Candidate, GazeFollower, Observation
from loopy.perception.face_pursuit import FacePursuit
from loopy.perception.puppy_tilt import PuppyTilt


def wave(head, measured, command):
    packet = head.propose(
        "wave", astuple(measured), 8, [0.1, 0.35, 0.2], commanded_state=astuple(command)
    )
    if packet is None:
        return ()
    action = {k: packet[k] for k in ("count", "axes", "target", "seconds")}
    return decode_plan(
        action, measured, command, ConversationalGoals, writer_origin=True
    )[0]


def replay(row, head, pursuit=None, camera=None):
    origin = Pose(**row["command"])
    recorded = row["measured"]
    measured = replace(
        origin,
        **{k: recorded[k] for k in ("roll", "pitch", "yaw", "body")},
        **{k: recorded[k + "_mm"] / 1000 for k in ("x", "y", "z")},
    )
    motion = Motion(initial=origin)
    motion.body_policy = SimpleNamespace(
        can_follow_face=lambda now: True,
        sample=lambda now, hold: hold,
        ears_in_motion=lambda now: False,
        visual_yields=lambda now: False,
        exploration=0.0,
        pending_cue=None,
    )
    motion.attention = Attention(responsive=True, yaw_band=(2.6, 1.1))
    motion.gaze_follower = GazeFollower(responsive=True, max_speed=28)
    if pursuit is not None:
        motion.face_pursuit = FacePursuit(pursuit)
        motion.puppy_tilt = PuppyTilt("mirror")
    idle = motion.idle_motion = IdleMotion(random.Random(60))
    face = Candidate(0.4, 0.4, 0.2, 0.2, 0.95, origin.yaw, origin.pitch, tilt=0.0)

    def observe(tick, bearing):
        person = replace(face, yaw=bearing)
        if camera:
            k = camera["K"]
            x = (
                k[0][2] - k[0][0] * math.tan(math.radians(bearing - motion.pose.yaw))
            ) / camera["width"]
            y = (
                k[1][2]
                + k[1][1] * math.tan(math.radians(face.pitch - motion.pose.pitch))
            ) / camera["height"]
            person = replace(person, x=x - person.width / 2, y=y - person.height / 2)
        motion.observation = Observation(tick, tick / 50, (person,))

    path = []
    for tick in range(500):
        now = tick / 50.0
        if tick % 5 == 0:
            observe(tick, origin.yaw)
        path.append(motion.step(now, 0.02))
        if idle.turns_completed:
            break
    end = path[-1]
    # Retain the measured-command errors from the cue as the simulated torso
    # moves. There is no physical measurement of this counterfactual endpoint.
    after = Pose(
        *(
            m + e - o
            for m, e, o in zip(
                astuple(measured), astuple(end), astuple(origin), strict=True
            )
        )
    )
    gesture = wave(head, after, end)
    validate_path([*path, *gesture], origin, WriterCheck(), {})
    reacquired = None
    if gesture:
        last = tick
        motion.body_policy.can_follow_face = lambda t: False
        for i, command in enumerate(gesture, 1):
            tick = last + i
            if tick % 5 == 0:
                observe(tick, origin.yaw)
            motion.body_policy.sample = lambda t, hold, target=command: target
            motion.step(tick / 50, 0.02)
        motion.body_policy.can_follow_face = lambda t: True
        motion.body_policy.sample = lambda t, hold: hold
        last = tick
        for tick in range(last + 1, last + 151):
            if tick % 5 == 0:
                observe(tick, origin.yaw + 12.0)
            command = motion.step(tick / 50, 0.02)
            if abs(origin.yaw + 12.0 - command.yaw) <= 3.0:
                reacquired = (tick - last) / 50
                break
    return dict(
        cue=row["hand_wave"]["greetings"],
        original_admitted=bool(wave(head, measured, origin)),
        turn_completed=bool(idle.turns_completed),
        time_s=now,
        initial_split_deg=origin.yaw - origin.body,
        final_split_deg=end.yaw - end.body,
        peak_yaw_error_deg=max(abs(p.yaw - origin.yaw) for p in path),
        peak_pitch_error_deg=max(abs(p.pitch - origin.pitch) for p in path),
        final_pitch_error_deg=end.pitch - origin.pitch,
        wave_admitted=bool(gesture),
        reacquire_12deg_shift_within_3deg_s=reacquired,
        roll_span_deg=max((p.roll for p in gesture), default=end.roll)
        - min((p.roll for p in gesture), default=end.roll),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--pursuit",
        type=Path,
        help="Use the deployed pursuit weights and upright eye-line input",
    )
    parser.add_argument(
        "--room",
        type=Path,
        help="Use the baked Reachy camera intrinsics to project the face box",
    )
    args = parser.parse_args()
    head = SocialGestures(args.weights)
    rows = [json.loads(line) for line in args.trace.read_text().splitlines()]
    camera = json.loads(args.room.read_text())["camera"] if args.room else None
    scores = [
        replay(
            next(
                row
                for row in rows
                if (row.get("hand_wave") or {}).get("greetings") == n
            ),
            head,
            args.pursuit,
            camera,
        )
        for n in (2, 3)
    ]
    args.output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))
    if not all(
        s["turn_completed"] and s["wave_admitted"] and not s["original_admitted"]
        for s in scores
    ):
        raise SystemExit("recorded wave recovery did not pass")


if __name__ == "__main__":
    main()
