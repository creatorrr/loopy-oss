"""Sample low-priority idle motion and authored holds from the simulator's single writer."""

import argparse
import json
from dataclasses import asdict, astuple
from pathlib import Path
from types import SimpleNamespace

from body_gym.controller import Writer
from damping import controller

from loopy.motion.body import Pose
from loopy.motion.pose_goals import ConversationalGoals
from loopy.perception.attention import Observation


def episode(seed, yaw, strength):
    initial = Pose(
        yaw=yaw,
        body=yaw / 2 + (-1) ** seed * 12.0,
        pitch=-2.0,
        z=0.006,
        right=-14.0,
        left=22.0,
    )
    writer = Writer(asdict(initial), goal_type=ConversationalGoals)
    for tick in range(40):
        writer.step(tick / 50)
    m = writer.motion
    m.tracking = m.expression.tracking = True
    m.idle_motion = controller("faster", seed)
    free, hold = True, m.pose
    m.body_policy = SimpleNamespace(
        can_follow_face=lambda now: free,
        sample=lambda now, pose: pose if free else hold,
        ears_in_motion=lambda now: False,
        visual_yields=lambda now: False,
        exploration=strength,
        pending_cue=None,
    )
    steps = []
    for tick in range(1100):
        if tick == 600:
            hold = m.pose
        free = not 600 <= tick < 700
        if tick % 5 == 0:
            m.observation = Observation(
                tick // 5, 1 + tick / 50, (), m.pose.yaw, writer.measured.yaw
            )
        writer.step(1 + tick / 50)
        if tick % 5 == 0:
            steps.append(
                dict(
                    t_s=tick / 50,
                    allowed=free,
                    command=asdict(m.pose),
                    measured=list(astuple(writer.measured)),
                    idle=m.idle_motion.status(),
                )
            )
    return initial, steps


def run(root):
    with (root / "idle-rollouts.jsonl").open("w") as stream:
        for seed in range(4):
            for yaw in (-22.0, 0.0, 22.0):
                for strength in (0.0, 0.75):
                    initial, steps = episode(seed, yaw, strength)
                    stream.write(
                        json.dumps(
                            dict(
                                seed=seed,
                                split="test" if seed == 3 else "train",
                                initial=asdict(initial),
                                exploration_strength=strength,
                                simulated=True,
                                steps=steps,
                            )
                        )
                        + "\n"
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
