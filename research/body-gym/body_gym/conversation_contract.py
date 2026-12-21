"""Shared pose order, audio clock and rest instruction for the worker and simulator."""

import numpy as np

from loopy.motion.body import Pose
from loopy.motion.pose_goals import ConversationalGoals

RATE = 16000
PACKET = RATE // 50
AXES = tuple(ConversationalGoals.axes)
FIELD = [
    tuple(Pose.__dataclass_fields__).index(v[0])
    for v in ConversationalGoals.axes.values()
]
FACTOR = np.array([v[2] for v in ConversationalGoals.axes.values()])
IDLE = "Attend to the conversation and the room."


def audible_playback(observation):
    return "own_audio" in observation and np.abs(observation["own_audio"]).max(initial=0) > 0.002


def fresh_directive(observation):
    """Give a current request its first decision even if earlier inference was busy."""
    return bool(observation.get("system2_directed")) and (
        observation.get("system2_first_observation", False)
        or observation["time"][0] - observation["issued"][0] <= 0.8
    )
