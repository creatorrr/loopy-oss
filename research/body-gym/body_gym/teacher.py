"""Demonstrator using only currently visible instance pixels and causal audio."""

import numpy as np

from .controller import empty_action, pack
from .env import expression, nod_target


def demonstration(env, obs):
    if env.stopped or env.phase == "idle":
        return empty_action()
    p = env.writer.measured
    ear, roll = expression(env.affect)
    travel = {"joyful": 0.16, "curious": 0.24, "concerned": 0.36, "calm": 0.48}[
        env.affect
    ]
    if env.valence is not None:
        ear = float(np.clip(ear + 12 * env.valence, -35, 35))
    if env.arousal is not None:
        travel = round((0.56 - 0.40 * env.arousal) * 25) / 25
        roll *= 0.6 + 0.8 * env.arousal
    if env.phase == "express":
        if obs["remaining"][0] > 0.02:
            return empty_action()
        return pack(
            [
                (
                    {
                        "left_antenna_deg": ear,
                        "right_antenna_deg": -ear,
                        "roll_deg": roll,
                    },
                    travel,
                    0.12,
                ),
                (
                    {"roll_deg": roll * 0.55, "height_mm": 2.0 if ear > 0 else -1.0},
                    travel,
                    0.24,
                ),
            ]
        )
    if env.phase == "listen":
        pitch = (
            nod_target(obs["audio"], 2.0)
            * {"joyful": 1.3, "curious": 1.0, "concerned": 0.7, "calm": 0.85}[
                env.affect
            ]
        )
        return pack(
            [({"pitch_deg": pitch, "left_antenna_deg": 0.35 * ear}, 0.12, 0.04)]
        )
    if env.exposed_center is None:
        return pack([({"yaw_deg": p.yaw + np.clip(-p.yaw, -4, 4)}, 0.24, 0.04)])
    x, y = env.exposed_center
    # Project the exposed pixel with the head pose at that exposure.
    yaw = env.exposed_angles[0] - np.rad2deg(
        np.arctan((x - env.scene.K[0, 2]) / env.scene.K[0, 0])
    )
    pitch = env.exposed_angles[1] + np.rad2deg(
        np.arctan((y - env.scene.K[1, 2]) / env.scene.K[1, 1])
    )
    return pack(
        [
            (
                {
                    "yaw_deg": yaw,
                    "pitch_deg": pitch,
                    "body_yaw_deg": yaw * 0.35,
                    "left_antenna_deg": ear * 0.4,
                    "right_antenna_deg": -ear * 0.4,
                },
                travel,
                0.08,
            )
        ]
    )
