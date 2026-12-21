"""Replay a supervised listening performance at the current conversational gym pose."""

from dataclasses import astuple

import numpy as np

from loopy.motion.body_policy import decode_plan
from loopy.motion.generated import rehearsal_check, validate_path
from loopy.motion.pose_goals import ConversationalGoals

from .actions import empty_action
from .conversation_corpus import verify
from .style_bank import origin
from .waypoint_timing import retime


class ListeningPerformance:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.styles = data["styles"].tolist()
            self.weights = data["weights"]
            self.masks = data["masks"].astype(bool)
        dimensions = 2 * len(self.styles) + 18 + 9 * len(self.styles)
        if self.weights.shape != (2, dimensions, 40) or self.masks.shape != (2, 4, 9):
            raise ValueError("invalid listening performance dimensions")
        if (
            len(set(self.styles)) != len(self.styles)
            or not np.isfinite(self.weights).all()
        ):
            raise ValueError("invalid listening performance weights or styles")

    def action(self, env, tick, style, arousal):
        """Try the original posture first and the fitted recovery posture if needed."""
        if style not in self.styles or not 0 <= arousal <= 1:
            raise ValueError("unsupported listening style or arousal")
        writer = env.writer
        pose = origin(astuple(writer.measured))
        actor = np.eye(len(self.styles))[self.styles.index(style)]
        features = np.concatenate(
            [
                actor,
                actor * arousal,
                pose,
                pose * arousal,
                np.outer(actor, pose).ravel(),
            ]
        )
        for weights, mask in zip(self.weights, self.masks, strict=True):
            prediction = (features @ weights).reshape(4, 10)
            action = empty_action(9)
            action["count"] = 4
            action["axes"][:] = mask
            action["target"][:] = np.clip(pose + prediction[:, :9], -1, 1) * mask
            action["seconds"][:, 0] = np.clip(
                np.rint(prediction[:, 9] * 25) / 25, 0.16, 0.76
            )
            action = retime(action, writer.measured, 1.0)
            if action is None:
                continue
            try:
                path, _ = decode_plan(
                    action, writer.measured, writer.motion.pose, ConversationalGoals
                )
                validate_path(
                    path, writer.motion.pose, rehearsal_check(writer.motion.reach), {}
                )
                return verify(env, action, tick)
            except ValueError:
                continue
        return empty_action(9)
