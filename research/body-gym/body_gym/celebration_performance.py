"""Supervised dip-and-rise phrase for the conversational simulator."""

from dataclasses import astuple

import numpy as np

from loopy.motion.body import Pose
from loopy.motion.body_policy import decode_plan
from loopy.motion.generated import rehearsal_check, validate_path
from loopy.motion.pose_goals import ConversationalGoals

from .actions import empty_action
from .conversation_corpus import verify
from .style_bank import origin
from .waypoint_timing import rehearses, retime


class CelebrationPerformance:
    """Predict the next burst from the pose reached at its boundary."""

    waypoint_counts = (3, 3, 2)

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as checkpoint:
            self.weights = checkpoint["weights"]
        if self.weights.shape != (3, 31, 40) or not np.isfinite(self.weights).all():
            raise ValueError("invalid celebration performance weights")

    def candidates(self, measured, phase, style, arousal):
        if phase not in range(3) or style not in range(10) or not 0 <= arousal <= 1:
            raise ValueError("unsupported celebration phase, style or arousal")
        pose = origin(astuple(measured))
        side = 1 if style % 2 == 0 else -1
        features = np.r_[1.0, arousal, side, arousal * side, pose, pose * side, pose * arousal]
        prediction = np.einsum("i,ij->j", features, self.weights[phase]).reshape(4, 10)
        count = self.waypoint_counts[phase]
        for scale in (1.0, 0.84, 0.68, 0.52, 0.38):
            action = empty_action(9)
            action["count"] = count
            action["axes"][:count] = 1
            action["target"][:count] = np.clip(
                pose + scale * (prediction[:count, :9] - pose), -1.0, 1.0
            )
            action["seconds"][:count, 0] = np.clip(
                np.rint(25 * prediction[:count, 9]) / 25, 0.16, 0.80
            )
            action = retime(action, measured, 1.0)
            if action is not None:
                yield action

    def action(self, env, tick, phase, style, arousal):
        """Return a rehearsed burst at a free decision boundary in the gym."""
        writer = env.writer
        if writer.remaining:
            return empty_action(9)
        for action in self.candidates(writer.measured, phase, style, arousal):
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

    def speech_action(self, policy, observation, predict):
        """Advance only a marked, admitted celebration. The live writer rechecks each proposal."""
        phase = observation.get("celebration_phase")
        if phase is None:
            original = predict(policy, [observation])[0]
            if (
                original.get("playback_gesture") != "delivery-delight"
                or not original.get("playback_turn")
                or "playback_phrase" not in original
            ):
                return original
            phase = 0
        else:
            bank = policy.style_bank
            bearing = observation.get("sound_direction", ())
            overlap = getattr(bank, "speaker_overlap", None)
            speaker = len(bearing) >= 2 and all(bearing[:2]) and bank.listening is not None
            if speaker and overlap is not None and observation.get("playback_turn"):
                speaker = overlap.present(observation)
            if speaker:
                from .speaker_attention import attend

                # Rehearse the speaker turn as an immediate replacement of this burst.
                attention = attend(bank, dict(observation, remaining=[0.0]))
                if attention is not None:
                    return dict(attention, celebration_yield=True)
            if bank.room_sound is not None:
                cue = bank.room_sound.cue(observation["audio"])
                if cue is not None:
                    from .room_sound import reaction

                    return dict(reaction(bank, observation, cue, False), celebration_yield=True)
            if observation["remaining"][0] > 0 or phase == len(self.waypoint_counts):
                return empty_action(9)

        language = policy.style_bank.language
        text = language.resolve(policy, [observation["system"]])[0]
        style = next(i for i, choice in enumerate(language.choices) if choice["system"] == text)
        state = observation["state"]
        for action in self.candidates(Pose(*state), phase, style, observation["modes"][1]):
            if rehearses(action, state):
                if phase == 0:
                    for key in ("playback_turn", "playback_phrase", "playback_gesture"):
                        action[key] = original[key]
                action["celebration_phase"] = phase
                return action
        return original if phase == 0 else dict(empty_action(9), celebration_yield=True)
