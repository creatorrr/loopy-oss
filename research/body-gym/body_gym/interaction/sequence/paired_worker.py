"""Isolated stdin worker with the two-view readout. Never imported by the live app."""

from unittest.mock import patch


def main():
    # The worker first installs SDK package paths after its own Torch environment.
    from body_gym import live_worker, playback_words, speech_motor
    from body_gym.celebration_performance import CelebrationPerformance
    from body_gym.interaction.sequence.correction import reconsider
    from body_gym.interaction.sequence.gate import Gate

    original = playback_words.PlaybackWords.action
    existing = CelebrationPerformance.speech_action

    def speech_action(performance, policy, obs, predict):
        head = getattr(getattr(policy, "speech_motor", None), "commit", None)
        if isinstance(head, Gate):
            head.interpretation = None
            if head.focus:
                head.tokenizer = policy.processor.tokenizer
        action = existing(performance, policy, obs, predict)
        action = reconsider(action, policy, obs, playback_words.PlaybackWords.mark)
        style = getattr(head, "interpretation", None)
        if (
            style
            and action
            and action.get("playback_gesture")
            in ("delivery-delight", "delivery-pleased")
        ):
            return dict(action, sequence_style=style)
        return action

    def read(words, policy, obs):
        action = original(words, policy, obs)
        if obs.get("sequence_pickup"):
            from body_gym.interaction.sequence.pickup import proposal

            return proposal(words, policy, obs, action)
        if obs.get("sequence_late_read") and action is not None and not action["count"]:
            # Only this experiment can request the extra read. Preserve the
            # standard request, acoustic overlap and gesture ownership checks.
            motor = getattr(policy, "speech_motor", None)
            overlap = getattr(policy.style_bank, "speaker_overlap", None)
            if motor is not None and (overlap is None or not overlap.present(obs)):
                proposal = motor.propose(policy, obs)
                if proposal is not None:
                    plan, gesture = proposal
                    return words.mark(plan, obs["playback_turn"], obs, gesture)
        return action

    with (
        patch.object(speech_motor, "CommitReadout", Gate),
        patch.object(CelebrationPerformance, "speech_action", speech_action),
        patch.object(playback_words.PlaybackWords, "action", read),
    ):
        live_worker.main()


if __name__ == "__main__":
    main()
