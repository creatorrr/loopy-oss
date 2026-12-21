# Augmentation and qualitative ranking, implementation review

Implement a separate, opt-in v2 data pipeline. Terra low proposes paraphrases
and state-specific DSL recipes; the existing frozen generator and chronological
50 Hz replay evaluate them. Retain failed candidates and bounded repair feedback.
Use grouped train/dev/test splits, paired starting poses, and explicit numerical
gesture specifications. Test whether accepted recipes fail when swapped between
the paired states; differing recipe text alone is not state-awareness evidence.

Luna medium compares blinded, timestamped schematic renderings of replayed
trajectories in both orders. Numerical safety and gesture success gate eligibility.
Record ties, abstentions, disagreements, usage and model provenance. Initially use
the judge offline for a separate SFT selection arm and preference audit, not in
the live GRPO loop. Add a versioned numerical gesture reward for GRPO. This keeps
the proposed experiment controlled and avoids uncalibrated online judge rewards.

The user subsequently authorized bounded live API verification using the local
OPENAI_API_KEY. No bulk generation, training, scheduling or publication during
implementation. The user supplied the existing key and selected the models.
Run commands, sample budget, reward weights and the human judge calibration
check are review items before the next experiment.
