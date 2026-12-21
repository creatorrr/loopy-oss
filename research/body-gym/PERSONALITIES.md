# Matched personality demonstrations

This expansion gives the same Reachy Mini eight performance directions. It builds on the conversational gym. Each matched set uses identical room and playback PCM, initial camera image, starting pose, instructions and emotional state. A different personality prompt changes the motion. The controller sees that prompt and its sensors. The short profile ID is a dataset index.

| Personality | Movement pattern | When the head must stay still |
| --- | --- | --- |
| Chirpy astromech | Registers a source in stages, with the torso arriving after the head | The antennas alternate before settling at different angles |
| Curious toddler | Peeks forward and up, overshoots in height, rebounds and settles closer | Both antennas spring outward, relax and perk again |
| Understated goth | Takes time to orient, then settles into a low oblique look | One antenna rises slowly while the other stays low |
| Formal military bearing | Maintains a level head and turns the torso into alignment | The antennas rise and settle together |
| Irritated California teenager | Pauses, rolls the head to one side and shifts sideways | One antenna flicks late |
| Sulking brat | Retracts and lowers the head, keeping a sideways watch | Both antennas drop, then one partly releases |
| Innocent storybook princess | Lifts smoothly into an inclined look and opens the antennas | The antennas open gradually and soften together |
| Easygoing good guy | Leans toward the speaker and settles into a steady gaze | One relaxed perk follows the other |

The eight profiles share 48 source situations and four interaction variants, giving 1,536 episodes. Another 192 hold the scene and speaker role fixed while crossing low/high valence and low/high arousal with each personality, with the head free or held. The training, validation and test sets have 1,216, 256 and 256 episodes. Source groups and their original room and voice splits stay together. Both corpora can be used for a total of 2,496 conversational episodes.

The profiles shape transition timing, antenna phase, posture, head–torso coordination and how frequently Loopy explores. Every trajectory still goes through the motion and kinematic checks. The teacher preserves deliberate System 2 requests. A head hold also holds the torso and all translations. The per-attempt receipt records successful fallback to a simpler base motion.

The personality audit checks paired inputs, head holds, affect contrasts and how easily a nearest-centroid classifier can recover the style from 1 Hz simulated pose measurements. It fits the classifier in training rooms and scores it in the held-out library. For head-held episodes it only receives the two measured antenna angles. Human recognition is a separate question, for which the eight-panel video presents the same cues at the same times.

The release has 236,704 decisions with 7,651 new plans. Seven additional gesture attempts exceeded the clearance envelope in every candidate path. They carry a blocked receipt and a continue label. All 480 head holds had zero measured angular drift after settling. The free-head probe identified 163/176 performances (92.6%), and the antenna-only probe identified 28/56 (50.0%). Chance accuracy is 12.5%. Each of the 96 matched valence comparisons and 96 matched arousal comparisons changed the measured response.

## Use the expansion

Extract the personality archive separately from the first conversational archive. The archive includes its own room bakes, voice bank, original motion prototypes and design index. For example, `007-2-goth-v-high-a-low` selects a positive-valence, low-arousal conversation in the library, with the goth performance direction and a head hold.

```python
import gymnasium as gym

env = gym.make("body_gym:LoopyConversation-v0", corpus="expansion/corpus",
               voices="expansion/voices", bakes="expansion/bakes", split="test")
obs, _ = env.reset(options={"episode": "007-2-goth-v-high-a-low"})
```

```bash
python -m body_gym.build_personas bakes voices candidates personalities --workers 12
python -m body_gym.audit_personas personalities personality-audit.json
python -m body_gym.persona_reel personalities eight-personalities.mp4
python -m body_gym.pack_personas personalities bakes voices candidates personality-audit.json personalities.tar.zst
```

To train on both conversational corpora, pass the new root with `--extra-episodes` and use a fresh feature cache. The corrected E4B checkpoint from the first experiment predates this expansion.

```bash
python -m body_gym.train_conversation original/corpus "$LEGACY_EPISODES" "$CHECKPOINT" \
    expanded-features expanded-checkpoint --extra-episodes expansion/corpus --bakes expansion/bakes
python -m body_gym.evaluate_conversation expansion/corpus expansion/bakes expansion/voices \
    expansion/candidates persona-test --checkpoint expanded-checkpoint --profiles goth toddler
```

## Reward signals supported by the simulator

The active gym reward compares the simulated pose with the reference trajectory and charges a penalty for a rejected proposal. The following are candidate objectives. The 50 Hz measured trace supplies motor timing while the event log supplies cue timing and role. Keep the teacher's event log private to the judge.

| Objective | Measurement | When to award it |
| --- | --- | --- |
| Own speech and instructions | Detect a pitch excursion and return for a nod, opposite yaw lobes and return for a shake, or a backward translation for uncertainty. Score onset, apex and completion once per cue. | Condition on the audible speaker, whether the word is quoted, the active System 2 request and its scope. Charge a missed cue or a false gesture in a matched negative clip. |
| Reaction time | Measure from the first available acoustic or visual cue to sustained motion on any allowed axis, then to settling. | Use an acceptable interval for each cue, personality and arousal level. A startle and a reluctant acknowledgement have different timing. Speech alignment needs audible timestamps and an annotated word or prosodic beat for fine synchrony. |
| Gaze and posture | Use the calibrated camera's optical ray for gaze azimuth and elevation, head translation in mm for height, and angular error to the visible speaker. Record median, range and dwell over a bout. | Fit quiet posture bands by personality and affect. While attending to a speaker, score target error and allow an expressive deviation with a return. Average angles using the ray to avoid yaw wrapping. |
| Motor phrasing | Record head angular-speed percentiles, time to peak, overshoot and settling, plus antenna asymmetry, relative onset and head-to-torso delay. | Compare with the conditional teacher range after satisfying the task. Give a held head full credit while scoring the antenna phrase independently. |
| Curiosity and habituation | Measure new heading coverage and dwell, time to reorient to a speaker, and magnitude of the response to a repeated noise. | Weight coverage by exploration strength and decay credit as a sector becomes familiar. Match repeated responses from the same source, level and interval. |
| Expressive variety | Across repeated, successful bouts, compare distributions of amplitude, tempo, lateral preference, antenna lead and quiet duration. | Match distributions within the same cue, personality and state. Evaluate short clips with a blinded human preference or recognition test before using a learned style judge. |

Keep safety admission and explicit holds ahead of style. A useful first scalar reward gives each eligible cue a bounded task score, penalizes false positives on quiet, quoted and other-speaker controls, then adds a smaller bounded timing/style term on successful bouts. Report each component separately. Fit bands on training rooms and use partially pooled estimates where a personality/state cell has few examples. Compare the teacher, a still policy, a volume follower, a time-shifted correct gesture and a noisy policy before optimizing the score. A single scripted cue per personality and affect cell cannot identify a natural distribution or a human-preferred response.

Track audio availability, audible onset, policy decision, first measured movement and settling on separate clocks. A held-out fixed-latency simulator can otherwise make a sub-250 ms response appear attainable for a policy that takes about 307 ms per warm inference on the Mac. Apply a bounded progress term for moving closer to an active target if an earlier training signal is needed. Combining outcome and motion imitation has precedent in [DeepMimic](https://arxiv.org/abs/1804.02717).

The calibration command computes observed response latency, head speed, mean head elevation above the pre-cue baseline, calibrated optical gaze elevation, peak roll and antenna asymmetry. It defaults to training rooms and the first shared room utterance in each episode. Its 2.5-second measurement window and four-tick onset test are explicit measurement choices.

For this cue the median onset in training rooms was 440 ms for the astromech, 520 ms for formal military bearing, 600 ms for the toddler and 1,040 ms for the goth. These are authored performance timings. The full calibration includes within-profile ranges and counterfactual changes from independently varying arousal and valence.

```bash
python -m body_gym.reward_calibration expansion/corpus expansion/bakes reward-calibration.json
```
