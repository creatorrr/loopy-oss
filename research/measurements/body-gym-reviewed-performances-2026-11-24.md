# Learning Loopy’s body movements from the silent review

We used the measured movements behind three clips the operator had described as sad, curious or confused, and excited or celebrating. Only the good-guy personality had a human reading. The experiment tests transfer from those three examples to other personalities, speech, arousal levels and starting poses. Curiosity and confusion remain ambiguous in the original feedback. [Human review and source clips](body-gym-readable-emotions-2026-11-23.md) · [Previous movement-shape trial](body-gym-motion-shapes-2026-11-24.md)

## What we trained

We trimmed the still lead-in and fit four smooth movement segments to each recorded performance. The fit used head roll, pitch, forward travel, elevation and the two antenna angles. Training blended the reviewed trajectory with recordings of the same emotion from the other demonstrated personalities. We varied the strength, side-to-side accents, timing, valence and starting pose, including poses left by an earlier expression. Every training action went through the existing simulator path and linkage checks. Of 3,690 proposed training actions, 3,406 passed. The validation and held-out demonstration sets admitted 714/720 and 810/900 respectively.

Three supervised waypoint regressions condition on personality, arousal, valence and measured pose. The training target is a checked action and its segment durations. The Gemma 4 E4B speech and personality adapters retain the v11 weights. One experimental checkpoint uses the regressions for early own-speech gestures. A second also uses the verified demonstrations when the existing policy selects a later performance or receives a streamed emotional state. This training used trajectories. The audiovisual judge evaluated completed simulator replays.

## Speech in the Mac simulator

We recorded 32 replies from Gemini Live across four new topics and voices. GPT-5.4 labeled what Loopy actually said. The three checkpoints received identical audio, transcript delivery times, camera frames and starting poses. The simulated body updated at 50 Hz. The end-to-end test used the production Mac worker. Counts below refer to the pre-existing criteria for the measured trajectory.

| Motion objective | v11 | First gesture updated | First and later gestures updated |
| --- | ---: | ---: | ---: |
| Delight | 8/8 | 8/8 | 8/8 |
| Curiosity | 6/8 | 7/8 | 7/8 |
| Disappointment | 7/8 | 7/8 | 8/8 |
| Yes, no and quiet controls | 7/8 | 7/8 | 7/8 |
| Total | 28/32 | 29/32 | 30/32 |

All three performed the expected emotional gesture before speech ended on the same 23/24 emotional replies. The three-class trajectory comparison described below matched the intended reference on those 23 in every condition. An independent waveform recognizer aligned both ends of the transcript evidence on 22/24 emotional replies. Of those, 21 had the matching gesture. Visible motion on all 21 started within the evaluation window from 650 ms before the first evidence word ended to 1.6 s after the last ended. This can be a broad window for a long question. The 95th percentile Mac decision time across 613 calls with playback words was 70.5 ms for v11, 75.3 ms for the first-gesture update and 72.1 ms for the full update. These are file-fed worker and admission timings.

The first-gesture update changed 13/32 measured trajectories. The later update changed another 12 relative to the first-gesture checkpoint. V11 and the full update differed on 23/32 and had identical gesture admissions and ticks on 31/32. All three recorded zero native rejections.

## What the videos showed

Gemini Flash saw two performances accompanying one audio track and rated each pair twice with the positions reversed. On the 32 replies, it preferred v11 ten times and the full update five times. Ten tied, five depended on position and two were unrated. Among six identical-motion controls, four tied, one depended on position and one was unrated.

Within the eight curious replies the full update won three, v11 won zero, two tied and three depended on position. For delight v11 won four and the update won one. For disappointment v11 won six and the update won one. The measured default-personality performance helps explain the split. Across the eight correctly admitted sad gestures the median antenna excursion fell from 49.0° to 36.8° and the median maximum pitch displacement from 12.3° to 7.4°. Median antenna excursion for delight fell from 31.2° to 23.4°. Across seven correctly admitted curious gestures the median maximum roll displacement grew from 10.1° to 10.6°.

On twelve individual silent excerpts, the same judge identified the intended feeling on 9/12 for v11 and 6/12 for the full update. Showing the four original human-labeled examples as demonstrations changed the results to 4/12 and 6/12. Each judge setup agreed with one of two separate earlier human readings and recognized all four stationary controls. These counts limit the use of the model as an emotion reward.

## Control over strength and personality

On the native Mac worker we streamed matched System 2 requests for three feelings at low and high arousal across five personality prompts. Each controller selected the intended reference shape on all 30 trials, using the numerical comparison described below. The full update increased movement amplitude on 15/15 high-versus-low pairs, compared with 13/15 on v11. Each controller responded on the first scheduled decision after the request in all 30. Separate mid-movement holds stopped head travel across three interrupted emotions, with less than 0.001° angular excursion after settling.

In the shy personality, low and high arousal produced 19.2° and 33.5° of mean antenna excursion for delight, compared with 25.2° and 29.0° on v11. For curiosity, head roll went from 7.2° to 10.6° on the trial and 11.2° to 12.9° on v11. A larger separation between low and high can come from making the restrained performance quieter.

The E4B prompt resolver matched four new personality descriptions to their intended styles. A five-way classifier trained on measured movement features of two emotions and tested on the third identified the prompted style on 18/30 trials with the new movements and 11/30 with v11. Features included the relative timing of the ears and head, travel, and the relative distance moved by each joint. The video judge had difficulty naming those styles. Given two requested personalities and the two rendered robots, the audiovisual model gave a consistent correct assignment on 2/15 silent pairs for the full update and 0/15 for v11. It chose the wrong assignment consistently on 6/15 and 2/15 respectively. All four identical controls for the full update depended on which side the robot appeared. The movement traces carry identity information, but a person has yet to judge those personality differences.

## Stress from different poses

We held the intended emotion fixed and tested ten personalities, nine starting poses and two arousal levels. The early speech test forced the act and personality at the E4B output and ran its actual decoder. The other two conditions exercised retrieval of a later gesture or a directly requested state. Every one of the 540 trials per condition began at a pose that met the initial clearance check.

| Movement path | v11 admitted | Full update admitted | v11 closest to intended reference | Full update closest to intended reference |
| --- | ---: | ---: | ---: | ---: |
| Early speech | 325/540 | 439/540 | 285/540 | 430/540 |
| Later speech following another gesture | 406/540 | 535/540 | 324/540 | 471/540 |
| Streamed emotional state | 244/540 | 474/540 | 241/540 | 444/540 |

The diagnostic measures six channels relative to the starting pose, normalizes their units and aligns progress by distance traveled. One overall magnitude preserves the ratios between channels. We identify the nearest of the three reviewed trajectories, allowing mirror symmetry, and assign stillness below a minimum amplitude. Failures count in every denominator. This reports resemblance to an example used for training. Readability for another viewer requires a separate judgment. In the full update, 101 early proposals still failed clearance. Five later proposals failed slew. State requests had 61 clearance and five slew failures. The path checks remained active.

## Prospective curiosity test

After examining the 32 original replies, we made a checkpoint that inherited v11 and updated only the curiosity regression and the two curiosity demonstration groups. We then generated 24 new Gemini Live replies on three different topics. Twelve were independently labeled curiosity. Neither these audio files nor their full transcripts appeared in the 32 original recordings, 264 earlier training recordings or three previous test panels.

The Mac worker produced the prescribed curious motion on **12/12** curious replies, compared with **11/12** for v11. Totals were 22/24 and 21/24. Both missed the two polite refusals. Twelve measured trajectories changed. Among those twelve, a blinded audiovisual judge preferred the new movement on five, v11 on zero, tied on two and switched its verdict with position on five. Across the other twelve trajectories it gave one consistent preference for the candidate on an identical movement. On six explicit duplicate controls it tied three times, switched twice and consistently preferred one side’s source identity once. No human has yet labeled this test panel.

A separate Mac replay streamed four new personality descriptions during the state tests. Both native and H100 E4B mapped all four to the intended profiles. Across 24 cases, 22 v11 traces and 18 full-update traces were numerically equal to the corresponding named-personality traces. The reference-shape matcher identified 24/24 and 22/24 respectively. Both checkpoints had six rejected proposals across the six trials using the new astromech description. These are counts of attempted proposals; the episodes continued under the normal writer.

## Combining direct state control and speech

A checkpoint can now supply a distinct demonstration group for a System 2 emotional-state request. For example, a joyful request can select a deliberately expressive performance while Loopy uses its ordinary speech-driven movement when it says something happy. The worker keeps the existing instruction priority and recognizes the resulting state action as an interruptible expression. An older checkpoint continues selecting its existing demonstration groups.

We installed a state-only trial and a combined trial with the new curiosity speech movement. The state-only trial’s 32 Mac speech traces were bit-identical to v11, and the combined trial’s 24 speech traces were bit-identical to the prospective curiosity checkpoint. On both trials all 33 native streamed-state and hold traces were bit-identical to the tested full state update. This verifies the combination on the same recordings and states that supplied the separate results.

We then sent three changing states and a final head hold during each of 18 H100 simulated episodes, using all six orders of delight, curiosity and disappointment. The three distinct starting poses all passed clearance, with initial margins of 3.55, 6.73 and 10.4 mm. V11 admitted a movement before the next state on 18/54 requests. The state-specific checkpoint did so on 48/54. Over these truncated movement windows, the nearest recorded trajectory matched the requested feeling on 14/54 and 32/54 respectively. Rejected attempts fell from 113 to 22. All 18 final head holds settled in both variants. We verified the child inference process loaded the new routing code.

## Moving from an emotional state into speech

On one of six simulated transitions, Loopy raised its head in delight before it began asking a question. The new curiosity movement would have exceeded the linkage clearance from that position. Slowing the same path also failed the check. We used the controller’s own measured positions during and after earlier expressions to generate more training examples. Of 720 preceding actions, 531 could be played. They yielded 1,049 distinct checked curiosity demonstrations that we added to the early and later speech lookup groups. The correction used poses and trajectories. The test recordings stayed out of training.

On replay the corrected checkpoint completed all six original transitions. We then tested 16 new spoken replies, each beginning after a streamed state request. Four additional episodes repeated selected recordings with an intervening head hold. The same audio, transcript timing and commands were replayed through the H100 and Mac production policy workers with a simulated writer.

| Outcome on the 16 replies | E4B v11 | E4B corrected trial |
| --- | ---: | ---: |
| Intended response during speech, H100 and Mac independently | 12/16 | 15/16 |
| Curious response | 10/12 | 12/12 |
| Head shake on a polite refusal | 0/2 | 1/2 |
| Quiet when intended | 2/2 | 2/2 |
| Writer rejections across all 20 Mac episodes | 12 | 0 |
| Successful head holds on Mac | 4/4 | 4/4 |

On the earlier 24-reply Mac panel, seven measured trajectories changed after adding the correction. Twelve differed between v11 and the final trial, all for curious utterances. In blinded comparisons of those twelve, the audiovisual judge preferred the final movement seven times and v11 zero times. It tied twice and reversed its preference when the videos switched sides three times. We reused 46 of 60 individual ratings whose encoded input was byte-identical. On six explicit identical-video controls, the judge tied three times, reversed twice and gave one consistent false preference. These results warrant a human review of the new curious movement. [Two questions with the original outgoing audio](/home/diwank/loopy-data/experiments/loopy-reviewed-performances-v16/reviewed-curiosity.mp4) · [Three emotions at low and high arousal](/home/diwank/loopy-data/experiments/loopy-reviewed-performances-v16/arousal-comparison.mp4)

The opt-in Mac checkpoint is `~/loopy-body-gym/trial-v16-augmented`. We verified all 40 installed files by SHA-256. Its native worker matched the expected motion count, axes, targets and durations for all 24 frozen non-speech observations. The body-gym suite passed 54 tests. The shared H100 filesystem holds scripts, trajectories, recordings, reviews and checksums under `/lambda/nfs/diwank-reachy-utah/loopy-reviewed-performances-v16/results`. These validation runs used the simulator. [Run the checkpoint](../../docs/operation.md) · [Mac verification](/home/diwank/loopy-data/experiments/loopy-reviewed-performances-v16/mac-verification.json)
