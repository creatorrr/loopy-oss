# Choosing a multimodal backbone for Loopy’s body controller

Gemma 4 E4B is my choice for the Mac simulator. Qwen3-Omni-30B-A3B is the H100 challenger. On matched training and held-out poses, Qwen more often recognized an emotion from Loopy’s finished utterance. E4B more often produced the requested movement from a new personality description. It also ran comfortably inside the 240 ms observation interval on the Mac. Nemotron remains a candidate for labeling speech cues. LFM was the fastest frozen encoder in the earlier trial. The earlier four-way comparison exercised continuous listening, scanning, commands, and holds. This new fine-tune focuses on the expressive part of the controller. [Earlier four-way comparison](body-gym-omni-cadence-2026-11-24.md)

## Supervised fine-tuning

Both models received the same room image, separate 16 kHz mono streams for room sound and audible self-playback, playback marker, available words, personality instructions and System 2 request. A numeric head also received the current pose, valence, arousal and a fixed third mode input. It predicted four successive pose targets and durations across head roll, pitch, forward travel, height and two antennas. A separate output chose delight, curiosity, disappointment or quiet. Each teacher trajectory originated in the earlier simulator performance library. Three original gestures from one personality had human readings. Their adaptations to other personalities are synthetic. [Demonstrations and human observations](body-gym-reviewed-performances-2026-11-24.md)

Each backbone received 2,304 training rows. Validation had 192 rows and the held evaluation had 288. The realized splits used 177, 36 and 59 distinct recordings respectively. Waveform hashes, originating poses, rooms and complete spoken lines were disjoint across those splits. Each seed saw identical minibatch indices across architectures. The two rank-eight LoRA runs per backbone updated the last four available query projections and the last four available value projections, plus output heads. The control trained the output heads with the backbone frozen. Completed training allowed up to 480 optimizer steps. Validation selected step 480 for the primary E4B and 320 for the primary Qwen. Both selected the same seed.

A successful expressive trial required an admitted trajectory whose measured motion matched the intended reference shape. A successful quiet trial required the body to stay still. The 50 Hz simulator writer and the app's path rehearsal both checked proposed actions. Qualitative human recognition of an emotion is a separate question.

| Completed-utterance or System 2 test | E4B | Qwen |
| --- | ---: | ---: |
| Frozen backbone and fitted head, successful outcomes | 144/288 | 101/288 |
| Adapted backbone, correct quiet or emotion choice | 223/288 | 234/288 |
| Adapted backbone, successful measured outcome | 167/288 | 183/288 |
| Second adapted seed, successful measured outcome | 166/288 | 155/288 |
| Initial proposals rejected by the path check | 69/288 | 63/288 |
| Successful outcome with v18 fallback after a rejection | 221/288 | 232/288 |
| Direct System 2 emotion request, correct decision | 70/72 | 63/72 |
| Own sound with words withheld, correct emotion | 45/72 | 53/72 |
| Same 72 observations with own sound silenced | 24/72 | 24/72 |

The verified demonstration itself met 286/288 measured objectives. The fallback kept every admissible student plan and progressively blended rejected proposals toward a posture-conditioned v18 demonstration. E4B gained 55 outcomes and lost one. Qwen gained 49 and lost none. Two E4B and three Qwen final plans still failed rehearsal. A suppressed, wrong positive can count as a successful quiet outcome, which explains how recovering a movement can lose a point. Keeping the plan rejection count alongside the measured scores makes this visible.

## Personality and arousal

Each backbone received two matched training continuations. Both saw causal prefixes of speech. One continued to see the canonical personality instructions. The other also saw 180 new descriptions. Gemini authored the training descriptions and a further 40 validation descriptions. GPT independently authored 60 held descriptions from the original personality briefs. Within each of 18 test contexts, the same pose, emotional request, strength, room and audio were presented with all ten personalities.

| Acting checkpoint on the new personality language | Identified personality, of 180 | Requested emotion in measured movement, of 180 | Closest movement was the correct one of ten, of 180 |
| --- | ---: | ---: | ---: |
| E4B, original descriptions | 31 | 124 | 16 |
| E4B, varied descriptions | 91 | 139 | 33 |
| Qwen, original descriptions | 86 | 103 | 26 |
| Qwen, varied descriptions | 124 | 102 | 27 |

The movement comparison uses the full measured time series in physical units scaled per axis. The teacher gave ten distinguishable trajectories in every context. A random personality choice would average 18/180 top matches. Qwen read more personality descriptions correctly. E4B showed the larger improvement in the motion itself.

In 60 additional comparisons, just the arousal input changed from 0.18 to 0.86. The primary neural waypoint heads produced no measured amplitude increase above 0.01 reference units in either model. A supervised motor head conditioned directly on the chosen personality, emotion, current pose, valence and arousal improved both control and rehearsal. With the original E4B semantic decisions fixed, higher arousal increased amplitude in 35/60 pairs when fit to the original SFT targets and 37/60 when fit to all 3,406 unique verified training demonstrations. Qwen went from 0/60 to 39/60 and 40/60. The existing v18 motor head achieved 34/60 and 36/60 with those same respective decisions. The teacher itself increased amplitude in 40/60 pairs. Its posture-dependent clearance adjustments sometimes reduced the stronger gesture. The new fit is exploratory because the first arousal failure motivated it on this panel.

The nine-second arousal video shows all three explicit requests for the shy personality through the E4B endpoint actor and the new motor head. Both strengths start from the same pose. The disappointment request fails at both strengths in that example. The three poses and both executions are visible in the clip. [Arousal sweep](/home/diwank/loopy-data/experiments/loopy-matched-acting-sft-v19/arousal-sweep.mp4)

## When to act during speech

Every 240 ms the actor received the audible prefix available at that instant and the words that had both arrived and been spoken. Gemini and GPT labeled isolated text prefixes independently with the future hidden. Disagreements were excluded from positive supervision. A word consensus is an approximate cue. Prosody can convey a feeling earlier. Separate training and validation data supplied 1,674 and 176 partial-speech examples. On the primary E4B, this correction improved the first correct measured gesture from 7/24 to 10/24 before using the fallback, and timely correct gestures from 0/24 to 4/24. Qwen validation retained the original weights for that comparison.

A second experiment trained a finite-horizon stopping policy with offline fitted Q iteration. At each recorded observation the agent can wait or perform its proposed gesture. A commitment ends the trial. Every candidate gesture was rehearsed from the actual starting pose and scored for shape and movement onset. The reward favored a correct gesture near the agreed word cue, penalized wrong gestures and rewarded staying quiet on controls. The two language models only supplied cue labels. Gradient-boosted regressors estimated the value of acting and waiting from information available by the current tick. The reference gates were immediate commitment and a tuned probability threshold held across consecutive observations. Training used 2,830 ticks in 177 recordings and validation used 549 ticks in 36 recordings. Evaluation used 649 ticks in four held-out sessions with 24 expressive and eight control utterances. These episodes measure the first commitment per turn.

With the partial-speech E4B on the Mac, the learned gate produced 12/24 correct, timely gestures during playback, up from 10/24 acting immediately. Early commitments fell from 11 to four, and quiet controls improved from 4/8 to 6/8. The confidence gate won the original validation comparison and achieved 10/24 timely gestures and 6/8 quiet on the Mac. Both candidates are retained to show sensitivity to the split. The warmed M5 Max computed the 649 single-observation forwards at a median of 143 ms and a 95th percentile of 156 ms. Its decisions agreed with the H100 on 621/649 prefixes. Replay charged the actual native inference time, skipped one observation while busy and discarded 20 decisions returned after speech ended. Motor travel is simulated. Real Gemini session transport and playback scheduling were outside this test.

TRL’s experimental SDFT trainer uses on-policy generated tokens and an extra teacher context to supply token-level distillation targets. Our fitted outputs are numeric waypoints and their durations. We used supervised LoRA with a numeric motion loss and offline RL for the wait-or-act decision. A token-policy experiment could separately distill teacher explanations or a discrete gesture vocabulary. [TRL SDFT documentation](https://huggingface.co/docs/trl/main/sdft_trainer)

## One checkpoint per backbone

For this comparison each backbone used a single varied-personality adapter on every panel, the same posture- and affect-conditioned regression, and the same recovery procedure. Each timing gate was fit to its own actor on the training streams. Validation chose fitted Q for E4B and the three-observation confidence gate for Qwen. This comparison includes interference between learning to interpret unfamiliar personality language and learning when to stay quiet during speech.

| Outcome | E4B | Qwen |
| --- | ---: | ---: |
| Successful measured emotion or quiet response across the 288 endpoint cases, with fallback | 230/288 | 187/288 |
| Explicit System 2 requests with the correct measured emotion, included above | 71/72 | 25/72 |
| Final rejected plans across those 288 | 1 | 2 |
| Correct measured emotion across 180 new personality descriptions, before fallback | 141/180 | 103/180 |
| Measured trajectory closest to its own personality reference among ten | 50/180 | 40/180 |
| Greater amplitude when only arousal increased | 36/60 | 19/60 |
| Validation-selected speech gate, timely correct shape on H100 replay | 6/24 | 6/24 |
| Stayed quiet on the eight speech controls | 6/8 | 8/8 |

Most of the overall difference comes from System 2 instructions. Qwen still got 45/72 measured actions on completed self-speech with words, compared with 43/72 for E4B. Training on partial speech and personality descriptions introduced a tradeoff for Qwen’s command following.

The combined E4B model ran every one of the 649 held speech observations on the M5 Max. Warm batch-one inference took 146 ms at the median and 160 ms at the 95th percentile. It agreed with the H100 emotion choice on 625 observations. The native timing replay used 629 observations whose responses arrived during playback. With the validation-selected gate, Loopy gave the correct measured first gesture on 14/24 positive utterances, including 9/24 inside the timing window during playback. It stayed quiet on 6/8 controls. The comparison with immediate commitment gave 4/24 timely gestures and 1/8 quiet controls. The speech-specialized E4B above still did better on timing than the version trained on varied personalities. This is the main obstacle to replacing the current local controller.

## What a viewer could read

Two independent visual judges saw the same silent, twelve-frame contact sheets in chronological order. Each got 12 matched E4B/Qwen situations per model, balanced across the three intended emotions, plus four original human-rated reference clips. They saw the robot from the same angle within each pair. They had no sound, personality prompt, requested feeling or model identifier. Each response chose a feeling, still or unclear and gave a visible reason.

| Blind visual reader | E4B | Qwen | Agreement on the four human references |
| --- | ---: | ---: | ---: |
| Gemini 3.8 Flash | 4/12 | 6/12 | 3/4 |
| GPT-5.4 | 4/12 | 4/12 | 2/4 |

GPT called all 24 learned performances curious. Gemini called eight E4B and five Qwen performances still. Neither judge identified delight in any of the 24 learned performances. A contact sheet can obscure the timing of a bounce or antenna flick. These results leave perceived expressivity unresolved even where the trajectory matches the intended shape. They also argue against optimizing either visual judge as the sole expression reward. The preregistered six-clip video gives a human viewer full motion at playback speed. Its answer key is separate. [Blind simulator video](/home/diwank/loopy-data/experiments/loopy-matched-acting-sft-v19/silent-sft-review.mp4)

## Artifacts and runtime

The current local simulator remains on the v18 responsive E4B controller. The native runs above used recorded speech and a fixed simulated perch. The trial covered a three-emotion overlay and quiet controls. It did not exercise spontaneous environmental scanning, bearing estimation, acoustic hardware or physical motors.

The full archive under `/lambda/nfs/diwank-reachy-utah/loopy-matched-acting-sft-v19/` contains the trained adapters, fitted motor and timing heads, hashed audio inputs, room bakes, measured trajectories, judge receipts, a batch-one Mac timing trace, source snapshots and reproduction instructions. The recorded source revisions are `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` for Gemma and `26291f793822fb6be9555850f06dfe95f2d7e695` for Qwen. The local experiment directory contains the same results. [Scores and weight hashes](/home/diwank/loopy-data/experiments/loopy-matched-acting-sft-v19/final-audit.json) · [Reproduction commands](/home/diwank/loopy-data/experiments/loopy-matched-acting-sft-v19/replay-notes.md)
