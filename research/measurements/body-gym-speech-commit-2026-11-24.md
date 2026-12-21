# Timing Loopy’s gestures against words it actually speaks

Gemma 4 E4B can learn to wait until its own stance becomes clear, including when it first quotes a visitor. The word-timed checkpoint made a correct first gesture within the timing criterion on 20 of 39 acoustically aligned personal responses in the Mac simulator, compared with 11 for v11. Both met the visible action criterion on 44 of 60 held-out recordings. A blind audiovisual judge preferred v11 in seven cases and the new checkpoint in none, so v11 remains the recommended speech controller. The new checkpoint is an opt-in simulator experiment. [Previous speech experiment](body-gym-speech-endorsement-2026-11-24.md)

## Recorded decisions

Gemini Live spoke 384 utterances across 32 topics and four voices. Scenes covered direct reactions, pure reports, sharing a visitor’s feelings, and expressing a different reaction after a quotation. Ambient audio and physical devices were outside this experiment. Whole topics were separated into 264 training, 60 validation, and 60 test utterances. The split audit found no repeated full transcript across partitions. GPT-5.4 independently assigned each recording a final personal stance or wait and identified the earliest supporting words. A separate shuffled pass judged individual transcript prefixes without their continuations. A CTC recognizer aligned supported words to the actual waveform. Of 43 personal test responses, 39 had a usable alignment. The test includes only two affirmative responses, which limits conclusions about nodding on its own.

The older clock exposed all the words from a provider update at its estimated midpoint. The new clock schedules each word separately and preserves provider arrival order. Its parameters were fitted to word endpoints in training recordings and chosen using the validation topics. On 837 aligned word endpoints from test recordings, mean absolute release error fell from **457 ms to 215 ms**. Releases more than 180 ms early fell from 60.8% to 19.0%. Releases more than 360 ms late rose from 3.8% to 10.4%. These are estimates of audible time.

## Training

Both supervised and reward-trained readouts use the existing E4B speech adapter. On an eligible decision they read its final representation, the last spoken token, a pooled spoken representation, the time and recent playback energy. Inputs contain the earlier words from the current turn and the estimated audible part of the active clause. Audio features discard scheduled samples that have yet to play. Prompts, affect and measured pose still condition the existing movement decoder.

The supervised loss teaches wait or one of six meaningful gestures at each available decision. Training included 3,847 historical direct-speech examples to retain ordinary responses. With the old clock there were 4,725 eligible training decisions. The per-word clock produced 4,827. For per-word prefixes without a separate blind rating, training used the independently annotated evidence span and acoustic time as supervision. The actor never receives the final stance or evidence span as an input.

A second training stage optimized the expected return over the first gesture in a recording. At each decision a policy can wait or commit. The objective sums the reward of each potential commitment, weighted by the chance of waiting up to that point, and accounts for staying quiet for the entire clip. It favors expressing the correct stance, penalizes premature or wrong commitments, and keeps a supervised anchor. The return uses annotated timing and gesture choice. The subsequent closed-loop evaluation separately runs the actual motion decoder, rehearse-and-admit checks, and 50 Hz writer. The gradient updates use the stored labels and rewards. The deployed readout runs locally in the speech motor’s E4B forward pass.

A validation-only comparison selected the reward-trained readout fitted to per-word inputs. The selection weighted correct visible personal reactions at 45%, quiet behavior at 25%, and correctly timed first reactions at 30%. The comparison included the original clock, a 420 ms opportunity after speech ended, and learned routing for reported speech. The selected checkpoint uses the ordinary in-playback admission window. The selected weights and clock extend v11 with one new readout and one replacement timing file. [Simulator instructions](../../docs/operation.md)

## Measured motion

A correct semantic result requires the expected measured nod, shake or retreat, or the designated visible emotional excursion. A quiet result requires the absence of these motions. For timing we require that the first admission has the intended gesture, the measured result passes, and the first sustained displacement begins no more than 180 ms before the decisive word ends. A late onset still passes this timing criterion, so its signed delay is reported separately.

| New 60-recording test | Visible objective | Personal | Quiet | Correct first gesture, onset within lead allowance |
| --- | ---: | ---: | ---: | ---: |
| H100 v11 | 42/60 | 27/43 | 15/17 | 11/39 |
| H100 frame-supervised, original clock | 46/60 | 30/43 | 16/17 | 18/39 |
| H100 reward-trained, original clock | 41/60 | 25/43 | 16/17 | 16/39 |
| H100 selected word-timed reward training | 45/60 | 29/43 | 16/17 | 24/39 |
| Mac v11 | 44/60 | 29/43 | 15/17 | 11/39 |
| Mac v11 with the word clock only | 42/60 | 27/43 | 15/17 | 16/39 |
| Mac reward-trained, original clock | 39/60 | 23/43 | 16/17 | 13/39 |
| Mac selected word-timed reward training | 44/60 | 28/43 | 16/17 | 20/39 |

On Mac, v11 started 21 of 34 measurable responses early. The selected controller started 7 of 30 early. Among aligned, correctly signed and measured first gestures, median onset shifted from 370 ms before the decisive word ended to 560 ms after. For all admitted speech gestures, median native worker plus validation time rose from 27 to 84 ms, with 95th percentiles of 84 and 91 ms. In v11 the later clauses can go through its smaller speech classifier. The two controllers both missed the measured shape once despite admitting the expected gesture. On personal cases, wrong-gesture failures fell from six to three while failures to admit any gesture rose from seven to eleven.

| Earlier recording panels | Personal stance after a report | Adopting or opposing a quote | General speech | Older 96-recording set |
| --- | ---: | ---: | ---: | ---: |
| H100 v11 | 35/47 | 16/32 | 67/72 | 90/96 |
| H100 word-timed | 37/47 | 17/32 | 60/72 | 91/96 |
| Mac v11 | 37/47 | 15/32 | 64/72 | — |
| Mac word-timed | 34/47 | 15/32 | 66/72 | — |

The H100 two-clause suite required both measured gestures on the same clip. The word-timed model passed 53/72, compared with 58/72 for v11.

## Audiovisual inspection

Before examining the held-out motions, we selected two clips per personal stance and four quiet clips using the independent spoken labels. Gemini Flash compared the two measured body performances with the same speech twice, swapping left and right. It consistently preferred v11 on 7 of 16, preferred the word-timed controller on 0, tied 8, and disagreed across positions on 1. Five genuine comparisons had identical sampled poses. It gave a consistent tie on three of four additional identical-motion controls. This is one automated judge's preference, with no new human ratings.

In four of its seven v11 preferences both models chose the same first gesture. For example, the visible droop on a direct disappointment response began at 0.56 s with v11 and 2.00 s with the word-timed controller. Two preferred clips used different gestures and the word-timed controller stayed still in one. In a diagnostic replay, we shifted only the new model's recorded movement 360 ms earlier while leaving its trajectory and the speech fixed. Across the same sixteen clips the results were 1 preference for earlier motion, 0 for recorded timing, 10 consistent ties and 5 order-dependent choices. A live controller would have to predict those earlier poses. The remaining misses implicate gesture choice, willingness to move and temporal placement together.

## Motion preferences available for the next fit

We also replayed all 264 training utterances with both v11 and the selected controller. Each pair used the same recording, persona, initial conditions and closed-loop simulator. A separate training-only review sampled six recordings per independently labeled stance (including wait), with four identical-motion controls. Each of the 42 real comparisons was presented twice with swapped positions. The two-order verdicts comprised 19 preferences for v11, 6 for the word-timed controller, 8 ties and 9 order-dependent choices. The judge tied two of the four identical controls consistently and changed its choice on the other two. The archive’s `preference-pairs.jsonl` links the audio, provider transcript timing, both measured traces, admissions, votes and artifact hashes. The preference labels were obtained after fitting v13. All paired examples in this file belong to the training split.

## Matched control of arousal

In one matched native simulator check, the same recorded personal delight was replayed with three personality prompts and with arousal at 0.16 and 0.84. We selected the first held clip where both reference controllers had already expressed delight. This probes performance modulation conditional on a successful case. Only the prompt and affect input changed. The table describes maximum displacement from the simulated pose at admission.

| Personality | Arousal | Admitted gesture | Antenna excursion | Upward head displacement |
| --- | ---: | --- | ---: | ---: |
| Curious toddler | 0.16 | delivery-delight | 27.0° | 5.4 mm |
| Curious toddler | 0.84 | delivery-delight | 58.5° | 8.4 mm |
| Understated goth | 0.16 | delivery-delight | 19.5° | 4.6 mm |
| Understated goth | 0.84 | delivery-delight | 55.3° | 7.4 mm |
| Shy playful companion | 0.16 | delivery-delight | 24.9° | 5.0 mm |
| Shy playful companion | 0.84 | delivery-delight | 56.7° | 8.2 mm |

## Reproduction and acceptance

The alternate Mac checkpoint is `~/loopy-body-gym/expressive-v13-speech-commit`. The body loop remains the sole motion writer. Twelve file-fed episodes through the checkout’s production worker reproduced the experimental simulator trajectories exactly. All 212 paired native replays used matching initial poses and camera input. The simulator rejected 0 paths on the selected branch. The production worker matched the reference on 24/24 non-speech packets. The explicit right-tilt command admitted three 12° roll targets with no measurable horizontal drift in this probe. These were software and simulator checks.

The checked archive is `/lambda/nfs/diwank-reachy-utah/loopy-speech-commit-v13/results`. It includes provider recordings and receipts, split and checkpoint hashes, per-decision supervision, reward and fit scripts, variant selection, measured traces, both video orderings, and `speech-timing.mp4`. The local output folder is `~/loopy-data/experiments/loopy-speech-commit-v13`. The app suite passed 1,937 tests with one skip. The gym suite passed 50 tests with two skips.
