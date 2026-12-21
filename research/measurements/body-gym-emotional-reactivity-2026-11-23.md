# Speech delivery, quiet exploration and room attention in Loopy

The opt-in Mac simulator checkpoint is `~/loopy-body-gym/expressive-v3`. It uses the E4B body controller and the resident Whisper playback encoder. A fit on enrolled Gemini voices selects a learned movement performance from the sound Loopy has already played. Streamed joyful, curious, and concerned states can also request a performance. The Python motion writer verifies every trajectory. [Simulator command](../../docs/operation.md)

The 33-second [simulator comparison](/home/diwank/loopy-data/experiments/loopy-environment-v3/own-speech-movement-wide.mp4) plays the first held-out Gemini session. It shows the installed E4B on the left and the new delivery performances on the right. The upper view uses the SDK mesh. The lower view is the head-mounted camera in an Atlas library at 1 fps. There are five utterances with unedited speech and real-time playback.

## What changed in the measured behavior

| Held-out simulator check | Installed expressive E4B | New behavior |
| --- | ---: | ---: |
| Recognizable target joint movement during Loopy's own delight, curiosity and disappointment | 1/36 | 31/36 |
| Own plain speech or a report of someone else's emotion without any of the three measured shapes | 24/24 | 23/24 |
| Streamed state produced the requested rise, lean and cock, or lowering across eight personalities | 0/24 | 24/24 |
| Startled on a sudden external sound | 2/8 | 7/8 |
| Antenna acknowledgment of a repeated external sound | 4/8 | 8/8 |
| Turned toward the speaker | 56/64 | 59/64 |
| Centered on request | 16/16 | 16/16 |
| Scan objectives in the mixed room episodes | 47/105 | 47/105 |
| Correct original yes, no and uncertain gestures | 45/48 | 45/48 |
| Correct original gestures within 600 ms of cue completion | 37/48 | 36/48 |
| Original room-speech controls passed | 89/96 | 92/96 |

The 31 successful speech-linked shapes comprised 11/12 for delight, 10/12 for curiosity and 10/12 for disappointment. All crossed their threshold before the clip ended, a median of 0.92 s after playback began. For 29 of the 31, the 100 ms window around the threshold crossing contained voice energy above 0.008 RMS. The fixed tests required a rise with antenna travel, a roll with forward displacement, or downward pitch with lowering. The old and new delivery runs produced the same counts of these shapes when the identical 60 recordings played as room speech. Natural listening turns can satisfy part of this shape vocabulary. The speech-delivery and state trials used the delivery checkpoint before the final change to speaker orientation. The final candidate also passed a separate native playback test.

One original uncertainty cue moved from 420 ms to 780 ms. In the 462-case regression suite, original false gestures on own neutral or quoted speech held at 3/48. The final candidate held the head in 96/96 held trials and completed 26/32 interrupted mid-stroke holds. Validation environment results were 64/64 speaker turns and 7/8 startles, with 67/105 scans compared with 68/105 for the incumbent. These are simulator outcomes at the same measured role-dependent clock.

In separate 48-second quiet episodes the incumbent made no autonomous looks. The new controller made 27 looks at low exploration strength and 41 at high. Every one of eight personalities looked both ways and increased its frequency with strength. All eight head holds stayed within 0.48° of travel. An additional quiet-only trial moved the initial yaw by 6° and used a different perch, a longer playback and background noise. Each personality again looked both ways and increased its frequency at the higher strength.

## Training signals and their limits

- The study generated 296 OpenAI speech clips with matched words and voices across four instructed deliveries. The labels were weak. The fused Nemotron teacher called every one of the 32 validation clips neutral at the 2.2-second prefix. This set alone did not establish sensitivity to vocal tone.
- A second set contained 240 naturally worded Gemini Live clips, recorded across 48 file-fed sessions. Topics were disjoint across the 140 training, 40 validation and 60 test clips. The same two Gemini voices appear in all three partitions. The marked-playback readout used causal acoustic features and simple pitch, energy and rhythm measurements. At a fixed evaluation prefix it classified 28/36 expressive test clips correctly and left 23/24 controls alone. These examples jointly vary wording and delivery.
- The performance library contains 480 linkage-verified examples of the three new movements and 672 verified student-state quiet-scan corrections. Speaker guidance uses lateral bearings and 3,169 verified train-split turns toward speech. It makes bounded turns and reassesses the bearing as the head moves.
- The transient detector used held-out recording folds from ESC-50 together with speech mixtures and synthetic bursts. It detected 120/208 positive windows and fired on 9/384 negative windows in the held-out mixture. The room trial includes sudden sounds and a short repeat. [ESC-50 dataset](https://github.com/karolpiczak/ESC-50)
- A blinded GPT-5.4 rating of silent mesh filmstrips called 63/64 trial presentations curious, including most stationary controls. There were only 25 unique rendered inputs, each rated once. It failed to distinguish joy and disappointment for either controller. Correct joint motion by itself has not established that a person will read the intended emotion.

## Native verification

On the Mac, the installed worker started through its ordinary entry point and returned READY. File-fed trials using the production worker and simulated 50 Hz writer showed the expected three distinct shapes in the first held-out Gemini session, with no shape on its plain or reported lines and no rejected plan. A lateral room cue produced about 11.7° of yaw, a directed right tilt produced 12° of roll and zero yaw, and the head holds stayed still. Those tests used no laptop microphone, speaker output, or physical robot. The data-backed body-gym test suite passed 42 tests. All 12 application body-policy tests passed.

The experiment, paid-audio receipts, fitted checkpoint, source snapshot and detailed scores are archived on the shared filesystem under `/lambda/nfs/diwank-reachy-utah/loopy-environment-v3/results`. The [backbone comparison](body-gym-omni-motion-2026-11-23.md) covers separate frozen-head and closed-loop experiments.
