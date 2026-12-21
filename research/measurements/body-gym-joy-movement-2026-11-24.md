# What Loopy’s celebration communicates

Four supervised motor heads were tested as alternatives to the Gemma E4B speech celebration. The current v28 controller remains installed on the Mac. A side-to-side wiggle was consistently read as curiosity. A hop and two performances adapted from Pollen’s recordings also gave weak evidence of exuberance. The experiment produced 336 fully rehearsed motion demonstrations for further training. [Seven-second Mac simulator comparison with the original voice](/home/diwank/loopy-data/experiments/loopy-joy-movement-v29/ginger-comparison.mp4) · [Download the rehearsed motion corpus](/home/diwank/loopy-data/experiments/loopy-joy-movement-v29/rehearsed-motion-corpus.tar.zst)

## Matched movement experiments

The first two teachers performed a counter-rotating wiggle and a dip followed by a hop. The other two teachers derived eight timed keyframes from Pollen’s dance1 and enthusiastic1 recordings. They minimized the pose reconstruction error under cosine interpolation. Three supervised ridge regressions per teacher predicted waypoint coordinates and durations from the measured starting pose, personality side and arousal. Each comparison changed only the full-celebration motor weights. The graded strawberry response, spoken-control readout and Gemma backbone came from the existing checkpoint. [Training scripts, splits and frozen selection rules](/home/diwank/loopy-data/experiments/loopy-joy-movement-v29/protocol.md) · [Recorded-motion protocol](/home/diwank/loopy-data/experiments/loopy-joy-movement-v29/recorded-protocol.md)

Separate development panels each contained three new poses per teacher. Development selected the wiggle over the hop and enthusiastic1 over dance1. Each winner then faced v28 on eight further poses with varied personality, arousal and viewing angle. Each reader received an individual silent replay with controller, emotion, and source identity withheld. Gemini received the video at its native 12.5 fps. GPT received 32 ordered frames. The table gives the number labeled exuberant on the corresponding matched panel. [All single-clip decisions](/home/diwank/loopy-data/experiments/loopy-joy-movement-v29/verification.json)

| Held comparison | Current, Gemini | Candidate, Gemini | Current, GPT | Candidate, GPT |
| --- | ---: | ---: | ---: | ---: |
| Wiggle, eight poses | 1 | 0 | 0 | 0 |
| Adapted enthusiastic1, eight other poses | 2 | 0 | 0 | 0 |

Gemini read the wiggle as curious on 8/8 and GPT on 6/8. In the matched full-episode replay, the wiggle took a median 4.08 seconds and the current movement 2.80 seconds. Two wiggles were still moving at the end of the fixed 4.4-second viewing window. Both completed in the extended writer replay, whose first 220 samples matched the rated version exactly. On the recorded-motion panel, two adapted performances and one current performance were declined at their starting posture. The rating includes those outcomes. [Completion traces](/home/diwank/loopy-data/experiments/loopy-joy-movement-v29/held-finishes.json)

The judges also saw six original library recordings that completed the independent physics replay. Both recognized curious1 as curiosity. Both read enthusiastic2 as curious. Neither read dance1 as exuberant. Without human calibration, a high score from either reader would be weak evidence for a human preference. [Reference readings](/home/diwank/loopy-data/experiments/loopy-joy-movement-v29/library-verified-ratings.json) · [Pollen’s reference descriptions](https://huggingface.co/datasets/pollen-robotics/reachy-mini-emotions-library/tree/873ae49f0b89114b7e535eff0c1f7560d21d9357)

## The same words through the Mac simulator

Each of two Mac checkpoints received the same 12 recorded Gemini utterance scenarios, marked audio, causal transcript, head-mounted camera and starting poses through the ordinary policy worker and 50 Hz gym writer. A separate H100 run compared three controllers on the same 12 scenarios. All admitted plans in those 60 simulated episodes passed independent rehearsal. Twenty Mac trajectories were rendered and checked in MuJoCo. The Mac candidate was a temporary separate checkpoint. The study used file audio.

Both Mac controllers made a quiet gesture on the strawberry remark with 35.4° of antenna spread excursion. Both honored a spoken hold and resumed on release. An explicit System 2 hold during the celebration left less than 0.001° of rotational movement after the settling window for either controller. Both selected a full celebration on the ginger line. On the “absolutely perfect” line, the current run selected a full celebration and the wiggle run selected quiet pleasure. The speech readout was identical in both runs. Wall-clock admissions can differ, so that example compares the two executions as experienced.

Eight Mac pairs were shown in both left–right orders. Each reader consistently preferred the current expression on one pair, and neither consistently preferred the wiggle on any. Gemini tied two and changed its answer with position on five. GPT changed on seven. Each reader chose a side on one of two identical-motion controls. Gemini received video and audio. GPT received ordered frames and the spoken text. The attached ginger comparison carries the original spoken waveform at its observed onset, with a decoded correlation of 0.9997. The earlier human preference for the graded strawberry gesture remains a separate comparison. [Paired ratings](/home/diwank/loopy-data/experiments/loopy-joy-movement-v29/mac-pair-results.json) · [Strawberry comparison](body-gym-quiet-pleasure-2026-11-24.md)

On the ginger comparison, the operator chose B, the current v28 celebration, over A, the wiggle. The answer was “B looked better to me.” This is one held-out preference for the same spoken line in one left–right order. The waveform and controller identities were checked against the saved presentation key. [Human review record](/home/diwank/loopy-data/experiments/loopy-joy-movement-v29/human-review.json)

## Training data

Of 432 attempted demonstrations across the four teachers, 336 completed all three bursts, 16 stopped partway, and 80 never admitted a first burst. Every retained episode was replayed with the original 50 Hz writer, phase timing and continuing servo history. A second replay checked for finite actuator controls and joint positions, simulation resets and MuJoCo warnings. On the raw Pollen sources, enthusiastic1 and cheerful1 produced nonfinite inverse-kinematics values in this simulator at samples 37 and 25, respectively. No raw recording is used as an admitted target. [Per-attempt results](/home/diwank/loopy-data/experiments/loopy-joy-movement-v29/corpus-audit.json) · [Raw recording checks](/home/diwank/loopy-data/experiments/loopy-joy-movement-v29/library-physics.json)

| Rehearsed teacher | Complete episodes |
| --- | ---: |
| Wiggle | 105 |
| Hop | 105 |
| Adapted enthusiastic1 | 67 |
| Adapted dance1 | 59 |

The downloadable corpus includes the 1,008 timed action bursts, 57,738 nine-axis pose samples, actuator controls, original reset poses, personality prompts, strengths, source families and a replay command. The individual training episodes have no human visual label. All 336 replayed on the extraction machine with absolute tolerance 1e-7. Repeating the replay on the local Linux host reproduced every phase clock. Maximum differences were 0.083° across angular axes and 0.0047 mm across translations. These are simulation results. [Replay instructions](/home/diwank/loopy-data/experiments/loopy-joy-movement-v29/rehearsed-motion-corpus/README.md)
