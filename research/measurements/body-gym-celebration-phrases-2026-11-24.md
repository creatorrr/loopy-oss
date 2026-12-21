# Can a viewer recognize Loopy celebrating?

A repeated dip, rise and antenna opening made the intended celebration easier to pick out in a comparison. Shown a single performance with the feeling withheld, Gemini recognized delight on five of ten new starting poses. GPT called all ten curious. I would keep this performance as a candidate for human review and use both a comparison and a single-clip question when selecting training examples. [Watch two matched simulator replays](/home/diwank/loopy-data/experiments/loopy-celebration-phrases-v23/celebration.mp4)

## What was trained

The study held the semantic controller fixed and supplied an explicit delight cue to the motor policy. Three teachers performed a sideways skip, a twist, or a vertical dip and rise. Each performed a preparation, repeated the accent, and finished in an elevated pose. Each burst had two or three waypoints and started from the measured result of its predecessor. The 50 Hz writer retained ownership of every motor. The head and both antennas moved within the existing rehearsal and slew limits.

Three small supervised regressions per family learned the nine waypoint targets and durations, conditioned on phase, pose, arousal and a shared left/right style feature. The 36 training seeds supplied 945 admissible decisions, 315 per family. On three separate development poses, Gemini read the dip-and-rise teacher as delight on two and the other new movements on zero. GPT read zero for all three. We selected the dip and rise by maximizing the lower judge count and then the total. We froze the weights and used ten further poses, ten style inputs and two camera angles for evaluation. The style input in this experiment does not provide ten distinct choreographies. [Demonstrations, trained weights, and replay code](/home/diwank/loopy-data/experiments/loopy-celebration-phrases-v23/celebration-study.zip)

## Blind visual evaluation

Each judge chose among delight, curiosity, disappointment, still and unclear. Gemini received the full silent simulator video at 12.5 fps. GPT received twelve chronological frames. Every clip ran for 5.12 seconds. The short control performed the identical learned first burst in all ten cases. The antennas-only control kept three bursts and held the head and body still. Its final burst started within 120 ms of the full performance in all ten trials.

| Single performance | Gemini, intended feeling recognized | GPT, intended feeling recognized |
| --- | ---: | ---: |
| V20 single celebration phrase | 1/10 | 1/10 |
| Learned first burst alone | 0/10 | 0/10 |
| Learned antennas only, three bursts | 2/10 | 0/10 |
| Learned full celebration | 5/10 | 0/10 |
| Separate curiosity control | 7/10 | 9/10 |

In a second task, the judge knew to look for happiness. Each pair appeared in both left/right orders. A win required picking the same movement both times.

| Full celebration compared with | Gemini wins / losses / order-dependent | GPT wins / losses / order-dependent |
| --- | ---: | ---: |
| V20 single phrase | 7 / 0 / 3 | 8 / 0 / 2 |
| Its own first burst alone | 10 / 0 / 0 | 8 / 0 / 2 |
| Its own three antenna bursts alone | 7 / 0 / 3 | 7 / 1 / 2 |

The previous gesture already had a larger median antenna excursion than the new one, 136° versus 113° of bilateral spread. The new movement had greater head-height excursion, 12.8 mm versus 7.6 mm. Both visible repetition and coordinated head movement contributed to the pairwise preference. [Individual labels and reasons](/home/diwank/loopy-data/experiments/loopy-celebration-phrases-v23/held-ratings-gemini,gpt.json) · [Order-swapped comparisons](/home/diwank/loopy-data/experiments/loopy-celebration-phrases-v23/paired-results.json)

Giving the judges identical image inputs helped check whether temporal sampling explained the disagreement. At twelve and 36 frames, Gemini labeled the learned celebration correctly on 4/10 and 1/10, respectively. GPT did so on 0/10 at both densities. Each judge agreed with the operator on four of six earlier human-rated reference performances at each density. Both labeled the operator's celebration curious at both densities. These six are rerenders of previously reviewed movements. The ten new performances have machine ratings only. [Frame-density experiment](/home/diwank/loopy-data/experiments/loopy-celebration-phrases-v23/held-sampling.json) · [Human-reference calibration](/home/diwank/loopy-data/experiments/loopy-celebration-phrases-v23/reference-sampling.json)

## Control and interruption

All ten held performances completed all three bursts. Increasing only arousal from 0.18 to 0.86 increased head rise, antenna excursion and peak antenna-spread speed in all twenty matched starting poses. Median height excursion rose from 10.3 to 13.7 mm and median spread from 87° to 115°. The larger gesture also took longer, 2.56 to 2.96 seconds. Visible movement first exceeded 2° on a rotational channel 40–100 ms after the supplied cue, with an 80 ms median. That timing starts after the semantic decision. [Arousal sweeps](/home/diwank/loopy-data/experiments/loopy-celebration-phrases-v23/arousal.json)

The gym issued a hold or a replacement curiosity request at 0.36, 1.52 or 2.68 seconds across ten poses. All 30 holds had zero measured drift after the 500 ms settling window. All 30 curiosity requests passed rehearsal on the request tick and produced at least 25° of movement on a rotational channel. Replaying an earlier request or duplicating the current one restarted zero superseded bursts. This exercises an explicit gym event and the shared simulator writer. It measures the time downstream of speech recognition, model inference and transport. [Interruption traces](/home/diwank/loopy-data/experiments/loopy-celebration-phrases-v23/interruptions.json)

The portable gym module reproduced all 30 held burst actions and submission ticks with the actual pose history and clock. All 50 held traces passed an independent path check across burst boundaries. Across 68 development and held renders, the MuJoCo audit found finite controls, no physics resets and no warnings. The 66 existing gym tests passed. [Gym module](../body-gym/body_gym/celebration_performance.py) · [Machine-readable scorecard](/home/diwank/loopy-data/experiments/loopy-celebration-phrases-v23/results.json)

The shared experiment archive is `/lambda/nfs/diwank-reachy-utah/loopy-celebration-phrases-v23/`. The motor head is opt-in for the research gym. The [matched Gemma E4B and Qwen3-Omni training comparison](body-gym-matched-acting-sft-2026-11-24.md) covers backbone selection and native Mac inference timing.
