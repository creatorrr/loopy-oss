# How much do the antennas contribute to curious attention?

The operator saw both versions of Loopy as good and very similar, with a slight preference for A if pressed. A was the v31 visual-interest controller. B was the early v32 version with a learned antenna accent. Both looked toward the first moving toy and missed the second. They rolled their heads almost identically. Across the two events, the difference in antenna excursion averaged 3.9°, the smallest of six scene arrangements. Excursion here is the peak-to-peak change in each antenna angle, averaged across the two antennas. This single human review is held out for evaluation. [Original clip](/home/diwank/loopy-data/experiments/loopy-object-expression-v32/curiosity-comparison.mp4) · [Recorded feedback and presentation key](/home/diwank/loopy-data/experiments/loopy-object-expression-v32/human-review.json)

## Matching the head and torso

Each of the six scenes provided two 6.4-second Mac simulator trajectories. For each trajectory we copied the other controller’s two antenna channels while preserving the timestamps and seven other pose channels. All 12 resulting trajectories passed the motion validator. An independent MuJoCo replay measured a maximum change of 0.003° in the windowed gaze-error metric and 0.016° in head roll across the 24 toy events. Both antennas stayed in frame throughout. The comparison linked here uses the scene with the largest measured difference among those where both controllers tracked both targets. Antenna excursion differed by 31° on average across the two events. The clip pairs the two antenna movements with the same v31 body trajectory. [Matched six-second replay](/home/diwank/loopy-data/experiments/loopy-antenna-comparison-v33/antenna-comparison.mp4) · [Event measurements](/home/diwank/loopy-data/experiments/loopy-antenna-comparison-v33/measures.json)

## What the blind readers could distinguish

Each reader saw the same 12 matched comparisons twice, with the clips switching sides. A consistent choice required both orders to yield the same answer. Gemini saw silent video at 12.5 fps. GPT saw 24 ordered frames per clip. Both could answer “equal” or “neither.”

| Across 12 matched comparisons | Consistently preferred v31 | Consistently preferred v32 | Equal twice | Answer changed with order | Called difference clear twice |
|---|---:|---:|---:|---:|---:|
| Gemini 3.8 Flash | 3 | 5 | 0 | 4 | 10 |
| GPT-5.4 | 2 | 6 | 1 | 3 | 1 |

Both readers picked the reviewed curiosity movement over a still robot in both orders. Gemini returned “equal” on all four identical pairs. GPT returned “equal” on three and chose a side once. The two readers consistently preferred the same antenna movement on only two of the 12 matched comparisons. Even on the 31° example they preferred opposite versions. These data support exposing antenna strength as an expressive control. They give little basis for rewarding a larger movement by default. The human judgment applies only to the original unmodified comparison. [Scores by scene and order](/home/diwank/loopy-data/experiments/loopy-antenna-comparison-v33/scores.json) · [Evaluation set with 30 presentations and checksums](/home/diwank/loopy-data/experiments/loopy-antenna-comparison-v33/perception-eval.tar.zst)
