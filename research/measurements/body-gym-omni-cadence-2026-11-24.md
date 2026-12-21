# Backbone choice for Loopy’s local body controller

Gemma 4 E4B is the current choice for System 1 on the Mac. Qwen3-Omni-30B-A3B is the first candidate for a matched supervised fine-tune. The installed Gemma controller with its purpose-trained speech and command heads met 29 of 40 simulator objectives. Qwen matched Gemma at 27/40 when each used the same kind of trajectory head. [Original closed-loop comparison](body-gym-omni-motion-2026-11-23.md)

## Giving each controller the same decision delay

Nemotron’s measured inference took much longer than the other models. To see whether that accounted for its weaker control, I reran all four frozen backbones on the same eight episodes, charging every inference five 20 ms simulator ticks. Each model still encoded the camera, two audio inputs and current state on H100. The writer advanced the virtual body by exactly 100 ms while that result was in flight. I kept the fitted heads, room inputs, movement limits and 40 event objectives fixed. Each model observed the consequences of its own actions throughout the episode.

| Backbone with common head architecture | Earlier warm H100 median | Objectives with measured delay | Objectives with 100 ms delay |
| --- | ---: | ---: | ---: |
| Gemma 4 E4B | 110 ms | 27/40 | 26/40 |
| Qwen3-Omni-30B-A3B Thinker | 94 ms | 27/40 | 27/40 |
| Nemotron-3-Nano-Omni-30B-A3B | 529 ms | 20/40 | 18/40 |
| LFM3-Omni-2B | 44 ms | 22/40 | 20/40 |

Qwen’s original delay had already rounded to five ticks. All eight of its measured trajectories reproduced bit for bit. Giving Nemotron more frequent decisions raised admitted actions from 98 to 201. It gained three event successes and lost five. Both schedules found two of 14 scanning targets. This slowdown experiment for LFM and speedup experiment for Nemotron describe how the frozen policies behaved under that schedule. The actual measured warm inference times are in the second column. The installed Gemma controller uses different heads and role-specific delays, so it appears separately above.

The eight episodes cover four personality families. They include just one nod and one shake. A separate held-out speech test gives a better basis for choosing a training teacher. Nemotron correctly identified 41/44 own-speech gesture cues with a fitted readout. It also made four false gestures across marked room audio, quotes and neutral recordings. Qwen got 35/44 positive cues and remained quiet on all 140 controls. LFM’s native Mac speech-probe latency was 112 ms, and its full controller missed all four hold objectives under both schedules. [Speech decisions and timing](body-gym-omni-backbones-2026-11-23.md)

My choice is to keep the E4B student, train Qwen as the challenger on the same demonstrations, and use Nemotron to nominate speech cues for labeling. Human judgments of the resulting motion remain the test of expressivity. The six existing human-labeled clips already expose disagreement between two visual judges on disappointment and curiosity. [Mac controller and visual judge results](body-gym-posture-recovery-2026-11-24.md)

The replay script, outputs, and per-event comparisons are in `results/matched-cadence/` under `/lambda/nfs/diwank-reachy-utah/loopy-acting-sequences-v18/`. Pass the original `loopy-environment-v3/results/omni-motion` directory to `score.py` to reproduce the scores and the trajectory identity check. This run changed the simulated delay and kept model weights fixed.

The subsequent [matched LoRA fine-tune and offline RL experiment](body-gym-matched-acting-sft-2026-11-24.md) trained E4B and Qwen on the same audio, room images and verified gestures, then compared their measured movement and E4B’s native Mac response timing.
