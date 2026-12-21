# Selecting a Loopy System 1 checkpoint

We stopped after two supervised training runs. The second E4B checkpoint is the candidate for simulator trials. The v48 timing-only checkpoint remains the recommendation for everyday use. The new reader missed six of 26 unfamiliar tilt requests, below the 85% recognition target set before fitting. The two models use the same listening and speaking movements. [Selection criteria](/home/diwank/loopy-data/experiments/loopy-convergence-v50/protocol.md) · [Latest human listening preference](body-gym-listener-rhythm-2026-11-24.md)

## What was trained

Both runs start from 2,200 labeled instructions and 702 new examples of requests, negations, descriptions, quotations, deferrals and cancellations. They use 406 existing and 68 additional validation instructions. They update only the readout that decides whether Loopy should tilt its own head now. The established side, speed and size readouts supply the requested movement. The movement generator, E4B backbone, audio encoders and personality controls retain their prior weights.

The first fit used ridge regression on a frozen representation of the instruction. It accepted too many descriptions and other commands. The second used Gemma's instruction-tuned chat format, starting from its own Yes/No token scores, then learned one regularized correction from the same examples. The second fit also selected its acceptance threshold on validation. Neither fit used an LLM judge or online RL. The operator's slight preference for B is recorded once as a near-tie with a forced choice. [First fit](/home/diwank/loopy-data/experiments/loopy-convergence-v50/fit1.json) · [Final fit](/home/diwank/loopy-data/experiments/loopy-convergence-v50/fit2.json)

## Held instruction checks

| Body command reader | Correct side, speed and size on 285 requests | Unwanted tilts on 260 other instructions | Correct side on 26 unfamiliar requests | Unwanted tilts on 72 unfamiliar negatives |
| --- | ---: | ---: | ---: | ---: |
| Everyday v48 timing-only | 75 | 12 | 3 | 2 |
| Earlier v48 experimental reader | 262 | 11 | 5 | 0 |
| Convergence run 1 | 278 | 31 | 16 | 12 |
| Convergence run 2 | 275 | 7 | 20 | 0 |

These counts use the same live classifier entry point and batches. The 545 older utterances form a regression suite. The unfamiliar set holds out wording templates and objects from fitting. All six missed new requests had the form “Stay looking straight at this [object] while you tip your head [direction].” The older suite still includes turns confused with tilts. A separate reserve set, first evaluated after the last fit, produced 7/8 correct requests and 0/24 unwanted tilts. These small sets contain related paraphrases. [Matched language results](/home/diwank/loopy-data/experiments/loopy-convergence-v50/scores-run2-primary.json) · [Reserve results](/home/diwank/loopy-data/experiments/loopy-convergence-v50/scores-run2-reserve.json)

## Executed motions

On the Mac simulator, run 2 reached the intended angle for all six direct tilt requests. A quick, small left tilt reached −7.8° and settled in 1.12 seconds. A slow, pronounced left tilt reached −14.64° and settled in 4.22 seconds. For the six requests, the first 2° of movement came 20–80 ms later than the prior experimental reader in separate wall-clock playbacks. The negated ear movement and the description of a tilted cup each produced zero change in head roll. The controller did reject 22 and 10 proposed actions in those two trials. The earlier timing-only version had also rejected proposals in both situations. A request to flick an antenna while keeping the head steady induced 1.4° of roll, outside the 1° tolerance. [Measured Mac motions](/home/diwank/loopy-data/experiments/loopy-convergence-v50/mac-results.json)

In 19 paired body-policy replays, the candidate matched every sampled axis of the v48 timing-only trajectories. These covered four pleased-speaker recordings, a downcast speaker, neutral listening, holds, marked self-audio, missing speaker direction, two starting scenes each for the ginger and strawberry remarks, and attention to moving objects. Every admitted action passed independent rehearsal. These checks used a 4 fps room camera and a 50 Hz simulated writer. [Trajectory and gesture comparisons](/home/diwank/loopy-data/experiments/loopy-convergence-v50/behavior-comparison.json)

The Mac candidate is `~/loopy-body-gym/trial-v50-scope-r2`. The shared checkpoint is `/lambda/nfs/diwank-reachy-utah/loopy-convergence-v50/run2`. The companion experiment directory contains both fitted readouts, the frozen data splits, feature tensors, training scripts and evaluation records. A separate Mac suite passed 13/13 scenarios for direct commands, delayed camera input, busy inference, replacement, stop, expiry and repeat, with zero rejected proposals. [Command regression suite](/home/diwank/loopy-data/experiments/loopy-convergence-v50/guard-results.json)

The physical robot's last attended trial used an earlier listening controller. [Earlier physical observation](body-gym-physical-listener-2026-11-24.md)
