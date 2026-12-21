# Loopy's timing and expression study

[Watch the comparisons locally](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/watch.html) · [The two conversations as an MP4](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/loopy.mp4) · [Reproduce](reproduce.md) · [Original gates](../plan.md) · [First pilot](../README.md)

**Keep v62 installed.** The most useful change in the simulator was letting a movement finish across punctuation in the same turn, while leaving it interruptible. Play the first conversation with sound. At 12 s the antenna tips cross on a doubtful answer. At 31 s one antenna droops as the head bows. In the second take the other speaker interjects and Loopy abandons the shake. These are my observations from watching the renders. No ratings from a human panel were collected.

The follow-up [Stage C comparison](../acting/README.md) trains a new rank-8 speech adapter, compares it to a smaller readout, and pairs that readout with learned puppy tilt and distance mirroring. Both optional models keep the installed v62 checkpoint.

## What to combine

Loopy already uses one Gemma 4 E4B backbone. **Keep the speech adapter and share its features for decisions about the same audible prefix.** Keep separate readers for explicit requests, perception and reaction timing. Keep the trajectory planner and a single writer. The [earlier study](../../../../measurements/gemma-expression-2026-12-20.md) found that a joint adapter could learn a gesture vocabulary, then respond to quotes, cancellations and ordinary speech. In the new recordings, even a correct decision could produce a long pause, an interrupted sweep, or an apparent answer opposite to what Loopy said.

I [inspected](adapters.py) the weights on the Mac and the GPU host. The v62 body and speech files are each rank 8, with 66 pairs of matrices targeting the attention query and value projections. Both copies match byte for byte between machines. **Every output matrix in the default body adapter is zero.** Its LoRA update `B @ A` vanishes. All 66 output matrices on speech have nonzero weights. On 22,471 usable public utterances, feeding the same speech prompt to plain Gemma and to the body setting produced byte-identical feature archives. The speech weights produced different features. This comparison isolates the adapters. The body heads, gesture library, sensory inputs and controller still affect the robot. I would leave the inactive adapter slot in place for loading compatibility. [Weights audit](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/variety/adapters.json) · [Feature hashes](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/variety/features.sha256)

* The [speech readout](gate.py) fits two seven-way linear classifiers and a selector on frozen speech features. A single matrix evaluates the 15 scores together. The training sources are the earlier speech prefixes and the older commitment data. The no-action option and the current prefix are important. A [temporary overlay](overlay.py) leaves the installed v62 weights and live app alone.
* The [forecast](forecast.py) estimates activity on both channels from audio already heard. It can help decide when to yield or wait. No model here generates dialogue, predicts a human's desired response or sees a scene's target label at inference.
* [Gesture planning](repertoire.py) combines recorded axis relationships, Gemma proposals and hand-designed timing. The [21-track archive](library.py) includes work by [Anne-Charlotte](https://huggingface.co/datasets/Anne-Charlotte/new-emotions), [Pollen Robotics](https://huggingface.co/datasets/pollen-robotics/reachy-mini-emotions-library) and [stellaaaa](https://huggingface.co/datasets/stellaaaa/thinking-animations). These tracks supply poses. They have no dialogue timing labels. The earlier learned residual lost to retrieval on the public movement subset, so the follow-up uses explicit retiming and [checked interpolation](continuous.py).
* A [single virtual writer](rollout.py) runs the actual body arbiter and kinematic checks at 50 Hz. Each replay retains previous pose, occupancy, cancellations and playback state. The simulator applies a 120 ms delay on a 240 ms grid unless specified. The live period is 250 ms with early wakeups. The plots and recordings use a MuJoCo model. Commanded motion, inferred linkage pose, actuator targets and physics output answer different questions. There was no physical trial.

## First comparison on the Mac

The [comparison](comparison.md) held the inflection version fixed before the remaining runs. Each arm made 11,421 decisions over 376 replays, including the five panels below. Some panels reuse material. The original test now serves as a regression set. Counts are separate by panel. A hit requires the **first** semantic tag to match. The half-movement measure checks whether commands reached half the intended excursion in its intended direction, including a later retry of the same gesture.

| Panel | Positive | First correct, v62 → inflection | Half movement | Unwanted tags on controls |
|---|---:|---:|---:|---:|
| Regression | 54 | 35 → 46 | 34 → 46 | 2 → 0 of 23 |
| Separate preference clips | 17 | 14 → 15 | 13 → 15 | 2 → 1 of 7 |
| Development lines | 24 | 22 → 21 | 22 → 21 | 1 → 0 of 12 |
| Additional scripts | 24 | 18 → 23 | 18 → 23 | 0 → 0 of 24 |
| Clause transitions | 24 | 16 → 20 | 11 → 16 | 0 → 0 of 12 |

On regression, Loopy started a tagged response on 44 → 51 of the 54 opportunities. Correct answers while speaking rose from 24 to 35 of 42. Listening stayed at 11 of 12. There were eight extra labels in each version. Direction or gesture switches fell from six to one. Six baseline scenes had rejected proposals and none of the candidate scenes did. No command movement appeared on the 23 inflection quiet cases. [Decisions and scores](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/pin/loopy-sequence-20261221/chosen.json)

On 35 shared correct cases, median jerk ratios versus v62 were 0.281 for commands, 0.278 for linkage estimates, 0.231 for actuator targets and 0.322 in simulation. Three simulated cases got worse. **Median movement size was 0.868**, below the required 0.90–1.10. These trajectories include different choreography. On 43 matched paths, a separate smoothing experiment reached only 0.979 in MuJoCo, and 1.006 with ±3 ms scheduling jitter. The big improvement cannot be attributed entirely to the interpolator. [Movement comparison](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/pin/loopy-sequence-20261221/chosen-movement.json)

On 18 matched moving situations with a cut, hold or in-flight cancellation, all 54 candidate runs stopped changing commands. Median simulated travel after a stop increased from 2.48° to 4.05° and median settling time from 930 to 1,050 ms. A second [retiming pass](recovery-plan.md) tested 569 freeze offsets on 29 matched development motions. Worst travel fell from 6.65° to 5.47° and the 95th percentile from 5.16° to 4.62°. This is a different comparison from the 18 moving situations.

## What the audio training bought

There is no requirement to train a model that talks. On separate audio tracks, the next few hundred milliseconds and the next speaker are observable labels. Stage A predicts future voice activity. Stage B can learn when to start, maintain or drop a movement, provided it sees the same prefixes, poses, cancelled starts and actual outcomes at training time. Exactly which movement communicates concern or amusement remains a separate choice. The public conversations have no paired Loopy body.

The training and validation setup reused 97 two-channel calls (19.04 hours, 66/18/13 split with disjoint speakers). The expanded experiments added training examples from 1,531 English sessions of [EmiliaDuplex](https://huggingface.co/datasets/AmphionLive/EmiliaDuplex) totaling 36.90 hours. The [design](expanded-plan.md) fixed the auxiliary sampling rate. Three seeds were compared on development data. Each row reports the chosen model on the original 13 calls and two [AMI](https://groups.inf.ed.ac.uk/ami/corpus/) meeting sets. The latter use headset channels, with additional talkers and acoustic leakage. These are repeated evaluations.

| Lower activity log loss is better | Calls | 6 meetings | 7 more meetings |
|---|---:|---:|---:|
| Original energy comparison | 0.50168 | 0.66328 | 0.62615 |
| WebRTC activity history | 0.49074 | 0.63626 | 0.57713 |
| Small audio model | 0.43919 | 0.56815 | 0.51221 |
| Small model trained partly on Mimi predictions | 0.43725 | 0.56409 | **0.50203** |
| Mimi with current features | **0.42016** | **0.56181** | 0.51251 |
| Mimi features one 100 ms step behind | 0.42183 | 0.56345 | 0.51025 |

[Kyutai Mimi](https://huggingface.co/kyutai/mimi) is a streaming neural audio codec. Here its frozen encoder supplied speech features. No audio was synthesized with it. Perturbing later input left the output through the chosen prefix identical on seven tests. The streaming comparison uses completed 40 ms encoder blocks. The delayed experiment combines earlier codec features with current inexpensive features.

Mimi cut loss 16.25% versus energy, but 14.38% versus WebRTC. The compact model used in the replays improved by 12.84% and 10.90% respectively. It beat WebRTC on all 13 calls with a call-level bootstrap interval of 9.98–12.80% lower loss. **It missed the original 15% gate.** Changing the forecast to a 36-state WebRTC lookup preserved all first gestures and their onsets on the 376 replays. Only one later semantic sequence changed. A better speech forecast did little for that particular controller.

There is a stronger signal at actual conversational boundaries. On 4,718 overlap onsets, predicting whether the new voice would continue yielded AUROC 0.570 for WebRTC, 0.785 for the small model and 0.799 for Mimi. On 1,045 pauses the corresponding values were 0.585, 0.689 and 0.775. See the [label definition](pauses-plan.md) and [full scores](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/gpu/expanded/hints/pauses.json).

### When to stop holding a listening pose

The [direct timing model](patience.py) chooses an extra 240, 480 or 720 ms of waiting at a pause. On the calls, it returned too soon in 45 of 360 continuations, compared with 46 for a fixed 480 ms wait. Its average wait was 458 ms. Compared with a randomized policy interpolating between adjacent delays at the same mean, the improvement was 2.04 percentage points, with a call-level interval from −0.62 to +4.68. On the meeting sets it was early 84 versus 92 of 358 and 120 versus 132 of 575. The last comparison had an interval of +2.27 to +4.11 points versus the equal-time control.

In 32 synthetic replays, the fixed 240/480/720 ms waits returned too early 8/5/4 times. The adaptive forecast did so 6 times. The direct timing model did so 4 times and chose the same return instant as the fixed 720 ms rule on 28 scenes. When the partner stopped, median time to start moving back increased from 958 to 1,198 ms versus fixed 480. The saved example is visible at the ferry pause in the first clip. On the paragraph example both versions relax while the speaker still has more to say. The listening clips deliberately pair a common audio lead-in with unrelated continuations to hold initial conditions constant. I would keep a simple listening delay. [Matched trials](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/synthetic/loopy-sequence-20261221/release.json)

## What changes in a whole conversation

The extra replays use an [independent setup](device-plan.md). The Mac was running a live worker, so I kept that session alone and ran the matching frozen Gemma and adapters on an H100 for **synthetic scenes only**. The smaller models still ran on the Mac. The writer and MuJoCo ran on Linux. No private recording went to the GPU machine. For both v62 and `deliberate` all 52 first labels agreed across devices. The full admission sequences matched on 51. On “Of course not” the speech readout on the H100 started the same shake 480 ms sooner and added a return. The v62 commands matched exactly in 45 scenes and the `deliberate` commands in 51. Keep comparisons within each setup. [Device check](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/synthetic/loopy-sequence-20261221/devices-prefix.json)

[The envelope](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/loopy.mp4) is one 14-line script performed twice. The second time, the partner interrupts the negative answer. There are six opportunities for a speech gesture and one neutral sentence per take. Each take was run at 120, 200 and 360 ms of simulated service time on a 240 ms grid, and again at 120 ms on an alternating 240/260 ms grid. These eight runs test sensitivity to timing. They are repetitions of one story.

* The answer about planting the seed in the sugar bowl should be a refusal. v62 chose a nod on “Certainly not” in all eight runs. The revised speech gate and the unfinished-word check selected a shake. The simulator showed it in all four uninterrupted answers. In the other four it was cut short, as intended.
* The original ownership rule cleared a speech movement at a new clause. With `resolved` all six intended gestures were selected on each take, but only **one of eight final nods** was visible to the movement detector. A separate return to neutral (`settle`) recovered three of eight.
* [Follow through](phrase-plan.md) keeps the already approved samples and their original clock across punctuation for up to two seconds in the same turn. The next phrase can cancel them and retains its own cue. All **eight final nods** were visible. On the orderly 120 ms take, the head tilt on uncertainty grew from 0.12° to 7.68°. The bow on disappointment grew from 0.51° to 10.28° with a 70° antenna drop. This change preserved the existing motion. It required no new dialogue model.
* In [Timed cues](tempo-plan.md), the first clear lift on “wonderful” in that take arrived 1.10 seconds earlier. The first 3° of lift took 480 instead of 720 ms from movement start. The controller also reduced two of the six repeated turns to listen. I preferred the friendly lift and the quieter listening. The bow arrived 660 ms later, lingered over the partner’s next line, and read worse to me. [All clocks and onsets](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/synthetic/loopy-sequence-20261221/story.json)

### Keep the movement interruptible

At first, two of four delayed copies of Loopy's own voice cut off the gesture. The [short echo check](reflection.py) estimates the contribution of a delayed, scaled playback signal to the recent microphone audio. It identified 768 of 768 clean copies and 768 of 768 noisy copies. All 768 mixtures with another voice and all 360 separate speech samples were allowed through. This covers the particular synthetic delays and mixtures, with no evidence yet for reverberant rooms or a real microphone.

At four points in the carried movements, the revised [interruption replay](interruption.py) matched the original prefix, left the four echoes alone, stopped for all four voices in 60 ms and produced zero further command changes on four cuts and four holds. Maximum simulated head travel after those last eight stops was 3.44° in `tempo`. This set tests speech handover. The comparison of 18 moving cases above covers other situations. [Individual interventions](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/synthetic/loopy-sequence-20261221/story-stops-tempo.json)

### Short answers

A word like “Yes” can be over before a regular decision arrives. Allowing another 200 ms of quiet caused premature nods on two of four paused negative answers. I dropped that rule. The [word experiment](word-plan.md) wakes once on a fresh audible word and waits at most 240 ms from the query for the same word to acquire final punctuation. A turn change, new words, a cut or loss of ownership invalidates the proposal. The `tempo` comparison also defers an unmarked autonomous accent before the first word of a transcript-enabled utterance. That removed one premature unlabelled nod, at some cost to unlabelled correct movements.

| Generated speech at 120 ms | v62 | Revised | Follow through | Word timing | Timed cues |
|---|---:|---:|---:|---:|---:|
| Correct first label on 40 ambiguous openings | 22 | 36 | 36 | 37 | 38 |
| Wrong first label on the same openings | 11 | 0 | 0 | 0 | 0 |
| First visible direction correct on 24 nod or shake openings | 6 | 22 | 23 | 21 | 23 |
| Correct first label on 20 expressive single words | 1 | 0 | 0 | 8 | 11 |
| Correct first label on 8 answers with a gap | 6 | 8 | 8 | 8 | 8 |
| Correct first simulated direction across 20 short directional cases | 5 | 10 | 10 | 15 | 15 |
| Command movement on 12 neutral single words | 0 | 0 | 0 | 0 | 0 |

Each direction score checks the first motion detected in the head trajectory, regardless of its label. The last directional row uses 12 one-word positives or negatives and eight gapped answers. The broader single-word set also includes doubt and curiosity. The recordings capture an asymmetric tilt for “Why?” and crossed antenna tips for “Perhaps”. “Correct” still goes by without a response. Word timing passed 40 stop cases and Timed cues passed 58, with matching prefixes, no new approvals or rejections and zero command drift. [Timing scores](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/synthetic/loopy-sequence-20261221/scores.json) · [Directional audit](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/synthetic/loopy-sequence-20261221/scores-motion.json)

At 200 ms of simulated proposal delay the isolated word score for `tempo` fell to 5/20. At 360 ms it was 0/20. For `word` alone it was 4/20 and 0/20. All eight gapped answers still worked with both versions. In [another four voices](extras.py), `tempo` got 8/16 of the familiar words and 10/24 of the new words, up from 1/16 and 1/24. All 16 full answers with a follow-up got their intended first gesture, up from six. None of the 16 neutral words had a named gesture. I found one unlabelled movement on “Ink”. I would preserve full-turn interruption and ignore a missed one-word cue once it has expired.

The [extra query at a phrase ending](boundary-plan.md) sometimes helped. At 120 ms it brought the bow forward by 640 ms in each version of the envelope conversation, with one additional decision in the orderly take. The lift arrived 180 ms later. At 200 ms it delayed those bows by 180 and 640 ms. At 360 ms nothing changed. On the alternating grid the bows were 400 and 440 ms earlier, but the lift shifted in opposite directions between takes. I would keep this as an experiment. A faster decision on a single line can also move the next decision point.

## When Loopy changes its mind

[Watch the ten comparisons](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/synthetic/loopy-sequence-20261221/reconsider-look/loopy.mp4) · [Per-scene measurements](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/synthetic/loopy-sequence-20261221/transfer.json) · [Interventions](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/synthetic/loopy-sequence-20261221/stops-revise.json)

The screen has four reversal scripts in four voices. On ten of 16 takes, a gesture had already started before the contrary word. On the other six, the second meaning can be the first actual response. I counted the second gesture separately. A first-label score penalizes a controller for skipping directly to the corrected answer.

| On 16 reversals | Timed cues | Re-read the new clause | Also replan at handoff |
|---|---:|---:|---:|
| Second meaning approved and visible | 5 | 13 | **15** |
| Of the ten already moving, changed visibly | 0 | 8 | **10** |
| Of those ten, gained at least 3° farther in the old direction | 8 | 4 | 3 |
| Rejected proposals | 0 | 7 | 0 |

[Reconsideration](correction.py) requests a fresh read of audible evidence during a carried gesture. A change requires the opposite intention, an active turn and the same phrase at handoff. The first version tried to replace a shake with a nod while the head was still turned. It incurred seven rejections in six scenes. Recomputing antenna travel from the current pose and allowing the nod to recenter yaw only when the shake already owned it removed those rejections. No switch occurred on the 16 non-reversing follow-ups. All 40 cuts and holds during proposals or movement preserved the pre-interruption commands with no subsequent command drift, approval or rejection.

The visibility count uses the existing nod and shake detector starting at the handoff pose. A change to a lift or bow requires at least 3° of pitch travel in the new direction. Command and MuJoCo results both matched on 15. Old-direction travel measures the increase after the contrary word for 600 ms or up to the handoff, whichever comes first. These thresholds cannot establish that a viewer understood a gesture or that it was timely.

**My read of the video.** The clearest difference is at 40–41 and 46–47 seconds. On “that's fantastic news” the old version stays bowed with an antenna nearly horizontal. The revised one tips up and spreads both antennas. The reversal into a nod at 20 seconds is subtler. The quick opening “Yes. No, wait” still looks late. Both versions give only a nod in the first scene. Clips 6, 9 and 10 show how little changes when the original gesture was already suitable.

## Can the speech pass also choose a style?

I tried the released [Reachy gesture classifier](https://huggingface.co/HuggingFaceM4/reachy-gestures), then trained [linear heads](fit_style.py) on [the associated public corpus](https://huggingface.co/datasets/HuggingFaceM4/reachy-gestures-data). The [method](shared-plan.md) uses the 23 labels for the robot's own speech. I froze Gemma, compared English-only and multilingual training at three seeds apiece and chose by English validation. Five out of 20,323 training sentences could not be used with the speech adapter's input limit. All experimental heads below use the same target distribution. It allocates 65% to the favorite label and 35% uniformly to valid answers.

| Acceptable on English speech | Validation | Generated test | Natural text | Hard cases |
|---|---:|---:|---:|---:|
| Published int8 model | 237/254 | 58/66 | 37/37 | 46/55 |
| Plain Gemma or v62 body with a fitted head | 206/254 | 39/66 | 36/37 | 35/55 |
| v62 speech with three features | 233/254 | 52/66 | 33/37 | 50/55 |
| v62 speech with two word features | 232/254 | 53/66 | 34/37 | 45/55 |

These use the 0.4 action threshold. The natural text contains 31/37 stillness-only examples. The three-feature model reacted on three, the published model on zero. There were no normalized training repeats within these English speech splits. The multilingual natural speech test has six repeated rows. The speech model's batched output matched one-example inference on 406/412 English decisions, versus 393/412 for the other Gemma settings. Compare the actual replay, especially near a threshold. [All languages, favorites, coverage and errors](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/variety/comparison.json) · [Two-feature model](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/variety/focus/selection.json)

I also used both heads of the published classifier on the authors' splits. On 104 English natural-text rows it gave 96 acceptable answers. Acting at the first above-threshold prefix took that to 87 and raised unwanted starts from 2 to 9 of 76. On Loopy's own generated speech, applying it at sentence end as a new trigger would have responded on 4/18 and 2/7 lines marked for waiting. [Prefix diagnostic](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/variety/official.json) · [Loopy scripts](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/variety/loopy.json)

### What the earlier words change

The usual speech pass reads the last model position, the last audible token and the sum of audible token states, each normalized. The appended instruction comes after the words. A [two-vector head](fit_focus.py) omits the instruction position. It can pool the token states of one short, already audible opening, within a second of the next clause starting. It checks the tokenizer's prefix boundaries. This requires no other Gemma forward. On 313 eligible-length English lines extended with the same short continuation, [272 qualified](focus.py) and [270 gave the same decision](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/variety/focus/agreement.json) as a pass on the opening alone. The largest probability change was 0.0504. The remaining 41 included multi-sentence and incompatible boundaries.

The [motion variants](accent.py) combine retimed excerpts from [Pollen Robotics](https://huggingface.co/datasets/pollen-robotics/reachy-mini-emotions-library) and [Anne-Charlotte](https://huggingface.co/datasets/Anne-Charlotte/new-emotions). They change roll, pitch and both antennas only after Gemma proposes a positive gesture. A style can never authorize a movement. If the selected variant cannot pass its preliminary check, the original proposal remains available. Every handoff still goes through arbitration and validation.


### Which gestures did it actually change?

[Watch the same words with different motions](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/watch.html#style-look/1) · [Second voice pair](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/watch.html#next-voices/1) · [First panel](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/synthetic/loopy-sequence-20261221/styles-palette.json) · [Second panel](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/synthetic/loopy-sequence-20261221/styles-registers.json)

I wrote two sets of 12 positive utterances, 6 quotations or reports and 6 factual lines. Each line has two synthetic voices. The second set changes both text and voices. The six desired readings are achievement, wonder, fondness, relief, gratitude and amusement. These are my labels. A correct style here means the requested variant made it into the controller. It takes a separate viewing to judge how it looks. Counts are out of the **24 desired gestures**, including misses by Gemma.

| How Loopy chose the style | First set, matched / applied | New voices, matched / applied |
|---|---:|---:|
| Three speech vectors, conservative threshold | 2 / 2 | — |
| Published classifier, conservative threshold | 6 / 7 | — |
| Whole turn, shared features | 10 / 10 | — |
| Whole turn, shared features at 0.4 | 14 / 16 | 10 / 10 |
| Opening, published classifier | **19 / 19** | **12 / 12** |
| Opening, two speech vectors | 18 / 18 | 8 / 8 |
| Opening, two vectors with corrections (`expressive`) | 18 / 18 | 8 / 8 |

The motion gate already limited the available choices. On both sets **all the standard-timing variants had the same gesture and start list**. The right first gesture occurred 20 times on set one and 12 on set two. Neither set had a control that moved or a rejected proposal. One head can reuse the Gemma speech pass at low cost. The released classifier is the stronger choice on these two screens if that extra dependency is acceptable. Do not use it alone to trigger a movement. [How the comparison was set up](variety-plan.md)

My favorite result is the close-set antennas and little lean on the blanket and the crooked pottery ducks. It is easier to read than a wide happy sweep for every compliment. Wonder leaves one antenna upright. Relief looks more like an inward breath. The laugh is much less convincing. Loopy looks baffled by “What a weight off my mind” and stays still for “It worked!” in both versions. Those errors happen before the style choice.

### Why I would keep the slightly later response

[Early cues](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/watch.html#early-look/3) · [When waiting wins](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/watch.html#why-wait/1) · [Timing measurements](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/synthetic/loopy-sequence-20261221/delivery-palette.json) · [New voices](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/synthetic/loopy-sequence-20261221/delivery-registers.json)

[Expressive](expressive-plan.md) combines timed gestures, corrections and the two-vector style head. [Early cue](pickup-plan.md) adds one fresh decision on hearing the next word after a short opening. [Visible onset](delivery.py) requires at least 3° of head travel or 10° of antenna travel lasting three 20 ms samples in MuJoCo, measured from the first admitted pose up to the next movement. The landmark is the end of the marked expressive words. It is only used in evaluation.

| Paired comparison | Expressive | Early cue |
|---|---:|---:|
| First set, median landmark to admission on 20 shared successes | 664 ms | 250 ms |
| First set, median landmark to visible response | 1,028 ms | 604 ms |
| New voices, median to visible response on 12 shared successes | 604 ms | 604 ms |
| New voices, correct first / 24 | 12 | 14 |
| New voices, matched style / 24 | 8 | 10 |
| Changes of mind, corrected gesture visible / 16 | **15** | 12 |
| Already moving at the correction, visibly reversed | **10/10** | 10/13 |

The faster decision got the piano tilt into the sentence, followed by a second, smaller head tip. It still took until the punchline of the parrot joke to get a reaction. On the new voices two fond responses came 340 ms earlier and “That's hilarious!” got both missing reactions. The crow joke gained movement while the narrator's report stayed quiet. On three takes of “That's great! Oh no, I read it upside down,” accepting the positive proposal carried it into the new clause. The slower version let the first proposal expire and went straight to disappointment. This is why I would keep `expressive` for further simulation. All 72 positive style interruptions and 40 correction interruptions per version reproduced their reference prefixes and had zero subsequent drift, admissions or rejections. These tests check commands. Physical stopping distance remains unmeasured.

## From the first comparison to Playful

[Playful and Vivid, four examples](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/playful.mp4) · [Two conversations through Playful](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/synthetic/loopy-sequence-20261221/play-session/loopy.mp4) · [Next study with new weights](../acting/README.md)

The earlier Expressive model changed which move Loopy chose. On the first 60 generated utterances it raised correct first decisions from 23/42 to 34/42 and reduced responses in the 18 quiet trials from two to zero. On the 24 new voices the corresponding results were 14/17 to 15/17 and two to one of seven. These are synthetic prompts with reference stances. A quoted character can make a perfectly reasonable acting choice count against a stance label.

Vivid changed the performance of an existing choice. Across 252 matched gestures in 352 replays the median simulated head travel in the opening 600 ms went from 4.59° to 7.44°. The median peak went from 8.40° to 11.56°. Median relative jerk was 1.22. We checked 72 style interruptions and 40 corrections without subsequent command drift. In the conversation cut tests, continued head travel after cuts and holds increased from 3.27° to 4.66° at the maximum. These are commands and simulator results. Real hardware can travel farther.

The owner saw a clearer nod in the stained glass scene and little change in the other three. Playful therefore adds a double take, a character turn, a more visible ear accompaniment and a way to finish a beat across punctuation. It still uses the installed v62 weights. The first four-scene Playful review compared Vivid predictions on the left with v62 and this new local performance layer on the right. That edit changed two things at once. In a separate trial using the same learned Vivid decisions on both passes, the library quote stayed quiet. That was an important reason to train the next controller.

### Matched Playful replay

We replayed 9,000 v62 proposals over 308 timelines using the original and Playful performance layers. The model proposals were held fixed as the poses diverged. Motion changed on 124 timelines. Playful changed the shape of 133 gestures and added 15 asides, eight quotes and seven double takes. One double take displaced a later pleased reaction. There were 68 continuations over a clause boundary. Of 64 formerly truncated gestures, only two were still ending early, by at most 60 ms. The same 26 repeated clearance refusals appeared on both arms. These are proposal counts.

| Matched performance over 196 gestures | Original | Playful |
|---|---:|---:|
| Median opening head travel | 2.92° | 7.27° |
| Median peak head motion | 3.87° | 8.64° |
| Median antenna excursion | 20.5° | 46.7° |

The median paired motion-size ratio was 1.78 and relative jerk was 1.64. The faster, larger response is intentionally brisk. A private per-rehearsal cache reuses identical clearance queries while preserving independent histories and the original bounds. Across 148 Mac events the p95 extra evaluation cost fell from 41.6 to 13.2 ms. Total local performance checking was 50.45 ms at p95, excluding Gemma and thread scheduling.

Watching the longer comparisons, I could see the head cock into the envelope question and the low ear at the broken pot. During the interruption the body settles, and quite a few ordinary words still share the original pose. This is a useful way to review whether the new range works over a complete turn.
