# Curiosity and listening while Loopy speaks

B in the ginger video was the existing v28 celebration. The operator preferred it, and that movement and the previously preferred graded strawberry response are both present in the new trial. The trial adds a separate curiosity gesture to Gemma E4B. The Mac simulator can select it with `~/loopy-body-gym/trial-v30-curious-listener`. The interruption fix also applies when using v28 with the updated app. [Ginger comparison and human preference](body-gym-joy-movement-2026-11-24.md) · [Curiosity comparison with the original voice](/home/diwank/loopy-data/experiments/loopy-curious-listener-v30/music-box-comparison.mp4)

## What exploration controls

The previous four-teacher study produced 105 fully rehearsed side-to-side performances. I took the first three waypoints of each, varied exploration, arousal and valence independently, and rehearsed each resulting example. Of 2,520 attempts, 2,246 passed. A supervised ridge regression learned the three relative nine-axis targets and durations from the current pose, personality and mode strengths. The fit used 1,748 demonstrations. A separate 498 from later starting seeds selected the regularization strength. Gemma’s existing speech readout still chooses when to ask for the movement. [Protocol and splits](/home/diwank/loopy-data/experiments/loopy-curious-listener-v30/protocol.md)

The held test used 12 further starting poses, 10 personalities, two valences, two arousals, and two exploration settings. Each controller admitted 960 actions. The new head supplied 864, and the previously rehearsed library supplied 96 through the normal fallback. Repeating the candidate grid after a native numerical-library adjustment reproduced every reported movement measure. [Paired grid and fallback decisions](/home/diwank/loopy-data/experiments/loopy-curious-listener-v30/verification.json)

| Median measured excursion | v28 low | v28 high | Trial low | Trial high |
| --- | ---: | ---: | ---: | ---: |
| Head roll | 9.55° | 9.55° | 3.30° | 11.86° |
| Antenna spread | 20.98° | 20.98° | 18.56° | 32.68° |
| Horizontal head drift | 0.00° | 0.00° | 0.15° | 1.42° |
| Duration | 1.60 s | 1.60 s | 0.96 s | 1.36 s |

Exploration varied from 0.05 to 0.95 with the other inputs held fixed. Roll increased in 442 of 480 pairs and decreased in five. Positive valence increased mean forward reach in 476 pairs, with a median increase of 1.90 mm. Higher arousal raised peak head speed in 376 pairs, down from 454 with v28. That last control became less consistent. [Matched exploration strengths in the Mac simulator](/home/diwank/loopy-data/experiments/loopy-curious-listener-v30/exploration-strength.mp4)

## Interrupting Loopy

The original v28 app remembered which clause owned a continuing celebration or a graded pleasure gesture. Other single-burst gestures could continue after a playback cut. The app now tracks the owning turn and clause for these gestures as well. An interruption clears queued motion and invalidates an outstanding policy decision. The tests exercised a cut, a new instruction, camera staleness, and another speaking turn arriving while an earlier prediction was in flight. [App handling](../../src/loopy/motion/body_policy.py) · [Regression cases](../../tests/test_body_policy.py)

The comparison used the original code and v28 weights, the updated app with v28 weights, and the updated app with the new curiosity weights. Each playback cut came 200 ms after gesture admission. A separate challenge placed a speaking person 32° left or 34° right, 360 ms after admission. The table reports the Mac gym's 50 Hz measurements.

| Mac replay | Original v28 | Updated app with v28 | Updated app with curiosity |
| --- | ---: | ---: | ---: |
| Queued gesture remaining immediately after a cut, two trials | 1.39 / 1.39 s | 0 / 0 s | 0 / 0 s |
| Largest angular travel after 500 ms of settling, including antennas | 7.56° / 8.65° | 0° / 0° | 0° / 0° |
| Time to turn 5° toward a new voice | 1.88 / 1.82 s | 0.62 / 0.62 s | 0.60 / 0.60 s |

The H100 replays also showed zero residual travel after both cuts with either updated controller. A System 2 head-only hold arrested head motion in both Mac trials. The antennas moved up to 15.68° on one hold with the curiosity weights. These measurements cover a simulated bearing and two locations. [Native and H100 measurements](/home/diwank/loopy-data/experiments/loopy-curious-listener-v30/verification.json)

## What the motion communicates

I recorded 12 unscripted Gemini Live replies across six two-turn conversations. Two independent audio readers agreed that ten replies expressed investigation and two had another intent. Both main controllers made a curiosity gesture for seven of those ten on the Mac. One question triggered it nearly four seconds after speech onset, and three got another gesture or none. The two factual replies drew no curiosity claims. Both Mac controllers used graded pleasure for the strawberry line and the full celebration for the ginger line. Antenna spread excursions were 35.40° and 97.75°, respectively. [Audio readings and receipts](/home/diwank/loopy-data/experiments/loopy-curious-listener-v30/audio-votes.json)

On eight matched silent speech clips, GPT read the original movement as investigative once and the trial movement three times. Gemini gave neither controller an investigative reading. It called six of the eight trial clips still and two puzzled. On four streamed-state clips, both readers saw stillness at low exploration with the trial. Their high-exploration readings differed. The camera framing showed the robot against a plain background. A future comparison can give the robot and the viewer the same visible object of interest and measure whether its gaze reaches that object. [Individual silent judgments](/home/diwank/loopy-data/experiments/loopy-curious-listener-v30/gpu-films-ratings.json)

On six spoken Mac comparisons shown in both left–right orders, Gemini consistently preferred v28’s expression twice and the new movement once. It tied one and changed its answer with position on two. GPT consistently preferred v28 four times and changed with position twice. Gemini received the video with the original voice. GPT received timestamped frames and the transcript. On two identical-performance controls, GPT tied both expression and timing each time. Gemini chose a side once for expression and twice for timing. The new head stays opt-in. I would use the updated app with v28 for ordinary conversation. [Blind pair results](/home/diwank/loopy-data/experiments/loopy-curious-listener-v30/mac-pair-results.json)

A separate native Mac run used the ordinary Gemini Live app, an owned mock daemon, the Atlas library camera, and file audio. Loopy asked “Does it speed up when the sun hits it?” and admitted a curiosity gesture. A second voice started 160 ms later. Gemini signaled an interruption 242 ms after that voice began. Loopy turned 5° toward it in 778 ms and asked a follow-up about another magnet. When the playback-cut hook ran, the app had already cleared the trajectory. This run demonstrates the whole interaction. The matched gym cuts isolate the change in gesture ownership. One motor proposal was rejected during the conversation. [Live timeline and measurements](/home/diwank/loopy-data/experiments/loopy-curious-listener-v30/live-audit.json)

## Reproducing the run

The portable corpus contains the 2,246 admitted demonstrations, nine-axis ordering and units, all ten personality prompts, the seed split, and a NumPy refit. Refitting on a separate machine reproduced the regularization choice and weights to a maximum absolute difference of 7.6 × 10⁻¹². The full experiment also retains the original synthetic waveforms, decisions, source code and per-frame trajectories. [Download the 444 KiB training corpus](/home/diwank/loopy-data/experiments/loopy-curious-listener-v30/curiosity-corpus.tar.zst) · [Replay instructions](/home/diwank/loopy-data/experiments/loopy-curious-listener-v30/replay.md)

Across 88 H100 and 56 Mac episodes, every admitted trajectory checked by the independent writer rehearsal passed. The Mac rejected 11 proposals on each 24-episode main panel and eight on the eight-episode arbitration control. Forty-eight selected trajectories also completed a separate MuJoCo replay with finite controls and no resets or physics warnings. Across those videos, the largest per-axis 95th-percentile angular tracking error was 4.49° on the H100 trajectories and 4.15° on the Mac trajectories. The application suite passed 1,973 tests and skipped one. All 72 gym tests and 42 focused app tests passed. Native Mac matrix multiplication emitted numerical warnings in the first run. A check of the new motor projection across 2,471 demonstration and runtime-derived inputs found finite results and a maximum difference below 6 × 10⁻¹⁶ between the two implementations. The installed code uses the verified contraction.
