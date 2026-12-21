# Interaction timing and motion pilot

The [follow-up study](sequence/README.md) covers continuous conversations, learned timing, the adapter weights, corrections and style. [Watch the simulator with sound](/home/diwank/loopy-data/experiments/loopy-sequence-20261221/watch.html).

**Keep v62 live.** This experiment missed three [predeclared thresholds](plan.md). Everything in this package runs on files or the simulator. The checkout, installed Gemma adapters and live control path remain independent of the experimental bundle.

[Watch and score nine blind pairs](/home/diwank/loopy-data/experiments/loopy-ab-20261221/review.html) · [MP4](/home/diwank/loopy-data/experiments/loopy-ab-20261221/review.mp4) · [Key after scoring](/home/diwank/loopy-data/experiments/loopy-ab-20261221/review-key.json) · [Numerical checks](/home/diwank/loopy-data/experiments/loopy-ab-20261221/verification.json) · [Reproduction](reproduce.md)

## Results from December 20, 2026

| Measure | Reference | A + B | Criterion |
|---|---:|---:|---|
| Held-out activity loss, two channels × four horizons | 0.50168 | 0.45077 | 10.1% lower, missed 15% |
| False starts on quiet or wait cases | 2/23 | 2/23 | Unchanged, missed 30% reduction |
| Positive cases with a gesture | 41/54 | 41/54 | Within five percentage points |
| Positive cases with the intended gesture | 33/54 | 33/54 | Descriptive |
| Median paired jerk, reference and ideal linkage | 1.00 | 1.00 | Missed the 0.80 target |
| Median paired movement amplitude | 1.00 | 1.00 | Within 0.90–1.10 |
| Rejected for clearance | 6 | 6 | No additional rejections |
| Cancellation failures | 0/43 | 0/43 | Passed |
| Explicit holds with motion during the hold | — | 0/52 | Passed on reference paths |
| Additional p95 per proposal on Mac | — | 40.4 ms | Below 50 ms |

The labels come from the final v13 prefix annotations and the v45 listener labels. Scoring the script names instead gives one false start for each arm. Neither definition estimates false starts per hour. The review includes quiet and identical controls. X and Y were randomized separately for each scene. Human preferences have yet to be collected.

## A · Forecast activity from past audio

[Training](train_a.py) uses the future of each conversation as the label. The inputs are two separate 16 kHz channels in 100 ms blocks, with up to eight seconds of history. No dialogue generator is needed. WebRTC VAD marks 20 ms frames for the targets at nominal 250, 500, 1000 and 2000 ms. Short responses and floor changes are acoustic proxies. The isolated channels are cleaner than a real speaker playing into the robot microphone.

The [source manifest](/home/diwank/loopy-data/experiments/loopy-ab-20261221/gpu/stage_a/sources.json) records hashes and pinned revisions of [DataHive](https://huggingface.co/datasets/datahiveai/en-us-conversations-sample), [Perit](https://huggingface.co/datasets/perit-ai/perit-duplex-support-en) and [Open Yap](https://huggingface.co/datasets/TheAgenticDataCompany/open-yap-1k). All three are attributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We resampled, derived features and labels, and used both channel orders. The 97 conversations total 19.04 hours before swapping channels. The 66 training, 18 development and 13 test conversations are disjoint by speaker ID within each source. The 38,802 scored windows are correlated.

A causal transformer and GRU each ran with seeds 731, 937 and 1061. The transformer with seed 937 won on development loss. The original 36-state baseline learns probabilities from the current fraction of energy-active frames in each channel. A [stronger secondary control](vad_control.py) uses WebRTC decisions in the same table on the same splits. Its test loss was 0.49074, putting the gain at **8.1%**. The primary loss is binary cross entropy on the two future speech channels. A separate GRU predicts large head shifts on simulated telemetry. Its test loss was 0.119 vs 0.299 on simulated conversation and 0.412 vs 0.685 on tracking against training-set priors. This measures a proxy for attention and gives no evidence of real visual social understanding.

## B · Adapt a demonstrated movement

[Motion preparation](prepare_motion.py) combines 336 rehearsed performances, 576 simulated conversation sources and 23 public clips from [new emotions](https://huggingface.co/datasets/Anne-Charlotte/new-emotions), [Anne-Charlotte moves](https://huggingface.co/datasets/Anne-Charlotte/anne-charlotte-moves) and [thinking animations](https://huggingface.co/datasets/stellaaaa/thinking-animations). We split before mirroring or changing intensity, duration and origin. The 6,804 training, 331 development and 217 test examples are phases or variants. The test set contains 201 phases from one held-out rehearsal family and 16 variants of two held-out clips. Generalization evidence is narrow.

The [decoder](decoder.py) receives four coarse targets, current pose and velocity, duration, amplitude and a role. It learns coordinated offsets over 51 phase points on nine axes. This task assumes an available gesture plan. A lower reconstruction error alone does not show a more expressive gesture.

| Method | Development RMSE | Test RMSE | Public test subset |
|---|---:|---:|---:|
| Half cosine | — | 0.06974 | 0.05713 |
| Retrieve nearest training offset | 0.05841 | 0.06671 | 0.05825 |
| Residual network, seed 1061 | 0.02881 | 0.06605 | 0.06090 |
| Conditional flow, seed 937 | 0.02604 | 0.07327 | 0.06943 |

Each network ran the same three seeds. Development selected the flow model, which we kept for the paired evaluation. Its zero-noise prediction lost to retrieval on held-out movement. Four random draws increased the mean error to 0.07655. The residual model's small overall advantage did not extend to the two held-out public clips.

## What reached the simulated writer

The [panel](panel.py) used the installed Mac v62 worker with 60 playback and 17 listener clips, scheduled word availability, fixed centered attention, neutral starting pose and blank camera frames. The primary panel stops at the first proposal and compares identical decisions. The five arms were v62, A, a cubic curve alone, B and A+B. There is no continuous live conversation, queuing after a deferral or learned recovery policy in this panel.

[The trial](runtime.py) can defer an expressive proposal. It cannot invent one. Holds and cancellation take priority. The decoder projects its offsets back onto the existing sparse plan. It preserves ownership, final pose and hold intervals. We rehearse candidate references with cloned writer state, clearance, rate and inverse-kinematics checks. Fallback keeps the approved base reference. Only 9/43 motions used the decoder and all nine were playback gestures. The curve alone changed five. An exploratory quintic follow-up changed 11/43 and left median jerk unchanged. The simulator uses one 50 Hz writer with ideal linkage. MuJoCo then renders its controls. Tracking on the physical head remains unmeasured.

The [Mac benchmark](benchmark.py) pairs 129 warm CPU measurements with synthetic audio. It includes inference and path checks. The p95 for A's scheduling step was 1.49 ms. The total p95 for A+B was 59.56 ms versus 22.41 ms for baseline. The p95 of paired differences was 40.42 ms. Worker inference, device I/O and real scheduling delays are outside this comparison.

## Timing probes

* When the actual Gemma worker heard injected overlap it already withheld 29/32 proposals. Stage A deferred the remaining three. **All three shared one room recording.** Treat this as a diagnostic. The 32/32 deferrals in the primary audit use fixed proposals.
* Crossing 32 fixed proposals with 13 distinct room snippets produced 415/416 deferrals during overlap and 0/416 after 240 ms of silence. A 240 ms energy threshold gave 384 and 0. A 600 ms threshold gave 416 and 384. These controlled gaps were constructed offline. They do not establish whether a person wanted a gesture.
* After the same playful line, both versions made a warm response 1.68 seconds into [ezwa's public-domain laughter](https://commons.wikimedia.org/wiki/File:Laughter.ogg) and held through the silence condition. The existing listener proposed that response. The interruption scene injects cancellation 240 ms into the gesture. It tests stopping after cancellation, leaving detection latency unmeasured.

**Next experiment.** Keep the known gesture library. Compare Stage A in shadow mode against short energy windows on real, naturally timed overlaps, pauses and quiet turns. Collect blinded preferences and repeated performances of the same gesture with different timing. Use those pairs to learn onset, hold and recovery. The current data can teach the shape of a gesture but cannot determine the right social response.
