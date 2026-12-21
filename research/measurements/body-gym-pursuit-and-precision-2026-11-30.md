# Learned face pursuit, Mac memory, and Bolt E4B

The recommended opt-in Mac simulator checkpoint is `~/loopy-body-gym/trial-v53-mapped-pursuit`. Select it with `--body-controller gemma --body-face-follow` and the existing simulator configuration. It adds the learned face head and uses exact BF16 lookup from the local weight file. The companion `~/loopy-body-gym/trial-v53-face-pursuit` has the same 30 KB head and all 65 files of v52 verified by SHA-256. The mapped variant changes one checkpoint configuration flag. The physical robot received no commands during these experiments. [Experiment protocol](../body-gym/face-distillation-quantization-plan-2026-11-30.md) · [Checkpoint manifest](/home/diwank/loopy-data/experiments/loopy-face-distill-quant-v53/trial-v53-manifest.json)

## Face following

The H100 supervised fit used 384 teacher-driven episodes and labels from 256 additional student-driven episodes. The teacher ran Loopy’s actual face association, comfort zone, yaw feedback and damped follower. The fast training plant models angular camera feedback, dropout, actuator lag, and horizontal/vertical motion. A 64-episode development set selected the width and training strategy. The student is a small System 1 readout of recent detector boxes, confidence, current pose, velocity, age and ownership. Gemma’s backbone weights stayed frozen. The deployed readout proposes a yaw/pitch waypoint at about four updates per second. The existing writer supplies interpolation and immediately yields to another motion owner.

| Angular error on 128 held analytic episodes | Median | 95th percentile |
| --- | ---: | ---: |
| Tracking disabled | 14.55° | 30.55° |
| Existing tracker | 3.58° | 15.16° |
| Supervised imitation | 3.97° | 18.11° |
| Imitation plus student-state corrections | 3.20° | 17.74° |
| Same fit with the three preceding frames masked | 3.00° | 14.63° |
| Same fit with ownership masked | 3.27° | 19.58° |

Removing ownership led to 176 pursuit proposals during interruptions. The common execution gate suppressed all 176. Removing history helped on the analytic holdout and had mixed results on the separate 64-episode SDK panel. The largest repeatable problem was choosing a larger second face. The hybrid uses the learned aim for a single face and the existing association during ambiguity and for 0.75 s afterward. [Development and ablation data](/home/diwank/loopy-data/experiments/loopy-face-distill-quant-v53/fit/pursuit-results.json) · [First SDK evaluation](/home/diwank/loopy-data/experiments/loopy-face-distill-quant-v53/fit/sdk.json)

| 96 fresh SDK trajectories | Median error | 95th percentile | Median reacquisition | Yaw reversals per episode |
| --- | ---: | ---: | ---: | ---: |
| Existing tracker | 4.51° | 23.04° | 1.25 s | 0.71 |
| Learned pursuit alone | 3.44° | 23.97° | 1.13 s | 1.15 |
| Hybrid | 3.34° | 23.09° | 1.00 s | 1.10 |

All three yielded on every simulated interruption. On two-face episodes, the hybrid reduced the student’s p95 error from 29.36° to 24.13°. The existing tracker scored 24.25°. Across complete episodes the paired bootstrap 95% interval for the hybrid’s median-error difference was −1.30° to −1.02°, and for its p95 difference was −0.72° to +0.98°. The SDK trials derive boxes from noisy projected targets and feed measured forward kinematics back into the camera. They exercise real motion code with synthetic detections. Angular errors are measured while the target was visible and pursuit permitted. Reacquisition counts recovery to within 5° following at least two unavailable frames, censoring unsuccessful attempts at the episode end. More frequent direction changes are the remaining reason to compare the feel on hardware. [Paired traces and scores](/home/diwank/loopy-data/experiments/loopy-face-distill-quant-v53/fit/challenge.json) · [Tracking figure](/home/diwank/loopy-data/experiments/loopy-face-distill-quant-v53/fit/pursuit-comparison.png)

## Idle exploration and damping

A separate H100 head learned the largest inward glance and net torso relaxation over four seconds, averaged across three random teacher runs per starting state. Training used 768 states, validation 128, and testing 256. On trials where the teacher moved more than half a degree, mean absolute errors were 0.07° for the glance and 1.02° for torso relaxation. Masking ownership, visibility and settling increased those errors to 2.57° and 1.58°. The conditioned head still requested more than half a degree during 4 of 42 busy states. The trial therefore keeps the existing idle scheduler, clearance, gaze-preserving yaw redistribution and antenna sway in the writer. [Idle head ablation](/home/diwank/loopy-data/experiments/loopy-face-distill-quant-v53/fit/idle-probe.json)

## Bolt on the published GGUF

NVIDIA’s release contains a 6.18 GB Q4_K_M target and a separate 0.99 GB BF16 audio/vision projector (decimal GB). The DFlash file adds 0.74 GB. NVIDIA’s 4 GB designation describes a deployment configuration. File sizes, GPU allocations and total process footprint are different measurements. All experiments used the pinned target revision `0e5d71fc20036486786f71befa103d23a97b79b1`. [NVIDIA release](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB) · [Companion drafter](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash)

We converted Loopy’s existing rank-eight LoRA into GGUF and loaded it alongside that target in the publisher’s llama.cpp build b11459. On an H100, passing the same exact token IDs and applying the existing spoken-control head produced 30 correct answers on the 42-phrase challenge, including a hold misclassified as a release. With the actual projector loaded, changing the recorded image to blank changed the last-token embedding (cosine 0.980). Replacing the voice with silence also changed it (0.868). This checks sensitivity to both inputs in one example.

We then refitted the three-way spoken-control head on the native GGUF embeddings of the same 722 training utterances. The original sweep chose the ridge penalty and class-specific decision margins using 159 validation utterances. The frozen test contains 245 utterances and the separate challenge 42. With the untouched Gemma readout, native Bolt scored 169/245 on the test set and 30/42 on the challenge. The Bolt refit raised those scores to 238/245 and 39/42. Gemma’s corresponding fit scored 242/245 and 39/42. On ordinary speech the Bolt fit issued two false holds and four false releases across 128 negatives. Gemma issued one false release. This comparison measures decisions from microphone transcripts. [Bolt trained head and confusion matrices](/home/diwank/loopy-data/experiments/loopy-face-distill-quant-v53/bolt-readout/fit.json) · [Matched Gemma scores](/home/diwank/loopy-data/experiments/loopy-spoken-control-v28/fit.json)

The current motor path uses forward passes and numerical readouts. It generates zero output tokens. A separate H100 greedy-generation check reproduced both 64-token completions with DFlash and accepted 44/112 and 40/148 draft tokens. Target-only decoding was faster on both short prompts in this configuration. The first prompt of each fresh process includes warmup effects. [Generation measurements](/home/diwank/loopy-data/experiments/loopy-face-distill-quant-v53/native-generation.json)

## Apple Silicon replay

We captured 221 complete worker requests from the functioning v52 Mac simulator, including four directed movements, four playback/listening scenarios and two recorded-actor camera sequences. The captured room-microphone track was silent. Own-output audio was nonzero on 68 requests, and all saved camera and PCM arrays were finite. A separate reserve below exercises the room microphone. Every precision received the same ordered inputs, pose histories and audio. Only 17 reference requests emitted a new waypoint packet. A second BF16 process reproduced every packet. Numeric changes below 0.00001 in normalized targets or seconds were ignored for the comparisons. Changed plans were independently rehearsed from the corresponding measured starting pose. Timing includes worker transport and inference and excludes robot travel. The p95 values are warm-process screening measurements on one M5 Max. They are sensitive to machine load.

| Full 221-request panel | Changed packets | Active packets | p95 per request |
| --- | ---: | ---: | ---: |
| Gemma v52 BF16 | 0 | 17 | 370–453 ms across two runs |
| Gemma, exact BF16 per-layer table mapped from disk | 0 | 17 | 426 ms (434 ms through the packaged checkpoint) |
| Gemma, W8 text linears | 1 | 18 | 975 ms |
| Gemma, W4 text linears | 6 | 11 | 4,128 ms |
| Gemma, W8 per-layer token table | 1 | 18 | 493 ms |
| Gemma, W4 per-layer token table | 3 | 19 | 453 ms |
| Bolt BF16, transferred Loopy adapter and heads | 3 | 17 | 609 ms |
| Bolt’s published GGUF text values expanded to BF16 | 17 | 30 | 450 ms in the expanded-weight worker |

For the text-linear rows, 342 matrices containing 3.95 billion parameters executed via the packed PyTorch Metal kernels. Embeddings, audio and vision encoders, LoRA, and motor heads kept their reference precision. For the two lookup-only arms, only the 2.82-billion-parameter per-layer token table changed. The W4 lookup reduced sampled process footprint from 17.60 to 13.67 GiB, but one additional visual action differed by 12° of head movement on SDK rehearsal.

The Google QAT comparison used the official unquantized Q4_0-trained E4B base and Loopy’s existing heads. A 60-request balanced subset gave the original Gemma 429 ms p95. The Google QAT base at BF16 changed 5 packets and measured 397 ms. Packing its text matrices into 32-value symmetric four-bit blocks changed 5 packets and measured 3,383 ms. The native Metal kernel uses BF16 scales. These timings apply to the Loopy worker’s Metal kernels and that group layout. [Google QAT release](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-unquantized)

For the Bolt full-body comparison we restored all 719 published text tensors, including the shared KV shard, into the BF16 companion model’s layout. Transformers used its normal audio/vision encoders and Loopy heads. The GGUF contains 336 Q4_K, 42 Q6_K, two Q8_0, one BF16 and 338 F32 text tensors, plus generated rotary frequencies. The action differences were concentrated in the actor videos and the neutral strawberry audio episode. The expanded-weight timing measures the Torch worker. The native GGUF evaluation above separately exercised llama.cpp, the Loopy adapter and the actual released projector. [All paired outputs and SDK action differences](/home/diwank/loopy-data/experiments/loopy-face-distill-quant-v53/precision-results.json)

The exact lookup variant kept the 2.82-billion-parameter BF16 table file-backed and moved only the rows selected for each forward onto Metal. The normal opt-in checkpoint applied this before transferring the rest of the model. Peak sampled warm process footprint fell from 17.60 to 12.39 GiB (29.6%) and live MPS allocation after construction fell from 15.45 to 10.20 GiB. All 221 action packets were exactly equal in both the experimental and packaged runs. All ten forced multimodal hidden vectors in the experimental run were bit-identical to BF16. The BF16 reference p95 varied from 370 to 453 ms across runs, too wide to attribute the candidate’s 434 ms to a speed change. Full-model custom QAT was unnecessary for this result.

On the M5 Max the actual native Bolt GGUF scored 31/42 with the original spoken head and 40/42 with the H100-fitted head. Median native latency for one transcript embedding was 73 ms (p95 79 ms). This measurement covers the transcript only. Replacing the image or silencing the audio in a multimodal request also changed the native Mac embedding. [Native Mac measurements](/home/diwank/loopy-data/experiments/loopy-face-distill-quant-v53/mac-native/comparison.json)

On the same 42 transcripts, the expanded-weight Torch embeddings had median cosine 0.952 and minimum 0.893 against the native H100 GGUF embeddings. Kernel and execution differences can change decisions. A complete native llama.cpp motor-path replay remains unverified. [Cross-engine parity](/home/diwank/loopy-data/experiments/loopy-face-distill-quant-v53/bolt-hf-native-parity.json)

The 64-request microphone reserve used two held human voice recordings and loud/faint startle fixtures. Fifty-six windows contained room audio above 0.001 peak amplitude. Own-output PCM was silent. The mapped Gemma matched all 64 reference packets exactly. The expanded Bolt worker emitted the same number of active packets (18) but changed 14 decisions. The largest difference in a changed plan reached 12.0° of head motion on SDK rehearsal. The reserve measures how strongly the existing controller changes under a backbone swap with fixed sensor inputs. Expressive quality would require separate ratings. [Microphone replay results](/home/diwank/loopy-data/experiments/loopy-face-distill-quant-v53/microphone/precision-results.json)

## Reproduction

The private Texas archive is `/lambda/nfs/diwank-reachy-texas/loopy-face-distill-quant-v53`. It includes the saved worker payloads, trained heads, trajectory splits, native token panel, conversion receipt, and source snapshot. The first application run passed 2,063 tests with one skip. The final repeat passed 2,062 with one skip and missed the injected process pause in the existing E07 host-watch timing test. That test passed immediately in isolation. The Mac body-gym test suite passed 115 tests with 16 skips. The targeted pursuit and attention suite passed 50 tests. [Reproduction instructions](/home/diwank/loopy-data/experiments/loopy-face-distill-quant-v53/REPRODUCE.md) · [Mapped checkpoint manifest](/home/diwank/loopy-data/experiments/loopy-face-distill-quant-v53/trial-v53-mapped-manifest.json)
