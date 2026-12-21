# Training Gemma to produce speech-linked body movements

The speech-motion student takes Loopy’s available playback words, personality prompt, measured nine-axis pose and numeric affect. Gemma predicts an action family and acting style, then a learned head supplies continuous motor targets and transition times for up to four waypoints. Each family and style has a demonstration-derived joint mask, waypoint count and reference trajectory. The network predicts the numerical difference from that reference. Existing audio audibility and utterance tracking determine when the speech branch is eligible. The room camera, microphone waveform, autonomous scanning and System 2 commands belong to the wider controller. Their policies were outside this training run.

A three-reply comparison uses the same newly recorded audio, starting conditions and measured simulator poses for both models. The clips were fixed before scoring. [Watch the learned head alongside the retrieval controller](/home/diwank/loopy-data/experiments/loopy-gemma-actuator-sft-v9/gemma-sft-replay.mp4)

## Backbone and training

The first run used the existing `google/gemma-4-E4B-it` adapter as the starting point. It continued training 2,269,184 query/value LoRA parameters on H100 plus a new output head. A matched frozen-backbone run trained just the head. The frozen and adapted runs used 2,700 sampled word, motion and personality combinations, covering 1,461 distinct utterances. On 262 full-utterance validation combinations with disjoint wording, semantic accuracy reached 68.7% and 81.7% respectively. The pose labels in this validation come from the training library. Novel starting poses are evaluated separately.

Two further SFT runs paired 8,100 examples with 5,175 distinct full utterances and independently labeled partial-word sequences. A fragment can teach the model to wait when the later words that identify an emotion are still inaudible. In the final run, nods and shakes are encoded relative to the measured starting pose. Mirrored shakes share a canonical first direction. Each action family has its own continuous output layer and times are decoded on the writer’s 25 Hz waypoint grid. The training split uses simulated, previously verified trajectory demonstrations. The controller rehearses each generated trajectory again at admission.

| Speech-motion policy | Correct measured outcomes on the 96-recording comparison | Clean shakes |
|---|---:|---:|
| Frozen Gemma, supervised head | 45/96 | 0/12 |
| Gemma LoRA SFT on full utterances | 55/96 | 0/12 |
| Gemma LoRA SFT with partial-word supervision | 72/96 | 0/12 |
| Partial-word SFT with pose-relative decoding | 90/96 | 11/12 |
| Existing speech classifier and retrieval controller | 96/96 | 12/12 |

On one failed initial shake, yaw went from 0° to −15.5° and finished near −10.5°. The relative representation makes the return-to-origin part of the target consistent across starting poses. The final model also changed the family-specific head and duration quantization, so the gain cannot be attributed to one edit alone. On the other three 96-recording panels the final student scored 85, 73 and 82, compared with 89, 86 and 89 for retrieval. Five clearance or timing rejections occurred on one ordinary-panel recording. The writer kept those proposals out.

## Prospective test and native timing

After training began, Gemini generated nine new sessions on three new topics in three voices. We saved PCM and incremental transcripts. GPT-5.4 rated the resulting 72 utterances from their words alone, without motion, prompt or model identity. Its labels differed from the requested intention twice. On the scored words the pose-relative SFT model achieved 70/72 and retrieval 71/72. On the requested intentions they scored 69/72 and 71/72. Both had zero rejected paths on the prospective panel. This is a close result on short single replies under one family of simulator conditions.

The native Mac timing probe used eight full utterances and eight partial ones from one recording session, loading the trained adapter and motor head into the existing Apple Silicon environment. Warm median tokenization, inference and numerical decoding took 60 ms over 15 calls. The first call took 5.25 s. The measurement omits audio buffering, image processing, IPC, path rehearsal and motor travel. The speech-only student remains an experimental checkpoint. The existing simulator controller still serves live sessions.

## Distillation and preference optimization

TRL’s experimental SDFT trainer samples action tokens from a student prompt. A demonstration or other privileged context lets a teacher score those same tokens, providing a distribution to distill. The existing motor head emits continuous waypoint arrays directly. A separate token-level probe presented seven shuffled action choices to the previous Gemma adapter. It identified the intended action on 49/112 examples from words alone, 57/112 with a matching numeric demonstration and 45/112 with a mismatched one. The demonstration provided some signal. An action vocabulary with a stronger teacher would make a better first TRL experiment. [TRL trainer documentation](https://huggingface.co/docs/trl/main/sdft_trainer)

The offline preference run starts from the selected pose-relative SFT weights. It uses 65 pairs from earlier silent video trials. Each pair starts at the same pose under the same personality, passes the simulator and contains two measured retreats. Gemini read exactly one member as doubt. Rebuilding each action reproduced the original judged trace hash. DPO adjusts only the uncertainty rows of the motor head with a fixed-variance Gaussian action likelihood, using the SFT model as reference. We used 43 unique pairs for training and 22 from other starting poses for validation. Repeating a pair with five training utterances adds linguistic contexts, not additional visual judgments. The validation preference loss fell from 0.693 to 0.666, but the fraction of held-out preferred movements ranked first stayed at 45.5%. The actor never calls an LLM during deployment.

Earlier experiments compared the same small action head across E4B, Qwen3-Omni, LFM3-Omni and Nemotron. Qwen and E4B each met 27/40 full-episode objectives, LFM met 22 and Nemotron met 20. LFM had the lowest H100 latency and Nemotron the lowest single-trajectory error. Gemma already had a Loopy adapter. These results support Qwen as the first alternate backbone for a matched training run. [Matched backbone comparison](body-gym-omni-motion-2026-11-23.md)

## What viewers can read from the motion

A silent Gemini video read covered all 34 prospective replies independently labeled as curiosity, doubt, delight or disappointment. It recognized 19/34 reference performances and 12/34 learned SFT performances, including 5/9 versus 1/9 for doubt. It called zero of eight delights correctly for either model. Windows were aligned to the same reference admission for each pair and rendered at the same scale. Retrieval produced 32 distinct rendered traces and SFT produced 34. Matching a numerical body-motion threshold often falls short of conveying an emotion. These automated labels still need human calibration.

We then tested the preference update on 30 previously unused starting poses, spanning all ten personalities and three arousal levels with real held-out uncertainty utterances. The SFT and DPO models each produced 30/30 measured retreats and zero rejected paths. The independent video read classified 13/30 SFT movements and 11/30 DPO movements as doubt. Both models scored 70/72 on the speech rollout against the actual spoken words. This preference pilot provides no evidence to choose DPO over ordinary SFT. More independent, human-calibrated readability comparisons are the priority before scaling this reward.

The reproducible SFT, preference and evaluation scripts, checkpoints, recordings, rating receipts and traces are in the [local experiment](/home/diwank/loopy-data/experiments/loopy-gemma-actuator-sft-v9). A checksum-verified copy is stored under `/lambda/nfs/diwank-reachy-utah/loopy-gemma-actuator-sft-v9/results`. The earlier performance bank used as training data is archived under `/lambda/nfs/diwank-reachy-utah/loopy-personality-uncertainty-v8/results/checkpoint`.
