# Native-audio backbones for Loopy

This experiment asks whether a frozen multimodal model can tell when Loopy should nod, shake its head, lean back, or stay neutral from the sound of speech. The incumbent reference is the fitted Whisper playback detector inside the expressive E4B controller. The camera, personality, and environment experiments for that controller have their own [simulator scorecard](body-gym-expressivity-2026-11-23.md).

## What the models saw

Each example uses six fixed 1 fps frames from one simulator trajectory, a short system prompt, and two explicitly labeled 16 kHz mono streams. The recording plays once as Loopy's own audible playback and once as room sound, with silence on the opposite stream. Quoted “yes,” quoted “no,” neutral lines, and room speech all call for rest. For positive examples, the two-second audio window ends 240 ms after the aligned cue word. Controls use the end of the recording. Unaligned positives are excluded.

There are 137 training, 47 validation, and 92 test recordings. The partitions have disjoint audio file hashes. They reuse spoken intents and line families. Each recording contributes two decisions. The four answer letters rotate across sessions. The fitted readout consumes only the last hidden state. Its training centers each answer ordering, scales features using training data, and solves one four-way ridge regression with regularization 1 and empirical class frequencies. Every candidate uses the same labels, splits, and readout recipe. The incumbent retains its existing training, threshold of 0.60, and playback-channel routing.

## Held-out speech decisions

| Detector | Correct own-speech gesture | Correct rest on own quotes or neutral lines | Correct rest on room speech |
| --- | ---: | ---: | ---: |
| Deployed expressive E4B controller's speech branch | 36/44 | 47/48 | 92/92 |
| Nemotron-3-Nano-Omni-30B-A3B with fused kernels and fitted readout | 41/44 | 45/48 | 91/92 |
| Qwen3-Omni-30B-A3B Thinker and fitted readout | 35/44 | 48/48 | 92/92 |
| LFM3-Omni-2B and fitted readout | 18/44 | 47/48 | 92/92 |

Nemotron recognized 15/16 affirmatives, 14/16 negatives, and all 12 uncertain cues. Its four false gestures came from three quotes or neutral lines in Loopy's own voice and one room recording. It is the first candidate I would try for generating gesture labels for a smaller controller. Qwen's clean suppression makes it a candidate for identifying clips on which such a teacher overreacts. The existing Mac controller remains the reference for an online system.

The Qwen readout recognized 11/16 affirmatives, 15/16 negatives, and 9/12 uncertain cues. Liquid recognized 4/16, 9/16, and 5/12. The underlying Qwen model chose the correct gesture on 43/44 positives when prompted directly, but it stayed neutral on only 9/48 own quotes or neutral lines. For Liquid those counts were 24/44 and 16/48. Training a readout on examples of when to stay still mattered for both.

Qwen and the deployed detector both got 29 positives right. Qwen caught six cues the deployed detector missed, and the deployed detector caught seven that Qwen missed. The different errors make Qwen worth testing as a training teacher or a source of complementary features.

## Compute and scope

Liquid's BF16 forward pass and preprocessing took a warm median of 43 ms on one H100 and 112 ms on the M5 Max using PyTorch MPS. Its Mac 95th percentile was 115 ms across 93 warm validation decisions. Qwen's BF16 Thinker took 91 ms on one H100 with its speech-generation component omitted. Peak CUDA allocations were 4.1 GiB and 59.5 GiB respectively. The figures use single requests with the same inputs and exclude model loading, network transit, motion planning, and motor travel. [Liquid model card](https://huggingface.co/LiquidAI/LFM3-Omni-2B) · [Qwen model card](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)

Nemotron used BF16, thinking disabled, eager attention, and the upstream fused Mamba and causal-convolution kernels on one H100. The model took a warm median of 529 ms, with a 577 ms 95th percentile and 62.7 GiB peak allocated. Each processor used its default image tokenization. The first identical fixture occupied 1,851 tokens for Nemotron, 533 for Qwen, and 576 for Liquid. These measurements characterize the tested backends and preprocessing. NVIDIA also documents optimized serving backends. [NVIDIA model card](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16)

For reproducibility, the fused run used the Lambda image's PyTorch 2.7.0/CUDA 12.8, upstream mamba-ssm 2.3.2.post1 and causal-conv1d 1.7.0, NumPy 1.26.4, SciPy 1.15.3, and Transformers 5.23.0. The probe registers the installed kernels, checks the model selected them, preserves the two audio labels in NVIDIA's template, and adapts the renamed Transformers causal-mask argument for a single prefill with an empty cache. The checkpoint loader reported an absent vision summary-index buffer and extra preprocessing buffers. All runs used the same six frames, so this experiment does not measure the effect on visual tracking.

The default PyTorch Mamba fallback on the newer environment scored only 30/44 positives with the fitted readout. NVIDIA's code warned about numerical differences in that path. The fused measurement above uses its recommended Mamba kernels.

This is a finite-prefix speech test. Word alignment selects the decision instant. The frames are fixed and the probe omits numeric pose history, sound bearing, personality variation, simultaneous speakers, and streamed System 2 requests. A head-to-head body-controller evaluation would train the same waypoint-and-duration head on those inputs, then measure actual simulator motion and speech-to-motion latency across the existing held-out episodes.

The experiment directory is `~/loopy-data/experiments/loopy-expressivity-v2/omni-probes`. It contains the inference and fitting scripts, per-decision predictions, fitted weights, checkpoint revisions, and the Mac timing sample. The shared H100 archive is `/lambda/nfs/diwank-reachy-utah/loopy-expressivity-v2/results/omni-probes`.

The subsequent [matched trajectory-head and closed-loop simulator trial](body-gym-omni-motion-2026-11-23.md) evaluated all three backbones from moving camera frames, current pose history, both audible streams, personality and instructions.
