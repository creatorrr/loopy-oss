# Learning when and how to follow a face, and measuring Mac inference

Record the protocol before fitting. Use v52 as the expressive policy reference. Keep the physical robot tucked. The two experiments can finish independently.

## Face pursuit

1. Use the current face follower as the imitation teacher. Record causal detector observations, target age, body orientation, motion ownership, teacher actions, student actions, and the resulting camera direction in simulation. Include lateral and vertical travel, pauses, occlusion, side exits, tracking noise, awkward starting orientations, and speech or sound interrupting a track. Hold out whole trajectories and random seeds.
2. Compare an inactive controller, the existing teacher, supervised imitation, and imitation with teacher labels on states the student visits. Ablate history and interruption information. Use development rollouts to choose among a small sweep, then evaluate the selected candidates once on the same held-out trajectories.
3. Compare tracking error in degrees, reacquisition, false pursuit during interruptions and absence, and motion reversals. Inspect errors by scenario. A candidate should improve materially on inactive tracking, stay close to the teacher, and yield promptly. Keep a single writer and the calibrated fast stabilization loop. Keep the candidate opt-in until a separate attended comparison.
4. Treat gaze-preserving head/body redistribution and exploratory glances as low-priority options. Random idle actuator commands make ambiguous imitation labels. Keep them outside the pursuit targets and check interruption and off-center poses explicitly.

## Apple Silicon precision

1. Replay identical observations through the native v52 policy on the Mac. Keep inputs, adapter, action heads, decoder, and thread settings fixed. Run separate processes with a warmup for each precision. Measure latency per decision, memory, output validity, and paired motion differences.
2. Compare the existing precision with 8-bit and 4-bit packed text linear weights. Check what actually executes on Metal, and record layer coverage and unsupported operators. Include speech and visual actions in the replay. Treat a short timing suite as a screening experiment.
3. If four-bit changes behavior, evaluate the official Gemma QAT base with its intended Q4_0 representation when accessible. Check transfer of the existing adapter. Try a small readout repair before a custom backbone QAT run. Only spend a training run on custom QAT with a reproducible behavioral regression and a useful native memory or latency gain.
4. Retain the current runtime default unless the candidate preserves cue responses, has no material motion regression, and improves p95 latency or resident memory by at least 20%. Record exact formats and artifacts so the decision can be repeated.

## Independent simulator check

After the first synthetic holdout, compare the preselected full-history readout and its current-frame ablation against the teacher and inactive tracking in the production motion loop with SDK forward kinematics. Use new seeds 16000–16063, pair starting poses and observations, and include off-center torso poses. Record measured rather than commanded gaze. For a possible simulator trial prefer a simpler head only if it preserves tracking, yields on every interruption, and does not increase the teacher’s p95 angular error by more than 2°. Leave autonomous idle scheduling independent in this experiment.

A two-face failure on the initial holdout motivates one hybrid. Keep the learned proposal for a single face. Give the existing spatial-continuity tracker authority during ambiguity and for 0.75 s afterward. Compare hybrid, unassisted student and existing teacher on fresh SDK seeds 24000–24095. Use the previously selected full-history student. Report results on the distractor subset as well as the full panel.

## Idle behavior ablation

Run one separate supervised probe for how far to glance inward and how much opposed torso/head yaw to relax over an idle interval. Use seeded episodes of the current idle controller as the teacher. Fit the mean change over multiple random draws at each initial state. Give the head pose, exploration strength, visibility and permission to idle. Compare against always holding and a model trained without the permission and visibility signals. Measure signed angular error and nonzero requests during interruption. Keep burst timing, smooth interpolation, clearance and motor ownership in the writer. Use this result to decide whether the idle readout adds enough to justify wiring it in.

## Mac lookup-table ablation

The initial W8 text-linear run slowed p95. The E4B per-layer token table has 262,144 rows of 10,752 values and is read by token index. Test packing just that table at 8 and 4 bits with per-64-value scales. Dequantize only the requested rows. Keep every attention/MLP matrix, the main input embedding, the adapter and action heads at their reference precision. Use the same saved requests and forced hidden-state probes. This tests whether Loopy can save memory without paying the measured low-bit matrix-multiply cost.

## NVIDIA Nemotron 3.5 Bolt E4B

Compare NVIDIA's post-trained Bolt base and its published 4 GB Q4_K_M target on the same sensor requests, adapter, expressive readouts and safety admission. Inspect the multimodal projector and tokenizer. First establish transfer with the BF16 companion. For the GGUF use the released tensors or native inference and state exactly which execution path was measured. Report action agreement, changed cues, and hidden similarity against Gemma. Count generated tokens on the body path before spending compute on the optional DFlash drafter. A separate token-generation demonstration cannot establish a motor-latency gain.

For the Bolt fit, reuse Loopy’s frozen spoken-control corpus and original train/validation/test/challenge assignments. Fit a three-class readout on last-token embeddings from the published GGUF with the Loopy LoRA attached. Use the original validation sweep over ridge strength and decision margins. Compare test and challenge confusion against both the transferred readout and the historical Gemma fit. This isolates a real control decision that can be trained and evaluated on the published packed model.

The four-bit lookup table saved process memory but changed three action packets. Test an exact-value control before any approximation repair. Memory-map the original BF16 per-layer table, gather the requested token rows on CPU and copy only those rows to Metal. All Gemma weights and readouts retain their trained values. Compare on the full frozen panel, including the forced hidden probes. Record load-time versus warm footprint separately.

## Microphone coverage check

An audit of the frozen 221-request panel found nonzero own-output PCM on 68 requests and silent room PCM throughout. A separate 64-request reserve pairs the fixed simulator view with causal 16 kHz microphone windows from two held human-voice recordings and matched loud/faint fixtures. It exercises the room channel with silent own-output PCM. Compare the BF16 reference, exact mapped lookup, and the expanded Bolt target under identical input sequences.
