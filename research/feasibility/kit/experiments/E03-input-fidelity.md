# E03 · Find the information lost by text alone

**Decision:** which cues must remain available to which layer. **Timebox:** 30 min screen +30 min confirmation. **Requires:** E01/E02.

## Comparison

Use 24 matched episodes where words alone are insufficient: eight prosody/turn cases, eight pointing/gaze/referent cases, eight silent arrivals or corrections. Start from one locally recorded audio/video episode and derive every representation from it.

- T: transcript + identical oriented entity facts.
- F: T + timestamped acoustic activity, speaker direction, visual tracks/gaze and provenance.
- M: raw audio or images on a model that actually supports them, plus the same memory facts.

For causal conclusions compare T/F on the **same model**. Compare T/M only if that model supports both. Comparing text-only Jev with a different native multimodal model is a system comparison; it cannot identify whether gains came from the model or input representation. Keep raw audio to the live speech model even if the decision reader uses text.

## Procedure

1. Annotate the decisive cue and the earliest moment the human interpretation is justified. Do not provide those annotations to the model.
2. Replay all representations at the same evidence cadence, including the latency of transcription and feature extraction. Do not supply a completed transcript earlier than it existed.
3. Score addressedness, selected entity, floor action and appropriate abstention. Count correct decisions that arrived too late as misses for the live opportunity.
4. Run a cue-drop ablation: remove one extra feature at a time from F on the hard subset. This determines whether a cheap local signal is enough.
5. Confirm on 24 fresh episodes only for the best representation changes.

## Gate and implications

Preserve a richer input path for a task if useful-by-deadline improves by ≥15 percentage points on its predeclared hard subset, with no >5-point loss on the easy control subset. Small or inconsistent differences are INCONCLUSIVE; these are proposed screening thresholds. If a cue helps semantic correctness but misses the fast deadline, keep it in cognition and use a local reflex for immediate response.

Report acquisition, extraction and inference latency separately. Native multimodality is not evidence of perceptual grounding without a measured decision gain. If all representations miss the same episodes, investigate annotation/perception quality before blaming architecture.

**Artifact:** matched episode manifest, decisive-cue annotations, representation ablation table. Do not upload household media to a newly tested provider without an applicable data-sharing authorization. Synthetic text is sufficient for adapter screens. **Evidence:** [S07–S10](../sources/SOURCES.md), [R05](../sources/SOURCES.md#r05).
