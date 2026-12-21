# E06 · One clock for voice and body

**Decision:** whether short motion commitments plus playback-grounded scheduling can preserve synchrony and interruption. **Timebox:** 45 min screen +30 min confirmation. **Requires:** E00/E05.

## Arms

A: trigger a gesture when a model output/chunk arrives. B: schedule the same gesture against the predicted **actual playback** of its acoustic anchor, correcting predictions with measured output progress. Keep audio, content, primitive, reserve and queue settings identical. B must not add a new audio hold to buy time for motion.

Use 20 short utterances with one marked accent each, plus 20 interruptions/revisions at varied points. Reuse appropriately matched E04 interruption trials where possible. Include a long SDK queue, delayed network chunk, late semantic proposal and a cancelled utterance. In shadow, compare scheduling without effects; use attended playback for actual synchrony.

## Procedure

1. Align the acoustic and video clocks using E00 calibration. Annotate acoustic accents from the waveform; observe physical accent peaks/onsets, not just commanded poses.
2. Estimate the minimum physical lead time for each primitive. If a gesture cannot reach its anchor within the admitted time, shorten/omit that gesture rather than delay speech or violate limits.
3. Sweep two or three proposed future commitment horizons (for example 100/250/500 ms) in replay. Keep the executed prefix; on invalidation, cancel pending accents and brake/settle through the existing motion writer.
4. Test user interruption during queue admission and during motion. Verify no cancelled speech-generation ID emits a later accent, no restarted old gesture and no snap to its origin.
5. Confirm the best horizon with external recordings. Verify semantic timing too: the same physically aligned nod can still be inappropriate.

## Gates

Scheduled accents: p95 absolute error ≤150 ms and ≥90% appropriate anchor matches. B adds ≤50 ms to median audible response onset relative to A. True interruption tail target is ≤300 ms p95; report missed stops separately. Pending stale accents: zero. Braking/settling must remain inside the accepted motion envelope; log measured stop time rather than forcing a universal physical cutoff.

If uncertainty exceeds 50 ms, timing qualification is BLOCKED. If timing remains poor because an opaque playback buffer cannot expose/estimate progress, fix audio observability before selecting a neural motion model. If a horizon only improves synchrony by hurting interruption, it is disqualified for the interaction role.

**Artifact:** acoustic/video alignment note, per-accent timing table, horizon sweep and cancellation traces. The accepted 1600 ms reserve, 3 s SDK queues and 2.5 s admitted cap are held fixed. Research motivation: [S02–S04](../sources/SOURCES.md); baseline: [R01](../sources/SOURCES.md#r01).
