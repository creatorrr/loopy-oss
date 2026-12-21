# Phased trailing compression: second consultation

2026-11-01. Discussion artifact following the user's refinement of the first
round. This records proposals, not an implementation decision or deployment.

The user agreed to continuous background construction, exact recent exchanges,
older episode reduction, and preservation of delivery/unfinished-work status.
They suggested decision-model frame selection, asked to avoid new retrieval
tools in Live, emphasized prefill/cache costs, and proposed warm-session overlap
only if measured handoff latency warrants it.

All three received the same [brief](brief.md), asking them to be imaginative and
develop the design rather than poke holes. No private recordings were supplied.
All three CLI calls completed successfully with the requested model/effort
arguments. Raw proposals are preserved below; provider claims inside them are
not automatically established facts. Invocation and result metadata are in
[consultations.json](consultations.json). Gemini's result reports success but
does not independently report its model identity; its CLI explicitly selected
the requested model.

| CLI | Requested model | Effort | Proposal |
| --- | --- | --- | --- |
| `muse exec --yolo` | `muse-wonder-full-1.0` | `xhigh` | [Muse](muse.md) |
| `agy --dangerously-skip-permissions` | `gemini-4-argon` | `high` | [Gemini](gemini.md) |
| `claude --dangerously-skip-permissions` | `claude-opus-5-5` | `xhigh` | [Claude](claude.md) |

## Most useful contributions

**Claude: render interactions first, group episodes later.** Produce the
transcript/frame/outcome representation as soon as a complete interaction is
available. Episode grouping can lag and be revised without holding up recording
or compaction. This makes a small first implementation possible without a
perfect topic-boundary detector.

**Gemini: sequential frame selection with STOP.** From a bounded candidate set,
choose a referent/correction frame, then a complementary changed-state frame,
then further context only if it adds information. Every choice may stop. Zero
images is valid for verbal exchanges. Pair this with Claude's idea of checking
which transcript-grounded questions remain answerable from the selected set.

**Muse and Claude: stable compact history across several handoffs.** Keep sealed
transcript/frame blocks unchanged. Newly aged material appends to that compact
history; the fresh tail and volatile current state change. Occasionally merge
older blocks in a larger consolidation. This offers possible prefix reuse while
also amortizing rebuild cost if cross-session cache reuse proves weak.

**Gemini: try progressively shorter dialogue extracts before prose summaries.**
The first reduction replaces costly media with exact dialogue, frames and tool
outcomes. A later reduction can retain selected exact exchanges and fewer frames.
Generative older-account summaries can wait until measurements show a need.
This is a useful experiment, not a claim that extractive reduction will support
arbitrarily long sessions or preserve all meaning.

**All three: measure a readiness curve.** Compare a fixed follow-up after varying
history sizes, media mixes, and delays between upload and the query. Separately
vary whether initial history remains open during the delay. Repeated identical
prefixes and early-prefix mutations can probe cache sensitivity. Record both
latency and semantic continuity, not merely successful socket writes.

## Suggested synthesis for discussion

1. Record source events and render completed interactions continuously.
2. Group those interactions into episodes retrospectively, without making the
   grouping step a prerequisite for the first useful reduction.
3. Assemble chronological compact blocks plus a protected recent tail. Keep
   changing orientation after the reusable historical prefix.
4. Use bounded decision-model selection of complementary frames, permitting
   STOP/zero images. Keep source time and historical-image labels intact.
5. Keep incomplete explanations, pending Activities, corrections, and observed
   delivery state explicitly available. Preserve a small relevant exchange or
   image where necessary rather than pinning every old open episode at full
   fidelity indefinitely.
6. First test sequential fresh-session reconstruction and meaningful continuity.
   Introduce overlapping sessions only if the measured latency benefit warrants
   their ownership and catch-up complexity.
7. Add older-history consolidation when compact blocks themselves fill the
   budget. Treat the exact tier budgets and protected-tail length as experimental.

Two types of reconstruction naturally emerge: frequent ones that append newly
reduced material while preserving an established compact prefix, and occasional
larger consolidations that knowingly rebuild more of the prefix.

## Evidence boundaries and adjustments

- Only text-state initial-history hydration has the cited prior provider
  acceptance. Gemini's proposal describes text-and-image hydration as proven;
  that overstates the supplied evidence. Historical images, assistant audio,
  and tool-part replay need exact endpoint/model tests.
- A latency plateau suggests useful preparation time; it does not expose exact
  internal prefill timing or prove a particular caching implementation. Compare
  repeated trials and latency distributions. Cached-token fields alone are not
  proof of an audible latency benefit.
- These proposals make no new measurements of prefill, natural user pauses,
  image token savings, or user-visible handoff quality. Numerical settings and
  latency targets in them are hypotheses.
- The local structured-reads interface supports typed decisions, not generated
  free-text captions. A frame-selection design must respect the selected
  backend's image-input contract. Caption generation or contact-sheet selection
  is a separate capability to implement and evaluate if needed.
- Keep fixed source timestamps and exact image encodings in stable blocks.
  Exclude regenerated clocks/session bookkeeping from their reusable prefix.
- The proposals' minimum counts, durations, and open-loop pins can conflict with
  a token budget. Prefer bounded protection of recent exchanges and the compact
  information needed to resume an old matter; no unlimited full-episode pinning
  is adopted.
- Automatic nod/acknowledgment interpretation, exact word-level playback
  boundaries, and geometric image measurements are not established by these
  consultations. Carry observed delivery status and uncertainty honestly.
- A warm replacement must catch up from preparation event N through final event
  M, including the outgoing session's last utterance. The boundary is completed
  interaction plus drained playback. Late input and rollback after ownership
  transfer need an explicit design; an already-responding replacement cannot
  simply be exchanged for the old session without accounting for new events.
- No new Live retrieval tool is proposed. Gemini's optional background
  re-promotion of older episodes is an additional experiment, not needed for the
  first implementation and not authorization to expand the retrieval system.
- Per-handoff disposable continuity probes may be useful offline, but do not
  need to become an expensive production gate. Model-generated questions should
  be supplemented with independently authored cases so omissions remain visible.
- Suggested retention changes or synthetic gestures to disguise latency are
  not adopted. Existing recording retention and motor behavior are unchanged.

## Small first experiment

Use a synthetic demonstration with a corrected referent, an interrupted
explanation, a delayed Activity result, and the latest exchange immediately
before cutover. Compare current bounded recovery with exact transcript/frame/
outcome reconstruction. Evaluate correct continuation after several successive
reductions, not just after the first successful hydration.

In a separate timing matrix, vary payload size/media, unchanged versus changed
prefix, open versus completed hydration, and delay before the same first query.
Measure setup/upload separately from first-audio latency and semantic accuracy.
That result determines whether to explore warm overlap.

No application code, robot session, provider-acceptance probe, deployment or
restart was performed for this consultation round.
