# Live context compaction: design consultation

2026-11-01. Brainstorming requested by the user; this packet is a discussion
artifact, not an approved implementation plan or a deployment record.

Three independent, text-only consultations used the same [brief](brief.md):

| Requested model | Effort | Proposal |
| --- | --- | --- |
| `muse-wonder-full-1.0` | `xhigh` | [Common-ground capsules](muse.md) |
| `gemini-4-argon` | `high` | [Cue-indexed storyboards and selective recall](gemini.md) |
| `claude-fable-5-1` | `xhigh` | [Event ledger, replay script, and handoff letter](claude.md) |

All completed successfully using the requested CLI and flags. They received
no private recordings and performed no robot operations. The supplied brief
asked for imaginative development, not an adversarial review. Full proposals
are preserved as returned; their suggestions are not verified API behavior.
Metadata is in [consultations.json](consultations.json).

## Synthesis for discussion

Keep the user's progression:

```text
raw multimodal experience
    -> exact transcripts + selected frames + short tool outcomes
    -> compact account of older episodes and current shared context
```

The proposed reconstructed context is:

```text
system contract
    | older shared context and a small episode index
    | chronological transcripts, keyframes, and tool outcomes
    | recent rich turns
```

It is built locally and hydrated into a fresh session, rather than spliced
into existing server history. Ordinary connection resumption remains a
different operation.

The strongest shared idea is to preserve **recognition cues**, not merely
factual conclusions. A memory of a demonstration might retain the object's
nickname, the exact correction, the decisive before/after frames, an unfinished
question, and why the object matters to the user. These cues let a later vague
reference find the right episode. Retrieval alone is insufficient if the
model no longer recognizes that a remark refers to something earlier.

The models contributed different emphases:

- **Muse:** keep small episode records with exact anchors and links to richer
  source material; select by unresolved relevance as well as recency. Pair
  them with a compact current account of shared references and corrections.
- **Gemini:** retain enough of an episode to recognize a later callback, then
  retrieve detail on demand. For demonstrations, prefer the held, clear moment
  and a before/after pair over fixed speech endpoints. It also explores keeping
  short audio excerpts where the sound itself carries meaning.
- **Claude:** make the source event record authoritative and treat each Live
  context as a rendering. Select visual frames retrospectively from a ring
  buffer, once transcript/deictic cues are available. Experiment with a short
  note from the outgoing Loopy session to its successor.

### Recommended initial shape

1. Keep the first reduction mostly mechanical: transcript text, role, source
   timestamps, interruption/playback evidence, selected images, and structured
   tool outcomes. It should not need a model to rewrite every turn.
2. Use a background summarizer for older material. It should preserve exact
   corrections, names, quotes, unfinished threads, and evidence references.
   Regenerate or check against source records rather than endlessly paraphrase
   the previous summary.
3. Keep the oldest account focused on referents, current corrections,
   unresolved matters, conversational tone and shared play. Preserve a thin
   chronological index so the relationship between events remains recoverable.
4. Prepare the stable prefix in the background and append the source-recorded
   tail through a defined event boundary before switching sessions. Python
   remains the one owner of audio admission and physical effects. Past tool
   records are context, not instructions to execute again.
5. Start visual selection with speech/tool boundaries, plus a small retrospective
   set around pointing language, held demonstrations and meaningful changes.
   Deduplicate similar frames. Keep capture time and historical-image labels.

### Choices still open

- **Rich tail:** how much recent raw audio/video is worth re-uploading, compared
  with exact transcripts and selected images. A short raw clip can matter for
  humming, pronunciation, laughter or a particular sound; most older speech
  may not need it.
- **Voice continuity:** whether an optional, explicitly subjective handoff note
  from the outgoing model improves the feeling of continuity. This should sit
  beside source-grounded facts, not overwrite them or masquerade as spoken text.
- **Budget:** how much context to allocate to each tier and how early to prepare
  a reconstruction. The proposed 80%/95% thresholds and 50% cut are hypotheses
  to test, not settled limits.

## Evidence boundaries and adjustments

- Text initial-history hydration has prior provider evidence in
  [the cognition integration report](../measurements/cognition-integration-2026-10-26.md).
  Recent raw user/model audio, selected historical images, and real tool-part
  replay through the exact Developer API/model combination need separate
  acceptance tests. These consultations did not perform those tests.
- No sub-second cutover latency, precise acoustic retention, or composite-image
  token saving is established by these proposals. Measure them.
- Playback evidence is not proof of what a person heard. Exact word-level
  playback cutoffs also require validated alignment; retain uncertainty where
  only generated text and played audio duration are available.
- A delayed old-session tool result cannot simply be sent as a function response
  to an unrelated fresh session. Preserve its logical Activity and deliver the
  outcome through the existing composer, unless a specific historical tool
  transfer protocol has been verified.
- Fixed 24-hour retention or deletion of debug recordings, suggested in one
  proposal, is not adopted. Existing recording retention is unchanged; compacted
  session context does not automatically become selected long-term memory.
- Summary tone/hypotheses must remain distinct from observed facts. The
  outgoing-model note is an experiment, not access to hidden model state.

## Small first experiment

Use a synthetic scenario with a demonstrated object, a correction, an
interrupted reply, a delayed result and a later oblique callback. Compare fresh
sessions hydrated with:

1. Current bounded continuity.
2. The user's transcript/keyframe/tool-record tiers.
3. Those tiers plus the structured older account and exact anchors.

Evaluate correct referent resolution, correction retention, pending-answer
continuity, remembered-versus-current visual distinctions, and conversational
tone. Separately test raw-media tail support and measure hydration time. Test
the optional first-person handoff only after the base representation works.
No live runtime changes are implied by this experiment proposal.

## Separate maintenance work

During these consultations, the previously requested fixes for newest-entry
retention, proactive checkpoint timing and guarded resumption were completed
in the working tree. Parent review added a closed-socket resume-rejection case.
The final six Python suites passed **262 tests**; the delegated run also passed
Ruff and whitespace checks. These are local/synthetic results. No deployment,
restart, physical acceptance, or real compression/resumption acceptance was
performed. That maintenance does not implement the design above.
