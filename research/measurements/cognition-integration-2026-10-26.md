# Cognition integration completion — 2026-10-26

Plans 1–4 now have an integrated implementation: shared situation/composer,
durable intentions, selective persistent memory, and bounded associative
notebook work. Room mapping/peripheral HUD, sleep-time dreaming, learned
preferences and attended personality acceptance remain separate experiments.
No robot, microphone, camera or speaker was opened for this work.

## Review defects fixed

- Sent activity outcomes and outcomes retained in orientation now invalidate
  the provider context when withdrawn. Task IDs distinguish multiple results
  belonging to the same activity.
- Rejected task admissions release their activity slots. A rejection detaches
  only that task when the activity still has other work.
- Forgetting preserves content-free terminal activity markers and leaves
  independent settled work intact. The coordinator supplies the affected
  lineage before local invalidation. Dependent unfinished activities are
  cancelled, rather than restored with withdrawn purposes after restart.
- A live probe exposed a startup ordering failure: ordinary silent context was
  not sufficient for an immediate first question after a fresh connection.
  Setup now declares `historyConfig.initialHistoryInClientContent`; hydration
  finishes with `clientContent.turnComplete=true` before realtime input.
  This is the documented history barrier, not a request for speech. Ordinary
  subsequent orientation still uses `turnComplete=false`.
- A live notebook continuation returned a nested object instead of the expected
  patch. The background worker now requests a strict JSON schema; local
  validation and revision/dependency checks remain authoritative.

The history behavior is documented in Google's [Live API reference](https://ai.google.dev/api/live#HistoryConfig).
The notebook uses OpenAI's [structured output contract](https://developers.openai.com/api/docs/guides/structured-outputs).

## Completed retrieval and expression paths

Gemini Embedding 2 supplies one versioned 768-dimensional space. Canonical
records retain selected-media metadata, timestamps, hashes, crop/clip provenance,
frame IDs and evidence links. Each selected media part and text record has its
own representation; retrieval deduplicates to episodes and fuses semantic,
lexical, linked, entity and optional temporal ranks. Relevance is explicitly
separate from factual confidence. Both primary recall and associative retrieval
use this service.

Owned media bytes and vector bytes live in separate SQLite tables. Worker-side
index commits compare the source hash and check tombstones. Corrections and
forgetting remove their derived representations; a delayed provider response
cannot restore them. The small local index needs no additional vector service.
Status reads avoid loading vector payloads. Provider calls, media staging and
database work stay off the Python physical loop.

Voice tools can explicitly select the current camera frame. The operator
`tools/diagnostics/loopy_memory.py` imports selected image/audio/video files and searches
with text or a selected visual cue. Query selections are temporary. There is
no automatic import of recording archives. Limits, fallback behavior, storage
scope and commands are in the [coordinator guide](../../coordinator/README.md#selected-multimodal-memory-and-notebook-continuity).

Optional `perk`, `reflect` and `curious` cues go through the existing local
behavior owner. They wait for the matching notebook revision to be sent to
Gemini, recheck applicability, and yield to speech, deliberate view holds and
pending intentional work. Admission, actual starts and physical acceptance
remain different claims. Autonomy and behavior settings were not enabled on a
running robot.

Google's [embedding documentation](https://ai.google.dev/gemini-api/docs/embeddings)
defines the shared modality space and query formatting. Its
[pricing](https://ai.google.dev/gemini-api/docs/pricing#gemini-embedding-2)
was verified for conservative full-window reservations through November 26.
The [GPT-6.1 Sol rate card](../../coordinator/config/research-pricing-gpt-6.1-sol-2026-10-26.json)
was reverified against the [model page](https://developers.openai.com/api/docs/models/gpt-6.1-sol)
and [search pricing](https://developers.openai.com/api/docs/pricing), and expires
November 9. These are reservation ceilings, not measured bills.

## Evidence

- **Offline:** 379 selected Python tests and 198 coordinator tests passed.
  This includes the real Python/Node/SQLite integration, selected-media restart
  and deletion, stale source/index/query races, task rejection, context
  invalidation, and expression ownership. Ruff, Prettier, generated protocol
  consistency and whitespace checks passed.
- **Multimodal provider:** synthetic red/blue fixtures ranked correctly for
  both text-to-image and image-to-text queries. Eight text/image calls took
  615–1,078 ms each. Synthetic audio and video protocol probes returned valid
  768-dimensional vectors. These are protocol and simple cross-modal ranking
  checks, not room-scene or audio/video semantic accuracy measurements.
  [Results](cognition-integration-2026-10-26/embeddings.json).
- **Notebook provider:** three bounded GPT-6.1 Sol calls (26.5 seconds total,
  $0.15754 reserved ceiling) developed an imagined expedition, incorporated the
  user's name “Minnow” on resumption, and produced a one-shot comparison.
  The continuation retained Hinge Island; the comparison started another scene.
  Both remained explicitly imaginary. This demonstrates one continuity example,
  not a statistical personality-quality result.
  [Outputs and comparison](cognition-integration-2026-10-26/association.json).
- **Gemini Live:** on `gemini-3.8-live-extended-thinking`, orientation produced
  no speech, the first response used the saved blue flag, a revision changed it
  to red, and an immediate question after a fresh connection retained Minnow,
  the red flag and the imagination distinction. The earlier implementation
  answered “I don't know about any boat” at that last boundary.
  [Corrected-path results](cognition-integration-2026-10-26/gemini-live.json).

The Live probe exercises explicit revision refresh and a new connection. Actual
server-triggered sliding-window compression was not forced; its refresh hint is
covered offline. Physical expression timing, audible handoffs, camera quality
and companionship remain for attended use. The probes discard generated audio
and use synthetic fixtures only.

During validation, a fixture inherited `GOOGLE_API_KEY` and an assertion printed
it. The fixture now supplies dummy values for all forwarded credentials; the
temporary local log was redacted. No credential is included in these artifacts
or the commit.
