# Cognition runtime integration — 2026-10-25

**Updated 2026-11-01:** [orientation delivery](measurements/orientation-delivery-2026-11-01.md)
now uses meaningful state deltas; periodic and per-turn full refreshes described
in the historical slice below have been removed. Startup and pruning recovery
still supply complete checkpoints.

**Updated 2026-10-26:** the remaining implementation and review fixes are complete.
See [the integration report](measurements/cognition-integration-2026-10-26.md)
for current behavior, limits, provider evidence and pending attended acceptance.
The initial-slice description below is historical; its keyword-only recall,
expired rate card and missing cognitive-expression limitations are superseded.

The first integration slice of the three committed cognition designs is implemented.
Python remains the interaction authority and sole path to existing body admission.
Chord/Pi owns durable tasks, selected memories, interests and notebook commits.

## Runtime paths

- `loopy_activities.py` holds revision-checked intentions, task/effect references,
  prerequisites, successor links and answer outcomes. MERGE, APPEND, REPLACE and
  CANCEL are explicit primary operations. A body tool can name its activity;
  its existing scope, planning and admission rules still apply. Host recovery
  pauses unfinished activities and never replays effects or speech.
- `loopy_situation.py` freezes a bounded common view; `loopy_orientation.py`
  renders snapshots, baseline-dependent deltas, frame-bound HUD referents and
  separately identified response opportunities. Gemini hydrates after setup,
  before ordinary input; pruning hints and snapshot age trigger full refreshes.
  Quiet orientation and admission receipts do not request speech. Requested
  findings use the response path, with provider idle, recent input and playback
  checks. Queued applicability is rechecked; transport send is not hearing.
- `loopy_prompt/capabilities.py` supplies the memory tool declarations and
  capability categories. Actual configuration, link readiness, invalidation and
  worker pricing availability determine the runtime report. Prompt 2.2.0 and
  prompt-lab v12 remove the amnesia, perfect-within-waking and fixed-first-memory
  claims. Authored notebook examples are seeds, not personal event evidence.
- Voice recall/save/correct/forget use the existing asynchronous coordination
  boundary. Admission is pending; terminal outcomes and retained receipt IDs
  remain visible across a provider refresh. Recall is keyword lookup over
  selected saved text, with dates, source IDs and explicit truncation/coverage.
  Empty lookup never establishes that an event did not happen. Saves persist
  only after a committed receipt. Corrections/forgetting invalidate text lineage,
  pending context, notebook accounts and contaminated provider context. The
  deletion scope excludes recordings and external logs.
- Final exchanges become attributed retained evidence, rather than automatically
  becoming factual memory. Explicitly selected saves can seed the existing
  consolidation workload. Diagnostic events have the existing 30-day/size
  retention; unreferenced old evidence is removed with that retention.
- `coordinator/src/associative.ts` schedules two authored interests: imaginary
  expeditions and a practical question about moving things. Short-lived tasks
  develop durable threads; one task is not the lifetime of an interest.
  `associative-worker.ts` provides separate notebook instructions. This workload
  uses the existing model, cancellation, deadline and verified-cost accounting,
  without web tools or device handles. Each burst allows at most four generation
  calls and two keyword recalls per step. Continuation can occur without a new
  event. Restatements back off; user interaction parks discretionary work.
  Sleep stops associative sampling; ordinary delegated research retains its
  existing sleep policy. Autonomy off withdraws queued discretionary offers.
- The SQLite worker commits the thread revision, notebook selection, consumed
  event cursor, optional development and operation receipt in one transaction.
  It rejects late/cancelled/conflicting drafts. Corrected source content is not
  copied into replacement interest accounts. Shared user reports, generated
  contributions and available playback evidence remain distinguishable.

Optional conversational offers are claimed before delivery and checked against
current thread revisions and unanswered user work. Unknown delivery is not
replayed. Notebook content also influences the next ordinary exchange through
quiet orientation. Cognitive notes do not independently acquire gaze or create
physical promises. Existing automatic expression remains with its current owner.

## Verification and operational limits

`test_cognition_workspace.py` covers activity continuity, composition, restart,
context pruning, quiet delivery, body metadata, bounds and source withdrawal.
`coordinator/test/associative.test.ts` exercises a playful scene and a practical
interest, interruption, return, shared improvisation, restart, late correction,
burst backoff, atomic commits and actual memory outcomes. The cross-process
`test_coordination_e2e.py` uses the real host, coordinator, SQLite and provider
adapter with offline transports. Its synthetic pricing card matches its configured
model; it cannot authorize a real paid request.

The committed production pricing card expires on October 25, 2026. Autonomous
sampling remains blocked until an operator supplies a current verified card.
This change does not renew rates, start a robot session, or perform paid probes.

These checks establish deterministic contracts. They do not establish Gemini's
semantic uptake, timing, language fidelity or the charm of a developing interest.
Those require the exact Live-model probe and an attended interaction described
in the designs. A room map, semantic vector search, automatic preference learning
and automatic cognitive gestures are outside this initial slice.

## Review corrections — 2026-10-26

Generated conversation now retains references to records exposed during the
provider session, including recalled records. Forgetting follows those references
through retained replies and derived notes; unattributed legacy assistant copies
are withdrawn conservatively. Retiring provider output is excluded from fresh
conversation, and late source-dependent writes are rejected.

Activity recovery uses paged authoritative records, including compact terminal
markers. Admission stays closed until recovery finishes, so a cancelled ID cannot
be reused after restart. A known inactive activity never falls back to utterance
matching for a late result. Failed, cancelled and interrupted tasks use the same
result delivery route as successful work, preserving the distinction between an
available outcome and confirmed speech delivery.

Association steps consume the first eight eligible events and leave the remainder
for later steps. Direct source lists use task/thread references; transitive
lineage stays in SQLite rather than growing in each new request. Regression
checks cover 30 bursts and subsequent invalidation of an early source.

The newer multimodal-retrieval design remains distinct from these text-memory
bindings. No embeddings or media query route is advertised as available here.
