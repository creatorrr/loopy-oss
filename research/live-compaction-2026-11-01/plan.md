# Loopy Live compaction implementation plan

Status: implemented and validated offline, 2026-11-02. The user authorized
implementation with sub-agents. Source capture, storage, rendering, selection,
replacement and app settings are integrated; the Nov 2 implementation defaulted to native. The integrated app now defaults to reconstruction; see the [operating guide](../../docs/operation.md#live-conversation-history).
See [implementation evidence and operating notes](../measurements/live-compaction-2026-11-02.md).
New live-provider and attended voice/camera acceptance are still required before
claiming first-release acceptance or seamless physical use.

## Outcome and first release

Loopy should continue a long conversation after a fresh-session handoff with
recent exchanges, corrected visual references, unfinished explanations and
pending outcomes intact. Background work progressively converts older media
into exact dialogue, selected historical images and concise tool outcomes.

The first release includes source-recorded interactions, deterministic history
assembly, decision-model frame selection, a protected recent tail, and sequential
fresh-session cutover. Record and render interactions immediately; group them
into episodes retrospectively. Add no history-search tool to Gemini Live.

Warm overlapping sessions, raw audio replay, historical function-part replay,
generated older-history summaries and automatic background retrieval are later
increments. They do not block implementing the tested representation.

## Evidence behind the choices

| Finding | Implementation consequence |
| --- | --- |
| [Continuity](smoke/continuity/README.md): six image-history sessions passed seven checks; image ablation removed the two image-only answers | Use chronological user/model text and inline historical PNGs through the initial-history barrier |
| Unplayed steps, a completed Activity result and the newest exchange survived three source-based reductions | Preserve delivery state and source identity; derive reductions from records |
| [Selection](smoke/selection/README.md): complete evidence in 10/10 cases with 15 rather than 20 images, but only 9/10 clean selections | Select complementary frames with STOP and explicitly reject superseded-only additions |
| [Timing](smoke/latency/README.md): a roughly 36.6k-token image history took 1.765 s query-to-first-audio immediately, 1.271 s after waiting 2 s | Build sequential cutover first; do not insert a fixed foreground wait |
| That wait increased sequential connection-start-to-audio from 2.880 s to 4.659 s | Advance preparation is useful only when it overlaps other activity |
| Cache counters were absent and early-prefix mutation effects inconsistent | Preserve reusable prefixes, but budget and recover without assuming cache hits |

These probes used synthetic scenes and simplified prompts. App playback,
microphone continuity, real-camera selection and physical acceptance require
the integration checks below. The tested 0.4-second gap between a current frame
and a query is a working probe recipe, not a production timing requirement.

## Ownership and storage

Preserve the existing architecture:

- **Python host:** source ordering, media references, ingress buffering,
  provider lifecycle and physical-effect admission. One existing motor writer.
- **Coordinator and existing SQLite worker:** acknowledged session-event index,
  immutable interaction/block metadata and prepared reconstruction manifests.
  Extend the existing store rather than create another long-term memory system.
- **Bounded Python background worker:** frame preparation and calls through the
  existing Decisions adapter. Return revision-bound selections; no speaker or
  motor authority.
- **Pure Python renderer:** compile a verified manifest and immutable selected
  media into canonical Gemini history messages.
- **Existing composer:** authoritative Activities, notebook, selected saved
  memories and new results. Reconstruction incorporates its current view;
  selection workers do not inject directly into Live.

Use a logical conversation ID that survives provider reconnects. Session
continuity metadata remains separate from explicit saved memory. Keep media
bytes in a session sidecar under the existing private data root, with hashes and
relative references in the coordinator store. Do not send bulk base64 imagery
through the bounded coordination control channel. Media encoding and file/SQLite
I/O remain off the audio and motor loops.

Keep existing recording retention. Ending a logical conversation stops automatic
rehydration of that session's history; it does not delete debug recordings or
promote every exchange to autobiographical memory. Apply existing correction and
forgetting scope to source eligibility and all derived blocks/manifests.

The diagnostic recorder drops items when overloaded, and the coordination spool
can report gaps. Neither is sufficient proof of complete history. Add durable,
contiguous acknowledgments for continuity events and media readiness. A gap must
make a reconstruction explicitly incomplete rather than silently successful.

## Data contracts

Use versioned immutable records with explicit provenance. Extend the protocol
schema and generated Python/TypeScript bindings together.

| Record | Required information |
| --- | --- |
| Source event | Conversation ID, monotonic continuity cursor, event ID, provider epoch, interaction/utterance ID, kind, source/receipt times with clock provenance, payload or media reference, revision/lineage |
| Delivery record | Utterance ID; generated, admitted, estimated playback interval, completed/interrupted/unknown; interruption cause and evidence |
| Interaction | Ordered source span and dialogue, completion state, tool/Activity references, candidate media, unresolved matters and source gaps |
| Rendered block | Source revision and interaction IDs, representation version, selected image hashes, canonical hash, estimated token/byte cost, completeness |
| Reconstruction | Acknowledged cursor N, ordered blocks, protected tail, composer and invalidation revisions, exclusions/gaps, estimated budget, serialization version |
| Handoff | Reason, old/new epochs, prepared N and final M, last audio sequence sent to A, first held sequence, activation point, timings and result |

Assign source cursors in Python before asynchronous processing. The coordinator
acknowledges the highest contiguous persisted cursor; referenced media must also
be ready. Deduplicate repeated event delivery. Chunk oversized source text with
stable IDs rather than enlarge bounded protocol packets indefinitely.

Capture transcript deltas/finals before the current eight-entry/character-limited
projection. Preserve genuine provider truncation as truncation. Later finals or
corrections create a newer revision and invalidate affected prepared blocks.

The existing playback callback reports estimated audibility, not what someone
heard. Preserve that distinction and add whole-utterance completion/interruption
records where queue evidence supports them. Do not manufacture word-level
heard/unheard boundaries from elapsed audio percentages.

## Representation and initial budgets

```text
system contract and tool declarations
  | sealed compact interaction blocks, chronological
  | protected recent exchanges with richer selected imagery
  | current composer orientation and unfinished-work records
```

Model dialogue stays model-role text. Internal playback and tool records are
explicitly labeled evidence, not fabricated human speech or executable function
parts. Historical images retain fixed source timestamps and remembered-view
labels. Current camera ingress resumes after hydration as current input.

Produce the first compact block when an interaction closes: exact available
dialogue, selected images and short structured tool outcomes. Episode grouping
may split or merge interaction spans later without blocking recording.

Ordinary handoffs append newly reduced interactions to the sealed compact
prefix. Keep image encodings and serialization deterministic. Regenerated
session IDs, current clocks and mutable orientation belong after that prefix.
Do not run replay history through `freeze()` and its generic list/text truncation.

The following are initial tuning choices, not validated provider limits:

| Setting | Initial choice |
| --- | --- |
| Fresh context target | At most 40k estimated total tokens including system/tools, history and orientation; calibrate against reported usage |
| Protected tail | Last three complete interactions, including the final outgoing reply; retain the in-progress interaction separately until closure |
| Frame candidates | Up to eight deduplicated candidates per interaction |
| Selected imagery | Up to two images per compact interaction, up to four per recent interaction, all within the total budget; zero is valid |
| Selection concurrency | At most two requests globally; bounded per-interaction work, never on the cutover critical path |
| Reconstruction request | Start with the existing 81,920-token early watermark plus estimated ingress/headroom checks |
| Native fallback | Retain current 104,857 trigger and 52,428 target initially; a move toward 95% requires evidence |
| Handoff input buffer | Separate 10-second PCM16 mono 16kHz buffer, 320,000 bytes; existing SDK/admission queues unchanged |
| Handoff deadline | Initially 8 seconds total, including teardown/setup/hydration, with buffer margin |

Reduce older media first. If the protected tail cannot fit, mark the manifest
unready and defer while the active session/native fallback remains available.
Never silently truncate the latest exchange to fit the nominal target. When
compact history itself fills the budget, report that boundary; later
consolidation is needed before promising indefinitely long continuity.

Old open obligations retain a compact record and necessary supporting exchange
or image. They do not pin every old episode at full fidelity indefinitely.

## Frame selection

Collect candidates from existing camera ingress, with no second camera reader:
interaction boundaries, reference/correction cues, stable views and meaningful
changes. Keep a short byte-bounded retrospective window and persist candidates
off-loop. Record the relationship between raw frames and model-delivered frames;
do not claim Loopy previously saw imagery it was never sent.

Use the tested `DecisionsClient` / `gpt-6-luna` path behind a provider interface.
Evaluate Jev or another backend later against the same cases. Keep questions
and context stable; supply changing transcript, frame IDs/times, selected IDs and
remaining budget as request state.

Choose a useful first frame, then a complementary frame or STOP. Explicitly
check that an additional frame contributes still-valid information. Reject
duplicate IDs and uncertain or superseded-only additions. An old target retained
to explain a correction needs explicit supersession labeling. Typed decisions
select IDs; they do not generate captions.

Bind each result to its source revision. On timeout or unavailable selection,
retain the richer candidate representation until a complete reduction fits;
do not interpret failure as a zero-image decision. If no complete manifest fits,
defer reconstruction and expose degraded readiness.

Add held-out correction-and-stop cases before promotion. Score coverage and
obsolete evidence separately; include zero-image cases and stronger cheap
heuristics alongside the existing fixed baselines. Real-camera evaluation is a
separate acceptance step.

## Sequential cutover

Add a dedicated provider-replacement path. Current `_rollover()` calls
`supervisor.interrupt()` and re-enters wake bookkeeping. Reuse its close and
ownership barriers without treating intentional compaction as operator sleep
or a hardware fault.

1. **Prepare through N.** Build a manifest from acknowledged sources while A
   remains active. Background work does not change foreground input routing.
2. **Wait for a complete boundary.** Require provider `IDLE`, drained local
   playback/admission, quiet input, and no pending synchronous tool work/control
   response. Long-running Activities may remain pending. Primary effects must
   settle or be revoked through the existing lifecycle, never replayed in B.
3. **Catch up through M.** Include everything after N through the final outgoing
   exchange, delivery records and latest composer revisions. Verify persistence,
   selected media, invalidations and the final budget.
4. **Commit input ownership.** Atomically hold subsequent microphone samples and
   record the audio sequence boundary. Speech starting before commitment defers
   the switch. Speech after commitment belongs to B's buffer. No sequence goes
   to both sessions.
5. **Close A and open B.** Keep host capture, logical conversation identity,
   local tracking and the motor writer alive. Advance the provider epoch and
   reject late A output. Open B without a resumption handle.
6. **Hydrate.** After `setupComplete`, send canonical history and current
   orientation with `initialHistoryInClientContent`. Close history with
   `turnComplete=true` before realtime input. Add no arbitrary prefill sleep.
7. **Activate once.** Transfer output authority, flush held audio in sequence and
   continue ingress. Apply camera freshness rules. Replay no greeting, old tool
   execution or already-delivered response opportunity. Before activation,
   recheck invalidation/source revisions: a correction that invalidates bytes
   already hydrated requires rebuilding B, not activating obsolete history.
   Ordinary post-M Activity results stay queued for once-only composer delivery.
8. **Record outcome.** Save source/audio cursors, timings, buffered duration,
   first response and completeness. Later work uses the new authoritative epoch.

The critical interleaving test combines A's newest reply, a delayed Activity
result and user speech arriving during replacement. M must include the final
historical reply, B must receive the new speech once, and the composer must offer
the delayed result once.

| Event | Required behavior |
| --- | --- |
| Input before commitment | Defer and prepare a newer M while A continues |
| Source gap, missing media, unfinished block or oversized tail | Do not certify the manifest; preserve active session/native fallback and report readiness reason |
| Native pruning before planned handoff | Keep local source history; reconstruct at the next eligible boundary rather than discard the local tail |
| Ordinary GoAway with valid guarded continuation | Preserve existing resume and tool-ledger path; avoid duplicate historical replay into a resumed session |
| GoAway requiring fresh recovery | Use verified history plus available tail, explicitly marking incomplete in-flight delivery |
| B fails after A closes | At most one fresh retry within remaining deadline/buffer budget; otherwise existing fault/sleep recovery and an incomplete-input notice if needed |
| Buffer exhaustion | Record actual lost coverage and require repeat/recovery; never silently drop words or claim complete handoff |
| Correction/forgetting | Reject affected prepared artifacts; after activation use existing context invalidation semantics |
| Sleep, shutdown or robot fault | Cancel preparation/activation; never reopen against a newer lifecycle decision |

## Implementation slices

Keep each slice independently reviewable and the existing native path available.

| Slice | Main integration points and proposed additions | Completion gate |
| --- | --- | --- |
| 1. Source contracts | `loopy_host.py`, `loopy_coordination.py`, `loopy_observations.py`, `reachy_audio.py`; protocol/generated bindings; new `loopy_continuity.py` | Stable session/cursor IDs, original transcript capture, honest playback records, duplicate/gap/revision tests; unchanged foreground behavior |
| 2. Storage and blocks | New `coordinator/src/continuity.ts`; existing `services.ts`, `store.ts`, `db-worker.ts`; session media sidecar | Durable contiguous acknowledgments, immutable hashes, bounded queues, no hot-path I/O, restart/gap/missing-media/invalidation tests |
| 3. Renderer and shadow mode | New `loopy_history.py`; `loopy_orientation.py`, `loopy_situation.py` integration | Deterministic chronological payloads, stable prefix, protected recent tail, total-budget accounting, late-final invalidation; manifests without foreground history changes |
| 4. Frame selection | New `loopy_history_selection.py`; reuse `loopy_decisions.py` | Held-out correction/STOP and coverage gates, bounded asynchronous work, revision-safe late results and explicit fallback |
| 5. Controlled replacement | `loopy_host.py`, `loopy_gemini_runtime.py`, lifecycle hooks in `reachy_runtime.py`; `loopy_app.py`, `loopy_config.py` | N-to-M catch-up, once-only input, stale output/tool rejection, history-before-input, no greeting replay, bounded failure and sleep races |
| 6. Integrated acceptance | Python and coordinator integration suites, existing smoke harnesses, operator status/runbook | Consecutive actual-app cutovers, truthful metrics, full affected checks, then attended voice/camera acceptance and documented rollback |

Slices 3 and 4 can proceed independently after slice 2's contracts settle. Use
manually selected fixtures to test rendering/cutover before selector integration.

Add a saved `live_history_mode`: `native`, `shadow`, `reconstruct`. Native remains
the implementation default; shadow builds/measures manifests; reconstruct
performs the new handoff. Expose prepared-through cursor, readiness/degradation
reason, last handoff result and durations. Apply mode changes through the
existing managed lifecycle, not an implicit restart of an active session.

Update the system prompt's memory explanation to describe historical images and
bounded coverage accurately. Keep internal bookkeeping out of ordinary speech.

## Validation and definition of done

Use the completed probes as regression fixtures, not the entire acceptance set.
Run targeted checks per slice, then the combined affected suites:

- Python provider, host, cognition, observation, coordination, audio, app/config
  and new history tests. Exercise actual host input/output queues, not only raw
  WebSocket requests.
- Coordinator store/protocol/continuity tests; generated schema/binding checks,
  types, and existing formatting/lint for touched files.
- At least three consecutive forced actual-app cutovers carrying a correction,
  image-only fact, final outgoing reply, interrupted explanation and delayed
  Activity result.
- Deterministic races: input at every phase, persistence-before-ack disconnect,
  duplicate events, late transcript finals, stale selection, forgetting, oversized
  tail, coordinator outage, buffer/deadline exhaustion, rejected resumption and
  shutdown during replacement.
- Real-provider tests with the implemented adapter, full production prompt/tools
  and budget-sized history. Recheck image uptake, silence and newest-exchange
  retention. Measure setup/upload separately from response and playback.
- Attended app trial: no missing/duplicate words or stale greetings/actions;
  recent references survive; remembered imagery stays distinct from current
  vision; audible pauses are acceptable to the user.

Record source N/M and audio coverage, source hashes, token estimates versus actual
usage, selector timing, queue high-water marks, preparation/cutover times, first
received audio and estimated playback, failures and native-fallback intervals.
User observation remains separate from provider/queue telemetry.

First-release done means the integrated path survives repeated handoffs, obeys
ownership/invalidation rules, handles bounded failures explicitly and passes the
attended trial. Synthetic acceptance supports implementation; it is not a claim
of seamless live use. Rollback selects native mode through the managed lifecycle
and leaves saved memory and source recordings intact.

## Later increments

- **Warm overlap:** if integrated audible pauses are unacceptable, prepare B
  through N while A stays authoritative; test incremental hydration, catch-up
  through M and once-only transfer. B has no output authority beforehand. Measure
  benefit with the full app rather than infer readiness from setup or a timer.
- **Older-history consolidation:** when compact blocks exhaust their budget,
  compare selected dialogue extracts against source-grounded generated chapters.
  Preserve corrections, open matters and exact anchors. Merge batches rarely,
  knowingly rebuilding part of the prefix. This is needed before claiming
  indefinite session continuity.
- **Richer media:** separately evaluate raw-audio history for pronunciation,
  music/noise and prosody, plus selection on representative camera scenes.

No further broad model or framework survey is needed before slice 1.
