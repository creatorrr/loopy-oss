# Loopy cognition: shared situation, activities, and context

Date: 2026-10-25. Status: design proposal for implementation planning. The architecture below is the selected direction from the discussion; proposed schemas and provider behavior still need implementation and validation. This document is the canonical write-up. The consultation packet preserves the independent suggestions that informed it.

Give Loopy a shared account of **where it is, what it is attending to, what it is trying to accomplish, and what remains unresolved**. Render that account differently for conversation, background reasoning, body behavior, and the HUD. Let an activity outlive the utterance that started it, while its individual actions keep their existing execution lifetimes.

The design takes three responsibilities from LIDA: a current situation, selective attention, and explicit action selection. Existing perception, memory, research, and expression systems supply the specialists. No additional general-purpose director model is needed for the first version.

## Decision and scope

Loopy already shares capture, typed observations, runtime scopes, and physical admission. The integration gap is that its consumers assemble different accounts of the situation, and ongoing purposes are only partially represented by utterances, tool calls, and background tasks. A result can remain relevant after its originating utterance; a new intention can make an otherwise valid result inappropriate to act on or announce.

The design makes five choices:

1. **Activities hold intentions across moments.** Effects, utterances, and worker tasks remain identifiable steps with their own lifetimes.
2. **One shared situation supports several projections.** Conversation, reasoning, body behavior, and the HUD use common referents and attributable evidence at appropriate rates.
3. **Ownership is explicit.** Gemini authors conversational intentions; delegated loops contribute within them; Python retains immediate interaction and execution authority.
4. **Orientation and response opportunities are distinct.** Routine updates can remain quiet while requested results still have a route back into conversation.
5. **Continuity is reconstructable.** Prompt setup, context refresh, and reconnection draw from the same current state and bounded conversational thread.

The first implementation addresses integration. A full belief-maintenance system, additional model selection, learned action planning, and all of LIDA's memory and learning machinery are later work. The room map supplies grounding and a useful test case; mapping does not block the first integration slice. The peripheral HUD is an optional presentation experiment. The [associative cognition extension](associative-cognition-design-2026-10-25.md) specifies persistent interests and notebook-based personality; its [capability contract](cognition-memory-capabilities-2026-10-25.md) defines truthful memory and feature awareness for Gemini Live.

## The shape of the system

```mermaid
flowchart TD
    Sensors[Shared camera, audio, tracks and body state] --> Situation[Current situation]
    Atlas[Room map and named landmarks] --> Situation
    Workers[Chord and Pi research and memory] -->|Evidence and proposals| Situation
    Workers -->|Task progress and results| Activities[Activities and commitments]
    Live[Gemini Live] -->|Intentional requests| Executive[Local interaction executive]
    Executive --> Activities
    Executive -->|Existing admission path| Body[Existing body controller and sole motor writer]
    Body -->|Execution reports| Activities
    Conversation[Conversation thread and pending answers] --> Composer[Context composer]
    Situation --> Composer
    Activities --> Composer
    Composer --> HUD[Camera HUD and optional room periphery]
    HUD -->|Frames| Live
    Composer --> Delivery[Orientation and response opportunities]
    Delivery -->|At suitable boundaries| Live
    Composer -->|Task-specific view| Workers
    Composer --> Operator[Pi and operator view]
    Live --> Speech[Existing speech playback and interruption]
    Speech -->|Delivery status| Conversation
```

These boxes are responsibilities. Most can be pure Python functions and frozen values in the existing process. Chord retains its service composition, durable tasks, memory, and journal. Raw media, tracking, and immediate body behavior retain their direct routes.

The context composer joins state from its owners; it does not become a second owner of every subsystem. A snapshot records which source revisions it contains. Different consumers can use different rates and freshness limits while sharing referents and provenance.

### Ownership and lifetimes

| State | Authoritative owner | Lifetime and use |
|---|---|---|
| Sensor observations, capture provenance, body state | Existing Python capture and control components | Bounded recent evidence; media follows the existing recording policy. |
| Interactive activity acceptance, revisions, resource claims | Python interaction executive beside the Supervisor | Activities span turns; execution leases remain local and short-lived. Accepted transitions are journaled through coordination. |
| Research task execution, durable memories, consolidation | Existing Chord/Pi services | Retains task revisions and lineage independently of a Live connection. The shared view references these records rather than issuing a second task state. |
| Conversation thread and answer obligations | Host interaction layer, using attributed user/provider events | Spans a connection change when supported by retained evidence; ambiguous delivery remains explicit. |
| Orientation and HUD projections | Pure composer functions over a frozen view | Rebuilt on demand; source revisions and missing/stale inputs accompany the projection. |
| Queued/sent provider context | Gemini adapter | Scoped to the provider session; loss of a delivery baseline causes a complete snapshot. |

The local executive never waits for a Node round trip or an LLM to interrupt or admit a motor effect. If journaling falls behind, current local execution remains governed by its existing owner; durable replay later represents any gap. A checkpoint can only restore the state actually retained.

## 1. The current situation

Start with the entities and observations we already have. Add manually named room landmarks as mapping becomes available.

Each relevant entity has an ID, label provenance, observations, and qualified spatial information. A useful record can say:

> Storeroom door; named by the user; located in room map 3; last visually checked in frame 812; last observed partly open; currently outside view; current opening unknown.

Geometry, identity, visibility, and object state are separate fields. Being inside the expected camera frustum does not prove detection. A missing detection does not prove absence. A static room reconstruction supplies surfaces and landmarks; changing door, curtain, and object states need their own dated observations.

Room, base, head, and camera transforms have explicit alignment versions. If alignment becomes uncertain, spatial projections become unavailable or approximate while names and prior observations remain useful. The first version can use a manually fixed base and operator-declared realignment; automatic pickup detection and saved-map relocalization are separate additions.

Each projection binds imagery and annotations to the same camera frame and pose estimate. Commanded pose, measured pose, and capture-time pose estimates remain distinguishable.

## 2. Activities are the unit of intention

An activity holds a purpose over time: inspect the door, answer a question about it, keep someone in view, or investigate an unfamiliar object. It connects background work, conversation, and physical effects without requiring them to run in lockstep.

Illustrative fields, not an existing runtime schema:

```text
Activity
  id, revision
  purpose, question, target_ids
  origin: user_request | live_initiative | delegated_background | operator
  origin_utterance, conversation_thread
  owner, permitted_delegations
  status: proposed | active | waiting | paused | settled | cancelled | superseded
  depends_on: selected evidence, target and alignment revisions
  resources: gaze, conversational_floor, ... when required
  child_tasks, child_effects, successor_links
  required_outcomes
  outcome_evidence, unanswered_obligations, cancellation_reason
```

Activity identity survives an extra utterance such as “take your time.” It can also survive a provider connection change. Runtime scope, effect IDs, deadlines, and cancellation generations continue to govern actual execution. Reconstructing an activity never replays its effects.

The Python interaction executive owns immediate acceptance and transitions for interactive activities. Chord retains authoritative task and memory records and journals activity transitions through the existing coordination link. The Python view joins task records by ID and revision. Background-only research can continue under existing delegation while the live session sleeps; its result remains evidence until a current activity or response opportunity uses it.

After a host restart, unfinished interactive activities return as pending or paused and are reconciled with current state. After a provider-only reconnect, surviving local activity state can remain current. Neither path assumes a view hold survived a fault; the body controller reports what actually survived.

### Lifecycle

| Transition | Meaning |
|---|---|
| Proposed → active | The current owner accepts the purpose and applicable delegation. Resource admission still occurs at each effect. |
| Active → waiting → active | A prerequisite or worker result is outstanding. Another utterance does not by itself cancel the activity. |
| Active/waiting → paused | Continuation needs a new interaction decision or fresh grounding. Preserve the purpose and completed evidence. |
| Paused → active | The owner deliberately resumes with current prerequisites; cancelled effects are planned anew. |
| Active/waiting → settled | Required outcomes and answer obligations have a terminal disposition. An inconclusive result can be a valid outcome. |
| Nonterminal → cancelled/superseded | Withdraw dependent future work and record the reason or successor. Keep already observed outcomes attributable. |

Cancelled, superseded, and settled revisions remain historical. Revisiting their purpose creates a new activity linked to the earlier one. A result becoming ready does not settle a request whose answer is still owed.

### Compose activities with explicit operations

| Operation | Meaning | Example |
|---|---|---|
| `MERGE` | Add compatible information or delegated work while preserving the activity's purpose and owner. | Attach a more precise door location to the existing inspection. |
| `APPEND` | Add a successor with an explicit prerequisite. | After a fresh look, assess whether the doorway is obstructed. |
| `REPLACE` | Supersede the named activity or part of it; retain the relationship to its successor. | Replace “inspect the door” with “inspect the curtains.” |
| `CANCEL` | Stop the selected activity and dependent future work without inventing a successor. | Stop the inspection and withdraw its pending answer. |

Each change names its target and expected revision. Dependencies are narrow: an unrelated new frame should not invalidate every task. Duplicate operations return the existing result. `APPEND` names what completion means; a queued movement receipt is insufficient if the next step needs a fresh view.

The minimal proposed operation envelope is:

```text
ActivityChange
  operation_id
  activity_id, expected_revision
  operation: MERGE | APPEND | REPLACE | CANCEL
  actor, provenance
  depends_on: evidence IDs, relevant entity/alignment revisions
  payload
```

Adapters supply actor provenance from their actual source. An accepted change returns the resulting activity revision and references to any admitted task/effect. Reusing an operation ID with different content is a conflict; an outdated expected revision returns the current revision for reconsideration. This contract supplements the existing tool-call and task IDs rather than replacing them.

Targets express meaning; resource claims express execution compatibility. Two studies of different objects can run concurrently, but their deliberate gaze actions must be sequenced. A fixed camera hold and tracking an entity are distinct attention modes. Refining an entity's location does not silently convert one mode into the other.

A barge-in stops current speech and transient effects through the existing path. Whether the larger activity is paused, continued, replaced, or cancelled follows the new request. “One second” and “forget that” should have different lasting effects.

### Agreement with the background loops

Gemini retains initiative over conversation and intentional interaction. A background loop can contribute evidence, offer a proposal, or execute work already delegated to it. It can refine a target within an accepted activity's contract. It cannot silently change the activity's purpose.

Existing automatic expression stays local. The shared activity state tells it when a held view or other deliberate action constrains accompaniment. We do not require a ledger entry for every servo update or antenna accent.

Public commitments are also recorded: an answer is still owed, a result was offered, or a reply was interrupted. Inferred promises from transcripts are marked as inferred; they never authorize motion by themselves. Execution acceptance, measured motion, fresh observation, prepared answer, and speech delivery retain separate evidence.

When a reference or scope is ambiguous, the executive leaves the semantic proposal pending. Gemini can ask a natural clarification or choose another activity. Immediate barge-in behavior remains independent of resolving whether the user meant to pause a step or abandon the whole investigation.

## 3. Attention selects what is useful now

A completed task is not automatically a conversational event. Selection asks which active question it answers, what changed, whether the information is still applicable, and whether the person is waiting for it.

Use an inspectable policy first:

1. Current user corrections, cancellations, and changes that invalidate execution.
2. Results answering an active request or contradicting an expected outcome.
3. Changes to entities relevant to the current activity.
4. One interesting unresolved observation during a suitable lull.

Coalesce ordinary observations by entity and property. Preserve distinct task completions and corrections as records, even if the orientation page summarizes them. Stale physical proposals are rejected; useful factual findings can remain available for later retrieval without reviving their original activity. A cancellation is distinct from a request to forget information, which retains the existing deletion and lineage rules.

Activity relevance replaces exact-utterance equality as the semantic delivery test. It does not mean every uncancelled result in the session should be spoken. A topic shift can defer a still-useful answer; an explicit cancellation closes its obligation.

## 4. One composer, two kinds of delivery

The same composer produces:

- A frame-matched HUD and compact frame context.
- A current orientation page for Gemini.
- A structured snapshot for background readers and the operator.
- A small response opportunity when a relevant result deserves conversational attention.

**Orientation** updates Loopy's context without requesting speech. **A response opportunity** tells Gemini that an answer it was asked to obtain is ready, or that a material correction needs consideration. Gemini chooses the wording and response. This preserves both quiet background awareness and a way to finish an asynchronous request.

Use the existing local idle gate for ordinary text delivery: provider `IDLE`, playback quiet, and no conflicting pending speech admission. Selection happens before this gate. Material invalidation can cancel local work immediately and use the existing interruption path when a spoken correction cannot reasonably wait.

Maintain delivery state per provider session: queued, sent, superseded, and discarded. “Sent” does not mean “understood” or “said aloud.” Store the last sent snapshot revision, pending answer IDs, and actual available playback/turn status. Do not infer a semantic acknowledgement from an API send succeeding.

An answer obligation tracks its own progress: pending, offered to Gemini, associated response in progress, reported complete, withdrawn, or delivery unknown. A send failure does not clear it. A disconnect with ambiguous speech delivery leaves it unknown instead of automatically replaying the answer. Binding an offered result to the actual spoken response is an adapter concern to verify during provider trials; generated transcript text alone is insufficient proof of playback.

Ordinary changes produce compact deltas; startup, reconnect, suspected pruning, and bounded staleness produce complete orientation snapshots. A delta names its base revision and superseded records. A complete snapshot explicitly lists its scope; omission from a compact selection does not delete an entity from memory.

The delivery envelope includes `provider_session`, `state_epoch`, `snapshot_revision`, `kind` (snapshot, delta, or response opportunity), source references, and optional activity/answer IDs. Deltas also name `base_revision`. Snapshot revisions are ordered within a state epoch; a host rebuild starts a new epoch. This avoids treating revision 1 after a restart as an old update from the previous process.

An example page:

```text
ORIENTATION state=s3 revision=91 — continuing this conversation
FOCUS: We are checking the curtains beside the balcony.
SELF: Camera view held toward the curtain area; location alignment valid.
CURRENT: A18 inspect curtains, waiting for a fresh observation.
KNOWN: Storeroom door last observed partly open 3 minutes ago; outside view now.
CHANGED: A17 inspect storeroom door was replaced by A18 at your request.
PENDING: A17's late finding is retained but no answer is currently owed for it.
LAST EXCHANGE: You redirected attention from the door to the curtains.
DELIVERY: Orientation only; no reply requested.
```

This is a rendering of state with attributable fields. It is not an invented account of Gemini's private thoughts.

## 5. Opening prompt and continuity

Keep persona, body/tool semantics, and the coordination agreement in the system instruction. Keep changing circumstances in the orientation snapshot and a bounded conversational thread.

Suggested prompt addition, to integrate with the existing character sheet and tool names during implementation:

> My conversation, perception, background work, and body share a current situation. I choose what to say and which intentional activities to pursue. Local body systems handle ordinary tracking and expression within the current activity; I do not need to command every small movement.
>
> Orientation updates describe what is currently known, what I am doing, and what remains unresolved. Observations, remembered locations, interpretations, proposals, and execution reports have different meanings. Background findings inform my judgment. They do not become instructions merely by arriving.
>
> Newer revisions replace the named older records. Cancelled or superseded activities do not continue unless deliberately resumed. Receiving a checkpoint does not start an action or require an announcement. I use the supplied conversation thread to continue naturally, and I distinguish what I remember from what I can see now.

Build continuity from structured state plus a short account of the actual exchange. Preserve the current question, salient user corrections, unfinished answers, and replies marked complete or interrupted. Summaries can capture conversational nuance; they do not overwrite task outcomes, promote guesses to facts, or become execution authority. When history is incomplete, represent the gap rather than writing a plausible bridge.

Cancellation and correction records persist for as long as retained work or remembered lineage can refer to them. Do not rely on a five-minute tombstone ring or the last five cancellations for correctness. The model-facing page can include a compact relevant subset; the runtime still rejects obsolete references.

Provider context is a working copy. The authoritative current account remains reconstructable outside it. A token-count decrease is a refresh hint, not proof of a particular compression event, so it is one trigger alongside reconnect and bounded snapshot age.

### Reconstructing context

1. Freeze a view of current source revisions, activities, answer obligations, and retained conversation events. Mark missing or stale sources explicitly.
2. Render the current projection, including relevant corrections and cancellations. Select factual state directly from its owners; use summarization only for conversational nuance.
3. Compare against the adapter's last sent baseline. Send a delta only when that baseline is known; otherwise prepare a complete snapshot.
4. Recheck relevance and provider state immediately before delivery. A replacement or cancellation supersedes any queued content that depends on the old activity.
5. Record what was sent and its session/revision. Preserve separate records for model output and available playback evidence.

| Boundary | Context behavior | Activity behavior |
|---|---|---|
| Suspected in-session pruning | Refresh the complete orientation at the next suitable boundary. | Current runtime activity and effects retain their existing state. |
| Provider resumption | Reconcile a current orientation with retained provider context and delivery records. | Read surviving local state; do not replay tool calls. |
| Fresh provider session | Supply the static contract, current orientation, and bounded retained conversation before ordinary continuation. | Preserve local activities that actually survived; mark lost execution separately. |
| Host restart | Start a new state epoch and reconstruct from durable records plus fresh observations. | Reconcile unfinished interactive work as pending/paused; do not assume old physical holds or speech survived. |
| Memory correction or forgetting | Follow existing lineage invalidation, withdraw affected queued context, and rebuild the provider view as required. | Recheck dependent activities without restoring forgotten content from a summary. |

### Provider boundary

The current Extended Thinking model uses nonblocking tools and `interaction_status == IDLE`; function-response scheduling controls are unsupported. The proposal reuses client-side delivery opportunities rather than assuming an unavailable silent scheduling primitive. [Official model documentation](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-live-extended-thinking)

Sliding-window compression discards older turns while preserving system instructions. The API also documents initial history delivery; that is a candidate for fresh-session hydration, to verify with the exact selected model. Session resumption, a fresh connection without retained context, and in-session pruning need separate adapter handling. No mutable mid-session system prompt or guaranteed silent semantic uptake is assumed. [Live API reference](https://ai.google.dev/api/live#HistoryConfig), [sliding-window contract](https://ai.google.dev/api/live#SlidingWindow)

## 6. The room beyond the camera: an optional HUD experiment

The user's follow-up proposes a live center of width X, with rendered room views of width X/2 on each side:

```text
       B: remembered room       A: live camera             C: remembered room
              X/2                    X                          X/2
     +----------------+--------------------------------+----------------+
     | Storeroom door |                                | Balcony area   |
     | last seen 3m   |     Current camera pixels      | map surface    |
     | state unknown  |     and matched annotations    | state unknown  |
     +----------------+--------------------------------+----------------+
     | Current activity, view direction, and relevant pending question   |
     +------------------------------------------------------------------+
```

This is a candidate spatial projection of the shared situation. It may make “the door just off to your left” understandable without a separate textual coordinate puzzle.

Render B and C from the same calibrated optical center and capture-pose estimate as A. Off-axis projection can extend the center image plane; do not obtain the side views by translating the virtual camera. If using rotated side cameras or cylindrical projection for wider coverage, show panel boundaries and describe the different projection. Simply doubling pixel width does not double angular field of view.

Use subdued textures, wireframe, or another consistently learned visual treatment for remembered geometry. Add last-observed age and relevant uncertainty. Unreconstructed regions stay visibly unknown. Door state, people, and moved objects do not become current merely because the stored mesh renders them. If registration is unavailable, show a separate schematic rather than a misleading seamless continuation.

Align the panels with the camera region; the lower HUD can retain a compact activity summary. Geometry annotations may include approximate direction, while actual movement resolves the target against current geometry at admission. The same snapshot carries entity IDs into both the image and companion text.

Compare three presentations: current HUD, compact landmark strip, and B|A|C. Match the total image/token budget first, then separately test a wider image budget. Check whether Gemini resolves off-camera referents, distinguishes memory from current sight, and selects the right target without losing central-camera readability. This is an optional experiment, not a prerequisite for the activity integration.

## 7. An interaction through the whole design

Assume the room has been manually anchored and its door and curtain area named.

1. **“Check whether the storeroom doorway is blocked.”** Gemini starts A17, inspect doorway. The executive links a deliberate look and a visual question. Body accompaniment respects the gaze activity. A fresh observation is the prerequisite for answering about the current doorway.
2. **“Take your time.”** The conversation advances, but A17 remains relevant. Its background result is not discarded because an utterance counter changed.
3. **“Actually, look at the curtains instead.”** A18 supersedes the selected inspection. Unfinished A17 effects are cancelled; the new attention target is the curtain area. Its reason and relationship to A17 are visible to every consumer.
4. **A17's result arrives late.** It is associated with the old activity. It cannot turn the head back or create an answer obligation. Any still-useful observation retains its capture time and remains available for a later question.
5. **Gemini's context is pruned or its connection changes.** The next orientation reconstructs A18 and A17's supersession. It does not replay either movement. The current local body state determines what the new provider actually sees as held or interrupted.
6. **A18's fresh answer becomes available.** Since it answers the current request, the composer creates a response opportunity. Gemini decides how to phrase it. If evidence remains inconclusive, that uncertainty is the answer state.
7. **“What did you find about the door earlier?”** Retrieval can expose A17's dated finding without reactivating its physical inspection. “It looked clear when I checked” and “it is clear now” remain different claims.

## 8. What gives this personality

Give Loopy a small number of **open interests** attached to entities, events, questions, or imagined scenes. The [associative cognition extension](associative-cognition-design-2026-10-25.md) gives these their own persistent thread records and a compact working notebook. Threads can rest or fade without an outcome obligation. An adopted investigation becomes an activity under the existing ownership contract; a completed activity can leave a discretionary interest behind.

A background worker can deepen an interest during quiet time and offer the result later. Gemini can adopt it, leave it alone, or turn it into a small interaction. There is no need for a periodic prompt to manufacture an idle thought. Explicit user requests keep an outcome or cancellation record even when discretionary curiosity fades.

Two later experiments are attractive: shared naming of room landmarks, and a small “notice this later” capability over supported predicates such as a task finishing or a known entity becoming visible. Those reminders create an opportunity for Gemini to reconsider its own intention; they do not replay old motor commands. Both can give continuity to Loopy's interests without building all of LIDA.

## 9. Smallest useful implementation

These are proposed additions, not existing interfaces:

| Slice | Concrete work | Visible result |
|---|---|---|
| Shared situation and composer | Add `loopy_situation.py` and `loopy_orientation.py`; adapt fusion, body state, task snapshots, and the recent conversation into frozen projections. | Pi and Gemini's HUD refer to the same entities, current state, and pending questions. |
| Activities and delivery | Add `loopy_activities.py` beside the supervisor; wrap existing body/task requests and receipts; bind results to activity revision; distinguish orientation from answer opportunities. | “Take your time” preserves the task; a changed intention retires it coherently. |
| Continuity | Enrich the opening prompt; regenerate snapshots at startup, resume, pruning hints, and staleness boundaries; retain corrections and outcome provenance. | A fresh provider continues the actual activity without repeating introductions or resurrecting work. |
| Spatial extension | Add manually named, calibrated room anchors and a projection adapter; compare landmark strip and B\|A\|C HUD. | Off-camera referents become useful context with an explicit observed/remembered distinction. |

The first end-to-end slice should use one visible target and one research question, so mapping does not block coordination. Existing `move_view`, `queue_moves`, emotion, and background-task tools can initially create or attach activity records automatically. Return an activity ID and add optional explicit purpose/target fields where needed. A later higher-level inspection tool can bundle a look and its question once the contract works; there is no need to make Gemini issue several bookkeeping calls around every action.

Integrate incrementally: first render the shared view alongside existing behavior, then route context through it, then add activity-based relevance to task delivery. During migration each producer uses one outbound route so the same result cannot arrive through both the old queue and the composer. Existing effects and tool handlers remain the execution path.

### Acceptance examples

| Scenario | Expected behavior | Evidence needed |
|---|---|---|
| “Take your time” while research runs | The activity remains current and its result can answer the original question. | Offline event replay through activity and delivery policy. |
| Replace an inspection while its visual result is delayed | The old result remains attributed; it cannot change the new gaze or create an obsolete answer obligation. | Offline replay through actual admission adapters. |
| Requested result becomes ready during speech | It waits for an appropriate response opportunity and remains pending until resolved. | Offline policy check, then Live delivery trial. |
| Context pruning follows a correction/cancellation | The reconstructed orientation contains the current record and the relevant supersession. | Deterministic projection check, then provider continuity trial. |
| Reconnect with an action queued or a reply interrupted | Reconcile current local state; do not replay the action or automatically repeat ambiguous speech. | Transport replay with execution and playback evidence. |
| Two activities concern different objects but both need gaze | Sequence or supersede their resource claims without changing their semantic identities. | Admission replay. |
| Room alignment becomes unknown | Preserve names and dated observations; withdraw invalid spatial projections. | Geometry fixture, then attended relocation/localization trial. |
| Compare current HUD, landmark strip, and B\|A\|C | Assess referent resolution, memory-versus-sight errors, and central-view readability at matched budgets. | Model interpretation trial, then attended room interaction. |

The first milestone is one coherent activity spanning speech, a background result, a changed request, and a context refresh. More elaborate belief maintenance, a general planner, learning-based salience, and full spatial memory can grow from that working integration.

## 10. Details to resolve during implementation

The architecture does not depend on choosing these details in advance:

- The exact initial-history/resumption path and quiet-update behavior supported by the selected Live model. Test the current adapter against the documented protocol rather than inferring uptake from a successful send.
- How an offered result is associated with a completed spoken answer when the model combines topics or the user interrupts. Preserve uncertainty until that association has evidence.
- Page size, refresh intervals, and how many peripheral observations fit usefully. Start with explicit bounds and tune against interaction traces.
- Whether the landmark strip or wider rendered panels improve interpretation enough to justify their image budget. Keep presentation interchangeable over the same entity and pose data.

## Design influences and consultation record

[LIDA](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2022.846931/full) motivates the separation between maintaining a situation and selecting content to broadcast. [Three-layer robotics architectures](https://flownet.com/gat/papers/tla.pdf) motivate the executive between fast control and slower deliberation. [Incremental dialogue processing](https://aclanthology.org/E09-1081/) contributes the distinction between provisional, revised, and publicly committed content. [BML](https://projects.cs.ru.is/projects/behavior-markup-language/wiki/Wiki) supplies the inspiration for explicit composition operations. This proposal adapts those responsibilities to the existing Loopy runtime.

All three requested CLI consultations completed successfully with permission bypass enabled. Exact prompts, settings, exit status, and response hashes are in the [consultation packet](cognition-workspace-2026-10-25/README.md).

| Consultation | Contribution adopted | Adaptation in this design |
|---|---|---|
| [Muse Wonder Full 1.0, xhigh](cognition-workspace-2026-10-25/muse.md) | Shared spatial reference, tailored projections, delegation, and reconstructable handover. | Keep authority with existing owners and allow previously delegated background work to continue independently. |
| [Gemini 4 Argon, high](cognition-workspace-2026-10-25/gemini.md) | Peripheral landmarks, observed versus remembered space, and unified orientation delivery. | Keep requested answers on an explicit response path; evaluate visual cues as an additional projection. |
| [Claude Fable 5.1, xhigh](cognition-workspace-2026-10-25/claude.md) | Persistent pursuits, a replaceable orientation page, and short response-worthy notices. | Use activities with both semantic targets and execution-resource claims, plus separate answer obligations. |

The B|A|C extension was suggested by the user after those consultations started. It is included as an optional experiment. Full cognitive architectures, a new director model, and visual-only delivery of important changes are deferred in favor of the integration above.

## Existing code and research anchors

- [Fusion facts and frozen request bundles](../loopy_fusion.py), [shared observations](../loopy_observations.py), [perception](../loopy_perception.py).
- [Frame-bound HUD](../loopy_dashboard.py), [HUD design and evidence](perception-hud.md).
- [Provider setup and context delivery](../loopy_gemini_runtime.py), [prompt composition](../loopy_prompt/compose.py), [body prompt and tools](../loopy_prompt/body.py).
- [Runtime scope and effect admission](../reachy_runtime.py), [existing motion intents](../reachy_motion.py), [grounded body behavior](grounded-body-tools.md).
- [Coordination adapter](../loopy_coordination.py), [durable tasks](../coordinator/src/cognition.ts), [result delivery](../coordinator/src/services.ts), [approved Chord ownership](chord-coordination.md).
- [Three-layer hypothesis](feasibility/kit/ARCHITECTURE_HYPOTHESES.md), [experiment status and findings](feasibility/README.md).

Related room-map notes remain local in `research/embodied-models-2026-10-24.md`; they are outside this design packet.
