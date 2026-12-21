# Loopy associative cognition and personality

2026-10-25. Detailed design extending the [shared situation and composer architecture](cognition-workspace-design-2026-10-25.md). The companion [memory and capability contract](cognition-memory-capabilities-2026-10-25.md) defines what Gemini Live must know about the resulting system. Interfaces and modules below are implementation proposals; this document does not enable them.

Give Loopy a small live notebook backed by persistent threads of interest. A background model can develop those threads through short stretches of association, retrieval, imagination, and reconsideration. The composer supplies a common situation to that process, Gemini, and body behavior, then selects which developments become available for expression. Personality participates in what attracts attention and survives over time, as well as in how Loopy speaks.

The logical process persists across conversations. Computation happens in bounded bursts, including continuations initiated by the process itself. A quiet interval can contain an ongoing interest without requiring continuous token generation or repeated attempts to attract attention.

## The selected design

Use one associative process with a compact working notebook and a small collection of durable threads. A thread can be a question, imagined scene, practical puzzle, remembered exchange, or unfinished joke. Several threads can contribute to the same association; they do not each need their own agent.

The notebook holds what Loopy is currently occupied with. A thread preserves enough history to return to it: what developed, relevant evidence, what was actually shared, and where to continue. The character sheet biases selection and interpretation. Gemini retains conversational initiative, including its own improvisation and deliberate requests.

This extends the earlier design in four places:

1. Discretionary interests get persistence semantics separate from activities with commitments and outcome obligations.
2. The composer gains a compact projection of current occupation, alongside factual situation and commitments.
3. Background developments can inform existing expression handling as well as conversation and investigation.
4. Actual conversational and execution outcomes return to the associative process, including details Gemini introduced during play.

```mermaid
flowchart TD
    Events[Observations, conversation and execution outcomes] --> Situation[Shared situation and activities]
    Memory[Durable memory] --> Loop[Associative process]
    Threads[Persistent threads and working notebook] --> Composer[Context composer]
    Situation --> Composer
    Composer -->|Current view and new events| Loop
    Loop -->|Revisions and developments| Threads
    Composer -->|Orientation and opportunities| Live[Gemini Live]
    Composer -->|Compatible expressive proposals| Body[Existing behavior and motion admission]
    Live -->|Conversation and deliberate requests| Events
    Body -->|Execution reports| Events
```

These are responsibilities within the existing Python and Chord/Pi arrangement. The composer joins and renders state from its owners. It does not acquire ownership of memory, activity acceptance, or motor control.

## Ownership and storage

| State | Owner | Persistence and readers |
|---|---|---|
| Canon and static coordination contract | Versioned prompt sources | Rendered for each model role; runtime cognition cannot change canon. |
| Observations, interaction state, capability readiness | Existing Python components | Current snapshots with source revisions; read by the composer. |
| Threads, notebook revisions, associative developments | Chord cognition service and existing store | Durable, attributable records; Python holds a replicated view for composition. |
| Factual memory, corrections and forgetting | Existing memory service | Durable records with dependency invalidation extended to threads and developments. |
| Immediate activity acceptance and body effects | Python interaction executive and existing control loop | Existing execution authority and lifetimes; no synchronous dependency on a model or store call. |
| Context queues and provider delivery status | Gemini adapter | Provider-session scoped; reconstructed from authoritative state after a connection change. |

The associative worker proposes changes. The cognition service validates and commits them through the existing store. Its scratchpad and model session are temporary execution state. SQLite access remains in the existing off-loop store worker.

Use record kinds for threads, notebook state, and developments alongside existing memories and tasks. Extend retention, correction, and forgetting to understand their references before enabling persistence. Store compact selected content, not every sampled token. Private scratchpad text is not added automatically to ordinary diagnostic logs. Existing recording and research-artifact policies still apply.

An accepted step commits its thread revisions, notebook projection references, new development IDs, and consumed event cursor together. Publishing those changes to Python is retriable by stable IDs. A crash after commit and before publication re-publishes the committed revisions; it does not repeat the model call or its side effects.

If a store result is uncertain, reconcile the operation ID before retrying a write. A provider timeout can lose a draft, while the last committed notebook remains available. Neither case justifies reconstructing a plausible missing episode.

## Interests and commitments

An activity represents an accepted purpose with execution and outcome semantics. An interest can remain unfinished, lose appeal, or return unexpectedly. A user request must not disappear merely because a related interest faded.

Use a small thread record:

```text
Thread
  id, revision
  subject and optional entity or event anchors
  current account, with sources and distinctions between fact and imagination
  where to resume and what might prompt a return
  links to relevant memories and activities
  actual shared exchanges and developments already offered
  state: active, resting, archived
```

Keep most creative content as short prose inside that record. Avoid requiring the model to turn every association into a structured goal. Revisions and source references support continuity and corrections; an interest does not gain a required outcome simply by being recorded.

A completed activity can leave an interesting question behind. An interest can produce a proposed activity when Loopy wants to inspect or investigate something. The existing owner accepts that activity under the relevant delegation. A notebook update alone never acquires physical resources or creates a promise to the user.

### State and revision contracts

An active thread is eligible for the current notebook. A resting thread retains its account and a resumption cue. Archiving removes it from ordinary selection while allowing later retrieval if retention permits. Archiving is distinct from forgetting, which removes affected content and invalidates derived records.

Every worker request carries a unique operation ID, the thread revisions it read, the source revisions its conclusions depend on, and the host generation in which it started. A repeated operation returns its existing receipt. A changed source or competing thread edit produces a conflict with current references for reconsideration. An unrelated new camera frame should not invalidate a thought about an unchanged remembered exchange.

The proposed step result is:

```text
AssociativeStep
  operation_id, run_id, host_generation
  input_cursor, depended_on_revisions
  thread_changes: expected_revision + bounded patch
  notebook_selection: references to committed entries
  developments: bounded content + source references
  continuation: continue, rest, or revisit condition
```

The event cursor represents incorporated input, not permission to discard unprocessed events. Events arriving during sampling remain available for the next step. If a new event changes an input dependency or invalidates the run, reject the affected result. Cancellation of a physical action is immediate even while a background request is finishing.

Within entries, keep distinct source kinds: observation, user report, retrieved record, model interpretation, and imagination. Source kinds and observed timestamps are attached by the host or memory service. A model can cite an observation but cannot mint a new sensor event by labelling its own text “seen.” A retrieved interpretation remains an interpretation. A single thread may contain entries of several kinds.

## Three views of the same developing thought

Separate what has been explored, what is currently available for expression, and what has actually entered the interaction.

| View | Contents | Use |
|---|---|---|
| Private exploration | Tentative associations, discarded alternatives, imagined scenes, retrievals | Supports further thinking and selective persistence. |
| Current occupation | A compact, attributable account selected by the composer | Gives Gemini and body behavior a coherent context for the next exchange or expressive opportunity. |
| Shared history | Available evidence of what Loopy expressed and what the user contributed | Supports callbacks and continued shared play without inventing prior participation. |

An imagined detail can be real shared history as an act of play: Loopy and the user gave an imaginary lighthouse a gull. The gull remains part of the fiction. The interaction that introduced it is an actual event. A compacted account must preserve that relationship.

This is also how Gemini contributes to the notebook. If it improvises a detail while speaking, the background process can incorporate that detail into the relevant scene. Record the generated text and available playback status separately. Interrupted or uncertain delivery does not establish that the user heard or adopted the detail.

## How the associative process runs

At each short step, assemble current situation, selected notebook content, relevant thread history, and new events. The model can continue an association, request a memory, revise a thread, offer a development, or park its work.

Retrieval belongs inside the process: a retrieved event may change the next question, which may suggest another memory. A new external event is not required between those steps. Allow association across interests and occasional exploration whose value is imaginative rather than instrumental.

Each step produces ordinary explicit output and tool requests. Literal thinking delimiters and access to provider-private reasoning are unnecessary. Preserve fresh events between steps and stop or redirect work when their meaning changes. Existing interaction and motor handling continue independently of inference completion.

The initial tool surface can remain small:

| Operation | Responsibility |
|---|---|
| Recall | Retrieve dated memories or thread entries, with source, revision, and relevance information. |
| Revise a thread | Propose an attributable notebook or thread change against its current revision. |
| Offer a development | Make an association, question, scene development, or proposed investigation available to the composer. |
| Park and resume | Preserve a useful continuation and request a later opportunity to revisit it. |

Existing memory correction and forgetting remain authoritative. A new memory record follows those owners' interfaces; changing a thread does not silently rewrite factual memory or character canon.

Prefer retrieval around a salient fragment or question. Reusing the entire growing scratchpad as every query can drown out the original concern. Deduplicate retrieved records by ID and revision. Relevance is distinct from source reliability and confidence in an interpretation; repetition adds no corroboration.

### Multimodal associative retrieval

Decision added 2026-10-25: use hybrid retrieval with a model/provider that supports multimodal embeddings. Text and images must be comparable in a shared embedding space; prefer a model that also supports audio and video. The retrieval interface accepts typed media parts from the start and declares the modality combinations actually enabled. Captions and transcripts provide useful additional search routes, while original visual or acoustic content can supply associations that those descriptions omit.

Combine four routes: semantic similarity, keywords and exact entity references, explicit event/thread/source links, and time or active-interest selection. Merge candidates by canonical record and revision, then select a bounded, varied set. A strong similarity score describes relevance, not the truth of a memory. The original sketch's `0.8` was a placeholder, not a selected threshold or calibration target. Choose retrieval cutoffs and ranking from examples; do not compare raw scores from different models or search routes as though they had one scale.

Index selected episodes and thread entries with source-linked representations:

- A dated text account, plus retained image crops/keyframes or short audio/video spans when available. Keep captions, transcripts, and imagined scenes attributed to their actual source kind.
- Multiple representations may refer to one episode: an image, its spoken description, and a mixed text/image input can each support retrieval. Deduplicate at the episode level without discarding which part matched.
- Preserve asset references, capture times, clip offsets, crop coordinates, entity IDs, and relevant camera/map alignment versions. Metric position and time remain structured fields for filtering and reasoning; semantic proximity does not establish physical proximity or identity.
- Retain selected material under the existing media policy. A continuously recorded session does not automatically become an indexed memory. If the original asset expires, report that limitation and distinguish a retained description from available media evidence.

The embedding adapter reports supported query/document modalities, mixed-input behavior, input limits, and preprocessing. Every index entry records its source revision and embedding-space identity: provider/model revision where available, dimensions, query/document task configuration, and preprocessing version. Query and stored vectors must use a compatible space. A provider change rebuilds or separately versions the index; rank fusion can combine separate searches without mixing incompatible vectors.

Embeddings are derived indexes over the memory service's canonical records. Index asynchronously outside the interaction and motor loops. Recheck source revisions before publishing an embedding or returning a match. Corrections and forgetting invalidate affected vectors, linked media representations, caches, and pending indexing jobs as well as dependent notebook content. A late job cannot restore a forgotten record. During indexing lag or provider failure, exact/link retrieval can remain available with explicit coverage and semantic-search status.

For example, a current curtain image could retrieve a saved visual episode, whose associated conversation mentions a breeze; following that episode's links could revive the question about the storeroom door. The retrieved image remains a past observation. A familiar-looking curtain does not establish that it is the same curtain or that the door is currently moving.

Provider candidates checked against official documentation on 2026-10-25; no Loopy retrieval trial or provider selection has been made:

| Candidate | Documented modality fit | Trial consideration |
|---|---|---|
| [Gemini Embedding 2](https://ai.google.dev/gemini-api/docs/embeddings) | Shared space for text, images, audio, and video. | Hosted candidate covering all four. Video input currently excludes its audio track; explicitly extract/index audio if needed. |
| [EmbeddingGemma 2](https://blog.google/innovation-and-ai/technology/developers-tools/embeddinggemma-2/) | Open model supporting text, images, audio, and video in a shared space. | Local candidate; actual runtime support and latency on this machine remain untested. |
| [Voyage multimodal 3.5](https://docs.voyageai.com/docs/multimodal-embeddings) | Text, images, video, and interleaved visual/text inputs. | Visual retrieval comparison; the cited interface does not establish native audio support. |

Use the same small frozen episode set to compare text-to-image, image-to-text/image, and enabled audio/video queries against a caption/transcript-only baseline. Include visually similar different objects, repeated scenes from different days, an absent target, and corrected/forgotten sources. Inspect useful associations and false matches separately from factual validity; measure query/index latency and cost. Add this to the first implementation experiment rather than starting a separate large benchmark. Public or synthetic fixtures can establish mechanics before selected private recordings are used.

### Scheduling and interruption

Pacing considers new evidence, an unresolved association, recent progress, interaction demand, and the available compute budget. Back off when the process is revisiting the same material without development. Textual variation alone is a poor progress signal: paraphrasing a line does not justify another burst. A settled scene may remain available for a long time with no further sampling.

“Daydreaming,” “rumination,” and “sudden idea” can describe what is happening in this process. They need not be mandatory modes with a fixed performance attached. Some modes may later prove useful as explicit controls, such as a period of freer imagination over saved context.

Keep one associative burst in flight initially. A burst begins on a relevant event, an eligible resumption cue, or a quiet revisit opportunity. It may continue without new input while an association is developing. The scheduler reserves a bounded model budget, caps steps and retrievals, and coalesces ordinary observation updates. Corrections, forgetting, user redirects, and explicit requests remain distinct ordered events.

Initial trial parameters should be configuration rather than a claim about ideal cognition: up to four generation steps per burst, up to two retrievals per step, a bounded output/context allocation, and backoff when no meaningful development occurs. Measure actual latency and spend before choosing cadence. Foundation scaffolding can retrieve by entities, keywords, time, and existing record IDs. The selected associative retrieval design adds multimodal embeddings through the adapter above; scaffolding alone does not complete that requirement or imply semantic search already exists.

The process can associate while Gemini speaks. Expression delivery has a different clock. A quiet interval in provider output alone does not mean the user invited a conversational interruption.

```python
while service_running:
    await scheduler.next_opportunity()
    grant = reserve_bounded_burst()
    while grant.has_capacity:
        view = composer.freeze_for_association()
        events = event_log.after(committed_cursor)
        request = assemble(character, view, notebook, selected_threads, events)
        step = await model.step(request, recall=bounded_recall, budget=grant)

        current = recheck_dependencies_and_run_generation(step)
        if not current:
            break
        receipt = await store.commit_step(step)  # idempotent, revision checked
        publish_committed_revisions(receipt)

        if step.wants_rest or scheduler.should_yield():
            break
    scheduler.record_progress_and_backoff()
```

This is control-flow pseudocode. Cancellation is signalled while awaiting inference, and late output is rejected even if a provider cannot stop immediately. Store work is asynchronous and off the control loop. Retrieval results are checked again before commit because a correction can arrive after a lookup.

On a practical user request, park unrelated discretionary exploration or lower its budget; association relevant to that request can continue. Disabling autonomy stops new discretionary bursts and revokes their pending offers. Sleep closes live sensory input and physical expression under current policy; any permitted background work uses saved context explicitly. Full application stop closes the worker. None of these states erases committed factual memory merely by occurring.

## The composer and expression

The composer supplies a view appropriate to each consumer. The background process sees the current situation, selected interests, and recent outcomes. Gemini sees concise factual orientation plus a short, characterful account of current occupation. Body behavior receives scoped expressive proposals through existing admission paths.

An illustrative Gemini projection:

```text
SITUATION
  The user identified the new object as a bike light.
  The requested door check has finished; its outcome is recorded separately.

CURRENT OCCUPATION
  [imagined, thread T4] expedition interrupted by a bike light.
  country has a name now. still interested in the hinge.
  [question, thread T7] remembered mention of riding in the rain;
  wondering how the light is attached. no answer known yet.

SHARED SO FAR
  The bike-light identification came from the user.
  The expedition scene has not been introduced in conversation.

AVAILABILITY
  Context for continuing the interaction; no reply requested.
```

The short private register draws on the existing character sheet. It supplies content and perspective; Gemini chooses its spoken words. Generated notes retain explicit attribution and epistemic status. They do not become instructions merely by using first person.

A development has several possible outlets: stay private, influence the next orientation, support an expressive cue, offer a spontaneous conversational opening, or propose an activity. Selection considers relevance, timing, recent repetition, and the kind of interaction underway. Spontaneous openings remain possible; the user need not solicit every idea.

Body-first expression is one attractive option. A moment of stillness, antenna movement, or compatible shift of stance may be sufficient. Actual gaze changes still use the existing attention and activity admission rules. No new motor writer is needed.

Avoid a universal sequence in which every idea must cause a gesture and then speech. In particular, a salient gesture should have an account Gemini can use if the user immediately asks about it. Prepare the current occupation through the available context path before staging that gesture. If a coherent update cannot yet be delivered, defer the new meaningful cue or retain expression already grounded in shared context. Provider uptake and timing still require a Live trial; a successful send does not prove understanding.

The return path records what actually happened: a proposal was admitted, an effect started or was superseded, text was generated, speech played as far as available evidence shows, or the user explicitly adopted or corrected an idea. A face box or silence alone cannot establish interest, rejection, or a shared joke. Keep uncertain outcomes uncertain, and do not feed the model's own contributions back as independent observations.

### Development and delivery contracts

```text
Development
  id, revision, thread_id, based_on_thread_revision
  summary and epistemic content references
  possible_outlets: private, orientation, expression, conversation, activity
  relevant_entities, optional_activity_id
  applicability_conditions, expiry, supersedes
```

Outlets are suggestions. The composer and existing execution owners decide what is currently applicable. Optional conversational bids can expire without creating an answer obligation. Explicit recall requests and other user-requested results retain their obligations in the activity layer.

The composer builds an immutable bundle with a state epoch, projection revision, capability revision, source revision vector, selected developments, and intended consumer. Its factual and creative sections derive from the same bundle. Latest-state orientation replaces older unsent orientation; requested results, corrections, and operation receipts keep their identities. Do not add a second notebook injection path beside the common composer.

Recheck applicability just before each outbound action. If a memory correction or activity replacement has invalidated a development, remove its pending context and expressive proposals. A new notebook revision alone does not restart a performance already admitted under its own valid lease.

The provider adapter retains queued, sent, superseded, expired, and delivery-unknown states. Conversation output and playback reports are separate records. Associating a response with a development can be uncertain; lexical overlap alone does not prove adoption. Store an attributed candidate association until stronger evidence is available, and avoid repeating an ambiguous offer automatically.

The first delivery implementation reuses the adapter's provider-idle and local-playback checks. Ordinary orientation requests no speech; selected conversational opportunities use the explicit response path. Fresh setup includes the complete current capability and memory account. Update strategy and recovery are specified in the [capability contract](cognition-memory-capabilities-2026-10-25.md#context-refresh-and-recovery).

## Continuity and personality development

Persist the thread account, source references, meaningful revisions, resumption cue, and shared history through the existing coordination store. Keep recent scratchpad material bounded and disposable. On compaction or reconnect, render the current account from those records alongside activities and conversation continuity. Do not restore old queued expressions or repeat old offers as if they were new.

Observed events, recalled records, interpretations, and imagined content need distinguishable provenance within a thread. The host can enforce source references and allowed update paths. The text model still needs evaluation for factual fidelity; labels alone do not guarantee it.

Character influences what is selected, the questions asked of memories, the imaginative transformations attempted, and what gets revisited. Start with the existing character's tendencies and a few persistent interests. Later, genuine patterns of return and explicit user interaction may inform changes to preferences. Self-repetition or the absence of a response should not become an automatic preference-learning signal.

Keep stable character canon versioned through its existing authoring path. Experiences and imaginative scenes can accumulate without rewriting that canon. In implementation, replace outdated capability and memory claims in the opening prompt so the notebook and Gemini have a consistent account of continuity.

### Gemini knows the actual memory it has

Remove both existing absolute claims when this is implemented: that all conversation is remembered within a waking, and that nothing carries between wakings. Replace them with the actual record-based memory and retrieval contract. The [detailed specification](cognition-memory-capabilities-2026-10-25.md) includes the opening-prompt text, runtime capability schema, tool outcomes, examples, and recovery checks.

Gemini must know which records are in its current context, whether additional recall is available, how selected records survive a normal restart, what has not been retained, and whether a save or correction actually committed. It can say it remembers a supported detail naturally. It cannot turn the presence of a memory service into a claim of complete personal recollection, continuous experience during shutdown, or knowledge of unobserved events.

A service outage does not rewrite Loopy's biography into amnesia. The capability snapshot says retrieval is unavailable, and marks whether already supplied records remain usable. A healthy service with no relevant search result likewise does not prove an event never happened.

Correcting or forgetting a source propagates through thread entries, notebook selections, developments, cached retrievals, and both models' retained contexts. Rebuild affected summaries from remaining sources. A provider context known to contain withdrawn material follows the existing invalidation and refresh path; block dependent use while reconciliation is pending. Keep only the non-content markers needed to prevent stale replay, subject to the established deletion contract.

## Two illustrative sequences

**A continuing imagined expedition.** The user identifies an object as a bike light. Loopy develops an imaginary expedition around it, then receives a practical request. The scene rests with a note about where it was left. Later, asked what it had been doing, Gemini draws on that scene. The user suggests that the bike light is the expedition's lighthouse; Gemini adds an imaginary resident gull. The background process preserves the exchange, including the fact that both details belong to shared play. On another day, a similar object can revive that scene without repeating the original introduction. The process can also leave the scene alone indefinitely.

**A practical association.** After two dated observations of a storeroom door partly open, Loopy retains a question about what makes it move. A later observation of curtain movement prompts retrieval of an earlier exchange about a breeze. It develops the possibility of airflow connecting the two. The composer may offer that hypothesis during a suitable conversation or propose a fresh check. The inference remains distinct from the observations; a new check or user correction updates it. No announcement or inspection is required merely because the association occurred.

Both sequences can begin with an external event and continue internally. They differ in what would establish progress: an interesting development in a scene, versus evidence bearing on a practical question.

## First implementation experiment

Build the smallest coherent slice around one playful interest and one practical concern. Use the existing event and memory boundaries, a bounded associative model adapter, thread storage, and a pure notebook projection. Reuse the existing worker lifecycle and accounting where they fit; give this workload its own instruction and result contract.

Start with a short synthetic or appropriately selected recorded sequence: quiet development, interruption by a request, return, shared improvisation, correction, and a fresh provider context. Compare a continuing notebook with a one-shot idle response at matched opportunities and a comparable model budget. Give both access to the same external evidence; the continuing state is the experimental difference.

Read the resulting exchanges for recognizable interests, continuity, worthwhile surprise, variation, and restraint. Check whether imagined material stayed distinct, the correction survived, and the model could explain a proposed expressive cue. Record calls and tokens as well. This is an exploratory comparison, not a statistical claim or a new benchmark project.

Then try the selected path in an attended interaction to judge timing, expression, and companionship. Offline text cannot establish whether a pause, glance, or interruption feels right. The first trial need not wait for a new room map, a mood engine, or a learned taste model.

A later experiment can use the same bounded loop over saved context during sleep, with freer association and no fresh sensory claims. Preserve the actual continuity record and select material on waking through the normal composer. There is no need to invent amnesia or an automatic morning dream report.

### Implementation sequence

| Slice | Work | Reviewable completion |
|---|---|---|
| Capability and context foundation | Implement the common projection and complete capability snapshot; replace stale memory claims in the next prompt version; keep unsupported operations explicitly unavailable. | Setup and refresh fixtures describe the actual configured system without claiming new abilities prematurely. |
| Durable threads | Add store records, source dependencies, revision checks, consumed-event cursor, and invalidation/retention handling. | A thread survives restart and correction without restoring deleted content or replaying offers. |
| Multimodal recall | Add the embedding adapter, source-linked media representations, hybrid retrieval, and revision-aware indexing. | A frozen episode trial demonstrates text/image retrieval in both directions, declared modality coverage, and correction/forgetting without stale results. |
| Associative execution | Add a dedicated model adapter and short-burst scheduler to existing coordination; bounded recall and patch commits. | A trace shows one association changing the next retrieval, plus meaningful yielding and interruption. |
| Gemini integration | Render selected notebook material, expose implemented recall/memory operations, and route outcomes back to threads. | A scene survives conversation, a practical interruption, and a fresh context; factual recall remains attributable. |
| Expression integration | Feed supported cognitive developments into existing behavior admission with shared projection references. | Attended use confirms that the expression and Gemini's account agree and deliberate actions retain precedence. |

Proposed module split: `coordinator/src/associative.ts` owns scheduling and validated changes, `coordinator/src/associative-worker.ts` implements the model/tool contract, and store schema support lives with the existing database worker. Python `loopy_situation.py` and `loopy_orientation.py` implement the previously proposed common view/composer. Capability rendering can live in a small `loopy_prompt/capabilities.py` module. These names are a concrete starting point; avoid duplicating ownership if existing modules provide a clean home.

### Acceptance scenarios

| Scenario | Expected result |
|---|---|
| A memory suggests a second association during silence | The loop can continue without a new user event, within its burst budget. |
| Consecutive steps merely paraphrase the same material | Backoff increases; an unchanged interest may remain without new computation or expression. |
| A user request interrupts an imagined scene | The scene rests; the request retains an explicit outcome; returning resumes the scene without replaying its introduction. |
| Gemini invents a detail during play | A source-linked fictional entry captures it; actual delivery and user adoption remain separately represented. |
| A correction arrives while a model call is pending | Dependent output is rejected or reconsidered before commit and before expression. |
| A requested save returns pending and then fails | Gemini does not claim durable memory; the request receives its actual terminal outcome. |
| Recall finds no match in a partial collection | Gemini describes the retrieval gap without denying the event or inventing an answer. |
| A current image retrieves a similar past scene | The result identifies the matched media, source date, and episode; similarity establishes neither identity nor current state. |
| A source changes while its embedding job is pending | Stale output is rejected; the index cannot reintroduce a corrected or forgotten representation. |
| A fresh provider session opens | The current capability, memory selection, occupation, and unfinished obligations are hydrated together. |
| The memory service disconnects | New retrieval/write claims reflect unavailability; continuity resumes from confirmed records when restored. |
| A forgotten source appeared inside a scene | Derived passages and queued offers are invalidated; a summary cannot recreate the forgotten detail. |
| A salient bodily cue is proposed during an incompatible view hold | Existing ownership defers or rejects it; no second controller competes for gaze. |
| Autonomy is disabled after an offer was queued | Discretionary offers are withdrawn; explicit user work follows its own lifecycle. |

Use deterministic state/replay checks for contracts, model probes for language behavior, and attended use for timing and character. Passing one class does not establish the others. Operator views should expose selected thread, latest committed step, why an offer was selected or held, capability revision, and available delivery evidence without dumping every scratchpad token.

## Current repository seams

| Existing component | Relevant change during implementation |
|---|---|
| [Cognition service](../coordinator/src/cognition.ts) | Currently schedules finite research and consolidation work. Add a distinct bounded associative workload with thread persistence; keep its lifetime separate from any one burst. |
| [Research worker](../coordinator/src/research-worker.ts) | Its factual final-synthesis instructions are useful for research. Supply a dedicated associative instruction and output contract for this new workload. |
| [Coordination services](../coordinator/src/services.ts) and [Python adapter](../loopy_coordination.py) | Carry thread revisions, developments, and attributable outcomes through existing ownership and invalidation paths. |
| [Session prompt composition](../loopy_prompt/compose.py) and [character sheet](../loopy_prompt/sheet.md) | Static setup already includes a private notebook and daydream examples. Add current occupation during hydration and reconcile the current claim that memory does not carry between wakings. |
| [Gemini runtime](../loopy_gemini_runtime.py) | Existing behavior and cognition context use different delivery paths. Integrate the new projection through the proposed common composer, with bounded latest-state updates and separate conversational opportunities. |
| [Behavior controller](../loopy_behavior.py) | Add attributable cognitive developments as a distinct source for compatible expressive proposals, preserving deliberate-action precedence and the sole writer. |

The existing `loopy_prompt/compose.py` assembles session instructions. The dynamic shared composer described in the earlier design is still proposed; this extension does not assume it already exists.

## Consultation choices

All three requested consultations completed successfully. The [packet](associative-cognition-2026-10-25/README.md) preserves exact prompts, full responses, requested settings, and response hashes.

| Contribution | Selected | Deferred or adapted |
|---|---|---|
| [Muse](associative-cognition-2026-10-25/muse.md) | Interests separate from obligations, short resumption cues, curiosity left over after a completed activity. | Defer its taste ledger and recurring canon-amendment process; require evidence for interaction outcomes. |
| [Gemini](associative-cognition-2026-10-25/gemini.md) | Characterful working notes alongside factual orientation, shared referents, ideas with possible bodily expression. | Use flexible selection instead of fixed ripeness thresholds, motion values, or a face-based invitation gate. |
| [Claude](associative-cognition-2026-10-25/claude.md) | A live notebook, pacing that responds to lack of progress, and capture of Gemini's improvisations into continued play. | Revise selectively rather than reword every line; do not add a separate delivery slot outside the common composer or treat text output as proof of speech delivery. |

The synthesis chooses a compact notebook as the current view, durable threads as continuity, and the composer as the connection between reasoning and expression. Richer association and learning mechanisms can be added when this small loop produces worthwhile moments.
