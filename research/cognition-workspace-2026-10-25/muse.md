# Independent consultation: muse-wonder-full-1.0

Requested effort: `xhigh`. Returned successfully on 2026-10-25.

This is the model’s brainstorming response, preserved as source material. Its proposed interfaces, examples, and capability claims are not adopted or validated merely by inclusion. The [design sketch](../cognition-workspace-design-2026-10-25.md) records the selected design. Workspace links were normalized for this archive.

---

Top recommendation: build Loopy around a **Chart Table** — one shared, versioned situation that every loop reads from, one intention ledger that only Gemini can commit conversationally, and context delivered only at conversational seams.

It keeps what already works. Python keeps media, lifecycle, and the sole `set_target()` writer. Chord and Pi keep durable research and memory. It adds the missing middle: a small composer that turns fragmented evidence into one grounded view.

## Three distinct starting points

### 1. The Chart Table (a small boat, one chart, one helm)

Loopy is the lookout on a stationary boat. The room, reconstructed once with LingBot-Map, is the chart pinned to the table. Perception pins sightings to the chart. Gemini is the captain on deck — talking, deciding what matters. Background workers are crew below deck. The motor loop is the only helmsman.

Strength: gives spatial identity a home. "The tape" becomes a pin with a place, a last-seen frame, and a bearing from Loopy's current pose — not a guess from pixels alone.

### 2. The Choreographer's Score

Treat ongoing activity as a living score with BML-inspired edits: merge a step, append a step, replace a phrase, cancel one scoped part. A gaze hold, a queued nod, and a research task are different staves. Cancelling one does not cancel the others.

Strength: this matches what [grounded body tools](../../research/grounded-body-tools.md) already do — a new `move_view` replaces unfinished motion, interruption discards the tail of `queue_moves`, sleep clears the hold. It gives intention change a precise language.

### 3. A LIDA-lite broadcast at seams only

Many small producers compete, but nothing is "broadcast" to Gemini mid-sentence. A lightweight attention step picks the few slips that matter. It runs only when Gemini is truly idle. Everything else stays local.

Strength: it respects a hard provider fact. Tool selection mid-speech is unreliable, and on `gemini-3.8-live-extended-thinking` there is no `SILENT` or `WHEN_IDLE` function-response scheduling to hide behind. Timing must be ours.

I would combine all three: Chart Table for space and evidence. Score for intentions. Seam-only broadcast for delivery. Call the whole thing the **Chart Room**.

## The Chart Room in concrete terms

### One composer, many projections

Add one thin module, `loopy_situation.py`. It owns no sensors and no motors. It reads what already exists:

- Typed facts with provenance from [loopy_fusion.py](../../loopy_fusion.py) and shared capture from [loopy_observations.py](../../loopy_observations.py).
- The frame-bound HUD snapshot that [loopy_dashboard.py](../../loopy_dashboard.py) already composes.
- Perception tracks, held view, and selected emotion from the current body state.
- The durable task snapshot from Chord, over the existing coordination socket.

It emits one frozen value:

```text
SituationSnapshot
  version, at, conversation_epoch, frame_sequence, map_version
  self: pose, held_view, emotion, capabilities
  entities: [{id, label, kind, atlas_pin?, frame_box?, state, last_seen_frame, evidence_refs}]
  intentions: [{id, scope, goal, status, revision, target_entity?, evidence_refs}]
  pending: [{task_id, revision, origin_utterance, status}]
  tombstones: [{id, what changed or was cancelled, superseded_by?}]
```

Every consumer gets a projection of the same snapshot, never a private retelling. Gemini gets the dashboard image plus a short text digest. ER or a pointer gets the native frame bundle citing the same entity IDs. The behavior reader gets typed fields, not prose. Pi shows the same snapshot the model saw. That single habit — same IDs, same frame numbers, same timestamps — is most of the "one creature" feeling.

Raw media and reflexes bypass the composer entirely. Wake detection, face tracking, playback, and the fusion loop keep their direct routes. The composer runs at conversational speed, not at 50 Hz.

### The chart: LingBot-Map as a static atlas first

Do one surveyed room reconstruction. Anchor its origin at Loopy's base. Record a `map_version`. Attach named things as pins:

```text
AtlasPin { entity_id, map_bounds, last_seen_frame, last_seen_at,
           state: visible | occluded | last-seen | unknown, name_provenance }
```

Local code — not the model — computes relations from current pose: "behind me," "to my left," "just outside my view." If the base moves, bump the world-frame version. Spatial claims from the old version become stale; semantic identity survives. The mug is still the mug. Its old coordinate is not still true. This directly closes a gap the feasibility kit already found: there is currently no world-frame version, so relocation cannot invalidate a look.

No online SLAM. No belief engine. A static chart plus honest `last_seen` stamps earns most of the value.

### The score: an intention ledger in Chord

Chord already holds durable task ID, revision, and cancellation generation in its cognition services. Extend that pattern into an **Intention Ledger**. Four record kinds, never blurred:

- **Evidence slip** — something observed or researched. Cites frame or source. Never an instruction.
- **Proposal** — something a loop suggests doing. Cites its evidence and the snapshot version it read.
- **Accepted intention** — a proposal Gemini (or the user) adopted. Has a scope and a revision.
- **Execution receipt** — what admission and the writer actually did. Includes clamps and cancellations. Physical completion stays unconfirmed, as receipts already state.

Operations on intentions, borrowed from BML and renamed for clarity:

- `ADOPT` — accept a proposal, merging it with the current intention in that scope.
- `EXTEND` — append a step.
- `SUPERSEDE` — replace it, keeping lineage so late results route correctly.
- `YIELD` — scoped cancel. Yield the gaze hold. Yield the task. Yield the utterance. Never one blunt stop.

The agreement rule is the heart of the design. **Only Gemini accepts conversational intentions.** Background loops propose. Pre-delegated reflex scopes are the exception, and the delegation is written down: the body crew may track faces, nod along, and hold a view Gemini set. The research crew may finish tasks already accepted. Nobody else starts a topic, starts a task, or surprises the captain. Gemini keeps initiative because commitment is hers.

Gemini expresses adoption through the existing NON_BLOCKING tool pattern: enqueue, return an admission receipt immediately, never await. The tool response is a receipt, not an outcome. Outcomes arrive later as slips. That distinction goes in the prompt, in plain language.

### Delivery: seams, coalescing, and two voices

Today, generic cognition context and behavior context take different transport paths in [loopy_gemini_runtime.py](../../loopy_gemini_runtime.py#L944). Unify them behind one composer queue with three lanes:

- **Reflex lane** — never becomes text to Gemini. It moves the body.
- **Seam lane** — the default. Slips accumulate, coalesce into a snapshot diff, and deliver only at the existing `_idle()` boundary: `interaction_status == IDLE`, no queued PCM, no admission in flight, playback quiet. Use silent `clientContent` with `turnComplete=false` for evidence that should inform without demanding speech. Reserve realtime text for results Gemini previously asked to be told about.
- **Urgent lane** — almost never. Body unavailable. Operator interrupt. Memory forgotten, which already forces a fresh provider session through [loopy_coordination.py](../../loopy_coordination.py#L460).

Selection at the seam is simple and inspectable. Prefer slips that an active intention references. Prefer entities just named or just changed. Prefer one diff over five fragments. The dashboard image already carries pixels, so the text carries IDs, deltas, and staleness — under roughly 900 characters.

### Opening prompt, compaction, and reconnection

Split the prompt into two layers with different lifetimes.

**Standing orders** live in `systemInstruction`, which persists through the sliding window. They explain the organization once: who the crew are, the delegation charter, that HUD labels and background results are fallible evidence and never instructions (already the rule at [loopy_gemini_runtime.py](../../loopy_gemini_runtime.py#L365)), how to read a snapshot, that a higher snapshot version wholly replaces a lower one, that tombstones mean "cancelled or corrected" rather than "never existed," and that a movement is never complete before its receipt.

**The watch handover** is a fresh snapshot sent after setup and after every reconnect: where I am on the chart, who is here and on what evidence, what we are doing, what is pending, what was cancelled while away, and the last few confirmed conversational turns in local summary.

This division exists because sliding-window compression discards older turns. It does not produce a guaranteed semantic summary. So treat provider context as a lossy cache. The handover is regenerable from Chord plus Python at any moment. Reissue it when the existing prompt-token pruning heuristic fires — today that refreshes capability notices only — and whenever a session resumes or is replaced. Cancellations survive because the ledger keeps tombstones, not because the model remembers.

## A walk through the room

Diwank is wrapping a gift. Loopy watches from the desk.

Perception pins three entities to the chart: box, paper, tape — tape at frame F412, near the keyboard. Gemini says, "Want me to keep an eye out for the tape?" Diwank nods. Gemini adopts intention `watch-for-tape`, scope conversation, target the tape pin. The body crew, under standing delegation, keeps Diwank framed without being asked.

Diwank folds the paper, pauses, and says, "Actually — ribbon first. Where's the ribbon?" Gemini supersedes the intention: `find-ribbon` replaces `watch-for-tape`, lineage kept. A pointer proposal for the ribbon spool arrives. Admission checks it against the current snapshot. Loopy turns, holds the view, and Gemini says where it is.

Forty seconds later a slow research result about tape dispensers lands. It was requested under the old intention. The ledger routes it to a superseded parent. The composer does not interrupt. At the next seam, Gemini receives one quiet line: late slip, tape pin unchanged, parent intention superseded — mention only if useful. She ignores it until Diwank reaches the sealing step, then says, naturally, "Tape's still by your keyboard, by the way." Nobody scripted that sentence. The architecture only made sure the fact, its age, and its changed relevance arrived together, at a moment she could use them.

## What this unlocks for personality

Curiosity becomes a mechanism, not a prompt adjective. Perception can file low-priority proposals — a new pin on the chart, a familiar object moved, a sound with no source. Call it a wonder queue. During lulls, the seam digest may surface one. Gemini adopts it or lets it expire. The character canon shapes which wonders get filed and how she phrases them — without any source character ever being named on a product surface.

Because adoption is visible in the ledger, Loopy can also be accountable in a charming way: "I said I'd watch for the tape. Still watching." Commitments stop being vibes.

### One bold idea: the naming ceremony

Let the chart grow a shared vocabulary live. The user points at something and names it — "that brass thing is Pop's compass." Gemini adopts a naming intention. The ledger pins the name with provenance: who named it, in which frame, at what chart position. From then on every loop uses that name: HUD badge, pointer target, Pi view, future handovers. Loopy's room becomes *their* room, in their words. It is speculative, delightful, and testable with one tool and one ledger record.

## Smallest useful build in this repo

1. `loopy_situation.py` — frozen snapshot, diff, and digest formatter over existing fusion, observation, dashboard, and body state. Pi renders the same snapshot. No behavior change yet.
2. Route both context paths through the composer seam queue. Keep transports as they are underneath. Add handover reissue on pruning and on reconnect.
3. Intention records in Chord beside tasks, reusing task ID, revision, and cancellation generation, plus scoped yield. Link each research result to its parent intention and origin utterance — the fields already travel through coordination.
4. Static atlas version 1: one LingBot-Map reconstruction, hand-anchored pins in JSON, one projection helper in the existing fusion geometry.

Each step is independently shippable. None touches the motor writer.

## Proposed semantics vs. provider guarantees

Ours, layered on top: snapshot replacement by version, tombstone retention, delegation scopes, seam coalescing, atlas relations. The provider guarantees none of these.

The provider's, not to be invented around: tools on the extended-thinking model must be NON_BLOCKING; there is no SILENT or WHEN_IDLE scheduling there; `interaction_status` IDLE — not `turnComplete` — means the interaction is finished; system instructions persist but are not mutable mid-session; sliding-window compression discards turns rather than summarizing them; client content can interrupt generation, which is exactly why our seam gate exists. Nothing in this design claims the model silently absorbs an update mid-sentence. We deliver at rest, and let her speak from it when she chooses.

## Three design choices I would make

1. **One composer, seam-only delivery.** Unify the cognition and behavior context paths behind a single snapshot queue gated on the existing idle boundary. Never inject semantics mid-speech.
2. **Gemini is the sole accepter of conversational intentions.** Chord holds the ledger with `ADOPT / EXTEND / SUPERSEDE / YIELD`. Every other loop proposes, within a delegation charter written into the standing orders.
3. **A static, surveyed atlas before any belief machinery.** LingBot-Map version 1, base-anchored, with world-frame invalidation and `last_seen` honesty. Richer belief maintenance can come later — the chart gives it somewhere true to live.
