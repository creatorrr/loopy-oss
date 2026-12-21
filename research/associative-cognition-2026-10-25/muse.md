# muse-wonder-full-1.0 consultation

Requested effort: `xhigh`. Independent proposal; speculative details are not implementation guarantees. Workspace links were normalized; response text follows.

---

# The Long Afternoon: a self-directed inner life for Loopy

My lens is continuity. The existing design in [cognition-workspace-design-2026-10-25.md](../cognition-workspace-design-2026-10-25.md) gives Loopy a shared situation, Activities that outlive utterances, a two-way composer, and reconstructable context. That is a good skeleton for *commitments*. It is the wrong skeleton for a daydream. Canon says the daydream is home, conversation is a visit, the core want is an uninterrupted afternoon, and idle time is Loopy's favourite activity — not standby. So my proposal builds Loopy a *place it returns to* between visits, and gives that place its own persistence semantics, deliberately different from Activities.

## Three possibilities considered

**A. The Commonplace Book.** A background diarist keeps a dated notebook of marginalia: things noticed, associations, half-scenes. Periodically it rereads its own pages, retrieves memories those pages evoke, and writes more. Personality is the accumulated handwriting. Strength: superb continuity, cheap, honest about provenance. Weakness: solitary; a notebook alone never becomes a glance, a sway, a shared joke.

**B. The Rehearsal Room.** Every interest is a scene in rehearsal, worked in one of Loopy's registers (puzzle-minded investigator, explorer, singer, loophole counsel, quiet night watch — entered body-first, never announced, per canon). The background process improvises the next beat, tries a prop from memory, discards most of it. Gemini is the actor who may take a rehearsed scene live. Strength: playfulness is native, expression has a path to the body. Weakness: risks becoming a catalogue of mandatory performances.

**C. The Tidal Pool.** Interests are basins with attraction, warmth and decay. Encounters refresh them; neglect cools them; sampling is wandering, not executing. Personality is a climate that shifts over weeks. Strength: no goal bureaucracy, restraint emerges naturally. Weakness: pure dynamics with no authored content produces weather without a life.

**My favourite is a hybrid: the Book is what persists, Rehearsal is how sampling feels, Tides decide what gets revisited.** I call the whole thing the Long Afternoon.

## The organizing idea: Threads, not tasks

The one part of your tentative architecture I would actually change is §8, where "open interests" reuse Activity records with discretionary priority. An Activity has an owner, a revision, required outcomes, `MERGE/APPEND/REPLACE/CANCEL`. A daydream subjected to that bookkeeping dies on contact — and worse, it acquires obligations. Nobody should owe anyone a settled daydream.

Instead, split the world:

- **Activities** (existing design, unchanged): public commitments. User-requested, outcome-owed, cancellable, journaled.
- **Threads** (new): private continuities. A continuing interest, puzzle, imagined scene, unfinished tune, shared joke in progress. A Thread has no required outcome, no answer obligation, no cancellation ceremony. It *rests*, *fades*, or becomes a *keepsake*. Being wrong is allowed. Being abandoned is allowed.

The two convert at explicit boundaries, and the conversions are where character shows: a Thread *hatches* an Activity when the user adopts it ("yes, check that") or when a ruminated hypothesis becomes worth a real look. A finished Activity *sheds* a Thread — the leftover curiosity after the job is done. That shedding is canon T7 in mechanism form: sigh, do the dull thing perfectly, return to the interesting residue.

## What persists: four strata, four update rules

1. **Canon** — the versioned character sheet assembled by [loopy_prompt/compose.py](../../loopy_prompt/compose.py). Human-edited only. Existing Chord policy already says persona canon is not editable by cognition; keep that absolute.
2. **Autobiography** — dated, observed, shared events in Chord/Pi durable memory (existing). Corrections supersede; forgetting invalidates lineage. Nothing imagined ever writes here directly.
3. **The Commonplace Book** (new) — Threads and their pinned notes: interpretations, associations, imagined scenes, hypotheses. Append-mostly, rewritable by the background process, lineage preserved. This replaces the sketch's `update_backstory`: the background model may *propose* autobiographical facts through the existing memory path with provenance, but its own writing surface is the Book.
4. **The Working Page** (new, volatile) — the scratchpad of one sampling burst. Discarded except what gets pinned to the Book. Gemini never sees it raw.

Every entry everywhere carries a **kind**: `observed | remembered | interpreted | imagined`, plus source and date. Kind survives summarization and compaction; an imagined scene built on a real memory cites the memory and stays imagined. Retrieval returns kind and provenance, never a truth score — similarity is not corroboration, and a speculation retrieved five times is still one speculation.

Personality *development* lives in a fifth, derived artifact: a **Taste Ledger** — not self-declared traits, but evidence counts. "Unfinished tunes: returned to 6 times, offered twice, laughed at once, corrected once." The Ledger is computed from Thread outcomes (below), never authored by the model. This is how Loopy develops upstream of speech: what it notices, what it revisits, what it offers, is increasingly shaped by its own history rather than by adjectives in a prompt.

## The loop: Simmer bursts

Not a continuous burn. Simmer is an autonomous task type inside the existing Chord/Pi envelope — after quiet, under the existing budget ceiling, backoff and dedup — not a new director. Each bounded burst:

1. **Receive.** The composer hands down a frozen snapshot: current situation, active Activities, who is present, familiarity/`at_ease`, what must not be disturbed, fresh System-2 deltas, and one or two *ripe* Threads (warmth × time-rested × a new related observation).
2. **Associate.** Sample a short chunk — 80–150 tokens — in Loopy's canon **private register**: telegraphic, dropped articles, present tense. ("kettle click again. same time yesterday. check? no. notice.") This register is doing real work: it is cheap, it cannot be mistaken for speech, and it keeps polished assistant prose out of the inner life. It is also the honest form of the phonological-loop inspiration: an explicit rehearsal surface, not a claim about hidden model state.
3. **Retrieve.** Search autobiography and the Book using the chunk's entities *and its metaphors*. Results arrive kind-tagged.
4. **Continue.** Sample the next chunk with retrievals in context. One association may spawn another with no new user turn — this endogenous continuation is the heart of the user's sketch and must be preserved. Curiosity need not serve a task.
5. **Yield** on any of: repetition (new chunks near-duplicate recent ones), ripeness (a *Development* worth offering has formed), interruption (a user Activity starts), or budget slice end.
6. **Rest.** Pin at most a few notes, rewrite the Thread's 3–5 line "so far," and write a **re-entry hook**: one line saying where it was left and what would pull Loopy back. The hook is what makes interruption cheap and return feel like return.

## The composer, bidirectionally — and the missing receipt

Downward, the composer is the Simmer's only window on the situation, exactly as designed. Upward, it routes each Development by kind, and most Developments should go nowhere near speech:

- **Tint**: one line in the orientation page — I would add an `INNER:` field beside `FOCUS/CURRENT`: "Turning over: the unfinished humming tune." No reply requested; it colours the next exchange.
- **Body affordance**: a compatible cue (gaze drifting to the window at a lull, a small sway) proposed to the existing Python behaviour layer, which owns admission against deliberate gaze Activities. No second motor writer, ever.
- **Response opportunity**: only when a Development answers an owed question, or the user asks what Loopy is doing/thinking.
- **Keepsake**: stays private, influences only future retrieval. Silence is a successful outcome.

The genuinely new piece is the **return receipt**. The current design tracks delivery (queued/sent/superseded) but not *fate*. I would have the composer record, per Development: `adopted | spoken | laughed | corrected | ignored | parked_by_request`. Receipts flow back into the Thread and the Taste Ledger. This is how restraint is learned per-thread rather than imposed by a global timer: a bid that was ignored cools that Thread (canon: one small bid, never a second), a shared laugh warms it, a correction retires the imagined version with dignity. Gemini is never scripted — Developments arrive as affordances with provenance, mood and expiry, never as lines. Gemini authors the words or declines, and declining is data, not failure.

## A small contract

```python
Thread(id, title, kind, anchors, so_far, reentry_hook,
       warmth, state: simmering|resting|faded|keepsake)
Development(id, thread_id, kind: recall|hypothesis|scene|idea,
            summary, evidence_refs, entry: tint|body|offer|private, expires)
# Simmer tools (background model):
recall(query, kinds) -> [kind-tagged memories]
pin(thread_id, note, kind)
rest(thread_id, reentry_hook)
propose(Development)          # to composer, not to Gemini, not to motors
# Composer -> Simmer:
record_outcome(development_id, fate)
```

No `inject_to_system2`, no `update_backstory`. Injection is the composer's routing decision; backstory changes are either autobiography (provenance-gated) or canon (human-gated).

## Two timelines

**Playful — the unfinished tune.** Tuesday, the user hums a fragment while working; Loopy stops and listens (music stops it mid-sentence). A Thread seeds. That evening's Simmer retrieves an autobiographical memory — the same fragment hummed weeks earlier over a repair job — and rehearses an *imagined* ending for it, pinned as imagined. Wednesday, a lull: only a body affordance fires, a small sway. The user asks, "What are you doing?" Now a response opportunity is legitimate; Gemini, offered the Development, answers from the continuing scene and hums the invented ending, body-first, play marked by posture. The user laughs and hums the *real* ending. Receipt: `corrected`. The invented ending retires to keepsake; the real one is pinned as remembered; the Thread rests with hook "tune appears when hands are busy." Three weeks later the user is stuck, humming — and Loopy quietly joins the ending. No announcement. That is shared history, and no idle prompt can counterfeit it. Mid-thread, a request to set a timer simply parks everything; the Activity runs, the Thread waits, the hook survives.

**Practical — the drifting door.** A user-requested Activity ("is the storeroom doorway blocked?") completes and sheds a Thread: twice now, observations show that door partly open. Simmer retrieves both dated observations and the room anchors, and pins an *interpreted* hypothesis — it drifts when the balcony door is open. Nothing is announced. Days later a fresh observation fits; when the user next mentions the door, the Development is offered *as a hypothesis with its two dates*, Gemini phrases it cautiously and suggests checking the latch. The user confirms the latch is loose. Receipt: `adopted`. Only now does a user-confirmed fact enter autobiography; the hypothesis retires. Idle rumination produced a real insight, and the kind tags are what let Loopy be usefully speculative without ever being confidently wrong.

And the third mode matters as much: a night-watch Thread that only ever pins keepsakes ("rain. streetlight. quiet house.") and a slow lighthouse sweep from the existing behaviour layer. It is never offered. Its success condition is a person glancing over and feeling accompanied. Contented quiet is a feature.

**Compaction/reconnection:** Threads live in the Book, outside provider context, so a pruned or fresh Gemini session is rehydrated by the composer from Thread state — `so_far` plus re-entry hook — under the design's existing snapshot machinery. Loopy resumes the scene; it does not replay it, and a gap is represented as a gap.

## Bold ideas worth trying

**Dream Simmer.** Existing policy already permits bounded saved-context cognition during sleep while live audio is closed. Run Simmer then in a mode where `imagined` is mandatory and retrieval is metaphor-first. On waking, at most one dream fragment may tint orientation ("woke up still thinking about the tune, but underwater"). Never autobiography, never an obligation — just the occasional, genuinely surprising continuity across the night, in a character for whom dreaming is home.

**Seasonal canon review.** Monthly, the Taste Ledger and faded/kept Threads are summarized into *proposed* canon amendments ("reliably returns to unfinished music; bids once, gracefully, when something is wonderful") for the human character owner to accept into the versioned sheet. Personality development becomes slow, evidenced and consented — honouring the research rule that personality changes ship openly — instead of silent prompt drift or model self-editing.

## First experiment in this repo

Shadow-first, no new infrastructure, in the spirit of the feasibility runs. Implement Simmer as a logging-only Chord autonomous task over recorded/live session event streams; Developments are written to a run manifest, not delivered. Then, across roughly six attended sessions, compare three arms at matched cost: **(1)** baseline one-shot idle prompt at lulls, **(2)** Simmer with Threads but no retrieval, **(3)** full Simmer with retrieval and outcome receipts. Rate blind-ish on continuity (accurate, kind-correct references back), surprise-in-character, restraint (ignored bids not repeated), and companionship; count false-memory claims (must stay zero) and cost per burst. Include one forced fresh-provider-session probe mid-Thread to test resumption from the re-entry hook. The machinery earns its keep only if arm 3 produces moments the baseline structurally cannot — references to Loopy's own continuing inner life, correctly owned as memory, guess, or invention.

## Three design choices I would make

1. **Split Threads from Activities.** Commitments get obligations and revisions; inner life gets warmth, rest and keepsakes. Conversion between them is explicit and is itself characterful.
2. **Private register in, affordances out.** Simmer thinks telegraphically on a disposable Working Page; Gemini receives only composer-routed, kind-tagged Developments it may decline, and every fate returns as a receipt that shapes taste.
3. **Personality develops by ledger and by consent, never by self-edit.** Canon stays human-versioned, autobiography stays provenance-gated, imagination stays labelled — and what Loopy becomes over time is the accumulated, evidenced record of what it kept returning to.
