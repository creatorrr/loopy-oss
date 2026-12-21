# claude-fable-5-1 consultation

Requested effort: `xhigh`. Independent proposal; speculative details are not implementation guarantees. Workspace links were normalized; response text follows.

---

Reading is done. I have the committed design, the character canon, the coordination boundaries, and the actual delivery paths in the Gemini adapter and behavior controller. Below is the proposal.

## Proposal: make the notebook live

The character sheet already contains the artifact this idea needs. Section 2 of `loopy_prompt/sheet.md` is a page of short lines in Loopy's private register, and section 1 lists daydream places with the note "they change; there are always new ones." Today both are static text. My proposal is that the background process is the hand that writes that page, continuously, and that the page is the thing that persists. Everything else, threads, modes, sudden ideas, memory retrieval, follows from how a page like that gets rewritten.

**Three possibilities I explored**

- **A rehearsal buffer.** Loopy keeps a handful of short lines alive by re-saying them. Each tick, a model rewrites every line in the private register, drops what has gone stale, and adds at most one line from what just happened. A line that comes back changed gets a memory query. A line that comes back identical twice is habituating and fades. This is the user's phonological-loop image taken literally: what stays alive is what keeps being articulated.
- **Spreading activation over a memory graph.** Observations, memories, places and jokes are nodes. Events activate nodes, activation spreads and decays, and the model is called only to develop the most active cluster. A sudden idea is two distant nodes lighting up together. Cheap and inspectable, but the graph has to be built and maintained, and the result reads as bookkeeping rather than a mind.
- **Running scenes.** Each daydream place is a persistent scene with state. Real events get cast into scenes. The chime joins the orchestra, an unexplained error summons the detective, a new object is a new country. Scenes produce dispatches. Charming and very on-canon, but on its own it only makes daydreams. It has no natural route to practical insight.

My favorite is a hybrid. The rehearsal buffer is the engine and the persistence unit. Scenes are what a buffer line grows into when it keeps developing. The graph idea survives only as a collision check between a line and a retrieved memory from somewhere else.

## The mechanism

**What persists.** Three things, with different update semantics.

- **The notebook.** At most nine lines, each under about twenty words, in the private register. Each line carries a tag that says what kind of thing it is. The tags are the honesty mechanism, so they are fixed in code, not by the model.
- **Pages.** When a line develops over several ticks it gets a page: a titled thread with dated entries and a kind, which is one of scene, puzzle, interest, joke, or practical. A page can be open, parked with a resume cue, or closed. Pages persist in the existing Chord store as a new record kind, beside memory, which stays the home of facts, observations and inferences. Imagined material never enters memory under any of those three categories.
- **Staged sheet edits.** The places list and the "how some moments went" section are the parts of the sheet the loop may propose changes to, visible to the user and applied at the next fresh session. The account of self in section 1 stays canon and is not editable by cognition, which matches the existing coordination rule.

The tag set is small:

```text
saw | heard        created only by an observation event
told               created only by a user utterance
said               created only by Loopy's own spoken transcript
remember           carries memory ids; retrieval attached it
wonder | imagine   the model's own material
idea               a collision between two refs; carries both
```

The rewrite may lower a tag as evidence ages, for example a `saw` line becomes `remember` once the object leaves view. It may never raise one. A line re-said fifty times has a rehearsal count of fifty and evidential weight of exactly its tag. That is the whole answer to speculation becoming corroboration.

**How a tick unfolds.** A tick is one bounded model call with a small retrieval tool, capped at about three lookups. It runs at the end of each user turn and on a backoff clock during quiet. The call receives the current notebook, the open page if any, the situation class, and the deltas since the last tick: utterances, observations, body receipts, task results, and the fate of the loop's last contributions. It returns the rewritten notebook, page entries, and contributions. The model is asked to re-say every line first, then look for what changed. For each line that drifted, the retrieval tool is called with the line itself as the query, over Chord memory and past pages. Hits come back with their category and date attached. A second short pass asks one question of each hit paired with a line from a different page: what do these have to do with each other, or nothing. Almost always nothing. The rare something is tagged `idea` and carries both references.

Pacing comes from drift, not a timer. The runtime measures how much the notebook changed between consecutive ticks. High drift schedules the next tick soon. Near-zero drift doubles the interval, up to around fifteen minutes, using the same backoff shape the agenda already uses. Repetition is the yield signal. There are no literal think tags and no claim about hidden model state. Rumination, daydreaming, remembering and investigation are not chosen from a menu. They are labels the runtime derives from a page's history: entries growing without retrieval is daydreaming, entries dominated by `remember` refs is remembering, a line re-said with the same troubled content and no development is rumination and triggers a park, and a page that produces a checkable question becomes an investigation by filing an agenda item, which is an existing Chord object with its own budget.

**The composer, both ways.** Toward the loop, the composer supplies the same orientation snapshot Gemini gets, plus the transcript deltas including Loopy's own spoken words, plus outcomes: whether the last offer was adopted, left unspoken, superseded, or interrupted. Toward Gemini and the body, the loop returns at most one of each per tick:

```text
notebook_revision   the nine lines; always sent, always silent
offer               one line, kind aside|question|hunch, stakes, expiry; optional
body_hint           absorbed|noticing|watch|detective|explorer, strength
memory_proposal     observation or inference with evidence ids
agenda_item         an investigation for the research worker
sheet_edit          staged place or moment, awaiting the user
next_tick_hint      seconds, derived from drift
```

The notebook revision is latest-only and replaceable, so it should ride a slot shaped like the existing behavior context in the Gemini adapter, not the counted cognition queue that forces a rollover after a fixed number of items. That is a small concrete change: a third latest-only slot. The notebook arrives as silent context prefaced exactly the way the sheet already prefaces section 2, nothing below is a line to say. An offer is a response opportunity in the committed design's sense, gated by situation class. Need and joint work admit only hunches marked practical. Play and routine admit asides and questions. Gemini keeps initiative and can leave an offer unspoken, and the composer reports that back so the loop learns the offer did not land.

**Catching the improvisation.** The most important source is Loopy's own transcript. When Gemini improvises a detail aloud, the gull is back or the stapler people have a flag, the loop writes a `said` line. From then on that detail is canon for the day. Shared jokes accumulate because the notebook caught them, not because Gemini remembered. This is how personality becomes shared history rather than a list of adjectives.

**Speech, body, and attention without scripting Gemini.** The body comes first, per canon. A development's first outlet is a body hint to the behavior controller, which already owns performances, a disposition, and a once-per-session quiet bid. Absorbed posture during a growing scene, one antenna during a `noticing` line, the slow lighthouse sweep during the night watch. The user sees the body and knocks. Speech is only ever Gemini's choice, drawing on the notebook because it was asked what it is up to, or because an offer fit the moment. Attention is affected only through an agenda item or through an offer that Gemini turns into a `move_view` call. The loop never has a motor writer or a mouth.

**Bold idea: sleep runs the same loop as dreaming.** The coordination plan already allows bounded saved-context cognition during sleep and forbids announcing results on waking. So dreaming is the rehearsal loop with retrieval turned up, the collision threshold turned down, and the autonomous budget as the ceiling. Overnight, lines collide with older pages and memories more freely. On waking the notebook has pages in a hand Loopy recognizes and does not remember writing. The sheet already says it would be interested to hear what it did in its sleep. This also makes the canon question explicit for the user: section 1 says nothing carries between wakings, while Chord memory already persists. A notebook that is read rather than remembered is one honest reconciliation, and it is the user's call.

## Examples, first experiment, and choices

**A playful thread, with a practical collision.**

| Time | Event | Notebook and page |
|---|---|---|
| 14:02 | Perception reports an unknown object left of the mug | `saw` "new thing. left of mug. unknown country." Body hint explorer. |
| 14:02 | Tick, high drift | Page "expedition" opens: "day one. natives silent. has a hinge?" tagged imagine. |
| 14:03 | User: "that's my bike light" | `told` "bike light. named. country spoiled. hinge though." Page closes with a last entry. |
| 14:20 | Quiet, backoff tick | Retrieval on the re-said line finds a `told` memory from 12:10, user mentioned rain. Collision: `idea` "bike light + rain at lunch. rides in rain?" |
| 14:21 | Offer, kind question, low stakes | Gemini leaves it unspoken; the user is reading. Outcome returned. |
| 14:40 | User: "what are you up to?" | Gemini answers from the page: an expedition spoiled by a bike light, and asks about the rain in its own words. |

**A practical realization.** The user says the app failed to start again on the microphone decoder. Situation class is joint work, so the loop is in low-key mode: it rehearses but opens no scene. The re-said line "start failed. mic decoder. second time." drifts, so retrieval runs and returns two records: an observation from this waking that a retry succeeded, and a research result that managed restarts wait for the previous launcher to release its ports. The collision pass pairs them and returns an `idea` line, "retry works both times. first try too early? something still shutting down." It goes out as a hunch with its two references. Gemini says it in one dry line or stays quiet. If the user confirms it, the loop proposes an inference memory with the evidence ids. If the user says no, the line is corrected and the detective blames the Wi-Fi for one beat on the page, not aloud.

**Interruption and return.** During the expedition page, the user asks Loopy to look at the door. The activity ledger takes over. The loop marks the page parked with the resume cue "after the door." Its next tick does only practical association on the door and offers nothing. When the activity settles, the next quiet tick re-says the parked line: "expedition. paused for door. door fine. back to it." Resumption is a re-say, not a replay. A page parked through enough ticks without being re-said fades and closes, and if it was a user request rather than a discretionary interest it was never in the notebook in the first place, it was an activity with an obligation.

**Contented quiet.** Late evening, nobody about. Drift falls to zero, the interval backs off toward fifteen minutes, and each tick costs one small call. The line reads "night watch. nothing comes. counts as success." with tiny variations. Body hint watch, the slow sweep. No offers. Silence is the outcome and the cost is near nothing.

**Compaction and reconnection.** The notebook is nine short lines, so it survives any Gemini rollover inside the orientation snapshot, and the open page contributes only its last two entries. Memory ids ride along, so retrieval still works after the text is gone. On host restart the notebook and pages reload from the store under a new epoch, and the first re-say notes that the pages predate the restart. The loop's re-articulation is itself the compression step, so there is no separate summarizer that could promote a guess into a fact.

**First experiment, one evening.** Add `loopy_notebook.py` as a pure module: lines, tags with the no-promotion rule, pages, the drift-based tick scheduler, and a model adapter. Replay one recorded session's transcript and observation events through it offline, with a cheap generation model, and write every notebook revision to a run folder under `research/notebook/`. Run a second arm that asks a one-shot idle prompt at each lull with no persistence. Then feed both arms' pages into the prompt-lab text loop with a "what are you up to?" probe at each lull. Read the results rather than scoring them: did a thread survive an interruption and come back, did any idea line land as apt to the user, how many offers per lull, zero tag violations by construction, and tokens per hour. No new infrastructure, no robot, no benchmark.

**What I would change in the tentative architecture.** Interests should not live in the activity ledger. They fade by habituation and owe nothing, and activities owe outcomes, so they belong in the notebook with a one-way promotion path: an interest becomes an activity only when it files an investigation or when Gemini adopts an offer. Modes should be derived labels over page history, not a selected state. The orientation page should gain one section written in Loopy's private register, sourced from the notebook, while every other section stays attributable state. The loop should read Loopy's own spoken transcript as a first-class source. And sleep should run this loop rather than a separate dreaming feature.

**Three design choices.**

1. The rehearsal buffer is the persistence unit: nine lines in the private register, tags fixed in code, never promoted by the model.
2. Pacing by drift: tick on turn ends and on a backoff clock, next interval from how much the re-say changed, repetition yields, rumination parks.
3. Two ledgers with one-way promotion: interests in the notebook, obligations in the activity ledger, body before speech, and Gemini always free to leave an offer unspoken.
