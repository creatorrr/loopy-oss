# Muse Wonder Full 1.0 — round 2 proposal

Requested model: `muse-wonder-full-1.0`; effort: `xhigh`.
Design consultation only; no implementation or provider validation.

## A concrete trailing-compression loop

My central suggestion: treat reconstruction as *assembly of prebuilt parts*, never as a summarization job. Design proposal, not a provider capability: a background “episode carver” runs continuously alongside normal recording. It seals an episode when several weak signals agree — a complete interaction boundary (`interactionStatus=IDLE` plus drained playback), a topic or demonstrative shift in the transcript, an Activity starting or finishing — or when a hard cap of roughly 90 seconds forces a seal. Carving never blocks capture. A long turn can yield three episodes. Three short exchanges about one mug can yield one.

Within seconds of sealing, background work precomputes every representation that episode will ever need:

- **Rich:** near-verbatim dialogue script, delivery ledger, tool outcomes, candidate frames noted but not yet selected.
- **Script + frames:** transcript with speaker labels, 0–4 selected frames anchored inline at the line they illustrate, tool calls collapsed to one-line outcomes (“looked up hinge torque: 0.4 Nm, user acknowledged”).
- **Terse:** a 3–6 sentence account preserving commitments, corrections, unresolved threads, and recognition cues (“the blue bracket, crack on the left ear”).
- **Stub:** one line destined for the consolidated older account.

An episode becomes eligible to drop a level only when two newer episodes have sealed *and* it is outside the protected tail. I would define that tail redundantly: the last six complete interactions *or* the last eight minutes, whichever is larger, plus any episode holding an open thread — an unfinished explanation, a pending Activity result, an unacknowledged correction, a pronoun whose referent lives only there. Open-thread episodes are exempt from demotion until the thread closes, however old they get. This directly serves the reported pain: recent exchanges cannot be demoted by a token threshold alone.

Reconstruction then becomes a knapsack choice, made in the background and refreshed after each seal: given a target headroom, pick the richest level per episode that fits, demoting oldest-first. Crossing the trigger leaves only serialization and upload on the critical path. Crucially, the middle tier — script plus frames plus tool outcomes — is already a large win before any older-account summarizer exists.

Delivery status deserves its own ledger line per assistant utterance, using only honest, device-level states: *generated, not yet played*; *played to completion on device*; *interrupted by user speech during utterance 2 of 3*; *later explicitly acknowledged by user*. Never “heard.” An unfinished explanation is carried as structure, not vibes: “You had covered A and B. You had not yet covered C. The user interrupted to ask about B.” That single habit may do more for felt continuity than any summary quality improvement.

## Choosing frames as a set, not a ranking

Hypothetical use of a decision-model interface (Jev, OpenAI Decisions, or similar — names treated as candidate interfaces, no API assumed): the model should not return the four highest-scoring frames. Four near-identical close-ups of the same crack waste the budget. It should choose a *complementary set* maximizing something like: coverage of transcript referents + visibility of changes the transcript claims + temporal spread + legibility − pairwise visual redundancy, subject to hard constraints.

Candidate generation stays cheap and deterministic: scene-change peaks, gesture/pointing peaks, frames aligned to deictic words (“this,” “look,” “here”), and frames just before and after a claimed change. The decision model only adjudicates among perhaps 12 candidates for a 3-frame budget.

Small invented example. Hypothetical transcript: “See this crack? … If I press here it opens … okay, glue’s on … now it stays shut.” Candidates include two similar crack close-ups, a pointing frame, a blurry press frame, a sharp press frame, a gluing frame, and a final closed frame. A good decision output reads as reasoning over the set: keep the first crack close-up (establishes referent); drop its near-duplicate; keep the sharp press frame (only visual evidence for “it opens”); keep the final closed frame *because* the press frame is kept — together they encode before/after; drop the gluing frame (transcript alone carries it, nothing visually distinctive). A correction moment gets special weight: if the user says “no, the *other* hinge,” the frame at that instant is close to mandatory, because the transcript without it is actively misleading. Purely verbal episodes should often keep zero frames, and the model should be rewarded for abstaining.

Frames travel inline, adjacent to the transcript line they anchor, with a short background-generated context note (“hand pressing left ear of bracket; crack visibly open”). Inline placement turns an image gallery into evidence at the moment of reference.

## Cache-conscious layout: compaction like an LSM tree

Established from the brief: common prefixes are recommended generally, but cross-session cache reuse on this Live endpoint is unproven and must be measured via the cached-token usage fields and latency. So design for *plausible* reuse without depending on it.

The tension: trailing compression wants to demote episodes just outside the protected tail — the middle of the history. Under any strict-prefix reuse model, changing a middle byte forfeits reuse of everything after it. Fluid per-episode demotion is token-optimal and cache-hostile.

Alternative I find promising: borrow log-structured merging. Episodes graduate in *batches*. A batch of, say, eight middle-tier episodes, once all at Script level, is frozen into an immutable segment with deterministic serialization — no session IDs, no wall-clock timestamps inside, stable ordering. The reconstructed prefix becomes: system contract, then frozen segments in order. Between freezes, successive reconstructions share that entire prefix byte-for-byte; only the unfrozen middle and protected tail change. Occasionally, several frozen segments merge into the consolidated older account — an expensive rebuild, amortized because it is rare and because it buys a shorter prefix for every subsequent session.

What is necessarily rebuilt regardless: any episode whose level just dropped, everything after the earliest changed byte if reuse is prefix-strict, the live Activities snapshot (keep it in a trailing state block, after the history, precisely so its churn never touches the prefix), and the freshest tail. Tool *outcomes* belong inline in frozen episodes as immutable text; tool *liveness* belongs in the trailing block. This respects the constraint that old function-call IDs are not replayed into a fresh session — a design boundary from the brief, since that protocol is not separately established.

## Making readiness measurable, then deciding on overlap

Established from the brief: `setupComplete` precedes history hydration and proves nothing about prefill; no prefill-complete acknowledgement is documented. So replace “ready” with a curve.

Experiment design: build fixed histories at several sizes (text-only first, then text-plus-frames), upload each as initial history, then wait a controlled delay — 0, 1, 3, 10 seconds — before sending one fixed spoken follow-up. Measure time to first audio and any reported cached-token counts. Interleave conditions to cancel server drift, and include two controls: the identical history uploaded a second time in a new session (hints at cross-session reuse) versus a length-matched permuted history (should not benefit). Also compare bursting all history at once against trickling it during the delay, which tests whether an open hydration window plausibly prefills incrementally. Define operational readiness as the delay where median first-audio latency reaches within, say, 10% of its asymptote. That is decidable in an afternoon and requires no assumptions about undocumented events.

Only if that curve shows a real penalty at zero delay that decays with waiting is warm overlap justified. Conditional design: open session B early, hydrate it through watermark event N while session A continues, with Python granting B zero output authority. Proposal to validate: keep B’s initial-history window open so the delta N+1…M — including A’s final utterance and its delivery state — can be appended before closing; fallback is the already-evidenced silent text-state hydration after setup. At A’s complete interaction boundary, Python atomically flips admission ownership. User audio arriving during the flip is buffered and delivered only to B, tagged in reconstruction as “arrived during handoff, unanswered.” If B’s first response fails, A remains the fallback while native compression headroom lasts.

## One hypothetical interaction, reduced three times

Entirely hypothetical. A user holds up a warped 3D-printed bracket. Loopy begins explaining three causes of warping; the user interrupts mid-second-cause to press the bracket, showing a crack opening. They glue it together. Loopy promises to remind them to test it after curing.

After the first reconstruction, that episode is middle-tier: full transcript, three frames (crack closed, crack pressed open, glued and shut), a ledger line noting the warping explanation was interrupted after cause one, and the curing reminder as an open Activity in the trailing block. After the second reduction, it is terse: “User showed a warped bracket; pressing the left ear opens a crack (one frame retained). They glued it. Your three-cause warping explanation reached cause one only.” After consolidation, one line remains, plus the recognition cue “warped bracket, crack on left ear.”

Now the first post-handoff response, hypothetical: the user picks the bracket up again and says, “Okay, moment of truth.” Loopy replies, “The glued ear — press it like before? And I still owe you causes two and three on the warping.” Nothing there required search. The frame, the interruption ledger, and the open promise were simply present. That is the continuity feel to optimize for: not total recall, but no dropped threads.

## A bold experiment, and the smallest first step

Bold but plausible: a *disposable shadow probe*. Before any real cutover, hydrate a throwaway session with the exact reconstruction intended for B, ask it three background-generated continuity questions (“What was the user pointing at when they said ‘the other one’?” “What had you not yet explained?”), score the answers with a decision model against the episode ledgers, then discard the probe so its Q&A never pollutes real history. Cutover proceeds only if the probe passes; failures tell you which episode was demoted too far. Continuity stops being a hope and becomes a gate with a failure diagnosis.

Smallest useful first implementation: skip raw audio replay (unvalidated on this endpoint — the rich path can be tested separately against this honest text-plus-frames fallback), skip older-account consolidation, skip overlap. Build only the background episode carver, Script-level representations with delivery ledgers, heuristic frame candidates with decision-model set selection, protected-tail rules, and reconstruction at a headroom trigger with native compression retained purely as an emergency backstop. Log first-audio latency and run the probe questions by hand on five handoffs.

Three choices most worth discussing:

1. **Batch-frozen segments versus fluid demotion** — token optimality now, or prefix stability that *might* pay off in cache reuse and latency once measured?
2. **Protected-tail definition** — interaction count, wall-clock minutes, or open-thread exemption as the dominant rule when they conflict?
3. **Frame authority** — should the decision model merely rank deterministic candidates, or also control the per-episode frame budget, including choosing zero?
