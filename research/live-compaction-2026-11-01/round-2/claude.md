# Claude Opus 5.5 — round 2 proposal

Requested model: `claude-opus-5-5`; effort: `xhigh`.
Design consultation only; no implementation or provider validation.

# Phased trailing compression for Loopy: a design proposal

Everything below is a design proposal unless I explicitly mark it as provider behavior you've already established. All interactions are hypothetical.

## 1. The core mechanism: render early, segment late, pin what's open

The key move is to make **every closed interaction produce its reduced form immediately**, while it's fresh and its evidence is at hand. Assigning interactions to episodes happens later, with hindsight.

**Closing an interaction.** An interaction closes at `interactionStatus=IDLE` plus drained local playback. At that moment a background renderer writes a reduction ladder for it:

- **R1** is the verbatim transcript with delivery markers, 1–4 selected frames each with a role caption, and tool-outcome lines.
- **R2** is a condensed transcript. Filler is dropped, and long Loopy explanations shrink to their gist plus a delivery status. Captions survive. Frames survive only if a caption can't resolve a referent.
- **R3** is one or two sentences inside a consolidated account chapter. It is written only during consolidation (§3).

Rendered blocks are immutable and content-addressed. Reconstruction just concatenates blocks that already exist, so almost no summarization sits on the critical path.

**Episodes are labels over spans, not recording units.** A background segmenter runs minutes behind. It can split one long turn at a topic offset ("…anyway, the chair—") or merge three short interactions into one episode. Episodes only matter for R2/R3 grouping and consolidation, so a late or wrong boundary never blocks ordinary recording.

**Status as inline markers, not a separate table.** Gemini reads status where it happened:

```
[i40 Loopy] "…so you'll want to clamp it for at least—"
   ⟂ cut off by Sam at ~"at least"; remainder generated but likely unheard (alignment unvalidated)
[i41 Sam] "hold that thought, doorbell"
   ◇ OPEN: Loopy's clamping explanation unfinished
```

Other markers follow the same pattern: `✓ acknowledged` (a "got it" or a nod), `◇ PENDING` (an Activity result not yet delivered), and `? unanswered` (a user question).

**Protected tail.** The tail is defined by meaning, not by a count. It holds:

- the last 3 closed interactions,
- the open one, if any,
- and every interaction pinned by an open loop.

A pinned interaction never drops below R1 while its loop stays open, even if it's 40 minutes old. When the loop closes (the explanation resumes, the result is delivered), the pin releases and the interaction ages normally.

**What "rich" means in the tail** has two paths:

- **Rich path (experimental):** replay the user's own audio as user-role content, and replay assistant audio only if validation shows it helps.
- **Honest fallback:** verbatim two-role transcript, denser frames during demonstrations (roughly one per change, not per second), and delivery markers.

The fallback is probably the right v1. It is also much cheaper.

## 2. Frame selection: pay down "deixis debt"

Frames matter most where the transcript points at something it can't name: "this one," "no, the other one," "see how it bends?" I'd call that **deixis debt**, and selection should pay it down first.

**Candidate generation** is cheap and local:

- timestamps of deictic words and corrections (±1.5 s),
- gesture or hand-entry detections,
- scene-change peaks,
- the first and last stable frames of any demonstration.

Perceptual-hash dedup and a sharpness filter cut this to a contact sheet of roughly 8–12.

**The decision model** gets the transcript with numbered anchors, the contact sheet, and a budget. It also gets **probe questions** that a background model generated from the transcript. The objective is:

> choose S, |S| ≤ B, maximizing Σ w(q)·answerable(q | S + transcript) − λ·redundancy(S) + μ·[before/after pair present when the transcript asserts a state change]

Corrections get the highest probe weights. A transcript containing "no, the front one" is actively misleading without the frame, because it records the wrong claim too.

**Example (hypothetical chair clip, budget 3):**

| cand | cue | probes it answers | decision |
|---|---|---|---|
| f2 | wide, both joints visible | "what does the chair look like?" | **keep: before** |
| f4 | Sam's hand on back-left leg, "it's this one" | (the wrong claim) | drop; caption covers it |
| f5 | near-duplicate of f4 | none new | drop: redundant |
| f6 | fingertip on front-left joint, gap visible, "no, THIS one" | "which joint has the gap?" (w=3) | **keep: correction** |
| f9 | clamp on, glue bead | "was it glued yet?" | **keep: after** |

Each kept frame gets a caption the model authors: `[f6 at Sam's "no, THIS one": fingertip on front-left joint; ~2 mm gap]`. Captions are what make progressive reduction graceful. At R2 the frames go but the captions stay, and the caption alone still resolves the referent.

**A variant:** after selection, a second blind call sees only the chosen frames and the transcript and tries to answer the probes. Any probe it fails triggers one swap. That keeps judgment in the decision model, but makes the result checkable.

## 3. Cache-conscious layout: append-only epochs

**Serialization order** puts volatile material last:

```
[system contract]                        ← byte-stable across sessions
[account ch.1][ch.2]…                    ← immutable, appended, never rewritten
[R1/R2 blocks, chronological]            ← immutable once rendered
[protected tail]                         ← rebuilt every handoff
[volatile orientation: activities, time, session facts]  ← always last
```

Rules that keep it stable:

- Timestamps live inside the blocks they describe, written once. No "now" appears above reusable content.
- Frames are stored as their encoded bytes and re-sent identically, never re-encoded.
- Serialization uses a fixed field order and normalized whitespace.

**The schedule (proposal): append-only epochs.** Each handoff converts the expensive rich tail into cheap R1. Video-heavy interactions shrink by a large factor. So for several handoffs we never need to remove old R1 blocks; we only append new ones. The prefix through the last R1 present at the previous handoff stays byte-identical.

Only when the R1 region exceeds its budget do we run an **epoch consolidation**. It folds the oldest R1 blocks into a new chapter appended after the existing chapters, and the next session starts a new epoch. That is the rare large rebuild, and everything after the new chapter is recomputed.

**What could plausibly be reused, and what can't:**

- If the endpoint does any cross-session prefix reuse (unknown; measure the cached-token fields), the candidates are the system contract plus chapters plus the earlier R1 blocks within an epoch.
- The tail and orientation are always rebuilt.
- After consolidation, everything downstream of the new chapter is rebuilt.

**An alternative: a two-speed tail.** Instead of one handoff threshold, keep the *fresh session's starting size* small, around 30–40% of the window. That pushes the next handoff far away, so rebuild cost is amortized over longer stretches whether or not caching exists. The tradeoff:

- Larger reconstructions carry more context but cost more prefill and bring the next handoff sooner.
- Smaller reconstructions lean harder on R2 and captions.

Think of the threshold as **headroom measured in worst-case interactions**. Open a handoff window while there's still room for about three video-heavy interactions before the native trigger. That lets you defer cutover to a good boundary several times before being forced.

## 4. Latency experiment: readiness is a curve, not an event

**Offline harness using existing recordings:**

1. Build reconstructions of about 10k/30k/60k/90k tokens in three compositions: text-only, text+frames, and text+frames+fallback tail.
2. Hydrate each with `initialHistoryInClientContent`.
3. After the final `turnComplete` history message, wait D ∈ {0, 0.5, 1, 2, 4, 8} s.
4. Ask a fixed probe needing both the oldest and the newest block.
5. Record time to first audio, probe correctness, and usage metadata including the cached fields.

If first-audio latency falls with D and then plateaus, **the knee is your empirical prefill time** per size and composition. That replaces the missing "ready" event with a fitted model.

**Two add-ons:**

- Run the identical prefix twice in quick succession, and again with one byte changed in block 2. This directly measures whether prefix sensitivity exists on this endpoint.
- From recordings, measure the **natural pause**: user speech onset minus Loopy's playback drain.

**Decision rule:** if connection setup plus the knee fits inside the p50 natural pause, ship sequential handoff and skip overlap. Python can also play a small existing attentive gesture during the gap. That uses the one existing motor writer, not a new one. Mic audio is buffered locally so nothing is lost.

**Experimental readiness canary:** have the prepared session B produce a tiny discarded generation. Its first token proves prefill completed. The cost is a maintenance exchange left in B's history. Test whether that artifact confuses later responses before adopting it.

## 5. Warm overlap, only if the numbers demand it

If overlap is needed:

1. Prepare B through event N: stable prefix plus R1 blocks plus the tail as of N.
2. A keeps talking, with full authority.
3. At A's next complete boundary M, Python enters a short **cutover hold**. It buffers mic input and sends B the delta N+1..M, rendered in tail form. The delta includes A's last utterance with its observed delivery status.
4. Final `turnComplete`, then route realtime input to B and flush the buffer.

**Cutover is abortable.** If user speech onset arrives before the switch, abort and stay in A. A still has headroom; that's why the window opens early. B stays warm and catches up again at the next boundary.

**Defer the cutover when:**

- the delta is large (Sam just demonstrated something for two minutes; re-prepare instead),
- or A has a synchronous function call outstanding.

Long-running Activities don't block cutover. Their results reach B through the composer as fresh content, never as responses to old call IDs.

## 6. Hypothetical interaction: the wobbly chair

**14:02.** Sam shows a chair: "it's this one." Sam's hand is on the back-left leg. Loopy says the dowel looks loose. Sam replies, "No, THIS one, the front. The back's fine."

**14:06.** Loopy starts on clamp time and is cut off by the doorbell. Loopy also starts an Activity: PVA cure time in a cold garage.

**14:08–14:30.** Sam talks about their sister's visit Thursday. The Activity result lands but hasn't been delivered yet.

**Handoff 1 (14:31).** The sister talk is the protected tail. The chair interactions are rendered as R1 with f2/f6/f9 and their captions. Interaction 40 is pinned by its ◇ OPEN marker.

**Handoff 2 (15:20).** The chair episode would drop to R2, but the pin holds it at R1.

**Epoch consolidation (16:05).** By now the explanation was finished and the pin released. Chapter 3 reads: *"Sam and Loopy diagnosed a wobbly chair: front-left joint gap (Sam corrected Loopy's initial back-left guess). Glued and clamped; cure-time research delivered."*

**First response after handoff 1:**

> Sam: "Okay, she's booked. Where were we with the chair?"
> Loopy: "The front-left joint, the one with the gap you showed me, not the back one I first guessed. I got cut off mid-clamping advice: give it at least an hour clamped. And that garage being cold matters; I looked into it…"

It feels continuous because the correction, the cut-off sentence, and the pending result were all carried into context directly. Gemini never had to search for any of them.

## 7. Bold experiment: continuity oracles

When an interaction closes, a background model writes 2–3 **future questions it should still answer**, stored with the debug artifacts:

- "Which joint has the gap?"
- "What did Loopy fail to finish?"

At every reduction (R1→R2→R3), a cheap text judge checks whether the rendered block still answers them. A failure forces the reducer to keep that fact, or a frame caption. The same probes drive frame selection in §2. Each interaction thereby carries its own regression tests.

**Offline use.** Replay recorded sessions with forced handoffs at random points. Compare the fresh session's probe answers against the uncompacted original. That gives you a continuity score per ladder setting.

## 8. Smallest useful first version

- An interaction ledger closed at IDLE plus drained playback.
- An R1 renderer using heuristic frames (deictic timestamp plus scene change, max 2) and captions.
- Inline status markers and open-loop pins.
- Sequential reconstruction at the first good boundary after the headroom window opens: system, then R1 blocks, then fallback tail (last 3 interactions plus pins), then volatile orientation last.
- When R1 overflows, drop the oldest blocks to one-line episode stubs.
- Native compression stays as the backstop.
- The latency harness runs alongside.

## Choices most worth discussing

1. **The tail's form:** validated multimodal replay versus the text-plus-dense-frames fallback. This sets what "protected rich" actually buys you.
2. **Append-only epochs versus rolling trim:** potential prefix stability and amortized rebuilds, against tighter token efficiency at each handoff.
3. **Whether open-loop pins should outrank the token budget.** A pinned explanation surviving 40 minutes at R1 is what makes the chair callback work. Unbounded pins need a policy.
