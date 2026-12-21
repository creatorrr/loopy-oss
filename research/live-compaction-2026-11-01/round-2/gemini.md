# Gemini 4 Argon — round 2 proposal

Requested model: `gemini-4-argon`; effort: `high`.
Design consultation only; no implementation or provider validation.

### 1. Continuous Shadow Reduction and the Protected Seam

The core shift is decoupling **stream recording**, **episode slicing**, and **session reconstruction** so crossing a token threshold only assembles pre-built pieces.

**Asynchronous Slicing and Shadow Reduction (Design Proposal)**
Python and Node/Chord continue writing utterances, playback buffer milestones, motor gaze settlements, and composer injections into an ephemeral, session-scoped ledger without blocking media admission. In the background, an episode slicer groups material semantically rather than by raw transport turns: ten rapid alignment corrections (*"left—higher—stop!"*) fuse into one manipulation episode, whereas a four-minute meandering show-and-tell turn splits at clear topic pivots so its opening topic can compress even before the turn is ancient.

Crucially, reduction happens **speculatively before an episode leaves the tail**. As soon as an episode closes—while its rich representation is still protected—the background pipeline extracts its transcript, selects keyframes, and freezes its canonical reduced block (`R_k`). When prompt tokens pass a reconstruction trigger (say ~75–80% of safe headroom, keeping native `slidingWindow` near ~95% strictly as an emergency guardrail), nothing needs summarizing on the critical path. Reconstruction waits only for the next true quiet boundary: `interactionStatus=IDLE` plus fully drained local speaker playback.

**Dual-Horizon Tail Protection and Conversational Status**
Counting transcript lines breaks whenever backchannels cluster. Instead, protect a **Dual-Horizon Tail**: at least the last **3 complete exchanges AND 90 seconds of active interaction** (capped by a ~15k-token ceiling), plus an **open-thread lock** that keeps any interrupted multi-part explanation unreduced until settled.

Every reduced block and tail exchange carries explicit **Delivery & Commitment Annotations** sourced from Python's admission/playback loop:
* **Generated vs. Played vs. Acknowledged:** Extended Thinking can emit several speech bursts before `IDLE`. Without validated word-level forced alignment—and because speaker output never proves human comprehension—annotations preserve explicit uncertainty: `[Utterance 2 of 3: generated 28 words; local playback drained ~40% (2.9s/7.1s) before user barge-in; Utterance 3 unplayed; uptake of partial clause unconfirmed]`.
* **Unfinished Explanations:** Deferred promises survive in a tiny **Conversational Debt** note at the seam (`[Deferred: promised to compare solder joints after checking magnification]`).
* **Activities Without Orphaned Call IDs:** Completed tools inside older episodes collapse to one-line outcomes (`[Activity #14 settled: iron preheat 320°C]`). Long-running in-flight Activities never replay stale `functionCall` IDs into a fresh session; they appear in a plain-text **In-Flight Ledger** (`[Activity #19 running: checking epoxy cure window — composer will inject result; do not re-dispatch]`).

**Rich Path vs. Honest Simpler Fallback**
Established provider docs confirm `initialHistoryInClientContent=true` hydrates `Content` turns silently up to a final `turnComplete=true`, but do *not* establish that assistant raw audio or historical tool parts preserve temporal fidelity on this Live endpoint.
* **Proposed Rich Path (to validate):** Hydrate the protected tail with multimodal `Content` turns—dense (~1 fps) recent video frames alongside transcripts, testing separately whether assistant audio parts aid prosodic continuity or confuse turn-taking.
* **Honest Simpler Fallback:** Hydrate even the protected tail as **verbatim speaker-attributed dialogue + dense scene strips (3–5 frames per recent exchange) + explicit playback/barge-in tags + plain-text tool outcomes**. Compared to eight truncated transcript entries and zero images, this fallback uses only proven text-and-image hydration while preserving recent visual and conversational grounding.

---

### 2. Retrospective Keyframe Selection via Decision Models

Transcripts lose meaning around **deixis** (*"this pin"*), **self-corrections** (*"not the top one, lower"*), and **before/after transformations**. Feeding hundreds of frames to a selector wastes latency; scoring frames independently wastes token budget on three nearly identical clear shots.

**Two-Stage Funnel (Design Proposal)**
1. **Local Stillness Harvest:** From the local debug recording of a closed episode, Python pulls 8–14 candidate frames around three cheap signals: deictic/corrective transcript words (*"here"*, *"wait"*, *"now"*), optical-flow troughs right after hand-motion spikes (the settled pose after placing or pointing, avoiding motion blur), and Reachy Mini's own head-pose stillness windows (since Python owns the single motor writer, stable robot gaze marks visual salience for free).
2. **Sequential Conditional Decisions (via Jev or OpenAI Decisions):** Treat selection as up to three sequential slot decisions conditioned on both the transcript and *already selected frames*, with an explicit `STOP` choice at every slot so purely verbal banter selects **zero** frames.

**Hypothetical Selection Example**
*18-second clip transcript:* *"See how this brass bracket bows inward? Wait—not the top tab, right here by the screw hole. Let me bend it flat... okay, how does that look?"* (Candidates `F1`–`F10`.)
* **Decision 1 — Referent & Correction Anchor** *(Objective: resolve primary ungrounded visual noun/deixis after self-correction, or `STOP` if transcript suffices)*: Rejects `F2` (finger at wrong top tab); selects **`F4`** (fingertip at lower screw hole clearly showing the inward bow).
* **Decision 2 — Contrastive State** *(Objective: given `{F4}`, capture physical transformation or outcome needed to interpret later dialogue, penalizing visual redundancy, or `STOP`)*: Rejects `F5` (near-duplicate of `F4`) and `F7` (pliers occluding bracket mid-bend); selects **`F9`** (hand withdrawn, straightened bracket visible).
* **Decision 3 — Residual Disambiguation** *(Objective: given `{F4, F9}`, resolve any remaining ungrounded visual claim, or `STOP`)*: Selects **`STOP`** (spends 2 frames, saves budget).

Surviving frames carry micro-labels tied to episode time (`[+05.8s: corrected point at screw-hole bow]`, `[+16.9s: bracket bent flat]`) so visual causality survives text serialization.

---

### 3. Cache-Conscious Prefix Layout and a Summary-Free Alternative

**Provider Capability vs. Design Constraint**
General Gemini guidance favors shared prefixes and Live usage metadata includes cached-token fields, *but* cross-session prefix reuse across fresh Live connections is unverified and must be measured. Either way, one structural law holds: **if cross-session prefix caching works at all, mutating token 900 invalidates everything after token 900.** Continually rewriting an early rolling summary—or placing wall-clock timestamps, session IDs, or changing orientation near the top—destroys prefix stability.

**Primary Proposal: Invert Dynamic Orientation to the Tail**

    Zone 0: Static System Contract (persona, embodiment rules, tool schemas; zero clocks/IDs)
    Zone 1: Sealed Older Chapters (immutable consolidated blocks; never edited once sealed)
    Zone 2: Sealed Reduced Episodes R_1 .. R_k (byte-canonical transcript + 0-3 frames + status)
    Zone 3: Dynamic Seam Footer (active/in-flight Activities, notebook threads, saved memories
            + passive recognition cues, current clock) + Protected Recent Tail

* **Plausibly Reused vs. Necessarily Rebuilt:** Across minor handoffs, Zones 0, 1, and previously sealed episodes `R_1..R_m` remain **byte-for-byte identical** from token 0; only newly sealed `R_{m+1}..R_k` append before Zone 3 is rebuilt. Every 3–4 minor handoffs (or when Zone 2 exceeds ~30k tokens), a **Major Consolidation** folds `R_1..R_k` into `Chapter N+1` (keeping 1–2 landmark frames), paying a prefix rebuild cost infrequently to reclaim headroom. Passive recognition cues (e.g., names, recurring objects) live in Zone 3, assembled by Node/Chord so Gemini recognizes callbacks directly without history-search tools.

**Interesting Alternative: Summary-Free "Mipmapped" Epochs**
Prose summaries risk flattening Loopy's conversational tone and turning unconfirmed speech into settled fact. Instead of writing prose chapters inside a session, compute **three immutable fidelity tiers** per episode right when it closes:
* **Tier A (~550 tokens):** Verbatim episode transcript + 2–3 frames + delivery status.
* **Tier B (~130 tokens):** Core user/assistant exchange lines + rank-1 frame + outcome.
* **Tier C (~25 tokens):** One-line recognition breadcrumb, 0 frames.

Group episodes into fixed epochs of eight. When a new epoch fills, demote an older epoch wholesale (`Tier A -> Tier B -> Tier C`). You preserve exact quotes and landmark imagery across an hour-long session without writing a single generative summary prompt.

---

### 4. Deciding Prefill Readiness and Conditional Warm Overlap

**Turning Hidden Prefill into a Measurable Curve**
Because `setupComplete` precedes `initialHistoryInClientContent` and the final `turnComplete=true` hydration message emits no prefill-complete event, readiness must be inferred from response latency.

Run an offline/harness **Soak-Curve Benchmark** at 15k, 45k, and 75k hydrated tokens: stream Zones 0–3, send `turnComplete=true`, wait a controlled soak delay $\Delta t \in \{0, 250, 750, 1500, 3000, 5000\}\text{ ms}$, then inject an identical 1-second audio probe referencing an early frame. Plot **probe first-audio latency (TTFA) vs. $\Delta t$**:
* If TTFA drops steadily from $\Delta t = 0$ and plateaus at $\Delta t^*$ (e.g., 1.8s at 45k tokens), hydration prefills *eagerly* after `turnComplete=true`, and $\Delta t^*$ is your exact warm-up lead time.
* If TTFA stays high regardless of $\Delta t$, prefill is *lazy* until realtime media arrives—meaning early idle connection opening buys little without priming.
* Running paired 45k trials (byte-identical prefix vs. mutated Zone 1) while logging Live `usageMetadata` cached-token counters directly tests whether cross-session prefix reuse occurs and lowers TTFA.

**Conditional Warm-Session Overlap with Tail Catch-Up**
Build cold quiet-boundary handoff first. Only if measured cutover exceeds natural conversational pause (~1.0–1.2s) add overlap:
1. At ~75% tokens, Python opens shadow **Session B** (mic withheld, speaker muted, zero motor authority) and hydrates events $1 \dots N$, closing initial history at $N$ if the soak test showed eager prefill requires `turnComplete=true` (or holding final `turnComplete=true` open if incremental chunks prefill eagerly).
2. Session A finishes speaking. At boundary $M$ (`interactionStatus=IDLE` + drained speaker buffer on A), Python flushes delta $N+1 \dots M$—including A's final utterance, playback confirmation, and composer updates—into B, then atomically flips mic routing and motor/audio admission from A to B.
3. **Single-Owner Barge-In Rule:** Until B ingests $M$ and acquires the authority lock, **Session A owns the user**. If user speech starts during catch-up, Python aborts cutover, lets A respond immediately with zero split-brain seam, logs A's interrupted playback fraction into $N+1 \dots M'$, and retries at the next `IDLE` boundary.

---

### 5. Hypothetical Interaction: Repairing the Orchid Planter

*(Explicitly hypothetical walkthrough.)* Maya spends 35 minutes at her desk with Loopy repotting an orchid and gluing a cracked ceramic planter:

* **Minutes 0–12 (Consolidated / Tier C):** Maya compares superglue vs. two-part epoxy, points out a hairline crack by the drainage hole, and mentions her cat Mochi knocked the pot down. Node/Chord holds a private notebook sketch of a weighted saucer and launches Activity #19 checking safe watering cure time for that epoxy brand. Surviving footprint: ~80 tokens + 1 crack-anchor frame + Mochi recognition cue.
* **Minutes 12–28 (Zone 2 Reduced Episodes):** While trimming roots in Episode `E_7`, Maya asks, *"Cut above or below this dark node?"* Shadow reduction compresses 20 seconds of video into 4 dialogue lines + **2 decision-selected frames** (`F_a`: scissors poised below the rotted brown node; `F_b`: repositioned onto healthy green tissue above it after Loopy's correction) + `[Played 100%, user confirmed]`. Twelve minutes of messy handling shrinks from ~26k media tokens to ~1.8k tokens.
* **Minutes 28–31 (Protected Tail + Handoff):** Maya tapes the glued rim. Loopy starts a two-burst Extended Thinking explanation: Utterance 1 covers strapping tension; Utterance 2 begins, *"And once the tape sits snug, wipe the interior bead before—"* when Maya interrupts (*"Hang on, tape stuck to my glove—okay, fixed!"*). At `IDLE` + drained playback (79k tokens), Loopy reconstructs Session B using pre-sealed `R_1..R_11`, Zone 3 (`[Activity #19 settled: 24h before soaking]`, saucer notebook thread), and the tail carrying dense taped-pot frames plus `[Utterance 2 played ~35% before barge-in; unplayed remainder: "...before it goes rubbery so roots don't snag"]`.
* **First Post-Handoff Turn:** Maya holds up the pot: *"How's my tape job, what were you about to say when my glove stuck, and can I water tonight?"* Session B glances at the rim, confirms the tape bridges the drainage-hole crack cleanly, finishes the exact interrupted half-thought without repeating Utterance 1 (*"I was just starting to say: wipe that squeezed-out bead inside the crack now before it turns tacky"*), and ties together the 24-hour epoxy cure with the earlier fresh cut above the rotted root node (*"Let both the epoxy and that green root cut air-dry tonight"*).

---

### 6. Bold Experiment, First Build, and Key Choices

**Bold Plausible Experiment: Reversible Ephemeral Re-Inflation (Zero-Tool Zoom-In)**
Keep all three mipmap tiers (`Tier A/B/C`) inside the ephemeral local session store (purged at session end—never saved as permanent autobiographical memory). Gemini still gets zero search tools. Instead, Node/Chord watches live speech in the background; if Maya unexpectedly revisits an hour-old `Tier C` object (*"Grab that first glue tube again"*), the composer quietly re-promotes that single episode's saved `Tier A` frames and exchange into Zone 3 at the next quiet boundary, letting it decay again three exchanges later. Test on multi-object workbench tasks whether reversible background promotion matches uncompressed visual recall at ~15% of the token cost.

**Smallest Useful First Implementation**
Start with cold reconstruction at `IDLE` + drained playback (~75% trigger, ~95% native `slidingWindow` guardrail), the **honest simpler fallback** tail (3 exchanges / 90s verbatim dialogue + stillness frames + Python playback-fraction tags), background-sealed Zone 2 episodes (transcript + 0–2 decision-selected frames + 1-line tool outcomes), and dynamic orientation moved to Zone 3—logging $\Delta t$ vs. first-turn TTFA on every handoff before touching warm overlap.

**Three Choices Most Worth Discussing**
1. **Mipmapped verbatim tiers vs. prose chapters:** Do we need generative chapter summaries inside a single session if tiered quote-and-frame decimation stays compact and preserves Loopy's exact voice?
2. **Embodied masking vs. dual-session overlap:** Since Python owns Reachy Mini's single motor writer independently of the Live socket, can a ~1.0s cold cutover at `IDLE` be bridged naturally by an attentive head/antenna "thinking glance," avoiding overlap complexity unless prefill exceeds ~1.5s?
3. **Sub-turn episode cutting in v1:** Should v1 slice strictly at `IDLE` boundaries for simplicity, or immediately split multi-minute user demonstrations so long show-and-tell turns can trail-compress mid-session?

