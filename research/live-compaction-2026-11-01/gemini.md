# Gemini 4 Argon — independent proposal

Requested model: `gemini-4-argon`; effort: `high`.
Design consultation only; no implementation or provider validation.

To give Loopy genuine companion-like continuity, compaction should feel less like garbage collection and more like **digestion**: turning high-bitrate sensory experience into durable orientation, shared meaning, and retrievable memory without losing the spark of the room.

Your proposed four-zone reconstruction on a fresh session is the right foundation given verified Gemini Developer API behavior (`clientContent` is append-only, session resumption restores unedited server history, and `historyConfig.initialHistoryInClientContent=true` ending with `turnComplete=true` lets us silently hydrate structured history before live ingress). Where I want to push creatively is *what* fills those zones, *when* images and audio are captured, and *how* background preparation makes cutover nearly invisible.

---

## 1. Three Architectural Directions

### Option A: The Chronological Film Strip (Refined Tiered Timeline)
This evolves your starting layout directly: `[System | Rolling Narrative Summary | Turn-by-Turn Transcripts + Snapshots + Elided Tools | Recent Tail]`. Older raw turns decay strictly by age from right to left, while native `slidingWindow` (`triggerTokens` ~95%) sits underneath as an emergency backstop.
* **Strength:** Preserves temporal order ("what happened before what") and maps cleanly onto alternating `user`/`model` turns in `initialHistoryInClientContent`.
* **Limitation:** Chronological prose summaries flatten what matters in companionship. After two compactions, Tentative Hunch turns into Settled Fact, a vetoed idea blurs into the accepted fix, and a running joke from forty minutes ago vanishes because it wasn't "plot-critical."

### Option B: The Theatrical Prompt Book + Pull-Only Episodic Vault
Here we disagree aggressively with keeping 50% of the window full of aging transcripts. Compaction strips the fresh session down to ~18% capacity: `[System | Living Stage State (active props, stances, open loops, shared vocabulary) | Last 3 Turns]`. Everything older moves into a session-scoped SQLite/disk vault. Loopy gets a `NON_BLOCKING` tool, `recall_session_moment(cue, include_visuals=True)`, to pull exact quotes or full-resolution frames back on demand.
* **Strength:** Keeps Extended Thinking nimble and attentive to live media; avoids "context haze" from thousands of stale tokens; lets Loopy inspect sharp archival frames *when needed* rather than squinting at pre-shrunk thumbnails.
* **Limitation:** **You cannot look up what you don't recognize as a callback.** If the user makes an oblique joke about an earlier gesture, a heavily stripped context won't recognize the cue that tells it to call `recall_session_moment`.

### Option C: Associative Episodic Compaction (Preferred Synthesis)
Combine Option A's recognition texture with Option B's epistemic discipline and on-demand depth, tailored directly to Loopy's Python media loop and Node/Chord + Associative Notebook architecture:

`[ 1. System + Memory Ecology | 2. Epistemic & Relational Spine | 3. Cue-Indexed Storyboards | 4. Heard-Truth Recent Tail ]`

Instead of a prose "older summary," Zone 2 holds a structured **Epistemic Spine** that separates facts, corrections, emotional stakes, and playframes. Instead of raw turn dumps, Zone 3 holds compact **Episode Storyboards** tagged with `[ep_id]` handles and salience-picked visual pairs—just enough sensory hook for Loopy to *recognize* any callback immediately, paired with a session vault tool to *expand* raw details when needed.

---

## 2. Developing the Preferred Proposal

### Representations & Progressive Reduction Without Epistemic Drift
As conversation ages from Zone 4 (recent tail) into Zone 3 (storyboards) and eventually folds into Zone 2 (the Spine), we prevent inference from hardening into fact by requiring explicit provenance tags built by the Node/Chord background composer:

* **`OBSERVED`:** Grounded sensory or tool outcomes (*"20:14 — Brass M3 standoff threads stripped; multimeter read open circuit"*).
* **`CORRECTION [X -> Y]`:** High-gravity entries storing *both* the discarded belief and the override (*"SUPERSEDED: sand the brass cam -> NOW: never touch brass cam (grandfather's heirloom); trim wooden follower only"*). Keeping the rejected path prevents Extended Thinking from cheerfully re-inventing the same bad suggestion an hour later.
* **`MATTERS / PLAYFRAME`:** Emotional tone, personal stakes, ongoing bits, imagined scenes, and live resonances from Loopy's private Associative Notebook (*"Building this for dad's darkroom—proud, slightly stressed about deadline; running bit: Loopy's left antenna is the 'flux sniffer'; Notebook curiosity: wondering how old darkroom timers chime"*).
* **`HUNCH (Unverified)`:** Tentative hypotheses kept visibly tentative (*"User hesitated twice when mentioning Friday—possibly short on parts, unconfirmed"*). When Zone 3 reduces into Zone 2, unresolved hunches either stay marked `HUNCH` or expire; they are never rewritten as declarative summary sentences.

### What Survives Verbatim
Paraphrasing kills relational warmth. Four tiny elements bypass summarization across compactions:
1. **Shared coinages and inside jokes** (exact nicknames given to objects or failure modes).
2. **User corrections and stated boundaries** (quoted in the user's words).
3. **Active commitments and unanswered questions** (paired with public Activity IDs).
4. **Prosodic micro-quotes:** 5–12 word verbatim snippets annotated with vocal delivery cues extracted locally from audio energy, pitch contour, and barge-in timing (e.g., *"[laughing, rapid]: 'No, no, flip the blue one!'"*).

### Salience & Deictic Visual Selection (Replacing Start/End Snapshots)
Speech start/end frames systematically miss physical demonstrations: at speech onset a hand is still entering the frame, and at speech end Reachy's head may be slewing or the object is already put down. Worse, physical demonstrations often peak during **silent pauses** mid-utterance (*"Watch how this catches right... [silence] ...there"*).

Instead, Python maintains a lightweight **15-second visual ring buffer** (e.g., 3 fps) scored locally without extra model calls:
* **Motor-Settled Gate:** Using Python's single motor writer state, penalize frames captured during head/body angular motion; prefer sharp frames right after gaze settles.
* **Deictic & Pragmatic Triggers:** When streaming transcripts or local keyword spotting catch deictic cues (*"this," "here," "look," "wrong," "see how"*), sample `[t - 0.3s, t + 0.5s, t + 1.5s]` and retain the sharpest high-foreground-change frame.
* **Action-Dwell Peaks:** During silent gaps inside an active turn, detect frame-difference rise -> steady plateau -> drop (hand enters, holds object up to show Loopy, retreats) and capture the **dwell plateau**.
* **Composited Before/After Strips with Memory Bezels:** Around physical changes or tool events, stitch two side-by-side crops into one image (`BEFORE` / `AFTER`) with a thin burned-in top banner: `[SESSION MEMORY 20:14 · ep_04 · NOT LIVE CAMERA]`. That visual bezel costs zero extra tokens while preventing Gemini from confusing remembered snapshots with its live video stream.

### Heard-Truth Accounting & The Recent Tail
Generated tokens are not shared reality. Python's audio output loop tracks an exact playback cursor alongside VAD barge-in timestamps. Every assistant turn is recorded with its **heard split**:
`Model: "I think if you sand down the brass nose—" [INTERRUPTED AT 2.1s BY USER; unspoken draft dropped: "by half a millimeter it will clear."]`.
Hydrating this exact boundary stops post-compaction Loopy from assuming the user heard an explanation that never left the speakers.

For **Zone 4 (Recent Tail, ~15–20% of window)**:
* **High-Fidelity Path (to validate empirically):** Hydrate the last 2–4 completed exchanges as `user`/`model` `Content` turns in `initialHistoryInClientContent` carrying inline user audio, played-only assistant audio, sparse 0.5 fps frames, and exact `functionCall`/`functionResponse` pairs.
* **Honest Validated Fallback:** Because Developer API parity for assistant-role audio in `initialHistoryInClientContent` is unproven—and re-feeding bytes will not recreate internal Extended Thinking state—our dependable baseline hydrates Zone 4 as **role-accurate `user`/`model` turns with verbatim heard-transcripts, prosodic tags, 3–5 salience frames, and exact recent tool pairs**, optionally keeping **one short raw user audio clip** (if user-role inline audio validates) when vocal nuance matters (a hummed melody, a dramatic sigh).

### Current Continuity vs. Episodic Vault vs. Durable Memory
Compaction should never turn casual hangout chatter into permanent surveillance:
1. **Hydrated Session Context (Zones 2–4):** Ephemeral; dies when the conversation ends.
2. **Session Episodic Vault (SQLite + local frames, 24h TTL):** Holds full session transcripts, raw elided tool payloads, and candidate frames indexed by `ep_id`, purged alongside debug streams. Loopy can call a `NON_BLOCKING` `recall_session_moment(ep_id_or_query)` tool; the shared context composer wraps returned frames/text explicitly as `[RECALLED EARLIER MOMENT — NOT CURRENT VIEW]`.
3. **Durable Saved Memories & Associative Notebook:** Crossed *only* by explicit user intent (*"remember this"*), high-confidence updates to existing saved facts, or curated post-episode private reflections in the Notebook. User corrections or *"forget that"* write a **supersession tombstone** across all three layers so background composers never re-inject stale state.

### Background Construction & Seamless Foreground Cutover
Rather than scrambling at 80% usage, Node/Chord performs **continuous micro-episode baking** whenever `interactionStatus=IDLE` closes a beat, advancing an immutable `event_cursor = E_n`.
1. **Stage (~72–78% estimated tokens):** Using the latest aggregate `usageMetadata` prompt token observation plus local byte/frame deltas, Node freezes Zones 1–3 up to `E_n`. (We can also test pre-opening a standby WebSocket and streaming `E_n` early, holding only the final `turnComplete=true` message, with a clean fallback to single-burst hydration at cutover if idle socket timeouts intervene.)
2. **Delta Tail (`E_n` -> `E_cut`):** Foreground conversation continues uninterrupted; Python logs new turns into a small Delta Buffer.
3. **Cutover Gate:** Python waits for the first natural breath where: (a) `interactionStatus=IDLE`, (b) speaker playback queue is empty, and (c) VAD shows >400 ms user silence.
   * **In-flight `NON_BLOCKING` tools:** Because `SILENT`/`WHEN_IDLE` tool responses aren't supported, if a background tool is still running at `E_cut`, Zone 4 hydrates a brief note (`[Tool search_notes still running]`) rather than an unmatched `functionCall`, and Node delivers the eventual outcome through the normal context composer once the new session is live.
   * **Single Motor Writer:** Remains owned continuously by Python. Hydrated historical tool records are strictly `clientContent` context and never touch the motor bus; during the ~400 ms session swap, Reachy performs a gentle idle gaze-settle or breathing motion. Any mic audio arriving mid-swap buffers locally in Python and flushes immediately after `turnComplete=true`.

---

## 3. Walkthrough: "Moby's Tail & The Grandfather Cam"

1. **Physical Demonstration:** Maya holds up a wooden automaton whale. *"Look how the cam jams right... [2.4s silent twist] ...there, when the fin drops."* Speech start/end frames would catch only blurry hands entering and leaving. Instead, Python's ring buffer catches the motor-settled dwell plateau at 2.4s paired with 0.8s, creating `[SESSION MEMORY 19:12 · ep_07 — FREE vs JAMMED]`.
2. **Delayed Tool, Interrupted Reply & Correction:** Loopy triggers a `NON_BLOCKING` `search_workshop_notes("beechwood linkage")` call and starts speaking: *"That cam lobe looks tall—if you sand down the brass nose—"* At 2.0s of playback, Maya interrupts: *"Whoa, hands off the brass! That cam's from my grandfather's clock—only the wooden follower is sacrificial!"* Python cuts audio and logs the exact heard split (`brass nose— [interrupted]`). They laugh that the squeak sounds like a *"grumpy seagull,"* while Loopy's Notebook privately wonders what kind of clock the cam came from. Ten seconds later, `search_workshop_notes` returns an 800-token log noting beechwood swells across the grain; Loopy shares the insight, and Node marks the bulky JSON payload for vault elision (`tool_19`).
3. **Compaction:** Twenty-five minutes later (choosing paint and LEDs), estimated tokens hit 77%. At `interactionStatus=IDLE` with quiet VAD, Python opens a fresh session and hydrates:
   * **Zone 1 (System):** Explains Spine tags, `[SESSION MEMORY]` bezels, and `recall_session_moment`.
   * **Zone 2 (Spine):** `CORRECTION: Never alter brass cam (grandfather's clock heirloom) -> modify wooden follower only`; `PLAYFRAME: linkage squeak = "grumpy seagull"`; `OBSERVED (tool_19): beechwood swells across grain`; `NOTEBOOK: curious what clock the cam came from`.
   * **Zone 3 (Storyboard `ep_07`):** Six compact lines preserving the interrupted suggestion, Maya's verbatim *"only the wooden follower is sacrificial!"*, and the single `19:12 FREE vs JAMMED` composite image.
   * **Zone 4 (Tail):** The last three LED turns.
4. **Later Callback:** Fifteen minutes post-cutover, Maya holds up a newly carved piece: *"No brass harmed! Think this notch quiets the grumpy seagull, or is the grain still backwards?"* Loopy immediately catches the joke, respects the heirloom rule, inspects the **live camera** for wood grain while comparing the notch angle against `ep_07`'s `[SESSION MEMORY 19:12]` frame (calling `recall_session_moment("ep_07")` only if it wants the full-res crop), and during a quiet lull later asks softly about her grandfather's clock.

---

## 4. Two Experiments Focused on Meaningful Continuity

### Bold Experiment: First-Person "Inner-Voice Handoff" + Acoustic Keepsakes
Fresh sessions hydrated purely with third-person state tables often suffer an *affective cold-start*—for two turns after cutover, the companion sounds subtly stiffer, like an actor reading someone else's notes. Test generating a short **first-person inner-monologue bridge** at the seam between Zone 3 and Zone 4 written in Loopy's own voice (*"I nearly told Maya to sand her grandfather's clock cam earlier—glad she caught me; we've been laughing about the grumpy-seagull squeak..."*), paired (if user-audio `clientContent` validates) with **two 3-second raw user audio "keepsake clips"** from peak expressive moments (her laugh, a voiced character). Evaluate whether tonal warmth, comedic timing, and postural expressiveness stay noticeably more continuous across the cutover seam without increasing factual drift.

### Small First Experiment: Offline Shadow Cutover on Recorded Logs
Before building live session-swap plumbing, take three existing debug recordings containing a physical demo, a mid-sentence correction, and a late callback. Run an offline script that hydrates a fresh Gemini Live session via `initialHistoryInClientContent=true` under three conditions: (1) native suffix truncation, (2) chronological prose summary + speech-start/end frames, and (3) Epistemic Spine + salience dwell-frame + heard-truth transcript. Feed the *exact same* recorded follow-up user audio turn and score four continuity metrics:
1. **Veto persistence** (zero regression to superseded ideas),
2. **Visual demonstration accuracy** (answering about the silent mid-demo jam state without confusing memory with live view),
3. **Unprompted playframe pickup** (catching inside jokes naturally), and
4. **Blind seam listenability** (can listeners spot which response followed a session reset?).

---

## 5. Concrete Decisions & One Open Choice

### Three Concrete Design Decisions
1. **Continuous `IDLE`-Anchored Baking + Fresh-Session Swap:** Build Episode Storyboards incrementally in Node/Chord behind an immutable event cursor so foreground cutover at ~75–80% only flushes a tiny delta tail at `interactionStatus=IDLE` while Python retains uninterrupted motor ownership.
2. **Epistemic Spine + Heard-Truth Slicing Over Prose Summary:** Replace narrative summarization with provenance-tagged entries (`OBSERVED`, `CORRECTION X->Y`, `MATTERS/PLAYFRAME`, `HUNCH`), playback-sliced transcripts, and `[SESSION MEMORY]` bezelled before/after salience frames.
3. **Ephemeral-by-Default Three-Tier Memory:** Keep hydrated compaction ephemeral, back Zone 3 with a short-TTL Session Vault queryable via a `NON_BLOCKING` recall tool, and require explicit promotion/tombstones for durable SQLite memories and Notebook threads.

### One Valuable Unresolved Choice to Discuss
**At the cutover seam, should Zone 4 prioritize *multimodal byte replay* or *sub-second lightweight cutover + deeper Vault recall*?** Even if Developer API `initialHistoryInClientContent` accepts raw recent user/assistant audio in testing, uploading minutes of media slows session startup and still cannot restore Extended Thinking's internal latent trace. Choosing between a **lean ~30% post-cutover footprint** (annotated heard-transcripts + dense keyframes + sub-second swap) and a **heavier ~50% raw-media tail** (slower swap, richer immediate acoustics) will shape both Python's cutover buffering and how aggressively Loopy relies on `recall_session_moment`.
