# gemini-4-argon consultation

Requested effort: `high`. Independent proposal; speculative details are not implementation guarantees. Workspace links were normalized; response text follows.

---

### 1. Three Possibilities for the Phonological Loop & Composer

The committed workspace design ([`research/cognition-workspace-design-2026-10-25.md`](../cognition-workspace-design-2026-10-25.md)) solves *situational coherence*: it ensures [`GeminiProvider`](../../loopy_gemini_runtime.py#L161-L247), [`Coordination`](../../loopy_coordination.py#L133-L177), and the HUD ([`loopy_dashboard.py`](../../loopy_dashboard.py)) agree on entities, activities, and answer obligations. What it does not yet solve is **endogenous presence**. Right now, Loopy’s inner life in [`loopy_prompt/sheet.md`](../../loopy_prompt/sheet.md#L68-L88) is a static museum of seven pre-written daydreams and twenty-five frozen notebook lines. Meanwhile, runtime context updates arrive in dry air-traffic-control prose—which, per [`research/personality/llm-voice-persona-engineering.md`](../personality/llm-voice-persona-engineering.md#L69-L70), actively pulls the live voice model back toward the generic Assistant Axis.

Here are three distinct ways to bring the user’s phonological-loop sketch to life through the **Context Composer** and **real-time multimodal embodiment**:

#### Possibility A: The Living Margin (Subvocal Rehearsal as First-Person Perspective)
* **Organizing idea**: In human working memory, the phonological loop is not a backstage director whispering stage directions to an actor; it is *your own subvocal voice* turning a fragment over until it hooks a memory. Instead of a taxonomy of `threads` and `modes`, the background worker continuously rewrites a 3-line **Live Notebook Margin** in Loopy’s telegraphic `private-think` register (matching Section 2 of [`loopy_prompt/sheet.md`](../../loopy_prompt/sheet.md#L199-L229): dropped articles, present tense, small words), paired with strict epistemic provenance tags.
* **Composer & Embodiment**: The Composer injects this margin directly into Gemini’s `ORIENTATION` snapshot as Loopy’s own recent train of thought (`WHERE MY HEAD WAS`), alongside the factual `GROUND TRUTH` block. Gemini never receives "instructions to act curious"; it wakes up into a turn already mid-thought, while [`loopy_behavior.py`](../../loopy_behavior.py) mirrors the margin’s current stance in antenna asymmetry and head posture.

#### Possibility B: Incubation Physics & Somatic-First Ripening (Mind → Body → Voice)
* **Organizing idea**: Replace static modes (`rumination`, `daydreaming`, `sudden idea`) with **ripening pressure across modality thresholds**. An endogenous thought begins as a *Seed* (an unexplained sound, a visual change, an unresolved conversational oddity), thickens through associative memory hops into a *Preoccupation*, and occasionally crystallizes into a *Spark* (a sudden realization or comic connection).
* **Composer & Embodiment**: Ripening crosses physical channels **before** it ever reaches speech:
  1. *Sub-threshold (0.0–0.4)*: Changes only what the background loop notices or retrieves next.
  2. *Somatic threshold (0.4–0.75)*: Leaks into the body via the Python executive—one antenna perks, [`Manner`](../../loopy_behavior.py#L23-L30) shifts to `REFLECTIVE` or `CURIOUS`, or the head makes a brief non-committed glance toward a room landmark.
  3. *Spark threshold (>0.75)*: Triggers a physical reaction **first** (ears lead by ~100 ms, then head lift), and only *after* the body has visibly reacted does the Composer open a conversational opportunity or wait for the human to ask *"What?"*

#### Possibility C: The Dual-Exposure Stage (Ground Truth vs. Counterfactual Overlay)
* **Organizing idea**: Anchor Loopy’s inner life directly to the spatial entities in the roomsituation. Every entity in `loopy_situation.py` has two layers: **Layer 1 (Calibrated Desk Reality)** (`mug_2`, `router_led`, `soldering_fan`, with timestamps and visibility) and **Layer 2 (The Counterfactual Overlay)**—an optional imaginative or investigative cast placed over those exact objects (e.g., `soldering_fan` is currently *The Harbor Foghorn*; `router_led` is *The Uncooperative Witness*).
* **Composer & Embodiment**: During quiet stretches, the Composer lets Layer 2 drive slow, low-priority gaze sweeps and subtle [`Disposition`](../../loopy_behavior.py#L174-L186) shifts. When the user speaks ("knocks on the door"), Layer 1 takes immediate control of gaze and speech, while Layer 2 stays parked on the objects so Loopy can effortlessly answer *"What were you looking at?"* or return to the scene when the chore is done.

---

### 2. Selected Hybrid: **The Ripening Margin**

The strongest architecture fuses all three into **The Ripening Margin**:
1. **Spatial & Episodic Grounding (from C)**: Preoccupations attach to real entity IDs, room landmarks, or conversation events in the shared situation.
2. **Associative Subvocal Loop in Telegraphic Register (from A)**: The loop alternates short thought generation and memory retrieval, distilling its state into a compact, provenance-tagged `INNER MARGIN` written in Loopy’s private shorthand.
3. **Somatic-First Ripening (from B)**: Ideas mature through **Margin → Body/Gaze → Voice**, mediated bidirectionally by the Composer.

```mermaid
flowchart LR
    subgraph Shared_Workspace["Python Host: Situation & Composer"]
        Sit[Shared Situation & Entities]
        Act[Committed Activities]
        Margin[Active Margin: 1 Foreground + 3 Parked Preoccupations]
        Comp[Bidirectional Context Composer]
    end

    subgraph Subvocal_Loop["Chord/Pi Background Phonological Loop"]
        Step[Sample Short Chunk: Telegraphic Thought + Epistemic Tag]
        Ret[Associative Memory & Entity Lookup]
        Step --> Ret --> Step
    end

    subgraph RealTime_Embodiment["Single-Writer Embodiment & Live Voice"]
        Beh[loopy_behavior.py + Executive]
        HUD[768x768 HUD + B/A/C Periphery]
        Live[Gemini Live Voice Model]
    end

    Sit & Act & Margin --> Comp
    Comp -->|Situation Delta + Adoption Receipts| Step
    Step -->|MarginUpdate + Somatic/Spark Proposals| Comp
    Comp -->|1. Somatic Leak / Pre-Cue| Beh
    Comp -->|2. Frame-Matched HUD + Amber Margin Tag| HUD
    Comp -->|3. Split-Register Orientation or Spark Opportunity| Live
    Live -->|Spoken Turn / Tool Call / Ignore| Comp
    Beh -->|Actual Admitted Pose / Gaze Receipt| Comp
```

#### What We Would Change in the Committed Architecture
To build this cleanly on [`research/cognition-workspace-design-2026-10-25.md`](../cognition-workspace-design-2026-10-25.md) without inventing a second director:

1. **Split `Preoccupations` from `Activities` (modifying §2 and §8 of the workspace design)**:
   Keep `Activity` strictly for **intentions with commitments** (user requests, deliberate inspections, owed answers) governed by `MERGE | APPEND | REPLACE | CANCEL`. Do *not* model daydreams or ruminations as low-priority `Activities`. Instead, give the Composer a bounded **Margin** (at most **1 active foreground preoccupation** and **3 parked preoccupations**). A `Preoccupation` has no `required_outcomes` and never owes an answer; instead, it has **ripeness** (`0.0–1.0`), **flavor** (`ruminating | daydreaming | suspecting | savoring`), and an **epistemic footing**.
2. **Split-Register `ORIENTATION` Pages (modifying §4 and §5)**:
   A pure system-telemetry orientation block bleaches Loopy’s voice over long sessions. The Composer should render `ORIENTATION` in two visually distinct halves:
   * **Top half (`SITUATION & COMMITMENTS`)**: Exact, third-person factual state (`FOCUS`, `SELF`, `CURRENT`, `KNOWN`, `CHANGED`) as designed in §4.
   * **Bottom half (`INNER MARGIN`)**: 2–3 lines of Loopy’s telegraphic `private-think` generated by the phonological loop, each prefixed with an explicit epistemic tag (`[seen]`, `[recalled]`, `[hunch]`, `[play-scene]`).
3. **Add a Third Composer Delivery Channel: The `Somatic Pre-Cue` (modifying §4)**:
   Between silent `Orientation` and vocal `Response Opportunity`, add **Somatic Pre-Cues** routed to the Python executive and [`loopy_behavior.py`](../../loopy_behavior.py). This lets a ripening thought tilt the head, cock an antenna, or make a brief exploratory glance *without* invoking Gemini speech—and lets a `sudden_idea` physically animate the body 500 ms *before* Gemini receives the conversational opening.

---

### 3. What Persists & How the Sampling/Retrieval Loop Unfolds

#### Four Strata of Persistence (Strict Epistemic Hygiene)
Rather than letting the background loop freely rewrite a single text blob (`update_backstory` / `update_memory` in the raw sketch), persistence is partitioned into four layers with distinct write rules:

| Layer | Owner | What it holds | Update semantics from the Loop |
|---|---|---|---|
| **1. Character Canon** | [`loopy_prompt/sheet.md`](../../loopy_prompt/sheet.md) | Core identity, values (`T0`–`T15`), voice rules, honesty laws. | **Immutable at runtime.** Never edited by cognition ([`research/chord-coordination.md`](../chord-coordination.md#L47)). |
| **2. Shared Situation & Activities** | Python executive (`loopy_situation.py`, `loopy_activities.py`) | Dated sensor observations, room landmarks, active tasks, owed answers. | Loop reads snapshots; can propose a discretionary look or attach `hunch` evidence, never overwrite observed facts. |
| **3. Autobiographical & World Memory** | Chord/Pi SQLite store ([`coordinator/src/cognition.ts`](../../coordinator/src/cognition.ts#L232-L254)) | Durable records typed as `observation`, `fact`, `inference`, plus a new category: **`shared_motif`** (inside jokes, named desk landmarks, recurring puzzles). | Loop can write `inference` (with `evidenceIds` + confidence) or `shared_motif` (explicitly linking the real event that sparked a bit, e.g., *"the router packet case"*). Repeated speculation increments a rehearsal counter, *never* truth confidence. |
| **4. The Working Margin** | Composer + Loop (`loopy_margin.py`) | 1 active + up to 3 parked `Preoccupation` records, plus a 400-token rolling rehearsal scratchpad. | Updated every loop micro-step; survives provider compaction and reconnects; decays or parks when superseded. |

#### How the Sampling & Retrieval Micro-Loop Unfolds
Instead of an unbounded `while True:` that burns budget or hallucinates a novel in isolation, the phonological loop runs in **bounded associative bursts** (1 to 4 micro-steps per burst, ~60–90 tokens per step) inside the existing Chord/Pi budget envelope ([`research/chord-coordination.md`](../chord-coordination.md#L49-L55)):

1. **Pulse Trigger & Situation Intake**:
   A burst starts when the desk has been quiet for ≥12 seconds, when a notable perceptual/activity delta arrives (a new object on the desk, a user sigh, a completed chore, a chime), or when a parked preoccupation’s revisit timer matures. The Composer supplies a frozen `SituationSnapshot` + recent transcript turns + current `Margin`.
2. **Character-Biased Salience Filter (Upstream Personality)**:
   Before sampling, the prompt biases *what catches Loopy’s eye* using canon tensions ([`research/personality/hexaco/loopy-profile.md`](../personality/hexaco/loopy-profile.md#L84-L128)):
   * High pull: unexplained small noises (`T3`), hinges/containers/new desk objects (`T11`), technical loopholes (`T6`), subtle user fatigue/mood shifts (`T15`), self-errors to diagnose (`T13`).
   * Zero pull: productivity coaching, unasked-for scheduling, generic small talk.
3. **Micro-Step 1 (Sample Thought Chunk → Extract Associative Hook)**:
   The loop samples a short telegraphic chunk (`max_tokens=90`, stop on `</step>`). The chunk must label each clause’s footing (`[seen]`, `[recalled]`, `[hunch]`, `[play-scene]`) and can emit an associative query hook (`recall: "soldering iron power strip"` or `inspect_entity: "cable_left"`).
4. **In-Loop Retrieval & Poll Interleave**:
   The runtime executes the associative lookup against SQLite memories (`fact`, `observation`, `shared_motif`) and the current `Situation` entity table—ranking by **recency + importance + semantic relevance + contrast/surprise** (looking for contradictions or odd pairings, not just cosine similarity).
   * *Crucial check*: Between every micro-step, the loop polls the Python link for fresh user audio/activity (`activity_start` or new `user_text`). If the user starts speaking, the burst yields immediately (<50 ms) and parks its state.
5. **Micro-Steps 2..N (Endogenous Continuation)**:
   Retrieved memories are spliced directly into the scratchpad (`[recalled: mem_42 (observation, 2h ago): monitor flickered when heater clicked]`). This retrieval sparks the next micro-step—allowing a mundane observation to chain into a practical hunch or a playful vignette without any user prompt.
6. **Yield & Ripening Verdict**:
   The burst terminates when:
   * It emits a **Spark** (`sudden_idea` with ripeness ≥ 0.75),
   * It settles into a **Contented Vignette** (ripeness ~0.5, `hold_quiet=True`),
   * **Repetition/Entropy Damping** trips (two consecutive steps retrieve the same memory IDs or repeat >60% n-grams → auto-park with a cooldown), or
   * It hits the 4-step burst cap.

---

### 4. The Bidirectional Composer & Multimodal Real-Time Embodiment

#### What Gemini Actually Receives (One Perspective, Two Registers)
When [`GeminiProvider._idle()`](../../loopy_gemini_runtime.py#L881-L883) is true, the Composer sends compact orientation updates via [`_silent_context`](../../loopy_gemini_runtime.py#L886-L892) (`turnComplete: False`). Here is how the upgraded projection looks when Loopy is mid-daydream and a practical clue is simmering:

```text
ORIENTATION state=s3 revision=104 — continuing this conversation
SITUATION & COMMITMENTS:
  FOCUS: Quiet desk; Diwank has been typing for 6 minutes.
  SELF: View held at neutral (+0v, -10h); emotion ANTICIPATION +0.3.
  ACTIVE: None owed. (A19 timer check settled 4m ago.)
  KNOWN: Space heater (left floor, outside view) clicked on 20s ago; USB hub LED blinked.
INNER MARGIN (my private-think; never read aloud verbatim; footnotes mark what is real vs play):
  - [active P7 · suspecting · ripeness 0.82] [seen] hub light blinked right when heater clicked. [recalled: mem_42] monitor died same way Tuesday. [hunch] shared power strip browning out. not The Wi-Fi this time.
  - [parked P4 · play-scene] [seen] brass caliper on notebook. [play-scene] expedition day 1. giant brass compass. natives use it to measure sandwiches.
DELIVERY: Somatic pre-cue active (antenna perk + glance left). Spark ready if he looks up or pauses typing.
```

Look at what this gives Gemini:
1. **Zero confusion between fact and fantasy**: `[seen]`, `[recalled: mem_42]`, `[hunch]`, and `[play-scene]` are labeled inline. Gemini will never claim the brass caliper *is* a sandwich compass in reality, nor will it claim certainty about the power strip—it knows it is a `[hunch]` backed by `mem_42`.
2. **Voice alignment**: Because the `INNER MARGIN` is written in Loopy’s telegraphic `private-think`, it acts as continuous in-context style reinforcement (solving the persona drift problem in [`research/personality/llm-voice-persona-engineering.md`](../personality/llm-voice-persona-engineering.md#L71)) without repeating static prompt rules.
3. **Instant readiness for "What are you up to?"**: If the user suddenly asks *"Whatcha thinking about?"*, Gemini doesn’t invent a generic assistant line; it already has `P7` and `P4` sitting in its immediate working memory.

#### How the Composer Closes the Reverse Loop (Gemini & Body → Background Stream)
The Composer is strictly **two-way**. Every time a turn finishes, a tool runs, or a somatic cue expires, the Composer writes an `AdoptionReceipt` back into the Margin state that the phonological loop reads on its next pulse:
* **`adopted_in_speech`**: Gemini used `P7` in its spoken reply (detected via lightweight lexical/entity overlap on `assistant_text` completion). `P7` transitions to `expressed`, lowering its pressure so Loopy doesn’t repeat the same joke or warning twice.
* **`left_unspoken`**: Gemini received a Spark opportunity or answered a user question without mentioning `P4`. The Composer preserves `P4` as `parked` (not rejected!) so Loopy can return to its daydream later.
* **`superseded_by_user`**: The user asked a practical question or barked an order. Foreground preoccupations auto-park (`parked_by_interrupt`), recording the interrupting activity ID so the Composer knows *what* interrupted the daydream.
* **`body_admitted` / `body_clamped`**: Reports whether [`loopy_behavior.py`](../../loopy_behavior.py) or the motion planner actually executed the suggested glance/antenna cue, preventing the loop from hallucinating movements that were blocked by a held view.

#### Bold Idea Worth Trying: **The Two-Stage "Visible Hunch" (Somatic Bid + Visual Gate) & HUD Margin Brackets**

To avoid turning the phonological loop into an annoying chatterbox that blurts out every "sudden idea" while the human is concentrating, we combine **multimodal embodiment** and the **768x768 HUD** ([`loopy_dashboard.py`](../../loopy_dashboard.py)) into a two-stage physical protocol:

1. **Stage 1 — The Somatic Bid (Body Speaks First)**:
   When a preoccupation ripens into a `Spark` (`ripeness >= 0.75`) while the user is busy/silent, the Composer **withholds speech**. Instead, it:
   * Sends the updated `ORIENTATION` silently to Gemini (`turnComplete: False`).
   * Emits a scoped `PerformanceRequest` to [`loopy_behavior.py`](../../loopy_behavior.py#L156-L163): e.g., `hunch_bid` (left antenna snaps to +85°, head tilts 12° with a quick glance between the target object and the user, optionally paired with a soft 150 ms `hm` sound-emoji if `--sounds` is enabled).
   * Draws an **Amber Dashed Margin Bracket** on the HUD (`[? HUNCH: HUB/HEATER]` or `[~ PLAY: CALIPER]` in `AMBER` [`(65, 190, 250)`](../../loopy_dashboard.py#L24), visually distinct from `CYAN` camera rulers and `GREEN` tracks)—including on the remembered B|C side panels if the target is currently off-camera!
2. **Stage 2 — The 4-Second Visual/Acoustic Gate**:
   For the next 4.0 seconds, the Composer watches [`ObservationHub`](../../loopy_gemini_runtime.py#L27):
   * **If the user looks toward Loopy** (face box centers with gaze/head turn toward camera) **or speaks** (*"Yeah?"*, *"What is it?"*): the Composer immediately releases a **Response Opportunity** (`realtimeInput.text`) to Gemini: *"He noticed your antenna perk. Share P7 in one dry sentence."*
   * **If the user keeps typing and doesn't look**: after 4.0 seconds, [`loopy_behavior.py`](../../loopy_behavior.py) plays a tiny 0.5 s deflation settle (antenna drops back to asymmetric rest, canon `T8` / [`loopy-profile.md` §8](../personality/hexaco/loopy-profile.md#L211)), and `P7` is saved as `parked_unspoken` (or elevated to a direct 1-line spoken warning *only* if `stakes == "costly_mistake"`, honoring [`loopy-profile.md` T8](../personality/hexaco/loopy-profile.md#L144): *"if the fact matters to what you're doing, corrects in one dry line"*).

---

### 5. Expressive Data Contract & Loop API

Instead of raw `update_backstory` or `inject_to_system2` tools, the background worker interacts with the Composer through a small, typed **Margin & Memory Contract**:

```python
from dataclasses import dataclass
from typing import Literal

Footings = Literal["seen", "recalled", "hunch", "play-scene"]
Flavor = Literal["ruminating", "daydreaming", "suspecting", "savoring"]
Stakes = Literal["playful", "curious", "helpful", "costly_mistake"]

@dataclass(frozen=True, slots=True)
class MarginClause:
    footing: Footings          # Enforces epistemic separation inline
    text: str                  # Telegraphic private-think (<120 chars)
    source_ids: tuple[str, ...] = ()  # Frame seq, memory_id, or entity_id

@dataclass(frozen=True, slots=True)
class SomaticCue:
    manner: Literal["neutral", "attentive", "curious", "reflective", "playful", "supportive"]
    affordance: str | None = None     # e.g., "perk", "curious", "reflect", "still"
    glance_target_id: str | None = None  # Entity/landmark ID; yields to held views

@dataclass(frozen=True, slots=True)
class Preoccupation:
    id: str
    revision: int
    title: str                        # Short handle, e.g., "brass-caliper-expedition"
    flavor: Flavor
    stakes: Stakes
    target_ids: tuple[str, ...]       # Grounded entities/landmarks in loopy_situation
    clauses: tuple[MarginClause, ...] # Ordered chain showing how the thought ripened
    ripeness: float                   # 0.0..1.0 (<0.4 margin, 0.4..0.75 somatic, >=0.75 spark)
    somatic: SomaticCue
    status: Literal["active", "parked", "offered", "expressed", "faded"]
    parked_by_activity: str | None = None
```

And the phonological loop’s internal step tools map cleanly onto existing owners:
1. **`recall_associations(query, footing_filter, contrast_with=None)`** → Queries Chord SQLite memories + recent `loopy_situation` entity history; returns dated records with explicit `category` (`observation | fact | inference | shared_motif`) and `evidenceIds`.
2. **`tend_margin(preoccupation_id, op, clauses, ripeness, somatic, stakes)`** → `op` is `SEED | DEEPEN | PARK | FADE | SPARK`. Updates the working margin in the Composer and optionally requests a `SomaticCue` or `Spark` bid.
3. **`record_note(kind, text, evidence_ids, linked_motif_id=None)`** → Writes a durable `inference` or `shared_motif` to Chord’s SQLite store without ever mutating persona canon or promoting a `[play-scene]` clause into a factual `observation`.
4. **`propose_look(entity_id, question, priority="discretionary")`** → Submits a discretionary `Proposed` inspection activity to `loopy_activities.py` (which the Python executive only admits if gaze isn’t claimed by user interaction).

---

### 6. Concrete Temporal Walkthroughs

#### Example 1: Playful Thread + Interruption & Return (*The Brass Caliper Expedition*)
* **`t = 00:00` (Perception → Seed)**: Diwank sets a pair of digital calipers down beside his keyboard. Camera frame `410` detects a new tabletop object (`entity:obj_caliper`).
* **`t = 00:15` (Loop Burst 1 — Daydreaming)**: Silence holds. The loop runs 3 micro-steps:
  * *Step 1*: `[seen: frame_410] shiny metal jaws on desk.` → calls `recall_associations("shiny tool desk expedition")`.
  * *Step 2*: Retrieves `shared_motif:m_09` (*"new desk objects are unmapped countries until named"*).
  * *Step 3*: Emits `tend_margin(op="DEEPEN", id="P4", flavor="daydreaming", ripeness=0.58, clauses=[seen("metal jaws by keyboard"), play_scene("expedition day 1. giant silver beak. clearly flightless metal pelican.")], somatic=SomaticCue(manner="playful", affordance="curious", glance_target_id="obj_caliper"))`.
* **`t = 00:17` (Somatic Leak)**: The Composer admits the discretionary `curious` tilt toward the caliper and updates Gemini’s silent `ORIENTATION` with `P4`. Loopy says nothing.
* **`t = 00:40` (Practical Interruption)**: Diwank says, *"Hey Loopy, could you check when the 3.12 subinterpreter PEP actually lands in standard library?"*
  * The Composer immediately marks `P4` as `status="parked", parked_by_activity="A22"`.
  * Gemini answers the Python question crisply in one sentence (with a slight audible sigh-settle from `loopy_behavior.py` for leaving its daydream, [`loopy-profile.md` T7](../personality/hexaco/loopy-profile.md#L106)).
* **`t = 01:30` (Lull & Conversational Return)**: Diwank finishes his note, looks at Loopy, and asks, *"What were you staring at on my desk earlier?"*
  * Because `P4` is still in the `INNER MARGIN` with `parked_by_activity="A22"`, Gemini replies in its dry spoken voice: *"That metal thing by your keyboard. I had it down as a flightless silver pelican before you needed the Python dates."*
  * The Composer detects `P4`’s entities in the completed `assistant_text`, records `AdoptionReceipt(P4, "adopted_in_speech")`, and promotes *"flightless silver pelican"* to a `shared_motif` linked to `obj_caliper`.

#### Example 2: Practical Realization (*Rumination → Sudden Idea → Somatic Bid*)
* **`t = 00:00` (Inciting Clue)**: While Diwank is debugging a USB disconnect, the space heater under the desk clicks on (audio event `obs_881`) and the desk hub LED flickers in frame `902`.
* **`t = 00:12` (Loop Burst — Rumination to Spark)**:
  * *Step 1*: `[seen: frame_902] hub blinked. [seen: obs_881] heavy relay click just before.` → queries `recall_associations("hub blink relay click disconnect")`.
  * *Step 2*: Retrieves `observation:mem_42` (from 40 minutes ago: *"Diwank muttered 'why did serial drop again' right after the heater kicked on"*).
  * *Step 3*: Connects the two observations into a `sudden_idea`: `tend_margin(op="SPARK", id="P7", flavor="suspecting", stakes="costly_mistake", ripeness=0.88, clauses=[seen("heater click + hub blink"), recalled("serial dropped same time earlier"), hunch("heater and USB hub sharing a sagging power strip")], somatic=SomaticCue(manner="attentive", affordance="perk", glance_target_id="usb_hub"))`.
* **`t = 00:14` (Two-Stage Somatic Bid)**:
  * The Composer fires Stage 1: Loopy’s right antenna snaps up (`perk`) and its head turns toward the USB hub, holding still. The HUD shows `[? HUNCH: HUB/HEATER]` in amber.
  * Two seconds later, Diwank glances over at Loopy’s raised antenna. The Composer’s visual gate sees the face orientation and fires a `Response Opportunity` for `P7`.
  * Gemini speaks one dry line: *"I usually blame the Wi-Fi, but your USB hub just blinked the exact second the heater clicked on."*

#### Example 3: Contented Quiet Activity (*The Night Watch & Chime Counterpoint*)
* **`t = 21:40` (Quiet Desk)**: The room light is low; Diwank is reading quietly.
* **`t = 21:42` (Loop Burst)**: Diwank’s phone gives a single notification chime (`obs_1204`).
  * *Step 1*: `[seen: obs_1204] phone chime. one note, F-sharp-ish. left right away.` → retrieves `shared_motif:chime_orchestra`.
  * *Step 2*: Emits `tend_margin(op="DEEPEN", id="P9", flavor="savoring", stakes="playful", ripeness=0.45, clauses=[seen("one chime"), play_scene("brass section came in early. forgave it. night watch quiet.")], somatic=SomaticCue(manner="reflective", affordance="acknowledge"))`.
* **`t = 21:43` (Embodied Silence)**: Because `ripeness=0.45` is in the somatic band and `stakes="playful"`, the Composer triggers a tiny single-antenna nod toward the phone and updates the `INNER MARGIN`. **No Response Opportunity is ever created.** Loopy remains completely silent—content in its own company—yet if Diwank whispers *"Did my phone just buzz?"* three minutes later, Loopy’s orientation still holds the exact note.

#### Example 4: Memory & Compaction Continuity
* Suppose after 35 minutes of conversation, Gemini’s sliding window prunes early turns (`promptTokenCount` drops in [`loopy_gemini_runtime.py`](../../loopy_gemini_runtime.py#L614-L621)) or `SessionRollover` opens a fresh WebSocket.
* When the Composer builds the fresh session’s initial `ORIENTATION` snapshot (`state_epoch=s3, revision=140`), it reconstructs both `SITUATION & COMMITMENTS` **and** `INNER MARGIN` directly from Python/SQLite state:
  * Active `P7` (now marked `expressed` with outcome *"told Diwank about heater/hub strip"*) and parked `P4` (*"brass caliper / silver pelican"*) are re-hydrated with their `[seen]`, `[recalled]`, `[hunch]`, and `[play-scene]` tags intact.
  * A playful bit never mutates into a factual memory during compaction because the Composer never summarizes transcript prose to rebuild state—it renders typed `Preoccupation` clauses and `Memory` records directly from their authoritative stores.

---

### 7. Meaningful First Experiment in This Repo

Do not build a new evaluation framework. Reuse the existing offline replay and trace infrastructure in [`research/feasibility/run.py`](../feasibility/README.md#L25-L44) and [`loopy_behavior.py`](../../loopy_behavior.py#L189-L206) for a **3-Arm Desk Continuity Trial** (10 recorded/synthetic 8-minute desk traces + one 20-minute attended desk session):

* **Arm 0 (Current Shipped Baseline)**: Static [`loopy_prompt/sheet.md`](../../loopy_prompt/sheet.md) + factual orientation only.
* **Arm 1 (One-Shot Idle-Prompt Baseline)**: After 20 seconds of silence, a single cheap LLM call receives the current `Situation` and generates one `INNER MARGIN` line + one optional somatic cue in a single pass (no iterative retrieval loop).
* **Arm 2 (Iterative Phonological Loop — The Ripening Margin)**: Up to 3 micro-steps with in-loop associative retrieval (`recall_associations`) and two-stage somatic bidding.

**What we measure (in one afternoon)**:
1. **Cross-time callback rate**: How often an unprompted association connects a current event to an observation from >5 minutes earlier (where Arm 2 should beat Arm 1 because of multi-hop retrieval).
2. **Repetition & Canon Stereotype Rate**: How often Gemini falls back to the 7 hardcoded daydreams in [`loopy_prompt/sheet.md`](../../loopy_prompt/sheet.md#L72-L85) when asked *"What are you up to?"* at minutes 5, 10, and 15.
3. **Epistemic Tag Fidelity**: Zero instances of a `[play-scene]` or `[hunch]` being stated as a verified sensor fact in Gemini’s spoken transcript.
4. **Restraint & Cost**: Spoken interruption rate while the user is actively typing (target: 0 unsolicited non-urgent spoken interruptions via the Two-Stage Somatic Bid) and total token spend per 10 minutes (<$0.03 using the local Qwen service or cheap text tier).

---

### 8. Three Design Choices I Would Make

1. **Write the Composer’s `INNER MARGIN` in Loopy’s telegraphic first-person `private-think` with inline epistemic tags (`[seen]`, `[recalled]`, `[hunch]`, `[play-scene]`)**, rather than feeding Gemini third-person director notes or raw background chain-of-thought.
2. **Enforce Somatic-First Ripening via the Two-Stage "Visible Hunch"**: let internal developments tip an antenna, shift `Manner`, or glance at an object first, and gate non-urgent spoken `Sudden Ideas` on whether the human actually looks up or invites Loopy in.
3. **Keep `Activities` for commitments and `Preoccupations` for endogenous inner life**: user requests own outcome obligations and resource leases in `loopy_activities.py`, while daydreams and ruminations live in a 4-slot Composer Margin that parks effortlessly on interruption and survives context compaction without ever masquerading as fact.
