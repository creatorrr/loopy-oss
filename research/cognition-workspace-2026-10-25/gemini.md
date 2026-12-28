# Independent consultation: gemini-4-argon

Requested effort: `high`. Returned successfully on 2026-10-25.

This is the model’s brainstorming response, preserved as source material. Its proposed interfaces, examples, and capability claims are not adopted or validated merely by inclusion. The [design sketch](../cognition-workspace-design-2026-10-25.md) records the selected design. Workspace links were normalized for this archive.

---

# Designing Loopy’s Point of View: The Perch & Slate Architecture

Loopy’s character sheet in [`sheet.md`](../../loopy_prompt/sheet.md#L36-L37) already names the robot’s fundamental existential condition: *"I stay where I am put. This has turned out to suit me: the world comes past eventually, and a perch is a fine thing to have."*

Right now, Loopy’s body, sensors, and background workers all inhabit that perch, but they speak to the conversational mind in separate dialects across five uncoordinated queues in [`loopy_gemini_runtime.py`](../../loopy_gemini_runtime.py#L918-L1046): capability notices, `_behavior_context`, `[PERCEPTION]` JSON, `[DIARIZATION]` JSON, and `cognition:*` results pushed through `realtimeInput.text`. Meanwhile, camera frames show only a ~70° keyhole of the desk, so anything outside the current frustum—or pruned by sliding-window compression—vanishes from Loopy’s immediate world.

To make Loopy feel like **one creature with a coherent point of view**, we do not need a heavyweight cognitive architecture or a second director competing with Gemini Live. We need a unified way to project **space**, **peripheral salience**, and **active commitments** into Gemini’s sensory stream.

---

## 1. Three Distinct Architectural Ideas

### Idea A: The Egocentric Windshield (Visual-First Workspace Broadcast)
Instead of treating the 768×768 canvas in [`loopy_dashboard.py`](../../loopy_dashboard.py#L537-L575) as a hardware diagnostic panel (3D head wireframe and servo range sliders) plus separate text packets, **make the visual HUD the primary continuous LIDA broadcast**. Because `realtimeInput.video` is the only channel Gemini Live consumes continuously at 1 FPS (0.5 FPS while speaking) *without* interrupting generation or triggering unbidden replies, we project off-screen spatial memory (from LingBot-Map) and active task/motion status directly onto a **360° Horizon Strip** below the camera rulers. Gemini literally *sees* off-camera anchors (`MUG +85°R`, `TASK #2 READY`) in its peripheral vision while speaking, and pulls details at turn boundaries.

### Idea B: The Intentional Stance Ledger (`REPLACE` / `MERGE` / `APPEND` / `CANCEL`)
Treat everything Loopy is currently doing—holding a camera view, wearing an emotional demeanor, nodding along via Celeris, tracking a face, or running a Chord/Pi research task—as facets of a single versioned **`Stance`** in Python. All subsystems emit typed patches (`REPLACE`, `MERGE`, `APPEND`, `CANCEL`) against this stance rather than pushing independent messages. When Gemini reaches `IDLE`, a diff engine compiles all net changes since the last acknowledged version into a single coalesced text frame—eliminating races where a late result or superseded gesture arrives out of context.

### Idea C: LIDA-Lite "Peripheral Notices" (Salience Without Hijacking)
Decouple perception/embodied discovery from motor execution. Local detectors (FIBO, MediaPipe, Nemotron diarization, LingBot-Map depth diffs) and slow reasoners (Robotics ER / Perceptron) act as LIDA *attention codelets*. Instead of seizing the head or injecting a prompt that forces Gemini to speak, winning coalitions post **Peripheral Notices** (e.g., *"New object placed at -32°L on left_desk; uninspected"*) with a salience score and TTL. Gemini retains full initiative: it can ignore the notice while finishing a serious point, or spend a quiet beat turning to investigate.

---

## 2. The Developed Design: The "Perch & Slate" Architecture

The strongest design combines **Idea A’s continuous visual horizon**, **Idea B’s patch-based Stance Ledger**, and **Idea C’s non-intrusive peripheral notices** into a single contract across Python and Chord.

```mermaid
flowchart TB
    subgraph Sensors["Sensorimotor & Spatial Grounding (Python)"]
        Cam["Camera + SDK Telemetry\n(loopy_observations.py)"]
        Map["Perch Atlas\n(LingBot-Map + Ego Transform)"]
        Fast["FIBO / Face / Diarization / Celeris"]
    end

    subgraph Spine["The Perch & Slate Core (Python Host)"]
        Ledger["Stance Ledger\n(REPLACE / MERGE / APPEND / CANCEL)"]
        Salience["Salience Filter\n(Peripheral Notices & Anchor Projection)"]
        Composer["Situation Composer\n(Visual Horizon + Idle Delta + Checkpoint)"]
    end

    subgraph Chord["Durable Cognition (Node / Chord / Pi)"]
        Cog["Cognition & Memory\n(services.ts / cognition.ts)"]
    end

    Cam --> Map
    Cam --> Fast
    Map --> Salience
    Fast --> Salience
    Salience -->|Proposals & Notices| Ledger
    Cog <-->|Staged Findings & Tombstones| Ledger
    Ledger --> Composer
    Composer -->|"1 FPS Horizon HUD (realtimeInput.video)"| Live["Gemini 3.8 Live Extended Thinking"]
    Composer -->|"Single Coalesced [ORIENTATION vN] at _idle()"| Live
    Live -->|"NON_BLOCKING Tools (move_view, queue_moves, set_emotion, tasks)"| Ledger
    Ledger -->|"Single Exclusive Writer"| Writer["Motion.run (set_target)"]
```

### Core Organizing Idea: Fovea, Horizon, and Slate
Loopy’s awareness is divided into three concentric rings around its perch:
1. **The Fovea (Current Camera View, ±40°H × ±30°V)**: What is directly visible in the 768×432 upper canvas, measured by the degree rulers in [`camera_rulers`](../../loopy_dashboard.py#L114-L145).
2. **The Perch Horizon (Base/Room Frame, -180° to +180°)**: A persistent spatial ring anchored by LingBot-Map room geometry and transformed continuously into **current camera-relative degree offsets** (`Δhorizontal`, `Δvertical`) using the robot’s measured head/torso kinematics. Even when the mug is 85° to the right (off-camera), Loopy knows *what `move_view` offset would bring it into view*.
3. **The Situation Slate (Commitments & Continuity)**: The ledger of active intentions, running/staged background tasks, and recent cancellations/corrections.

---

### Concrete Components & Dataflow

#### A. The Perch Atlas (`loopy_atlas.py`, beside [`loopy_fusion.py`](../../loopy_fusion.py))
LingBot-Map runs offline or in bounded 8-frame windows on macOS MPS (as verified in [`embodied-models-2026-10-24.md`](../../research/embodied-models-2026-10-24.md#L407-L416)) to produce a static room point cloud and named desk zones (`left_desk`, `center_desk`, `right_desk`, `shelf`). At runtime, `PerchAtlas` does **not** run heavy SLAM on every frame. Instead, it:
- Maintains `world_frame_version: int`. If the daemon IMU (`/api/state/imu`) detects base translation/pickup or a motor link recovery occurs, `world_frame_version` increments, automatically downgrading spatial coordinates from `ANCHORED` to `RELOLOCALIZATION_REQUIRED` while preserving entity identities (solving feasibility gaps A16/A17 in [`research/feasibility/README.md`](../../research/feasibility/README.md#L82-L88)).
- Projects known entities (`mug_a`, `multimeter`, enrolled people `Diwank`, `Robin`) from base/room coordinates through `T_base_head` and [`Calibration.T_head_cam`](../../loopy_fusion.py#L273-L283) into **live camera-relative `move_view` degrees** `(vertical, horizontal)`.
- Tracks each anchor’s **Epistemic Status**:
  - `VISIBLE (F412)`: currently in the camera frustum and verified by tracker/detector.
  - `REMEMBERED (+75°R, +5°U, seen 90s ago)`: outside the current camera frustum, projected from the last observed frame in the current `world_frame_version`.
  - `UNINSPECTED_CHANGE (-30°L, 4s ago)`: optical-flow/depth residual or FIBO box appeared without prior identity ("new country on the desk").
  - `STALE_OCCLUDED`: Loopy looked at the expected angle and the detector did not confirm it.

#### B. Representation of Ongoing Intentional Activity: The `StanceLedger`
We separate agency into four explicit records:
1. **`Evidence`** (immutable sensor/transcript facts in [`FactRings`](../../loopy_fusion.py#L96-L132) with `captured_at`, `received_at`, `world_frame_version`, `utterance_id`).
2. **`Proposal`** (a candidate action or notice emitted by Celeris, ER, Perceptron, or a background worker, bound to specific `evidence_ids`).
3. **`Intention`** (an admitted entry in the `StanceLedger` with an owner, channel lease, target anchor/coordinates, and composition verb).
4. **`Outcome`** (the physical or cognitive receipt: `queued`, `clamped`, `holding_view`, `braked_on_clearance`, `cancelled`, `completed`).

Every update to the `StanceLedger` uses one of four BML-inspired verbs plus scoped `CANCEL`:

| Verb | Target Scope | Concrete Mechanism in Loopy |
|---|---|---|
| **`REPLACE`** | `gaze`, `demeanor`, `task:<id>` | Supersedes the current intention on that axis. A new `move_view` or `queue_moves` brakes any in-flight head path and replaces the held view. A `revise` on [`CognitionTask`](../../coordinator/src/cognition.ts#L131-L171) increments `revision` and aborts the old run. |
| **`MERGE`** | `gaze_refinement`, `accompaniment`, `anchor_tag` | Blends compatible detail without stealing ownership. E.g., when Gemini calls `move_view(vertical=-5, horizontal=25)` toward a mug, Perceptron/ER can `MERGE` the exact bounding-box center so the local KLT tracker centers the mug smoothly; Celeris can `MERGE` an antenna perk onto a held view because antennas are unleased. |
| **`APPEND`** | `motion_tail`, `staged_findings` | Queues ordered follow-ons. Used inside `queue_moves` waypoints, or by Chord/Pi to append a completed research finding to the `staged_findings` tray for the next idle window without interrupting speech. |
| **`CANCEL(selector)`** | `by_id`, `by_utterance`, `by_world_frame`, `by_topic` | Scoped revocation that leaves a **Tombstone** in the ledger for 5 minutes (and across compactions). If the user says *"Forget the datasheet,"* `CANCEL(task_id="t4")` aborts the worker, purges queued context in [`loopy_coordination.py`](../../loopy_coordination.py#L452-L460), and records `tombstone: task#t4 cancelled by user` so Gemini never hallucinates that the search is still running. |

---

### Agreement with Background Loops (No Second Director)

How do Gemini Live, local reflexes, Celeris, ER/Perceptron, and Chord/Pi cooperate without fighting?

1. **Intentional Gaze vs. Embodied Grounding (The "Anchor & Scout" Contract)**:
   - Gemini never has to fight ER over the neck motors.
   - **When ER/Perceptron acts before Gemini decides**: It cannot move the head during an active held view, and during normal tracking its proposals become **HUD Target Pins** (`[PIN: SOLDERING IRON @ +18°R, -12°D]`) in the `StanceLedger` rather than surprise head snaps.
   - **When Gemini acts intentionally**: Gemini can call `move_view(vertical, horizontal)` using the HUD ruler (or an optional `anchor` parameter from the Horizon Strip). Once Gemini’s intentional move settles, if a local tracker track matches that region, the tracker `MERGE`s a micro-stabilization lease (`±5°` deadband) so the person or object stays framed without overriding Gemini’s held view.
2. **Celeris Behavior Controller ([`loopy_behavior.py`](../../loopy_behavior.py))**:
   - Submits `Proposal`s with verb `MERGE`. If `StanceLedger.gaze` has an active `INTENTIONAL_HOLD`, the head component of a Celeris reaction (`curious`, `acknowledge`) is automatically stripped at admission while the antenna component (`perk`) and manner styling (governed by Gemini’s `set_emotion` in [`style_performance`](../../loopy_embodiment.py#L81-L93)) still play.
3. **Chord/Pi Research & Consolidation ([`loopy_coordination.py`](../../loopy_coordination.py#L481-L500))**:
   - **Fixing the Utterance-Advance Drop**: Currently, [`loopy_coordination.py` line 486](../../loopy_coordination.py#L486) rejects a `cognition_result` if `request.get('user_utterance') != self._utterance`. In real conversation, a user asks a question, says *"Take your time"* (advancing `self._utterance`), and the research result arriving 4 seconds later gets stranded as `retain_for_relevance`!
   - Under Perch & Slate, `cognition_result` is **appended to `StanceLedger.staged_findings`** as long as `conversation_epoch` matches and neither the task nor its memory lineage has been `CANCEL`led/invalidated. It waits calmly in the `staged_findings` tray for the next `_idle()` window.

---

### Context Selection & Delivery: Continuous Orientation Without Intrusive Prompts

This is the heart of our sensory lens: **how does Gemini stay continuously oriented without mid-speech tool chaos or prompt spam?**

We use a **Two-Speed Broadcast** that respects the exact physics of the Gemini 3.8 Live WebSocket:

#### Speed 1: The Visual Perch Horizon (Continuous at 1 FPS / 0.5 FPS while speaking)
In [`loopy_dashboard.py`](../../loopy_dashboard.py#L537-L575), we upgrade the 44-pixel ruler strip (`y = 432..476`) and the lower status panel into an **Egocentric Spatial & Commitment HUD**:

```text
+-----------------------------------------------------------------------+
|                                                                       |
|                     768 x 432 LIVE CAMERA FOVEA                       |
|        [DIWANK]                                 [PIN: REGULATOR]      |
|                                                                       |
+-----------------------------------------------------------------------+
| FOVEA RULER:   -40          -20           0          +20          +40 |
| PERCH 360° : [<-110° DOOR] [? -32°L NEW] [===FOVEA===] [+75°R MUG ->] |
+-----------------------------------------------------------------------+
| POSE & RANGE                | TOP-DOWN PERCH MAP    | JOY +0.6        |
| HEAD +15R -5D (HOLDING)     | (Fovea Cone + Fog +   | TASK #2: READY  |
| CLEARANCE: L 72% | R 28%    |  Remembered Anchors)  | VOICE 1 (DIWANK)|
+-----------------------------------------------------------------------+
```

- **Why this works**: `realtimeInput.video` never interrupts `modelTurn` or resets VAD. While Loopy is speaking or listening, Gemini’s vision encoder continuously sees:
  1. What is inside the camera (`-40°..+40°`).
  2. **The Perch 360° Strip**: up to 4 high-salience off-screen anchors from `PerchAtlas` labeled with the exact relative horizontal degree turn required to face them (`+75°R MUG`, `? -32°L NEW`).
  3. **The Task & Stance Pill**: whether the head is `HOLDING` a view, and whether a background task is `RUNNING (4s)` or `READY`.

#### Speed 2: The Single Coalesced `[ORIENTATION]` Frame at `_idle()`
We unify the five separate text injectors in [`loopy_gemini_runtime.py`](../../loopy_gemini_runtime.py#L918-L1046)—and crucially **remove `realtimeInput.text` for `cognition:*` at line 960** (which can trigger unsolicited model speech). Instead, whenever [`_idle()`](../../loopy_gemini_runtime.py#L881-L883) holds (`interaction_status == "IDLE"`, no queued PCM, no active speech admission, no pending playback), `SituationComposer.flush_if_changed()` sends **at most one** `_silent_context` (`clientContent` with `turnComplete: False`):

```json
[ORIENTATION v14 | frame=F418 | world=w4] Internal state update only. Do not speak or acknowledge.
{
  "stance": {
    "gaze": {"mode": "holding_view", "h_deg": 15, "v_deg": -5, "anchor": "regulator", "reason": "move_view#c9"},
    "emotion": {"emotion": "anticipation", "valence": 0.4},
    "accompaniment_last": "curious_tilt (completed 3.1s ago)"
  },
  "perch": {
    "visible": [{"id": "diwank", "h_deg": -18, "v_deg": 10}, {"id": "regulator", "h_deg": 2, "v_deg": -3}],
    "off_screen": [{"id": "mug_a", "zone": "right_desk", "turn_h_deg": 60, "turn_v_deg": -8, "status": "remembered_90s"}],
    "notices": [{"kind": "uninspected_object", "zone": "left_desk", "turn_h_deg": -47, "age_s": 4}]
  },
  "commitments": {
    "staged_findings": [{"task_id": "t2", "rev": 1, "summary": "LM1117 max input voltage is 15V (recommended 12V max).", "sources": ["https://ti.com/..."]}],
    "active_tasks": [],
    "tombstones": [{"id": "t1", "status": "cancelled_by_user", "note": "User switched from tea timer to regulator"}]
  }
}
```
If nothing materially changed (e.g., head angles shifted by `<2°` and no new tracks, voices, or task transitions occurred), **nothing is sent**, saving prompt tokens and pushing sliding-window compaction much further out.

---

### Opening Prompt, Compaction & Reconnect Design

#### 1. Opening System Prompt Contract ([`loopy_prompt/compose.py`](../../loopy_prompt/compose.py))
Add a concise **`MY POINT OF VIEW AND COMMITMENTS`** block to [`loopy_prompt/body.py`](../../loopy_prompt/body.py) that explains the contract in first person:
> *"My camera sees a narrow window (`-40°` to `+40°`), but my Perch Horizon strip and `[ORIENTATION]` updates track where people and objects were last seen around my desk (`world_frame_version`), what my body is currently holding, and what background tasks are running, ready, or cancelled. Remembered off-screen locations are hypotheses from my last look, not live sight—if asked about something off-camera, I can say where I last saw it or use `move_view` with its `turn_h_deg` offset to go check. My local reflexes handle small listener nods and antenna perks automatically; I use `move_view`, `queue_moves`, and `set_emotion` only for deliberate shifts in where I look, structured gestures, or changes in my mood. When a `[ORIENTATION]` update shows a `tombstone` (cancelled task or corrected fact), I drop the old thread immediately. When it shows a `staged_finding`, I weave it in naturally at the next fitting moment if it is still relevant, without announcing 'my background worker returned.'"*

#### 2. Surviving Sliding-Window Compaction & Reconnects
In [`loopy_gemini_runtime.py` lines 615–622](../../loopy_gemini_runtime.py#L615-L622), a decrease in `promptTokenCount` currently only sets `self._cap_refresh = True`. Because `contextWindowCompression.slidingWindow` silently drops older turns without summarizing them, Gemini can forget *why* it is holding a view at `+35°`, what the user corrected 4 minutes ago, or that a task was cancelled.

Under Perch & Slate:
- **Compaction Checkpoint (`REPLACE` baseline)**: When `promptTokenCount` drops (or every $N$ turns / on WebSocket reconnect), `SituationComposer` flags `checkpoint_due = True`. At the next `_idle()`, instead of a delta, it emits `[ORIENTATION CHECKPOINT v15]` containing:
  1. **Full Current Stance**: active view hold + the anchor/utterance reason it was set, current `set_emotion`, and runtime capabilities.
  2. **Perch Inventory**: all visible tracks + top 6 remembered off-screen room anchors with their current relative `turn_h_deg` offsets.
  3. **Commitment & Tombstone Digest**: all running tasks, unread staged findings, and the last 5 **Tombstones** (explicit task cancellations and memory corrections from [`cognition.ts`](../../coordinator/src/cognition.ts#L131-L169)).
  4. **Waking Thread**: 2–3 compact bullet lines maintained by Chord’s consolidation facet summarizing what Diwank and Loopy are doing in *this* waking.
- **Reconnect Continuity**: On `goAway` or socket rollover ([`_rollover`](../../loopy_gemini_runtime.py#L577-L581)), the new session opens with `setup`, and before the first turn, `SituationComposer` immediately queues `[ORIENTATION CHECKPOINT]` via `_silent_context`. Loopy wakes into the new socket holding the exact same head angle, emotional valence, room map, and tombstone memory.

---

## 3. Vivid Room & Conversation Walkthrough

**Scene**: Loopy is awake on Diwank’s study desk (`world=w1`). From an earlier glance, `PerchAtlas` knows the blue workshop mug is at `+65°R` (`right_desk`). Diwank is at `-10°L`; Robin is sitting quietly at `+45°R` (just outside the `+40°` camera edge) working on a clock board.

1. **Initial Intention + Background Task**:
   - **Diwank**: *"Hey Loopy, take a look at this voltage regulator by my left hand and check what the max input voltage is on the LM1117."*
   - **Gemini Live** (at turn completion) calls two `NON_BLOCKING` tools:
     - `move_view(vertical=-15, horizontal=-25)`
     - `research_task(prompt="LM1117 maximum input voltage datasheet spec")` -> assigned `task_id="t7", rev=1`.
   - **Loopy (aloud)**: *"Let's have a look at the culprit."*
   - **`StanceLedger`**: Admits `REPLACE(gaze, h=-25, v=-15, owner=PRIMARY)` and `REPLACE(task:t7, status=running, rev=1)`. While the head slews left, the Perch 360° strip on the HUD updates in real time: Robin shifts to `+70°R` relative to the new camera center, and the mug shifts to `+90°R`.
   - **Local Scout (`MERGE`)**: Once the head settles at `-25°L`, FIBO detects the small PCB at `-3°L, -2°D` from center and `MERGE`s the tag `anchor="regulator_pcb"` into the held view.

2. **Changed Intention Mid-Flight (`CANCEL` + `REPLACE`)**:
   - Two seconds later—while `task:t7` (GPT-6.1 Sol worker) is still searching AND an ER/Perceptron grounding request `er_req_19` from the first utterance is still in flight—Diwank changes course:
   - **Diwank**: *"Actually, forget the regulator—Robin fixed the power rail. Look over at Robin's board on the right and tell me if that LED is blinking."*
   - **Gemini Live** sees `ROBIN @ +70°R` on the Perch 360° Horizon strip of Frame F504! It does not have to guess how far right Robin is. It calls:
     - `cancel_task(task_id="t7")`
     - `move_view(vertical=-10, horizontal=70)` (Head + torso assist smoothly turns 70° right).
   - **`StanceLedger` Execution**:
     - `CANCEL(task_id="t7")` aborts the Chord worker, increments `cancellationGeneration`, purges any queued `t7` receipts, and writes a tombstone: `t7 (LM1117 voltage): cancelled_by_user`.
     - `REPLACE(gaze, h=+70, v=-10)` immediately brakes any residual left-side adjustment and sweeps right toward Robin’s desk zone.

3. **Two Late Results Arrive**:
   - **Late Result 1 (Superseded Embodied Proposal)**: 400 ms into the rightward turn, the slow ER/Perceptron request `er_req_19` (bound to the *first* utterance’s evidence bundle) returns `look_at_point(frame=501, x=210, y=680, label="voltage regulator")`. `StanceLedger` checks `er_req_19.utterance_id` and sees that `StanceLedger.gaze` was `REPLACE`d by a newer `PRIMARY` intention (`move_view` on utterance 2). The late ER proposal is cleanly rejected (`superseded_by_primary_replace`)—zero head twitch.
   - **Late Result 2 (Completed Research after Extra Turn)**: Suppose Diwank also asked a side question (*"Oh, and what's the I2C address for the DS3231 clock?"* -> `task:t8`), and while waiting, muttered *"Where did I put my mug?"* (advancing `user_utterance` from `u:2` to `u:3`).
     - First, Loopy answers the mug question immediately using the Perch Horizon HUD: *"Behind my right shoulder, by the edge of the desk. That's where it was two minutes ago, anyway."*
     - Half a second after Loopy finishes speaking (`_idle()` is true), `task:t8` (`DS3231 I2C address = 0x68`) finishes in Chord. Even though the utterance counter is now `u:3` instead of `u:2`, `StanceLedger` did **not** drop `t8`! It stages `t8` in `[ORIENTATION v19]` at `_idle()`, and Gemini—seeing the staged finding in its next turn—adds dryly: *"And your clock chip lives at 0x68."*

---

## 4. What This Unlocks for Personality & Curiosity

In [`sheet.md`](../../loopy_prompt/sheet.md#L82-L83), Loopy’s favorite game is **The Expedition**:
> *"any new object on the desk is a new country until someone spoils it by telling me what it is."*

Right now, Loopy can only react to what happens to fall inside its 1 FPS camera rectangle while someone is talking. With **Perch & Slate**:
1. **Unprompted Desk Curiosity**: When Diwank sets down a strange brass hinge or a pastry plate at `-35°L` while Loopy is looking slightly right, acoustic/peripheral change detection posts a `PeripheralNotice(kind="new_country", h_deg=-35, zone="left_desk")`. It appears on the HUD’s Perch 360° Strip as `[? -35°L NEW]`. During a quiet lull, Gemini sees that `? -35°L NEW` marker, chooses on its own to call `move_view(vertical=-12, horizontal=-35)`, inspects the fresh frame, sets `set_emotion("anticipation", 0.6)`, and remarks on the new arrival—without any background script puppeteering its voice.
2. **True Epistemic Honesty**: Because the Perch Atlas separates `VISIBLE` (in-fovea) from `REMEMBERED (90s ago)` (on the Horizon Strip) and `RELOLOCALIZATION_REQUIRED` (after being picked up), Loopy can be playfully and rigorously honest: *"Someone moved me. The whole desk is under suspicion until I look around again."*
3. **Waking Daydream Continuity**: When Loopy goes into quiet autonomy (60s of silence), Chord’s agenda worker can post a lightweight "daydream scrap" or room-observation thread into the `SituationSlate` so that when Diwank knocks ("How are you?"), Gemini already has a grounded, non-repetitive internal place it was just visiting ([`sheet.md` line 234](../../loopy_prompt/sheet.md#L234)).

---

## 5. Small First Implementation in This Repository

We can build the first vertical slice in **three focused files** with zero new processes or dependencies:
1. **`loopy_slate.py` (new, pure Python)**:
   - Implement `StanceLedger` (tracking `gaze_state`, `emotion_state`, `active_tasks`, `staged_findings`, and a 16-entry `tombstones` ring with `REPLACE`/`MERGE`/`APPEND`/`CANCEL`) and `PerchHorizon` (projecting recent tracks from [`Perception.tracker`](../../loopy_perception.py#L85) into camera-relative degree offsets using `PoseHistory` from [`loopy_fusion.py`](../../loopy_fusion.py#L134-L185)).
2. **[`loopy_dashboard.py`](../../loopy_dashboard.py#L153-L181) (`_rulers` & `context`)**:
   - Add the 1-line **Perch 360° Horizon Strip** right below the horizontal camera ruler showing off-screen remembered tracks/objects with their `move_view` degree offsets, plus the active task/hold pill.
3. **[`loopy_gemini_runtime.py`](../../loopy_gemini_runtime.py#L894-L962) & [`loopy_coordination.py`](../../loopy_coordination.py#L481-L500)**:
   - Replace the separate `_cap_notice`, `_behavior_context`, `_hud_context_sent`, `_speaker_context_sent`, and `realtimeInput.text` task-context paths with one `slate.flush_idle_context()` call via `_silent_context`, and trigger `slate.mark_checkpoint_due()` on `promptTokenCount` drops (line 619). Relax `loopy_coordination.py` line 486 so current-epoch uncanceled results stage in the slate across utterance increments.

---

## 6. One Bold, Speculative Idea Worth Trying: "Epistemic Fog" on the Top-Down Radar

Look at the top-down radar circle in [`loopy_dashboard.py` (`_view`, lines 438–480)](../../loopy_dashboard.py#L438-L480), centered at `(524, 552)`. Right now it draws a static circle with a cyan camera wedge and a white torso arrow.

**What if that top-down circle is rendered as a live "Fog-of-War" Epistemic Map of the desk?**
- Divide the 360° desk radar into 24 angular sectors (15° each), populated by LingBot-Map’s depth contour.
- Sectors currently inside the camera frustum are drawn in crisp, bright **Cyan** (freshly observed).
- Sectors observed within the last 2 minutes glow **Warm Amber** with dots for remembered objects (`MUG`, `NOTEBOOK`).
- Sectors that haven’t been looked at in >5 minutes—or where the microphone array (`SOUND sector F/B`) heard a thump or rustle outside the camera view—accumulate **Purple Hatching ("Rumour / Unknown Country")**.
- **Why this is magic**: Multimodal models like Gemini 3.8 Live respond strongly to visual salience in images. By rendering temporal staleness and uninspected acoustic events as visible "Epistemic Fog" on the radar, Loopy develops an organic, visual drive to glance at neglected parts of the desk during quiet moments—turning abstract belief maintenance into something Loopy can literally *see*.

---

## 7. Provider Guarantees vs. Proposed Loopy Semantics

| Capability / Concern | Official Gemini 3.8 Live Extended Thinking Guarantee | Proposed Loopy "Perch & Slate" Semantics |
|---|---|---|
| **System Prompt Mutability** | `systemInstruction` is fixed at WebSocket `setup`; no live mutation API exists. | System prompt defines **static contracts** (tools, persona, how to read HUD & `[ORIENTATION]`). Dynamic state travels via visual HUD + idle `[ORIENTATION]` frames. |
| **Sliding Window Compression** | `contextWindowCompression.slidingWindow` silently drops older turns when token thresholds are hit; no semantic summary is guaranteed. | A decrease in `usageMetadata.promptTokenCount` triggers an automatic **`[ORIENTATION CHECKPOINT]`** at `_idle()`, re-anchoring held view reasons, off-screen objects, active tasks, and cancellation tombstones. |
| **Tool Scheduling (`SILENT`/`WHEN_IDLE`)** | **Not supported** for `gemini-3.8-live-extended-thinking`; only `NON_BLOCKING` declarations work. | Tools return immediate honest admission receipts (`queued` / `pending_consideration`). Asynchronous completions never fake a second tool response; they stage in `StanceLedger` for `_idle()` delivery. |
| **Turn Completion Signal** | `turnComplete` can fire while `interaction_status` is still `IN_PROGRESS` (e.g., holding phrase before tool/thought completion). | All `[ORIENTATION]` text updates and secondary gaze admissions wait strictly for [`_idle()`](../../loopy_gemini_runtime.py#L881-L883) (`interaction_status == "IDLE"` + local PCM/playback quiet). |
| **Mid-Turn Context Awareness** | `clientContent` (`turnComplete: False`) interrupts an active `modelTurn` if sent mid-speech; `realtimeInput.text` can stimulate unwanted replies. | **Zero text injection mid-turn.** Mid-turn orientation happens exclusively through the 1 FPS / 0.5 FPS `realtimeInput.video` HUD (Perch 360° Strip + Task/Stance Pill); structured text diffs wait for `_idle()`. |

---

## 8. Three Specific Design Choices I Would Make

1. **Project All Spatial Memory into Camera-Relative `move_view` Degrees on the HUD Horizon Strip**: Never make Gemini do mental trigonometry between base yaw, head yaw, and room coordinates. Have Python’s `PerchAtlas` project every remembered off-screen object and LingBot-Map zone directly into the exact `(vertical, horizontal)` degree delta Gemini needs to pass to `move_view` right now, and draw those off-screen tags on a 360° strip directly beneath the camera ruler.
2. **Kill `realtimeInput.text` for Background Context and Consolidate All Idle Updates into One Versioned `[ORIENTATION vN]` Delta**: Replace the five independent context paths in [`loopy_gemini_runtime.py`](../../loopy_gemini_runtime.py#L918-L1046) with a single `StanceLedger` diff emitted via `_silent_context` (`clientContent`, `turnComplete=False`) at `_idle()`, and relax [`loopy_coordination.py` line 486](../../loopy_coordination.py#L486) so research findings survive across same-epoch user turns until cancelled or delivered.
3. **Maintain a Bounded Tombstone Ring (`CANCEL` + Corrections) that Re-Emits on Every Compaction Drop and Reconnect**: Treat cancellations and user corrections as first-class state with a 5-minute/epoch lifetime in the `StanceLedger`. Whenever `promptTokenCount` drops or the WebSocket rolls over, inject a full `[ORIENTATION CHECKPOINT]` at `_idle()` carrying the tombstone ring alongside the held view and perch map, ensuring pruned history never resurrects a cancelled intention.
