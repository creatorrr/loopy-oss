> 2026-09-28 approved overlay: [Chord/Pi coordination](chord-coordination.md)
> permits bounded saved-context cognition during explicit sleep. Live A/V closes;
> full app stop closes all work. Historical sleep-cancels-everything rules below
> apply to legacy mode, not promoted durable cognition.

# Loopy runtime: core and expanding layers

Recorded 2026-09-20. This consolidates the user's architecture discussion from
2026-09-19; it was not previously saved as a complete roadmap. The comparison
plan and an earlier dual-actuator design already existed. Goals and explicit
choices below are settled; the layer order and contracts are design proposals,
not implemented features or authorization to start a robot/model session.

The robot is occupied by the user's separate experiment. Continue with offline
work only until they say it is available. Do not infer current robot state
from the previous session's stand-down snapshot.

Implementation update, 2026-09-20: the user approved the next offline slice. The
[session supervisor](runtime-supervisor.md) now has a provider-independent core,
fake-provider lifecycle tests and a runnable simulation. Production-provider,
wake-detector and hardware integration remain pending; the layer acceptance
criteria below are not yet all met.

Next approved slice is also implemented offline: [body lifecycle and consumer
revocation](body-lifecycle.md), with reversible wake/wind-down, tucked sleep,
future sleep-cue generation guards and real audio/motion consumers under fake
providers. The full suite passes 226 tests. Separating conversational reply
interruption from the lifetime of an underlying task is the next runtime slice.

## Brief and decisions

- Eventually run the application on the robot, without needing this laptop.
- Provide a sidechannel into the running agent for observation, context, task
  injection and control, analogous in purpose to a live-session sidechannel.
- Use local wake-word detection to sleep and reawaken the conversational loop.
- While asleep or nobody is addressing it: **local wake word and quiet idle
  behavior stay active; cloud sessions are closed**. Sleep is an application
  mode, distinct from torque-off, power-off or stopping the local runtime.
- Wake/wind-down have local routines and named baselines. Sleep tucks into the
  front shell with antennas retracted. Future snoring and antenna dream tics
  remain local and optional; a wake immediately revokes deferred sleep cues.
- Separate embodied attention and immediate interaction from consolidation,
  deliberate reasoning, tools and parallel work. Both roles know what the other
  is doing; enforcement prevents competing speech or actuator commands.
- Compare voice and motion first: Gemini extended thinking LOW / Laomedeia and
  GPT-Live-1 / Marin, both with web search. Testing is deferred until the robot
  is available. See [comparison plan](comparisons/live-voice-motion/plan.md).
- Face-presence, familiarity, expressive composition and interaction state need
  a coordinated rewrite. Brief detection loss resetting familiarity is a TODO
  in `FaceTracker.run`, not the next isolated bug fix.

Use **System 1** for immediate embodied interaction and **System 2** for slower
deliberation/background work in this note. These label responsibilities, not
particular model brands or a requirement for two continuously open live models.
The user originally used System 1 for both descriptions; this naming simply
separates the roles.

## What is already present

The app has one motor writer, audio scheduling, procedural expressions, a
versioned persona, health checks and GPT-Live client delegation. The separate
[persona trial](measurements/persona-live-2026-09-19.json) has user acceptance
for that conversation's voice/listening and an acknowledged reminder. This is
not proof of the future runtime, all invitation behavior or long-run reliability.

The comparison plan, runner and scorecard are prepared. Subsequent separate
[technical checks](measurements/live-voice-motion-2026-09-20/results.md) exercised
both providers and search: Gemini speech/nod received user acceptance; GPT had
a spoken cutoff and an uncertain nod. The scored comparison remains incomplete
and no winner is selected. The new supervisor runs only in its offline
simulation/tests; the existing app has not been rewired to it. The combined
offline suite now passes 202 tests, including 34 supervisor cases.

## Layers and completion criteria

Each layer must leave a useful standalone robot. Introduce the next layer when
its inner dependencies work; do not build a general multi-agent framework first.

| Layer | Deliverable | Evidence needed to call it complete |
| --- | --- | --- |
| 0. Local body and state | One owner of SDK writes; immutable observations and bounded intents; explicit ownership for gaze, expression and interaction; local idle/fault handling | Replay competing intents and interruptions; stale work cannot move the robot; actual motion remains acceptable |
| 1. One live front end | Provider adapter behind a session supervisor; one speaking owner; common persona, tool outcomes and local state | Run the voice/motion comparison, check interruption, then a small visual-attention comparison before fixing the primary-model choice |
| 2. Wake and sleep | Local detector feeds lifecycle events; fresh cloud session on wake; idle/explicit sleep closes it while the local body remains alive | Repeated wake/converse/sleep cycles, no duplicate sessions, no self-waking, no cloud session left open in sleep |
| 3. Agent sidechannel | Local observe/context/task/cancel/sleep/wake interface through the same supervisor | A sidechannel client can inspect and submit work without becoming another speaker or motor writer; stale/repeated commands are rejected or deduplicated |
| 4. Deliberation and consolidation | Bounded background jobs, progress/results, source-aware consolidation and selective media context | Loopy stays interruptible during slow work; corrections invalidate old results; jobs cannot directly acquire speech or motor ownership |
| 5. On-robot runtime | Package the same local core as an on-robot app, replace network media access with a verified local adapter, measure compute and lifecycle behavior | Operates with laptop disconnected; wake-word, audio, motion and shutdown pass on hardware; startup and update recovery are demonstrated |

Portability starts at layer 0: isolate media/robot adapters, configuration and
data paths. Deployment is last because laptop measurements do not establish
on-robot CPU, memory, thermal or audio performance. The current implementation
remains the laptop Python client until the deployment layer is explicitly taken
up; the hardware daemon stays on the robot.

The voice-only comparison can suggest a preferred conversational front end. It
cannot resolve the user's main reason for considering Gemini: integrated visual
attention. Before committing to a primary, test a visible change during speech,
an interruption/correction, and whether each candidate stays factually current.
For any delegated-vision candidate, measure the extra observation-to-reaction
delay instead of assuming it must verbally request a camera tool first.

## Small next engineering slice

Define and implement the **local session supervisor** with a fake provider first.
Reuse the current media and motion implementation. Keep provider-specific
protocol state inside adapters; common lifecycle state must not conflate a
finished utterance with a finished interaction.

Proposed lifecycle:

```text
ASLEEP --wake event--> OPENING --session ready--> ENGAGED
ENGAGED --explicit sleep / disengagement policy--> CLOSING --> ASLEEP
OPENING / ENGAGED / CLOSING --failure--> FAULT
FAULT --explicit recovery / a fresh accepted wake--> OPENING
```

`CLOSING` cancels pending work, clears obsolete playback/intents and closes cloud
resources. Do not label the state ASLEEP while closure is unconfirmed. Failed
opens have bounded timeouts; they never start an uncontrolled retry loop.
Separate requested state from observed provider/robot state.

The prototype should demonstrate, without hardware or paid calls:

1. Repeated wake events create only one session.
2. Sleep during opening cannot leave a late session connected.
3. A correction, sleep or new session invalidates older jobs and queued motion.
4. A provider failure leaves local idle and fault handling responsive.
5. No active cloud session or background cloud job survives the ASLEEP boundary
   under the default policy. Pending task metadata can be retained for later.

Then connect a wake detector and the selected live adapter. Wake phrase, idle
timeout and interruption of a useful active job remain open product choices;
do not silently hard-code those decisions into the state machine. Quiet alone
is not necessarily disengagement: track an addressed interaction and pending
work explicitly. A future exception allowing work during sleep would need an
explicit change to the default cloud-closed policy.

Use the existing [wake-word skill](../.agents/skills/livekit-wakeword/SKILL.md)
when implementing the detector. Tap the existing microphone consumer; do not
add a second reader that drains the SDK queue. Scoring is bounded and off the
motion/audio event-loop path. Wake starts a fresh session, without replaying
old gestures or queued speech.

## Shared contracts: how the systems avoid competing

Sketches below are internal application contracts, not new vendor API events.

| Contract | Minimum content / rule |
| --- | --- |
| Observation | Source, capture time, sequence, expiry and provenance; publish immutable snapshots |
| Intent | Source, permitted channels, session epoch, request revision, deadline and idempotency key; the local arbiter accepts or rejects it |
| Job | Parent request, scope/capabilities, budget, cancellation token, progress and final result; bounded concurrency |
| Result | Matching epoch/revision, evidence, freshness and actual execution status; queued, completed and physically observed are distinct |
| Snapshot | Lifecycle, attention, active speaker, actuator ownership, current jobs and capability availability; both systems read the same state |

The live front end owns conversational timing and presents relevant results.
Background workers propose answers, task results or semantic action intents;
they never play audio, write motor targets or mutate familiarity/mood directly.
The local runtime grants capabilities and owns state changes. Speech ownership
and actuator ownership are separate; permission to reason grants neither.

Start with one live owner plus a background worker with no direct actuators. If
two live models later request body channels, enforce disjoint partitions or
explicit expiring leases in the arbiter. Preserve exactly one `set_target()`
writer. The older fixed Gemini-head/GPT-antennas assignment is a candidate from
the original research, not a conclusion of the new comparison.

For background media, begin with selected observations or short summaries linked
to capture times and the current question. Both part-feed and whole-feed routing
remain options to evaluate; duplicating the entire room stream is not a default.
On correction, increment the request revision and cancel obsolete work; reject
late results even if upstream cancellation cannot stop computation immediately.

Consolidation is a distinct task from live interaction. Preserve source, time,
uncertainty and user corrections in candidate memory updates; do not treat a
model's inference as a remembered fact. Persistent mood, expanded gestures and
a general behavior director remain separate future persona work.

## Sidechannel shape

Define the internal command/event types alongside the supervisor, then expose a
small local transport at layer 3. A Unix socket or loopback endpoint can be chosen
at implementation time; no remotely exposed control service is required now.

- Observe status/capabilities/events, with transcripts and media off by default.
- Add scoped context with provenance and an expiry; context is not an instruction
  to seize the conversational floor.
- Submit a task, obtain its ID, observe progress and cancel it.
- Request wake/sleep or interrupt through the supervisor's normal transitions.
- Return an accepted/rejected receipt separately from eventual task completion.

This is an application sidechannel: an adapter may use provider append/sideband
features, but clients do not hold provider credentials or a robot SDK handle.
An observer cannot silently wake the robot or open a cloud connection. External
tasks and local speech follow the same ownership and cancellation rules.

## Relationship to older notes

dual-live-architecture.md (retired; in git history at 139f75a) remains the research source
for immutable intents, bounded queues and enforced partition ownership. Its
fixed model split and original eight-step build order predate the user's later
comparison, wake/sleep and on-robot goals. This roadmap records that changed scope
and a proposed sequence; it does not implement or validate a new split.

Preserve the current measured audio settings and the user's preference for
smoother speech: 1600 ms reserve, 3-second SDK queues, 2.5-second admission cap.
The older dual-live sketch's 200 ms/drop-oldest speaker policy is historical,
not permission to reintroduce truncated replies. Current expressive motion and
persona canon continue to constrain the body and behavior.

No final dual-system model assignment, wake phrase, sleep timeout,
media-retention policy, memory backend or on-robot performance claim is settled
by this roadmap. None blocks the next offline supervisor/contract design.
