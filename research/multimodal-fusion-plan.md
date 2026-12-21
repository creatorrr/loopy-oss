# Multimodal fusion: Gemini Live, Robotics ER and local perception

Status: plan, revision 6, 2026-09-24. Revised after three review rounds by
Muse Spark, Grok 4.7, Codex (gpt-6-astra) and Gemini 3.8 Flash; see
the consult (retired; in git history at 139f75a). Rings 0 to 2
are implemented offline and ring 1 ran against the ER API with synthetic
inputs; see [Implementation](#implementation). It does not authorize a robot
session. Existing verdicts
still hold: one motor writer, one camera reader, one speaker consumer, frozen
intents, Supervisor-owned scopes, deliberate effects outranking accompaniment.

All three reviewers in round three gave a conditional go for the **reduced
ring 0** below, and none for anything further yet. Revision 4 records the
user's decisions of 2026-09-24: paid tier confirmed, cost is not a
constraint, audio returns as a first-class ER input arm, Qwen is dropped for
now, and the two people who use the space consent. Revision 5 keeps the wake
model out of scope and states the lifecycle contract ER relies on.

## Why

The user proposed a third body-control approach after the local Qwen behavior
controller: Gemini Robotics ER 2 streaming (`gemini-robotics-er-2-streaming-preview`)
as a slow embodied reasoner beside Gemini Live and the local reflexes. Offline
probes on 2026-09-24 used synthetic speech and generated desk scenes, never
household media.

| Probe | Result |
|---|---|
| Protocol | Live API only; text output; tools must be BLOCKING; JPEG at most 1 fps |
| Speech plus frames: mug, "which would you write in", "over here", "check this out" | Correct target 11 of 12. Scored against the scene shown when the reply arrived, so frame attribution is not validated |
| Speech end to first action | 1.5 to 4.5 s; transcript about 1.2 s with server VAD |
| Manual activity turns | Transcript 0.2 s, action 1.6 s after speech end, one run, with no end-of-speech silence wait |
| Visual change with no speech | Nothing unless prompted |
| Heartbeat pattern (frame + `[HEARTBEAT]` + `ack`) | Person arriving, object held up: correct look in 2.3 to 5.5 s; unchanged scene: `ack` |
| Heartbeat while people talk | Speech cancels heartbeat turns |
| Unaddressed chatter | Nodded along |
| Synthetic knocks | No response under those prompts and turn conditions |
| Direction and speaker note mid-utterance | Model turned toward the named off-screen speaker. One run |
| Usage counters under 1 Hz heartbeat | Summing every `promptTokenCount` snapshot gave about 1,000 per second. That sum is not a verified bill |

Documented constraints:

- Without context window compression, audio-video Live sessions end after 2
  minutes and audio-only after 15. A connection lasts about 10 minutes and
  ends with a GoAway. Resumption handles are valid for 2 hours. Sessions are
  not resumable during generation or function execution.
- ER streaming costs $1 per million input and $5 per million output tokens
  through 2026, doubling on 2027-01-01. Retained context is re-billed per turn.
- Free-tier data may be used to improve Google's products; paid tier is not.
  An API key cannot be queried for its tier; billing is a project setting.
  The user confirmed on 2026-09-24 that this project's key is paid tier.
- The Robotics privacy notice requires notice and consent of anyone
  identifiable in the area, and minimization such as face blurring.
- Realtime input is unordered; `clientContent` is ordered, and with
  `turnComplete` true it interrupts generation.
- Extended-thinking Live requires NON_BLOCKING tools and signals idle through
  `interaction_status`. ER is BLOCKING-only and signals idle with
  `turnComplete` on its own socket.
- The API receives mono audio. The XVF3800 direction and speech flag come from
  `GET /api/state/doa`, receipt-timed. The SDK wrapper says pi/2 is front or
  back; the daemon docstring says front.

## Roles

| Layer | Who | Latency | Owns |
|---|---|---|---|
| Reflex | Local face follower, direction lease, wake word, local VAD, echo gate, salience | target under 100 ms, not measured | Continuous gaze, first orienting response |
| Embodied | Robotics ER streaming | 1.5 to 5.5 s | Object grounding; revising or releasing a reflex look; later, accompaniment |
| Conversational | Gemini Live | existing | Speech, requested named actions, background tasks, sleep |

ER never speaks. A late ER look revises what the reflex did. ER earns its cost
on objects and ambiguous references, not on "who spoke".

## Wake and sleep: out of scope

The wake model is a separate workstream (user, 2026-09-24) and this plan does
not change it. The Hey Loopy candidate stays evaluation-only; its training,
labelling, recordings and acceptance follow the wake notes and
handoff (retired; in git history at 139f75a), not this plan.

This plan only relies on the existing lifecycle contract:

- **Asleep**: only local wake detection listens. Live and ER sessions are
  closed; ER receives no audio or frames.
- **Wake**: any existing trigger (manual `loopy_ctl.py wake` today, the wake
  word once accepted) opens Live as now. ER opens only after Live is ENGAGED.
- **Sleep**: explicit only, owned by Live and the control socket. It closes ER
  first. ER has no sleep or wake tool.
- The wake detector's audio path is untouched. ER audio comes from the same
  canonical capture downstream of it and never feeds or gates the detector.

Every ring below uses manual wake, so none waits on wake-model acceptance.

## Facts, effects and views

- **Facts** live in bounded per-kind rings next to `ObservationHub`. Frozen
  dataclasses with slots. No event-bus framework. Retention sizes are set in
  ring 0 by measurement.
- **Effects** stay with the Supervisor and `permits()`. The trace records
  receipts; it never becomes a second effect store.
- **Canonical utterance ids** are minted locally at onset. Live turns and
  transcripts attach to them, ambiguity included. Transcript prefix
  extension, correction and revocation reuse `BehaviorController.observe`.
- Envelope fields start minimal: id, kind, producer, `captured_at` or `None`,
  `received_at`, `valid_until`, scope, utterance id where relevant. Dependency
  ids, privacy class and connection generation are added when the ring that
  needs them is built.

### ER request bundles

Every ER request is an immutable bundle frozen when it is sent: scope,
utterance id and transcript version, addressedness, the eligible frame ids
with their capture metadata, and the facts it depends on. Every tool call is
validated against **its own bundle**, never against whatever is current when
the reply arrives. If the bundle's evidence was superseded or expired, the
call is rejected with `stale`. This gives `gesture` and `ack` a causal
binding without extra model arguments.

At most one ER request is outstanding and at most one is pending. A newer
utterance replaces the pending request; an expired pending request is
dropped.

### Views

| Consumer | Receives | Rules |
|---|---|---|
| Gemini Live | Unchanged audio and frames; optional context, last ring | Only when the existing `_idle()` holds: provider idle, no queued PCM, no speech admission, no pending playback |
| Robotics ER | User speech as audio (audio arm) or Live's completed or versioned transcript (transcript arm); `[AUDIO]` and `[BODY]` notes; images tagged `[FRAME n]` | See [ER input arms](#er-input-arms). Never Loopy's own speech or its echo tail. No names below the identity threshold. Small objects get a crop |
| Motion | Effects through admission | Existing 50 Hz writer |
| Sidechannel and trace | Derived facts, receipts | No raw media |

Both input arms run in the first cloud experiment; its measurements pick the
default.

## ER session

- A host-owned child task, started after Live is ENGAGED and closed on sleep.
  It never calls `Supervisor.fail()` or `interrupt()`. Live and local
  attention continue without it.
- Setup: TEXT output, BLOCKING tools, thinking low, no search or maps tools,
  context window compression with `triggerTokens` below the enforced window
  (the card lists 131,072), session resumption enabled.
- A **semantic request ledger** survives reconnects. On GoAway or socket loss,
  outstanding requests whose outcome is uncertain are abandoned, never
  replayed, and any admitted effect from them is revoked. Replies from an old
  connection generation are fenced.
- "Exactly one terminal response" means one local outcome per tool call.
  Delivery across a broken socket is not guaranteed.
- On 429 or protocol errors ER sheds first with its own backoff. Quota is per
  project.
- Cost is not a design constraint: the user's budget is well above a few
  hundred dollars. Usage counters are logged per message and reconciled
  against the bill in the first cloud experiment. A configurable runaway stop
  (default $100 per day, persisted across reconnects) shuts ER off on bugs
  such as reconnect or heartbeat loops, not in normal use.

### Turn states

Idle, reasoning, executing, awaiting-result, interrupted. One outstanding
turn. No timed recovery heartbeats. Reception stays live during tool
execution so `toolCallCancellation` is seen. A heartbeat or request that
comes due while ER is busy is **suppressed locally**, not sent.

## Tools

First slice:

- `look_at_point(frame, y, x, label)`: point in a frame from the request's
  bundle. Allowed only if that frame was captured while head speed stayed
  under the quiet threshold over a bounded interval around exposure.
  Otherwise `rejected: untrusted_geometry`.
- `ack()`.

Later rings, each behind its own gate:

- `look_at_person(frame, y, x)`: needs face-track continuity across frames,
  which the current `Candidate` matcher does not provide, and the same
  geometry gate.
- `turn_toward_utterance(utterance)`: runtime supplies the bearing; needs
  calibrated direction.
- `gesture(name)`: needs the ownership rule below.

Coordinates are `[y, x]` in 0 to 1000, mapped through the crop and resize of
the JPEG actually sent, then intrinsics, distortion and the head transform
stored for that frame, to a world bearing. Not `look_at_image`, which uses the
current pose and `goto_target`.

Terminal outcomes in the first slice: `commanded`, `rejected` with reason,
`timed_out`, `cancelled`. `settled` needs telemetry arrival checks and
`acquired` needs track continuity; both come later.
`deferred` is nonterminal: nothing has been commanded yet. Final admission or
discard is recorded locally without sending an unsolicited second tool reply.

## Arbitration

One resource arbiter covers every motion author: Live named actions, ER, the
reflexes and expression heuristic cues. The Qwen behavior controller is
dropped for now; ER runs with `--behavior off`.

- Resources: gaze lease, gesture slot, body yaw, antennas.
- ER effects use `Source.EMBODIED`, motion channel only. PRIMARY preempts it;
  it never preempts PRIMARY.
- The achievable invariant is **exclusive concurrent ownership**: two authors
  never drive one resource at once. Revocation cannot undo a finished nod.
  ER may prepare a look concurrently, but admission waits for Live's full
  IDLE interaction boundary for the same user utterance. First audio and
  turnComplete with IN_PROGRESS are not decision boundaries: named motion
  can still follow. If PRIMARY accepted motion since that utterance began,
  discard the ER look, even if PRIMARY's lease has already ended.
  Keep at most one deferred candidate, under its original evidence deadline;
  recheck scope, generation, transcript, geometry and ownership at admission.
  Cancellation, newer speech, sleep or fault discards it. A deferred receipt
  means no motion yet; it is not a commanded or completed movement. A long
  Live interaction may therefore expire an ER look rather than replay it.
- Reflex leases are short. Causal ownership history is kept separately, so ER
  can revise the look the reflex made, and a revision is rejected when newer
  attention has superseded it.
- With ER accompaniment on, heuristic expression cues are suppressed the way
  `behavior_controlled` does.

## Consent and data

Recorded 2026-09-24: the space is used only by the user and their cofounder,
and both consent to their voice, face and room being sent to Google through
the ER session. The project key is on paid billing. The Robotics privacy
notice is satisfied for them.

Guards that stay: the app requires an explicit paid-tier configuration
assertion, since the key cannot report it; a test checks that ER setup has no
search tool; if anyone else is present, they are told first or ER stays off.
Face blurring and a camera blank remain optional.

## Rollout rings

0. **One offline vertical slice.** Fake clock. Inject an utterance onset, a
   transcript revision, an addressedness fact and quiet-frame metadata into
   bounded rings; a pure view produces one immutable ER request; a fake ER
   returns `look_at_point` or `ack`; the bundle and geometry are validated;
   the effect is admitted through the real Supervisor and output boundary
   into a fake motor sink; an honest `commanded` receipt comes back. Tests:
   successful admission, transcript correction, expiry, wrong generation,
   Live ownership in both arrival orders, cancellation after admission, ER
   failure leaves the Supervisor ENGAGED, a busy ER suppresses a due request
   locally, bounded retention, no raw media in traces. Other fusers are stubs;
   competing authors use the same admission interface.
1. **First cloud experiment, no actuator, synthetic inputs.** Both input
   arms on the same timelines: contrasting scenes, objects appearing at
   different times, synthetic speech, Loopy speech with its echo tail, and a
   speaker starting while ER is still reasoning. Score each arm on frame
   attribution against the submitted ledger, speech-end-to-action latency,
   reactions to Loopy's own voice, and frame-tag echo rate. Compression and
   resumption configured from the start; cancellation tested; usage counters
   reconciled against the bill. Then extend past the 2 and 10 minute
   boundaries with forced GoAway. Pick the default arm from these results.
2. **Full author integration offline**: expression cues, reflex leases,
   Live's decision boundary, the semantic request ledger across reconnects.
   Required before any real motion.
3. **Consent and tier gate.** Satisfied 2026-09-24 for the user and cofounder.
4. **Local direction and addressedness**, no ER: calibration, bearing error on
   the robot's own microphone, echo tail, double-talk policy.
5. **ER shadow in the room**, comparative against local attention plus Live:
   useful and false reactions, duplicates, latency.
6. **Gaze**: quiet-head `look_at_point`; later `look_at_person` once track
   continuity exists.
7. **Accompaniment** behind the decision-boundary rule.
8. **Voice identity and context to Live.** Deferred.

## ER input arms

**Transcript arm.** Live's completed or versioned transcript, the notes and
tagged images go out together as one ordered `clientContent` per request,
only when the ER socket is idle. Strongest frame attribution; depends on
Live's transcription timing.

**Audio arm.** User speech streams to ER with hybrid VAD: 20 to 40 ms chunks,
server start detection, `audioStreamEnd` at local end of speech and on gaps
over 1 s. Full manual mode only with client pre-roll (length to be tuned) and
at least 500 ms of end silence. Fastest measured path and independent of
Live's transcript.

- Echo: ER receives no audio while Loopy is audible or within the measured
  echo tail. User speech overlapping Loopy's is delivered to ER as Live's
  transcript instead, with direction `unknown`.
- Binding: tagged images and notes go as ordered `clientContent` with
  `turnComplete` false inside the utterance's activity window. Realtime text
  and video are unordered and are not relied on for binding. The request
  bundle is frozen at local end of speech; eligible frames are those sent in
  that window.
- A new utterance while ER is reasoning follows the single-pending rule; if
  the server's own VAD interrupts the outstanding turn, its tool calls are
  cancelled through the normal path.

## Decisions

Recorded from the user on 2026-09-24.

1. **ER input**: both arms in the first cloud experiment; the measurements
   pick the default. The user sees audio as a good fit; the reviewers had
   preferred transcript-first for binding and echo safety.
2. **Consent and tier**: satisfied for the user and cofounder; paid tier
   confirmed.
3. **Cost**: not a constraint. Only a runaway stop.
4. **Qwen**: dropped for now. It can return later as an addressedness
   comparator.

## Implementation

Revision 6, 2026-09-24. Code: `loopy_fusion.py` (pure facts, bundles, views,
geometry, segmenter), `loopy_er.py` (`ErSession`, `Embodied`), host hooks in
`loopy_host.py`, flags in `loopy_app.py`, `Source.EMBODIED` in
`reachy_runtime.py`, a `look_at` intent in `reachy_motion.py`. Tests:
`test_er.py`. Ring 1 harness: `tools/diagnostics/er_experiment.py`; results in
[the ring 1 note](measurements/er-ring1-2026-09-24.md).

| Ring | State |
|---|---|
| 0 | Done offline: every listed test, plus geometry against the SDK's `look_at_image_pose` |
| 1 | Run with synthetic scenes and speech, no actuator, both arms, three runs each; soak past 2 and 10 minutes with a forced drop |
| 2 | Offline: Live ownership both orders, request ledger across reconnects with revocation, fencing. Accompaniment and its decision boundary are not built (ring 7) |
| 3 | Satisfied; the app also requires `--er-paid-tier` |
| 4 | Direction poller and `[AUDIO]` notes built; calibration on the robot not done |
| 5, 6 | `--er shadow` and `--er on` exist; need attended robot sessions |
| 7, 8 | Not built |

Decisions made while implementing, from ring 1 evidence:

- A request's evidence lifetime starts when it is sent; a separate pending
  lifetime bounds the wait for an idle socket. Heartbeat bundles live 8 s,
  since ER replies in 3 to 5 s.
- No heartbeat is sent while a local utterance awaits Live's transcript, or for
  6 s after local speech. Spoken requests carry their own frames.
- Audio arm: speech that starts while any ER turn is outstanding is not
  streamed. The server folded such audio into the running heartbeat turn,
  making attribution ambiguous. That utterance goes through Live's transcript
  instead. If the server opens no turn 5 s after `audioStreamEnd`, one ordered
  complete turn asks for the tool.
- Every ER entry point from the host is fenced: a local ER exception stops ER
  only. Before this, one faulted the whole Live session.
- Geometry uses the commanded pose stored with each frame, not telemetry;
  the quiet gate checks commanded head speed from 0.35 s before to 0.1 s
  after receipt. Measured pose at exposure is still open for ring 6.
- `--er` requires `--behavior off` and camera frames.
- Images go at `MEDIA_RESOLUTION_LOW`: in ring 1 it grounded as well as the
  default on these targets with about a quarter of the prompt tokens early
  in a session. In long sessions retained context grows back to the
  compression window (about 18k tokens a turn, about $13 an hour at a 2 s
  heartbeat), so the window and the heartbeat interval are the cost levers.
  Fine targets may need more resolution; `--er-media-resolution` switches it.

Two implementation review rounds followed; see
the implementation consult (retired; in git history at 139f75a).
They added, among other fixes: revocation on interrupted turns, stop, budget
exhaustion and GoAway; one admission fence; reconnect instead of timed
recovery after `interrupted`; supersession by newer speech at local onset, by
newer Live motion and by transcript corrections; frame age checked at
admission; all ER file I/O on one writer thread; charge at most once per turn;
the audio nudge off by default. Reviewers agree on a go for an attended
`--er shadow` session and a no-go for `--er on` until the robot measurements
below.

Before `--er on`, on the robot: pose at exposure against the commanded pose
and head lag after slews; near-field parallax from the 5 cm camera offset;
delivered frame size against calibration in network mode; the
direction-of-arrival sign; whether the audio arm acts on partial utterances
when the server's VAD ends a turn early.
