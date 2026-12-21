# RFC · Gemini Live Duplex for Loopy

**Status** · Simulator implementation under evaluation. The first release that
passes acceptance should select Duplex by default and retire both 3.8 voice
options. The current default remains 3.8 extended thinking. Physical activation
requires live-update parity, simulator qualification and an attended trial.

## Decision and constraints

Use a Python WebSocket provider for [Gemini Live Duplex 1](https://aistudio.google.com/docs/live-api/duplex)
over [Live Interactions v1beta](https://aistudio.google.com/docs/live-api/live-interactions).
This preserves Loopy's timestamped microphone, camera, device playback and recording
paths. Google's preferred browser transport, WebRTC, would introduce another media
owner here. A model-name change alone would leave the app speaking BidiGenerateContent.

[Architecture](../docs/architecture.md) assigns immediate authority to Python.
Chord owns durable cognition and memory. The existing 50 Hz writer remains the
only motor writer. The migration changes the conversational provider, not ER,
the learned body controller, wake detection, or memory ownership.

| Existing assumption | Duplex design |
| --- | --- |
| Automatic VAD with 600 ms end silence | Continuous 16 kHz input. Send 100 ms of zero PCM during gaps. No manual activity events. |
| Interruption revokes every output | Yield acoustically under model control. Preserve local revocation for operator stop, expired effects, sleep and faults. |
| One assistant turn with a terminal flag | Track concurrent transcript IDs. Derive quiescence from status, open streams, input, audible speech and tool queues. |
| 800 ms speaker reserve | Start at 250 ms, measure device lead and all upstream queues separately. |
| PNG or JPEG, throttled while speaking | Latest fresh JPEG at up to 1 FPS throughout speech. |
| Silent clientContent and realtime text | Fresh orientation at creation, read_situation for requested facts and quiet replacement for unsolicited updates. |
| Server resumption handle | Reattach to a live interaction on a drain. Reconstruct from local evidence for a fresh interaction. |

## Session, media and control design

The entry point is [DuplexProvider](../src/loopy/providers/duplex.py), selected by
the existing `--live-model` option. Share Loopy's prompt composition, bounded audio
and control queues, tool validation, scope checks, history gates and output
admission. The adapter supplies its own wire protocol. Chord and reconstructed
history are required for simulator use. Set JPEG, automatic turn-taking, Fola
and low thinking by default. Keep user-configured supported thinking levels.

```mermaid
sequenceDiagram
    participant H as Python host
    participant D as Duplex provider
    participant G as Google
    participant O as Supervisor and outputs
    H->>D: Wake with capabilities and current state
    D->>G: Create store=false with silent input
    D->>G: Attach interaction ID
    G-->>D: interaction.connected
    par Continuous capture
        H->>D: PCM plus latest camera frame
        D->>G: Audio or silence and JPEG
    and Playback and captions
        G-->>D: PCM and overlapping transcript events
        D->>O: Scoped speech and expression cues
    and Tools
        G-->>D: function_call
        D->>H: Validate current authority and execute once
        H-->>D: Receipt or rejection
        D->>G: Matching function_result
    end
    H->>D: Sleep
    D->>G: interaction.complete and socket close
```

- **Media.** Do not wait on playback or tool execution in the receiver. Keep
  input flowing while muted, backpressured or waiting on background work.
  Avoid filling the playback queue with idle silence. A 250 ms reserve alone
  cannot guarantee a 250 ms acoustic stop tail. Measure stalls, queue depth,
  audibility and the model's lead under real network conditions.
- **Transcript and body.** Commit non-interim deltas per source and ID. Keep
  model text and PCM associated with the same local utterance for speech accents.
  An overlapping user acknowledgment never calls Supervisor.interrupt. A
  correction can change the model's speech while a previously admitted action
  remains live. Before physical release, verify cancellation against explicit
  stop requests, action validity and activity withdrawal. Preserve intentional
  holds until release. Never infer successful movement from spoken text.
- **Explicit interruption.** Revoke local speech and motion synchronously and
  fence subsequent tool calls. End the old interaction through the host rollover
  path. A new interaction cannot replay issued actions. A conversational
  interruption alone must not reconnect.
- **Transport.** Serialize writes with reattachment. On a drain close the old
  leg and attach the same ID, retaining call IDs and captions. Accept PCM even
  without a repeated stream-start event. Ambiguous transport loss fails closed.
  Use no persistent server history. Never log credentials or raw IDs. Keep
  capture behind wake, make capture visible, obtain applicable consent and
  complete sessions promptly because silent streaming bills at the active rate.

## Delivering context without discrete text

Follow the [cognition delivery contract](cognition-workspace-design-2026-10-25.md)
and [sequential handoff design](live-compaction-2026-11-01/plan.md).

```mermaid
sequenceDiagram
    participant C as Chord or local sensors
    participant H as Host
    participant A as Current interaction
    participant B as Fresh interaction
    C->>H: Updated facts or pending answer
    H->>A: Enqueue with identity, expiry and applicability
    H->>H: Prepare history and verify quiet boundary
    H->>H: Hold microphone at a sequence boundary
    H->>A: Revoke authority and close
    H->>B: Seed verified history, current orientation and eligible updates
    B-->>H: Connected
    H->>H: Recheck source validity and transfer queued arrivals
    H->>B: Activate and deliver held samples once
    B-->>H: Optional spoken answer with independent playback evidence
```

1. Leave authoritative state in its existing owner. Supply the projected
   conversation view and current readiness at creation and via read_situation.
   Return function results only for genuine call IDs. Long-running research
   receives a prompt pending receipt. Its later result follows the existing
   activity and answer lifecycle. An optional tool lookup alone cannot ensure delivery.
2. Preserve the distinction between orientation (silent) and an answer
   opportunity (speak first when appropriate). Coalesce ordinary updates over a
   two-second window. Monitor memory, occupation, activity and capability changes.
   Do not replace sessions for every camera or transcript revision.
3. Require provider idle, no pending audio admission or audible speech, no open
   captions, drained tools/control and at least 400 ms of quiet. Recheck after
   manifest preparation. Defer if speech starts before commitment. Capture once
   into the bounded handoff buffer after commitment. Close A before opening B.
4. Render verified dialogue blocks and evidence with the latest orientation
   once. Omit the Bidi-specific wait instruction. Label unavailable historical
   images explicitly. Duplex accepts streaming camera frames and silent seed
   text. Historical pixels remain in local storage. Never pass an old image as
   current vision. Preserve expiry, activity, source invalidation and applicable
   revisions. A stale candidate must not acquire output authority.
5. Distinguish queued, expired, withdrawn, transport-sent and ambiguous outcomes.
   A sent answer still needs matching content and audible delivery. Do not
   automatically repeat an ambiguous result. Keep history lineage and the
   logical conversation across replacements. Check for a stale provider epoch
   on every output. Report handoff duration, first playback and buffered seconds.

**Open release risk.** Silent input does not force speech. A speak-first prompt
can produce a late or incorrect response. For outstanding requests, evaluate
a short opening instruction and an explicit scoped result lookup against
matched 3.8 trials. If association or timely speech remains unreliable, keep
the physical gate closed. Do not inject synthesized user speech, embed hidden
directions in camera frames, or fabricate tool replies.

## Implementation and release sequence

| Stage | Work and exit evidence |
| --- | --- |
| 1. Contract | Freeze the [skill](../.agents/skills/gemini-live-duplex/SKILL.md), protocol fixtures, model selector and simulator guard. Verify offline preview and unchanged 3.8 defaults. |
| 2. Media | Exercise real create, attach, silence, microphone, camera, overlapping captions and shutdown. Force a drain and a failed reattach. Verify one sender per stream, no duplicate tools or lost samples. |
| 3. Cognition | Run three consecutive automatic handoffs with durable Chord storage. Include an empty conversation, changed memory, activity withdrawal, task completion, an intervening correction and speech during cutover. Check every surviving update against its identity, freshness and expected response. |
| 4. Body and audio | Compare paired simulator recordings to 3.8. Inspect delivered audio, physical-intent receipts, listening cues, explicit stop and late callbacks. Run interruption and echo evaluation. |
| 5. Qualification | Require zero duplicate effects, false completion claims, lost input sequences or stale updates. Match 3.8 on silent-update recall and unsolicited answer completion within each existing expiry. Measure answer latency from readiness to audible response. Require no p95 regression on matched trials. Keep failures in the denominator. |
| 6. Attended trial and release | After parity, allow a supervised hardware build only. Verify echo, speech, stops, holds and motion on the robot. Obtain operator acceptance. Then switch the default, migrate saved 3.8 selections, retire the old voice provider, flags and protocol skill, and retain unrelated ER adapters. |

Use [E04](feasibility/experiments/E04.md) for the conversational gates. Target
at least 95% interruption recall and precision, at most one false cutoff per
30 non-interruptions, zero self-triggers across at least ten echo cases,
90% backchannel precision and 70% opportunity recall. Measure acoustic stop
tail p95 at or below 300 ms with at least 20 trials. Score model yield using
annotated speech boundaries separately from explicit local stop. There is no
Duplex interruption event to timestamp. Require paired human ratings.

Run the [development checks](../docs/development.md) and save redacted findings
in [the measurement note](measurements/gemini-live-duplex.md). Raw recordings
stay outside git. Before cutover revert simulator settings to the current default
to roll back. After removal restore the last accepted 3.8 build and its saved
configuration together, then open a fresh session. Never replay pending motion.
