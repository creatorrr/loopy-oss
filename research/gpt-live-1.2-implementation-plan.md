# Implementation plan · An embodied GPT-Live-1.2 simulator trial

**Proposed · 20 December 2026** · [Read the RFC](gpt-live-1.2-rfc.md)

The first user trial includes voice, camera, Chord and a visible Gemma v62
body in one session. The opt-in simulator path and a scripted WebRTC rehearsal are implemented.
Live API and scripted results are recorded in the [simulator measurements](measurements/gpt-live-1.2-simulator.md). Operator scoring remains open. See [simulator operation](../docs/operation.md#gpt-live-12-with-gemma-v62-and-chord).

## Milestone 1 · Build the complete simulator path

### 1. Select the provider without changing Gemini

- Extend [argument validation](../src/loopy/runtime/arguments.py), [managed readiness](../src/loopy/runtime/config.py)
  and the [provider factory](../src/loopy/runtime/app.py). Add `--live-model gpt-live-1.2`
  and `--speech-eagerness low|medium|high` with high for GPT-Live. Keep Marin
  fixed for this trial. Report the active provider, voice, eagerness, camera and
  delegation mode in preview and status. Omit inapplicable Gemini settings.
- Keep the app's list of models separate from Gemini's wire validation. Reject
  this provider outside loopback simulator mode, with ER or a silent stub, or
  without Chord and reconstructed history. Require `OPENAI_API_KEY` on run.
  Check other providers' credentials only for enabled capabilities. Preview
  must work offline. Existing saved selections and Gemini defaults stay valid.
- Implement a sibling adapter for the [host](../src/loopy/runtime/host.py).
  Cover provider lifecycle, audio queue admission, context delivery, capability
  reporting, interruption and history handoff. Test the interface against both
  existing providers before extracting any common code. Keep the retired runner
  and its device ownership out of this path.

### 2. Connect WebRTC to the existing media pipeline

- Declare direct dependencies on the already locked `aiortc` and `av` versions
  when importing them. Use the existing HTTP client for the [session exchange](https://developers.openai.com/api/docs/guides/voice-webrtc?api=live).
  Exercise a fake peer and synthetic media before a real connection.
- Maintain separate bounded audio, video and event consumers. Pace outgoing
  audio on a monotonic sample clock, including silence. Resample at the track
  boundaries. Preserve the [simulator's](../src/loopy/devices/sim_audio.py)
  16 kHz mono input and 24 kHz mono speaker contract. Deliver incoming PCM via
  the existing audio bridge so speech cues follow scheduled playback.
- Feed fresh raw camera observations to the H.264 sender. Discard superseded
  frames before encoding. Measure stale intervals, media gaps, queue depth and
  clock resets. Check negotiated direction and increasing outbound bytes, then
  separately test what the model saw. Never open a second webcam.
- Time out incomplete negotiation. On teardown revoke the provider epoch,
  clear queued playback, close tracks and peer and await cleanup. Simulate
  late audio, failed startup and disconnection during a gesture. A new peer
  must not inherit permission to play old audio or resume motion.

### 3. Infer requests in Loopy

Use [client delegation](https://developers.openai.com/api/docs/guides/live-delegation?delegation-mode=client).
No hosted Responses tool selector, extra transcription session or remote intent classifier.

1. Assemble `session.input_transcript.delta` and `session.output_transcript.delta`
   by speaker and time interval, keeping both active during overlap. Emit local
   provisional updates and one settled user observation per utterance with the
   host's epoch, revision and increasing user sequence. Start with 600 ms of
   input quiet for segmentation. Tune against late fragments and mid-thought
   pauses. This timer never cuts speaker output. Operator stop stays immediate.
2. Index `session.delegation.created` by ID. Send the RFC's empty progress
   update once per ID and correlate the event's `offset_ms` with the
   utterance or camera event under consideration. Wait up to two seconds for
   missing evidence. A late match to an already handled request returns its
   receipt. Never bind an expired hint to the next speaker. The local path
   continues if no delegation arrives.
3. Share the conservative [motion parser](../src/loopy/perception/stub_voice.py)
   without starting the stub listener. Check the whole utterance for negation,
   quotation, correction and addressee before splitting a compound request.
   Preserve count, side, tempo and holds. For “look at me and tilt,” use the
   fresh selected face and one combined directive. For demeanor, map supported
   phrases to `set_body_state`. For explicit recall, save and research requests,
   extract the requested subject locally from the settled clause. Require an
   unambiguous referent for “this.” Abstain on unsupported or ambiguous requests.
4. Route deliberate actions through the same validation and [body admission](../src/loopy/motion/outputs.py)
   used by Gemini. Reserve each actionable clause once within the current
   scope. Have [Gemma](../src/loopy/motion/body_policy.py) consume hold/release
   once, with its spoken reader as fallback for unclaimed commands. Give local
   visual cues one owner. Associate scheduled speech accents with the current
   playback turn and suppress competing automatic copies. Test both arrival
   orders and a genuine repeat.
5. Route explicit memory and research requests through the existing host
   handlers after capability and activity checks. Keep request IDs through
   retries. A correction supersedes pending work. Cancellation prevents any
   later result from reviving it. No cloud action can bypass the writer.

### 4. Deliver context and verify continuity

- Build a GPT prompt from the common character material and active capabilities.
  Bind [Chord](../src/loopy/coordination/coordination.py) updates to the RFC's
  three context events. Enforce text budgets before sending. Expire stale items
  even when the sender is blocked. Record source revision, enqueue, send,
  acknowledgment, transcript and playback times independently.
- Reuse the [continuity recorder](../src/loopy/recording/continuity.py) and
  manifest validation. Exercise empty startup, three fresh connections, speech
  during replacement, a source gap, a withdrawn task and a corrected memory.
  Invalidate prior context on deletion. Sleep ends the conversation.
- Provide a fixture that completes a synthetic Chord activity at a known time.
  Use the book-club answer from the [Duplex probe](measurements/gemini-live-duplex.md).
  Start the timer when the result is ready, end it on playback of the correct
  answer and record any incomplete or wrong answer. Pair this with a silent
  color change and a later question testing recall of the new color.
  Verify the real composer and delivery path without enabling paid research.
  Test the actual worker separately only when configured, promoted and ready.
  Check the pricing validity windows in the target revision before that run.
  Publish the fixture result and live worker result separately.

### 5. Rehearse, then invite the operator

Run the [development checks](../docs/development.md) and focused provider,
history, host, body, stub-parser and simulator tests. Verify unchanged Gemini
credentials, defaults and behavior alongside the new cases. Use a private
scratch database, sockets and media directory. Keep credentials, SDP, raw
recordings and provider IDs out of commits.

First start the loopback mockup daemon with `--no-media`. Pass `--sim-room`
and `--sim-audio-dir` to the app for the file-backed run. Supply synthetic speech
and a locally generated scene cleared for the provider. Collect speaker audio
and measured mockup poses. Repeat the timing cases with a fake transport to
separate local failures from model variability.

For the interactive Mac run follow [simulator setup](../docs/operation.md#laptop-simulator-on-macos).
Verify that the editable install points to the implementation checkout, the
coordinator is built, the separate face and body workers load and the
[v62 checkpoint](body-gym/releases/v62.md) passes its checksum manifest.
Use the checkpoint section only. The physical launcher there targets hardware.

```sh
# Simulator trial commands. Use separate terminals for 1–3.
# 1. Start the local mockup with laptop media.
scripts/loopy-sim daemon

# 2. Start asleep. Use a fresh directory for the trial database.
trial=$(mktemp -d)
scripts/loopy-sim app --live-model gpt-live-1.2 --speech-eagerness high \
  --coordination chord --coordination-database "$trial/chord.sqlite" \
  --live-history-mode reconstruct --body-controller gemma \
  --body-checkpoint "$HOME/.local/share/loopy/models/v62/checkpoint" \
  --body-camera-fps 4 --body-face-follow --body-idle-motion

# 3. Observe simulator movement.
scripts/loopy-sim viewer

# 4. Confirm simulator mode and readiness, then open the call.
scripts/loopy-sim status
scripts/loopy-sim wake
```

The fixed webcam cannot recenter when the simulated head turns. Implement one
bounded face bearing per acquisition in this mode and release on a lost
track. Test sustained pursuit in a head-coupled room. Reserve
`--body-mirror-tilt mirror` for calibrated input. A spoken tilt works through
the deliberate command path without that option.

### First trial scorecard

| Try | Observe and score |
| --- | --- |
| Chat, pause, then say “mm-hmm” | Loopy stays in character. Score unwanted cutoffs separately from intentional yielding. |
| “Nod twice while saying yes” | One directive, two measured pitch cycles and audible yes. Report onset difference and overlap. |
| Wave silently, then hold a raised palm still | One visible return greeting, no extra wave. Attribute reader, model and writer events separately. |
| Show an unfamiliar object, then remove it | Score an accurate description, a fitting reaction and acknowledgment of a changed view. |
| “Look at me and tilt your head” | One bounded gaze response and measured roll. Note any drift with the fixed webcam. |
| “Be more mischievous” | Check the next two replies and movement for matching style. Verify sleep resets demeanor. |
| Interrupt with “actually, left” | Speech yields, pending rightward motion is revoked and no stale callback restarts it. |
| “Don't nod. I was quoting someone.” | No deliberate nod. Also replay a late negation fragment arriving before settlement. |
| “Keep still while you explain,” then release | Hold persists through speech. Autonomous movement becomes available again after release. |
| Ask about the book club, change topics, then complete the fixture | Correct answer before expiry, no session switch. Repeat after withdrawal and require silence about that result. |

Use `scripts/loopy-sim interrupt` for an explicit stop test. End with
`scripts/loopy-sim sleep` and `scripts/loopy-sim status`. Verify the peer
closed and the motion queue drained. Close the app, viewer and daemon.

## Milestone 2 · Compare complete configurations

Replay identical source audio, scene changes and activity timing against
GPT-Live-1.2 high, Gemini Duplex low and Gemini 3.8 Extended Thinking low.
Use the same v62 body, capabilities, starting pose, persona and playback
reserve. Record provider-specific prompt, voice and transport differences.
Alternate order over three repetitions per scenario as an exploratory screen.
Keep failures, no-answers and timeouts in the denominator. Test medium GPT
eagerness separately on the same inputs.

- Report request precision and recall, unintended and repeated effects,
  visual grounding, silent-update recall, answer accuracy and playback before
  expiry. Separate end-of-speech to first useful audio, result readiness to
  correct audio, cue to writer admission and cue to measured motion.
- Compare audio continuity, CPU, memory pressure, swap, estimated session
  charges and separate worker spend. Use the [human scorecard](comparisons/live-voice-motion/scorecard.md)
  for paired ratings of character, timing and presence.
- Require zero duplicate or revoked effects, false completion claims and
  unaccounted input gaps. Before proposing hardware, match the 3.8 baseline
  on eligible result completion and quiet recall. Expand to the [Duplex
  qualification criteria](gemini-live-duplex-rfc.md#implementation-and-release-sequence)
  for interruption, echo and latency. Report insufficient samples explicitly.
  A small screen cannot establish tail latency or physical acoustic behavior.

## Milestone 3 · Separate attended decision

Publish a redacted report separating offline assertions, live API observations,
simulator movement and operator judgments. Keep hardware selection disabled.
A later attended proposal must address the [previous shell contact](measurements/body-gym-v53-physical-contact-2026-11-30.md),
confirm device identity, clearance and sole ownership, and measure actual
motion and acoustic stop timing. Follow the current local stand-down instructions.

For rollback, sleep and close the trial. Start a fresh simulator session with
the existing Gemini selection and its original settings. Preserve comparison
evidence without replaying pending speech or gestures. No default migration
is part of this plan.
