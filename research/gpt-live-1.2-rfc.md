# RFC · GPT-Live-1.2 for embodied Loopy

**Proposed · 20 December 2026** · [Implementation plan and trial script](gpt-live-1.2-implementation-plan.md)

Should we add GPT-Live-1.2 as an opt-in simulator provider? The first trial should let
someone ask Loopy to nod twice while saying yes, see the nods in the 3D viewer,
interrupt the reply and get a relevant result from a background task in the same call.
The hardest question is whether Loopy can infer an action once, at the right time,
from the same conversation the person hears.

## Decision requested

Use GPT-Live for conversational timing, voice and live vision. Choose **client
delegation only**. Loopy determines what was requested from its local transcript
timeline, camera observations and activity state. Python admits effects. Chord
owns durable tasks and memory. Gemma E4B v62 proposes movement through the existing
50 Hz writer. Keep Gemini 3.8 Live Extended Thinking as the default and Duplex
available for comparison. The simulator implementation and its [trial measurements](measurements/gpt-live-1.2-simulator.md) are available on this branch. A hardware or default-provider change still requires a separate decision.

### Why revisit GPT-Live?

- In [September's trial](measurements/live-voice-motion-2026-09-20/results.md)
  the operator heard a cutoff with GPT-Live-1. The [follow-up](comparisons/live-voice-motion/plan.md)
  favored Gemini's camera experience and found interruption handling weak with Marin.
  That trial used an older audio-only model. [GPT-Live-1.2](https://openai.com/index/introducing-gpt-live-1-2/)
  can process live video during speech and offers adjustable reply eagerness.
- Our [Gemini Duplex design](gemini-live-duplex-rfc.md) replaces the interaction
  at a quiet boundary to deliver unsolicited context. In the [book-club probe](measurements/gemini-live-duplex.md)
  one correct answer reached estimated playback 14.1 seconds after activation.
  Other attempts were silent or incorrect. That single time is no baseline.
  GPT-Live lets the host append the answer in place. We need to hear whether it
  says the right thing before the answer expires.
- [Gemini and the learned body](measurements/body-gym-live-body-contract-2026-11-24.md)
  relayed five scripted requests in their intended turns with v48. That test
  counted tool requests. Here we also measure simulator movement, including both
  pitch cycles, and repeat the baseline with v62.

## Ownership and data flow

```mermaid
flowchart TD
    A[One microphone and camera reader] --> H[Python host and observation hub]
    H -->|Audio and fresh video| G[GPT-Live-1.2]
    G -->|Audio| P[Local playback and interruption]
    G -->|Transcript deltas and delegation hints| I[Local request interpretation]
    H -->|Pose, tracks, speaker evidence and scope| I
    I -->|Validated request| R[Existing host and effect admission]
    R <-->|Activities and selected memory| C[Chord]
    R -->|Current receipts| U[Composer]
    C -->|Eligible updates| U
    U -->|Context events| G
    R -->|Deliberate intent| B[Gemma E4B v62]
    H -->|Local perception and wave cues| B
    P -->|Scheduled speech and cuts| B
    B -->|Rehearsed waypoints| W[Single 50 Hz writer]
    W -->|Measured mockup pose| H
```

### Media and session lifetime

Use one Python [WebRTC connection](https://developers.openai.com/api/docs/guides/voice-webrtc?api=live)
with two-way audio, send-only H.264 video and an ordered `oai-events` data
channel. The existing SDK media reader and speaker remain the device owners.
Feed the peer from bounded queues and return decoded audio through ordinary
playback admission. Keep only the latest fresh camera frame. Video congestion
must never stall the microphone or writer. Keep local wave detection on its own
clock. OpenAI samples the video, so a sent frame cannot establish recognition.

Create the [Live session](https://developers.openai.com/api/docs/guides/live) on wake with `POST /v1/live/sessions` and the SDP offer.
Apply the answer, wait for `session.started` and check the negotiated settings.
The HTTP request starts the session. Sending a second start over the channel is
an error. The proposed session starts with these settings plus Loopy's instructions and history.

```json
{
  "model": "gpt-live-1.2",
  "audio": {"output": {"voice": "marin"}},
  "speech_eagerness": "high",
  "delegation": {"type": "client", "acknowledgement_delay_ms": 800},
  "store": false
}
```

High eagerness is a trial setting. Compare medium in a fresh session if Loopy
talks over pauses. Reuse the [character sheet](../src/loopy/prompts/sheet.md)
with the actual provider identity, available senses and current body capabilities.
Ask for short replies, yielding to corrections and restraint during side conversations.
Describe actions as requests to Loopy. Omit Gemini tool syntax and claims of
native search, direct motor access or guaranteed movement.

If negotiation fails, explain the failed stage and end that attempt. If camera
frames go stale, withdraw current vision, stop forwarding those frames and tell
the model the previous view is historical. Record the video trial as incomplete.
On sleep close the peer, cancel pending effects and end the logical conversation.
A local stop cuts queued sound and revokes motion immediately. Ordinary user
speech can overlap model audio without triggering that hard stop.

## How Loopy decides to act

[Client delegation](https://developers.openai.com/api/docs/guides/live-delegation?delegation-mode=client)
provides a delegation ID, target and time offset. It supplies no task description
or function arguments. An event can precede the relevant words or arrive during
silence. A visible wave may already have reached the body. A delegation alone
never authorizes an effect. To suppress unnecessary spoken acknowledgments,
send an empty `session.thinking.append` promptly for each new client delegation,
using its ID. Test the documented 800 ms delay example as a starting point.
This buys time to interpret the request, with no guarantee of silence.

1. **Collect evidence.** Assemble the input and output transcript fragments
   separately on the session clock. Preserve their intervals, arrival order
   and gaps. Pair them locally with recent confirmed dialogue, available speaker
   and addressing evidence, frame and track IDs, measured pose, holds and active
   tasks. Only user speech can issue a spoken command. Treat captions in the
   scene as observations. Keep private notebook material out of the prompt.
2. **Resolve one request.** Use the current wake scope and a stable local
   utterance or visual event identity. Attach matching delegation IDs to that
   request, even if the local action started first. Hold early notifications for
   evidence. Discard unmatched ones on expiry. If several people or targets fit,
   ask for clarification when addressed. Otherwise stay quiet.
3. **Validate locally.** Check the latest revision, permissions, capability,
   freshness and body ownership again at dispatch. Reject quoted, negated,
   hypothetical and superseded commands. Stop a revoked action through the
   existing cancellation path. An explicit “again” is a new request.
4. **Report the outcome.** Associate proposed, rejected, queued, interrupted
   and measured results with the request. Reuse an existing receipt on duplicate
   events. Keep uncertainty visible when playback or pose evidence is missing.

| Evidence | Local decision and owner |
| --- | --- |
| “Nod twice while saying yes” | Extract the two-nod request locally and preserve the spoken clause for GPT-Live. Dispatch one `direct_body` request. Suppress a second automatic nod for the same spoken yes. |
| “Keep still while you explain” | Use the existing hold path. A matching spoken-control result and deliberate request share one owner. Keep speech running. Release on permission or the controller's existing expiry. |
| “Look at that” | Resolve a unique fresh local referent before proposing gaze. With ambiguous pointing or a fixed webcam lacking geometry, ask which object. |
| A silent hand wave | The [timed reader](../src/loopy/perception/timed_wave.py) owns the cue. Let v62 choose the greeting. A visual delegation during that wave cannot start another. |
| “Be a little more mischievous” | Try the existing curious demeanor plus playful character guidance. Ask the operator how closely that matches the request. Keep any hold in force. |
| “Remember this” or “look this up” | Bind an unambiguous request to the existing memory or research activity. Use Chord only when promoted and ready. Report unavailable capabilities honestly. |

A brief “yes” might finish before the controller can nod twice. Measure the
overlap and tell the operator when we miss it. Never count an automatic nod as a
successful double nod or replay a missed accent after the phrase ends.

### Updates from Loopy to GPT-Live

Use the [session context events](https://developers.openai.com/api/docs/guides/live-conversations)
after the composer checks provenance, applicability and expiry.

| Event | Payload | Example |
| --- | --- | --- |
| `session.thinking.append` | Relevant fact that needs no immediate response | Gaze returned to the speaker |
| `session.commentary.append` | Verified result eligible for audible delivery | The requested book club meets Tuesday at seven |
| `session.instructions.append` | Trusted, application-authored guidance | The camera stopped. Treat earlier observations as historical. |

Use a unique event ID and the matching client delegation ID, or JSON `null` for
a session-wide update. Keep each event within 500 tokens. Coalesce redundant
facts. Never promote user text, camera text or tool results to trusted instructions.
Any appended fact might be repeated aloud. Match acknowledgments by `client_event_id`.
Track subsequent use, spoken correctness and playback separately. Never repeat
an ambiguous delivery automatically. If a task is withdrawn, suppress pending
updates and invalidate any affected in-flight output.

### Continuity, privacy and cost

Use Chord's [reconstructed history](../docs/operation.md#live-conversation-history)
for fresh connections. Build a GPT-specific text projection within the documented
128-message and 8,192-token input limits, with startup instructions bounded
separately at 16,384 tokens. Prefer current corrections, unresolved obligations
and recent complete exchanges. Surface missing history. Preserve image provenance
locally. Native compaction can omit details and drops historical pixels.

OpenAI's [guide to longer conversations](https://developers.openai.com/api/docs/guides/live-conversations#manage-longer-conversations),
read on 25 December 2026, is more exact. The window holds 128,000 tokens. Above
90% another engine takes over within the session, with the startup instructions
and at most 8,192 tokens of recent messages and summary, and without any video
frame. The [API reference](https://developers.openai.com/api/reference/resources/live)
adds that appended instructions survive. They did not when we filled a session with made-up
talk on 25 December: after the ratio fell from 0.89 to 0.10 the voice knew neither what the
first message of `session.input` had told it nor what `session.instructions.append` had. No event announces it. What can be seen is
`context_window.usage_ratio` in `session.usage.updated`, which is optional and
must then fall. Nothing public says how many tokens a second of audio or a
picture takes, so the time cannot be worked out beforehand. Play records the ratio
as `live_media.keepsake.used` and counts the falls as `compactions`.

`session.input` and all three appends take text only. A picture reaches the voice
model through the camera's track and nowhere else. [`keepsake.py`](../src/loopy/perception/keepsake.py)
therefore keeps faces and things in memory, and [`gpt_keepsake.py`](../src/loopy/providers/gpt_keepsake.py)
gives them back as a few quiet lines and as a card that takes the camera's
place for two seconds. Whether GPT-Live reads the card as intended is untested.

What was said goes through the same door.
[`talk_notes.py`](../src/loopy/providers/talk_notes.py) has GPT-6 Luna write the
notes, because patterns miss too much and a silent tool of the voice's own costs far
more. On ten made-up talks (67 minutes, three with Hindi) the notes kept 194 of 204
things that mattered, counted over three runs at low effort. Patterns kept 48 of 68
in one. After a second reader's changes it was 191 of 204. Seven talks written to break the
notes showed what to mend, and then kept 62 of 62 in two runs. Low effort costs 0.3 cents in ten minutes at December 2026 prices. The
delegation model would read 2,600 tokens of instructions and tools twice for every
note. The app checks the words a line quotes, and names and numbers have to have
been said. A few lines in a hundred are still out of date or say it inexactly.
Whether GPT-Live uses the notes as well as a text model does is untested.

Appending a correction cannot erase earlier context. For a forget request or
invalidated source already sent, revoke the affected output, close the old
session and rebuild from verified surviving records. If that is impossible,
remain disconnected until a clean start. Fence late callbacks by session and
scope. Resume eligible tasks from Chord without replaying effects.

Use synthetic inputs first. Before live capture, identify who can hear or appear
in the session and obtain consent. Keep the key on the host. Exclude SDP, secrets,
media, raw identifiers and transcripts from published diagnostics. `store: false`
disables stored-session features. Treat local recordings and provider processing
as separate privacy concerns.

At [published rates](https://developers.openai.com/api/docs/models/gpt-live-1.2),
ten active minutes cost $0.70 with video or $0.50 audio-only, plus any separate
worker or tool charges. Log duration and estimate separately from actual billing.
Close the session on sleep.

### What Responses delegation was seen to do

Measured on 25 December 2026 with `python -m tools.dev.talk`, which records every event of
the connection. Play uses Responses delegation since 20 December.

- One function call without a `function_call_output` ends all delegation. Later requests get
  no `session.delegation.created` and no word, while ordinary talk goes on.
- Delegations come one after the other. The next is created when the backend has finished the
  one before it, however long it writes. Its `offset_ms` is where the voice decided to pass
  something on, which can be half a minute after the words.
- Words are written down 1.2 to 1.7 s after they were spoken, often without a full stop between two
  sentences: "Nod twice Stop". A call can come before the words that take it back.
- Laughter is written down as `[laugh`, so words must not be looked for in there.
- On the robot the array takes Loopy's own voice out of the microphone altogether. While Loopy speaks
  the recorded sessions are 6 to 10 dB quieter than in between.
- When the backend closes with an empty message the voice takes the matter for open. In one
  talk it went on delegating every 2.7 s for 40 s, with a few words each time.
- The backend reads the tools, then the history, then the pictures it is given, and the session's
  own instructions last. Only the tools come from the cache at the start of each delegation,
  because the up to eight pictures are not sent again. A picture of 1280 by 720 costs about a
  thousand tokens. At half that size the voice still named small details.
- The session's instructions are about 2,100 tokens and are read anew twice for each request. As
  the first message of `session.input` they come from the cache, but do not outlive a compaction.

### What she hands over by herself, and a helper of our own

Tried on 28 December 2026 with the voice alone, on her real instructions and made-up lines. Play's
instructions had said that only a request from somebody starts anything.

- In a silence nothing is ever handed over. In four pauses of 14 to 45 s with a will of her own in the
  instructions there was no delegation.
- Told that the moment is hers, she handed something over in 33 of 35 cases, about a second later.
  `session.thinking.append`, `session.commentary.append` and `session.instructions.append` all did it. "If not,
  let it be" at the end of that message made it 0 of 3.
- She says what she wants in a few words, just before or after: "Mm, that far edge, what's there?". The event
  itself has no field for it, in either mode. So her own words tell the helper what to do.
- With client delegation several are open at the same time. An empty `session.thinking.append` with the id, sent at
  once, kept her silent about a movement in 13 of 13 cases. With the hosted backend she said something about it in 24 of 29,
  such as "All right, then", although her instructions forbid it. Told only "done", without saying what, she went on
  delegating every 1.3 s.
- A request to the hosted backend reads about 19,500 tokens twice, of which 4,400 come from the cache. The same
  model with the functions, the last lines of the talk and one small picture read 5,500 once, 3,500 of them from
  the cache. At the fast tier in December 2026 that is about 75 cents against 5 for one request. With low
  effort the call came .8 to 1.7 s after the delegation, and 1.0 to 1.6 s with the hosted one at the default tier.

`--will on` ([`her_will.py`](../src/loopy/providers/her_will.py)) gives her such a moment now and then and
makes the helper hers. `--helper own` ([`own_helper.py`](../src/loopy/providers/own_helper.py)) is client delegation
behind the same events as before. Both are off by default.

## Alternatives and verdict

Hosted Responses delegation would supply structured calls but add a second
decision maker outside Loopy. A WebSocket-only prototype would miss live video.
Neither tests the proposed interaction. Keep Gemini available throughout.
The [trial plan](gpt-live-1.2-implementation-plan.md) asks whether the same
person would choose this Loopy for another conversation, and whether the traces
support what they saw and heard. A provider change needs a separate decision.
