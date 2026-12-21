# Live comparison — 2026-09-20

User authorized execution. Original conditions: Gemini extended thinking LOW /
Laomedeia and GPT-Live-1 / Marin with search, common procedural motion, no face
tracking. These initial runs are technical checks, not a completed scored pair.

## Preliminary impression

User: the test was not long enough or uninterrupted enough to decide. GPT-Live
felt "just very slightly more natural than gemini". This is a tentative
preference for these model/voice configurations, not a winner or a model-only
finding. The assistant reviewed protocol/health logs and had no independent
listening recording.

Engineering observations: both requested model/voice setups connected, both
produced search evidence and queued a motion tool, and all three processes
finalized normally. No logged backend errors, speech rebuffers, input/output
drops, SDK overruns or capacity waits. Maximum admitted playback lead was about
2.39 s for Gemini versus 1.96 s for GPT in these short checks; this is buffer
occupancy, not response latency or comparative speed. Neither tested the
capacity-wait recovery path. Gemini delivered interaction-status transitions
and explicit interruption events; the longer diagnostic had six interruptions,
which cannot be attributed to intended user barge-in versus TV from these logs.
In this implementation Gemini combines search and direct motion-tool requests
in the Live session; GPT routes work through a separate Responses backend.
That gives Gemini fewer application-managed coordination steps here, not proof
of better reasoning, speech, vision or overall reliability.

## First checks

- `gemini-check1.jsonl`: 60-second check, normal timed completion and transport
  close. User: "speech worked. didnt test nod". Search grounding received (four
  metadata events, not necessarily four searches). No motion tool recorded.
  Zero speech rebuffers, input/output drops and SDK overruns. Three playback
  rebuffers include silence between utterances; counters are not acoustic proof.
- `gpt-check1.jsonl`: 60-second check, normal timed completion and close ACK.
  One completed hosted web search and one queued nod (`value=15`, controller
  caps this at 12 degrees before expression composition). User heard skipped
  speech after the search request: a pause, then speech resumed mid-sentence.
  User was unsure whether a slight nod occurred. Speech continuity failed human
  acceptance despite zero counted speech rebuffers/drops/SDK overruns.
  One transcript-triggered playback flush occurred at elapsed 51.303 seconds;
  the hosted search completed at 36.872 seconds. The log alone cannot establish
  whether that flush caused the reported cutoff. SDK emitted a signaling error
  during teardown after session closure; process exit was zero.
- `A1-gemini.jsonl`: the longer round had started before GPT feedback arrived; it was
  reclassified as diagnostic. Do not pair it with a changed runner as a scored
  comparison. User then requested stand-down because a TV was on in the
  background, and confirmed "nod worked". A nod was queued at elapsed 121.803
  seconds. Operator stop at 167.091 seconds, transport closed at 167.209, process
  exited normally at 169.796. Six native interruption events and two grounding
  metadata events occurred. Zero counted speech rebuffers/drops/SDK overruns.
  Background TV confounds turn-taking; its presence in earlier checks is unknown.
  Do not treat this incomplete diagnostic round as a scored comparison.

## Proposed GPT playback correction — not implemented

The comparison runner introduced destructive playback clearing on timestamped
user transcripts. The production app does not do this. A transcript can arrive
after new assistant audio has been queued, so it is not a reliable playback
cancellation signal. Remove that heuristic, preserve primary audio delivery
order, and repeat the search scenario. This is a correction of the adapter's
behavior, not an established explanation of the observed cutoff.
Stand-down arrived before implementation; the runner remains unchanged. Resume
with an offline regression for delayed transcripts before another supervised run.

The [primary audio event reference](https://developers.openai.com/api/reference/resources/live/fork-websocket)
specifies playback in delivery order and omits audio timestamps on the primary
socket. Transcript offsets alone therefore cannot identify which queued PCM
belongs to an earlier reply. Keep Gemini's explicit interruption handling.
GPT's existing 1600 ms buffer can delay audible barge-in; score that limitation
instead of deleting audio based on late transcripts. Add metadata-only timing
for transcripts, delegation and result acknowledgments to correlate later reports.

No raw audio, video, transcript text, credentials or model thoughts are stored.
Source hashes in each run identify the exact implementation. A fresh matched
pair is required after adapter changes; retain all earlier outcomes.

## Stand-down

User requested stop; no further cloud session or motor test is authorized until
resumed. Verified at 2026-09-20 00:27:34 SGT (2026-09-19 16:27:34 UTC): local
app lock free, no managed app, expected hardware identity, daemon ready without
backend error, volume 100, motors enabled. The application is stopped; motors
remain enabled to support the head. No torque, gains or firmware were changed.
All three runs are retained. The comparative study is incomplete; no winner.
