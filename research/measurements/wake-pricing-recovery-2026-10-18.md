# Wake readiness and pricing recovery — 2026-10-18

The user reported Hey Loopy stuck in Starting and both Background research and
Autonomous work blocked. The live host received microphone samples, but ingress
repeatedly skipped sequence numbers as it reset continuity, preventing a full
two-second detector window. No model or threshold change was requested.

The saved research card expired at 2026-10-18 00:00 UTC. Rechecked the exact
GPT-6 Luna model and web search pricing against the official pages:

- https://developers.openai.com/api/docs/models/gpt-6-luna
- https://developers.openai.com/api/docs/pricing

The new dated card retains standard-route ceilings of $0.25 per million input
(including long-context cache writes), $0.75 per million output, and $0.01 per
web search. It is valid until 2026-10-25 00:00 UTC. Fast/regional processing is
not enabled. Dates were refreshed only after checking the published rates.
Apply receipt `e1db24e6-4820-459a-b343-35b62f49f5e4` selected the new card at
revision 23, preserving all other saved settings. Offline readiness returns no
blockers. No synthetic paid research task was dispatched.

Recording now includes source PTS and DISCONT alongside microphone receipt
timestamps. This adds no reader and preserves original sample bytes; it allows
source continuity and network receipt jitter to be distinguished during replay.

Apply completed into `20261018T112739Z-managed`. Background research became
Active, autonomy Ready/enabled, and the coordinator healthy/connected. The
microphone stream restart recovered wake readiness without changing audio gap
thresholds or model settings. Initial source timestamps included corrections
while buffers arrived in a burst; after settling, PTS increments were 20 ms
and the discontinuity count stopped increasing. Attended phrase acceptance is
separate from the Ready indicator. Recorder tests: 8 passed; cognition tests:
20 passed. Ruff and diff checks passed.

## Celeris restart follow-up

The requested Celeris/live-behavior restart completed at saved revision 27.
Behavior is `on`, with provider/gate `celeris`; identity also uses Celeris.
The local llama service was already stopped, with no managed dependencies or
listeners on its ports. The research worker remains GPT-6.1 Sol, low effort,
ultrafast, as selected by the operator.

The first replacement (`20261018T122235Z-managed`) exposed a recurring wake
readiness defect: forward-moving WebRTC timestamps sometimes overlap the
previous buffer's nominal end. MicrophoneIngress treated overlaps over 1 ms
as lost audio and continuously reset the two-second wake window. Replaying
3,584 recorded packets produced 1,147 resets with that rule. Comparing packet
start times instead preserves forward clock corrections while still resetting
on backwards timestamps, gaps over 80 ms, explicit DISCONT, and source changes.
The same replay then produced two resets and a 58.7-second contiguous window.
No audio bytes, wake weights, or detection threshold were changed.

Regression coverage checks bit-preserved PCM, real backwards-time resets,
and wake readiness under overlapping forward timestamps. All 52 focused
audio/wake tests passed; Ruff and diff checks passed. Restart receipt
`96cdc48b-558d-43e2-956f-684a5e73a745` completed into
`20261018T122352Z-managed` with the corrected ingress. The live listener became
Ready, with Loopy asleep and no fault; a spoken wake and live behavior trial
remain operator acceptance checks.
