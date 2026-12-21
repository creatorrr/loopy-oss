# Motion, voice and lifecycle integration

## Keep diagnosis modular, then test the whole app

A failed WebRTC sender startup should not block an authorized motion-only
comparison. Use one network SDK with `media_backend="no_media"`, the actual
motion composer and read-only telemetry. Do not instantiate a second controller
alongside a running app. For audio-only testing, preserve motor policy: the SDK
constructor normally sends automatic-body-yaw configuration even without a
motion loop. This repo's voice-only subclass suppresses that constructor action.

Motion-only testing deliberately bypasses media and Live initialization. It
does not validate those paths. Rejoin them only after checking each, and obtain
the user's listening plus movement verdict. In this session they separately
confirmed named expressions and then “Speech and motion both look good.”

## Startup traps that passed isolated tests

- **Controller not attached yet:** the retired GPT-era runner authenticated/started Live before
  connecting the robot and assigning `live.motion`. A new `start()` prompt
  accessed `self.motion.enabled`, causing AttributeError. Pass planned motion
  and tracking capabilities explicitly to `start()`; retain fallback to an
  attached controller for other callers. Test startup with `motion=None`, not
  only fixtures that already construct Motion.
- **First gesture hidden:** the controller forces neutral during its startup
  settle. Starting a short expression at time0 can consume it while output is
  overridden. Wait for `settle_until` before the demo's first gesture.
- **Idle HTTP connection:** media startup can outlast the daemon HTTP
  keep-alive timeout. A reusable connection then fails its next GET although
  the robot is healthy. The symptom was reproduced after a six-second idle:
  RemoteDisconnected on reuse, success after fresh connection. Reset the health
  connection at this known startup boundary. Preserve reuse during normal
  polling and immediate failure for actual motion-runtime health errors; do
  not hide outages behind broad retries or open one new socket per poll.
- **Cleanup can idle too:** SDK teardown plus register checks left a diagnostic
  HTTP connection stale. Its motion completed, then final health failed. Open
  a fresh connection for final checks and report the phase of failure accurately.
  Never rerun a completed motion merely because its final status read failed.

Regression tests, real command delivery, user-observed motion, audible continuity
and sustained operation are separate evidence. A new code integration can fail
before any motion despite a passing test suite. A physical short-run pass can
coexist with a later long-run failure. Timestamp both.

## Audio contracts to preserve

- User chose1600ms reserve for smoother speech; default400ms remains a separate
  preference. Both downstream queues retain3s; scheduled-ahead cap is2.5s.
  Shrinking queues below the accepted horizon can discard samples before due.
- `BufferedPlayback.push()` returns lead **seconds**, not a Gst timestamp
  origin. Expression playback timestamps use `monotonic + lead` only after the
  HQ resampler emits real samples. Input chunks can yield zero output.
- GStreamer owns sample timing. Do not add a Python sample pacer, percentage
  speed compensation, or compare absolute Gst and monotonic clock origins.
- Zero local drops, steady RTP and mixer activity do not establish sound in
  the room. Use the acoustic-loop skill or the user's listening verdict.
- A missing streamed tone and a missing identical daemon tone are inconclusive
  microphone evidence, not a WebRTC diagnosis. Distinct spoken introductions
  help a human compare direct and streamed paths.

**Open issue after the accepted conversation:** the app stopped at18:54:31 on
“Speaker backlog exceeds the2.5-second scheduling budget.” It had136.6seconds
of mic input,132.9seconds of model output, zero counted drops/rebuffers/SDK
overruns, and observed maximum admitted lead2476.1ms. Thus the same guard that
prevents silent queue starvation can still terminate a good-sounding session.
The precise rejected lead/duration and arrival pattern were not captured.
Do not mark this fixed or simply raise the cap beyond retained queue capacity.

Next investigation, when work resumes: reproduce burst/catch-up at1600ms reserve,
capture attempted admission lead/duration without room PCM, and consider bounded
backpressure that preserves every speech sample. Account for the existing500ms
outgoing handoff, HQ resampler output granularity and continuous silence/refills.
Do not mutate timing/counters repeatedly while retrying one unadmitted chunk;
do not silently drop speech or create an unbounded latency queue. This is a
proposal, not an implemented solution. Stand-down prohibits live retries.

Optional emotion-classifier calls also timed out intermittently; procedural
fallback continued. The updated four-minute persona anchor acknowledgment and
recorded moves were not validated in the final run. A short general acceptance
does not establish the specific play invitation, interruption or reminder cases.

## Stand-down and handoff

“Stand down” here means stop the owned application, finalize Live, end capture/
playback and the target writer, then verify the lock is free and no managed app
is active. Check the actual result even if a prior failure already ended it.
Do not silently equate app exit with torque off, sleep or power-off. SDK context
exit closes media/client; it does not disable motors. An upright robot may
remain powered and holding. Turning that torque off can drop the head.

Keep one current state in `agents.local.md`; move detailed chronology into
dated research notes. Distinguish last successful behavior, later failure,
current app/motor state, consumed one-off approvals, and remaining work. Preserve
the shared index and other agents' edits; deliberately choose files for commits.
Do not push or launch a test because a handoff gives an example command.

For this user's current session, Agent Manager is prohibited. Local reservations
must not become a reason to violate that prohibition. Fresh explicit user
instructions supersede stale requirements in old handoffs.
