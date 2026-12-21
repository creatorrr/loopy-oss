# Local body lifecycle and output revocation

Robust runtime update: [robust-runtime.md](robust-runtime.md) now integrates the
real provider and separates conversation/task lifetimes. Wind-down reversal
holds current antenna angles until centering/lift completes. Explicit sleep
after a closed provider fault can wind down a held, enabled body; physical/core
faults disable application motion and require explicit local recovery.
No live clearance or trajectory acceptance is inferred from this update.

2026-09-20: user approved the consumer-integration slice after the three runtime
reviews and requested wake-up/wind-down routines, named states and baselines.
Sleep means head tucked into the front shell and antennas retracted. This
supersedes the earlier literal roof-sleep choreography; the character still
experiences sleep as dreaming. Implementation and tests are offline for now.

## Body, cloud and torque are separate facts

The body states are AWAKE, WAKING, WINDING_DOWN, ASLEEP and HELD. They describe
the local commanded trajectory, **not measured physical arrival**. The cloud
supervisor retains its own OPENING/ENGAGED/CLOSING/FAULT states. A robot can be
tucked while cloud cleanup is still failing; that does not satisfy cloud-closed
sleep. Motor control mode is neither changed nor inferred by either state.

Binding the runtime initially holds the supplied pose, so first wake runs the
lift routine even when the head starts in the shell. The existing `Motion.run()`
remains the sole writer. Body routines override
gaze, expression poses, recorded clips and speech offsets while active. Normal
expression limits remain unchanged. Only named local lifecycle trajectories
may travel outside that envelope; cloud tools cannot supply arbitrary targets.

## Baselines and paths

2026-10-10 update: the user found free antenna travel at the tucked pose, with
the shell obstructing rearward travel as the head turns upright. They requested
unfolding just after departure from the tucked pose. Wake now gives the head a
0.2-second lead, then unfolds the antennas during the remaining lift using a
separate minimum-jerk progress curve. Segment duration still respects every
axis's rate limit, including the shorter antenna window. Antennas finish their
commanded unfold before the home/settle phases release lifecycle ownership.
This changes commanded timing only: motor arrival is not verified by the
lifecycle, and the observed left-antenna overload is not repaired by this change.
The overlapping path needs attended clearance validation. Sleep still holds
current antenna positions during centering, including on a partial-wake reversal.

The slow trial revealed a second issue: a manually moved folded antenna can
start across the single-turn boundary. A left origin near -175 degrees unfolds
toward +10 by increasing, rather than decreasing from its canonical +175 fold.
Wake now rejects right >90 or left <-90 degrees before any lifecycle change;
the host returns `antenna_start_wrong_side` before opening a provider. Ordinary
near-upright origins and partial-wake reversals still work. Correct the fold
using normal sleep from the upright range; never modulo-wrap a commanded path
across the single-turn position limits. This check cannot diagnose horn alignment.

Source: vendored SDK commit `9d364df0d8b6c92fbda7a9252fc378e23d4ab47c`,
`daemon/backend/abstract.py`, INIT/SLEEP_HEAD_POSE and antenna constants.
SDK translations are metres, our rotations are degrees.

- Neutral: zero head/body pose; awake antennas approximately (-10, +10) degrees.
- Once fully awake, release to the existing expression composer's asymmetric
  rest/listening poses. Those remain defined in `reachy_expression.POSES`.
- Sleep: SDK head rotation converted to XYZ Euler, translation
  (-0.021, +0.001, -0.044) m, body centred, antennas (-3.05, +3.05) radians.
- Wind-down: return through neutral, a short still hold, then tuck and fold.
  September27 attended tuning: the head hold includes an antenna transition to
  awake angles. Give that transition at least0.8s (previously0.3s) after the user
  identified its jerk; head centering/tuck and reversal-clearance order stay the
  same. See [the measured command replay](measurements/wind-down-2026-09-27.md).
- Wake: start lifting from the current commanded pose, begin unfolding after
  0.2 seconds, then home and settle at neutral. Reversal starts from the current command, never an
  assumed endpoint. Duplicate requests do not restart the animation.
- Fault/hold: retain the last commanded pose while cleanup is unresolved.
  September27 E00 exception: a classified cloud-only failure (Gemini transport,
  server protocol error or interrupted-generation expiry), with all resources
  confirmed closed and no local fault, transitions to local sleep. The existing
  writer tucks only if still enabled; wake listening re-arms without reopening
  cloud. Unknown/output/cleanup/hardware faults remain held. A revoked sleep tool
  is never replayed. See [the recovery policy](robust-runtime.md).

Minimum-jerk segments have duration scaled to the existing per-axis slew limits.
The writer still applies those limits. Transition completion waits for its
commanded endpoint, not only elapsed time. A disabled writer refuses routines.

Future sleep behavior belongs to a local, opt-in scheduler: an antenna-only
dream offset around the sleep baseline and a quiet local sound cue through the
same speaker. Use the sleep generation to discard a delayed tic/snore after
waking. No automatic dreaming/snoring, sound assets, wake phrase, cloud session,
torque changes or timers are introduced by this slice.

## Consumer integration

Carry a revocable lease with queued PCM and semantic actions. Recheck at final
media admission (including capacity retries) and every motion tick. Scope loss
must cancel the pending player, clear PCM/HQ state/future speech envelopes and
flush SDK playback before a new generation is accepted. The user-approved
2026-09-27 baseline is an 800 ms playback reserve and 500 ms Live VAD silence;
1600 ms remains configurable. Keep the 2.5 s admission cap and 3 s SDK queues.
A local flush cannot recall RTP
packets already delivered to the robot: acoustic interruption latency still
needs a supervised measurement.

Observe supervisor snapshots without draining effects/results. The binding
revokes outputs on interruption/sleep/fault and requests body transitions;
provider adapters remain fake for this slice. Do not infer interruption from a
GPT transcript delta. Conversation/task lifetime separation remains next.

Ordinary nod/look/pose admission preserves ongoing speech motion and compatible
held channels. Only a conflicting semantic channel is replaced. Expiry releases
that channel if its original behavior still owns it, without flushing current
prosody. This incorporates persona-integrate's queued integration note; full
speech-motion blending remains their separate stretch refinement.

## Acceptance

Exercise real audio/motion consumers with fake devices: blocked speaker
capacity, full producer queue, stale/late output, interrupted/reversed body
transitions, deferred sleep cues, disabled motion and provider failure.
Then run the existing offline suite. Physical tuck clearance, antenna travel,
wake/wind-down character and audible flush latency require the user's later
supervised acceptance. Existing stand-down and staged work remain intact.

Recorded offline result: **226 tests passed** (14 existing GI/pkgutil warnings).
The accelerated demo `scripts/simulate_body_runtime.py` (retired 2026-10-11; use
`tools/evaluation/simulate_robust_runtime.py`) exercised real audio
resampling and the motion composer with synthetic media and a fake provider;
it prints each body/cloud state, including tucked sleep and folded-antenna lift.
Ruff passes. No hardware or model session was started by this work.
