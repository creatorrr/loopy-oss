# Queued nod: reversal clearance and repeated receipts

The operator's 18:47 IST run sent one Gemini `queue_moves` call containing
vertical deltas `[10, -20, 20, -10]`. Recording:
`~/loopy-data/sessions/20261018T131515Z-managed/`; call
`call_1054502_fc_0_0` at monotonic 262181.183323213. The provider accepted the
array schema and received the requested and scaled arrays in its tool result.

The planner accepted scale 0.771728515625 (7.7173-degree extrema, 4.2017 s).
The writer completed two legs, then cancelled during leg three and held about
7.5 degrees upward from the initial view. Commanded starting pose was roll
0.306839, pitch -7.506898, yaw 5.969893, body 0 degrees; translations zero.
The recorded correction is a commanded-path result, not a measured contact
event. No runtime, health or motion fault was reported in the subsequent
read-only status check.

## Reproduction and correction

Replaying the preceding target history into the refined servo model and
running the real `Motion.step` reproduced the same scale and third-leg stop
without robot I/O or the behavior model. The old planner queried every
candidate against the starting servo history. Pitch reversals re-seat the
modeled yaw envelope, so later-leg clearance can be smaller even when a
waypoint was clear on the first visit.

The planner now rehearses each complete candidate on a private copy of the
servo history, advancing it at 20 ms intervals, checking both transient and
goal clearance and the delayed torso position. It retains the final writer
checks and whole-tail cancellation. Candidate construction still prefers
the smallest torso movement; no clearance table or threshold changed.

The corrected offline replay accepted scale 0.766357421875 (7.6636-degree
extrema, 4.1558 s), visited all four waypoints and returned both head and torso
to their original commanded pose without a correction. One-shot planning
was about 0.6 s; an eight-step travel-limited example was about 2.5 s on this
host under concurrent tests. These are indicative timings, not benchmarks.

## Behavior and display

The user's transcript includes an early automatic nod, before Gemini's
deliberate call. Later nod proposals were rejected by policy; they were not
extra Gemini calls and did not cause the third-leg stop reproduced above.
The behavior controller now consumes obsolete head-reaction opportunities
while a deliberate view is held, avoiding repeated rejected proposals and
delayed replay after release. Antenna-only opportunities remain eligible
for their usual admission checks. This does not predict or suppress an
automatic reaction before a deliberate call arrives.

Pi previously displayed both the truncated policy receipt and the full body
tool result. Policy receipts now carry their action, allowing the display to
show just the full body result while retaining policy telemetry.

Focused verification initially passed 172 Python checks and 12 Pi feed
checks. The reproduced path completes at 10, 20, 33 and 40 ms writer intervals;
planning leaves the live servo history untouched. Actual movement after this
correction still requires an attended trial.

The broader run passed 304 provider/output/refined-model/handoff/behavior
checks. Final torso interpolation and threaded planning were checked in a
26-test path run; the exact recorded-history replay still completes all four
steps with no correction. TypeScript build, Ruff and whitespace checks passed.
These test runs overlap and do not represent independent trial counts.

Restart `531e341e-dd34-4822-ba78-eb9aca8a4382` loaded the fix at saved revision
28, asleep, no runtime/health/motion fault. New recording:
`~/loopy-data/sessions/20261018T132328Z-managed/`. No physical test was run by
the agent; an existing Pi window needs `/reload` for its display change.

## Requested 25% faster transitions

Deliberate `move_view` and `queue_moves` transitions now use a 1.25x pace
(20% less time), while retaining hard axis slew caps, independent braking and
the full chronological clearance rehearsal. The recorded nod replay completes
all four legs and returns to origin in 3.3209 s of planned motion, compared
with 4.1558 s previously. The accepted extremum is 7.6465 degrees, versus
7.6636 previously; the refined model accounts for the changed motion speed.

The 219-check motion/output run had 218 passes and one timing-dependent test
assertion: its fixed 30-degree cancellation endpoint assumed the old speed.
That test now checks stopping distance against the unchanged brake limit and
verifies the original 40-degree destination is never resumed. The final
54-check embodiment run passed, including the corrected cancellation check.
Sampled transition velocities remained within every writer slew cap. This is
offline verification; the faster physical motion still needs observation.

The first faster-profile restart (`fd2dab32-b2c1-43d1-ad70-ffe9e59779eb`)
failed because `configure_receive_audio` could not find the microphone Opus
decoder. The confirmed failure was followed by one app-start retry,
`6d533241-8cfa-4d11-876e-b440242a3e1b`, which completed asleep at revision 28
with no reported runtime/health/motion fault. Recording:
`~/loopy-data/sessions/20261018T132828Z-managed/`. No live motion test was run.

## Subsequent user report: body unavailable

The user reported both Gemini's "stuck/body unavailable" statement and a
visible stop. In the same recording, SDK heartbeat losses occurred at Unix
1792330173.1187913 and 1792330260.6910646. Both had an open WebSocket and a live
receiver thread; microphone ages were 0.038 and 0.009 s. The SDK's one-second
state-message heartbeat marks the client unavailable and prevents writes.
The first recovery completed after 3.81 s, verified from measured pose.

Gemini's `call_3822832_fc_0_0` requested two vertical steps `[-12, +12]` at
monotonic 262926.945659096, during the first recovery. It received
`Body unavailable. Nothing queued.` immediately; the faster trajectory never
started. The later `call_3824472_fc_0_0` left turn was accepted. Measured yaw
then changed from about 40.9 to 56.8 degrees, confirming actual head movement
after recovery, although not full commanded-angle accuracy or nod acceptance.

Both heartbeat losses overlap two-second robot `/api/state/full` HTTP
timeouts and nearby one-second-latency reads; local app status remained
responsive in milliseconds. This supports a robot network/TCP-path stall over
a planner or app-event-loop freeze. As with the earlier network-blip report,
these recordings alone cannot separate robot Wi-Fi loss from Windows/WSL
network-path stalls. No heartbeat tolerance, recovery limit, torque, target,
or live setting was changed. Latest read-only status: engaged, connected,
no active runtime/health/motion fault, two automatic recoveries used.
