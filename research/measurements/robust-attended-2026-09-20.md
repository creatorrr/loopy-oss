# Attended robust runtime — 2026-09-20

## MEDIUM run

Source: main `b427d60`. User explicitly resumed an attended test.
`loopy_app.py --run --mode network --host reachy-mini.local --seconds 360`:
Gemini extended thinking MEDIUM, Laomedeia, camera and local attention enabled.
Audio reserve 1600 ms, queues 3 seconds, scheduling cap 2.5 seconds unchanged.
One camera reader and one Motion.run writer. No raw room recordings/transcripts.

Preflight 18:21:49 SGT: expected hardware ID configure-your-reachy, Rama, ready/no
backend error, app lock free, no managed app, aggregate motor mode enabled.
The initial pose was near upright neutral. Raw per-motor torque/gains were NOT
checked before this run; a later mismatch cannot be dated from this preflight.

App started ASLEEP/HELD around 18:23:40; manual wake accepted 18:24:12.
Observed status ENGAGED/AWAKE, camera/motion/tracking available, no reported
runtime/local/health fault. These are reported/commanded states, not per-motor
holding evidence. Last sampled counters: 2830 frames, 1781 detections.
Two holding utterances logged near the run end. The configured service bound
ended normally; no explicit torque-off, sleep/tuck or gain command was issued.
At 18:29:43 the process had exited, lock was free and no managed app active.
Log said application stopped, torque/power unchanged; the raw torque state was
not known at that moment, so this message is not hardware-state verification.

User feedback to response speed, interruption and character: "much much better
on all fronts. let's do thinking@low though". This does not individually close
play_invite, requested nod or physical sleep/wake acceptance. User then reported
asking for a nod and hearing that a system error occurred. No tool result was
logged in this run, so the spoken error is not yet attributed to a local refusal,
provider failure or hallucinated report. No runtime fault was in the saved log.

## Partial head torque loss discovered after stop

User: "the robot turned off in a state where the motors are limp-ish?"
LOW restart was paused; no new motion/cloud session was started.
At 18:31:43 the daemon still reported enabled/ready/no backend error, correct ID,
lock free and no managed app. The read-only register helper subsequently found:

| IDs | Torque | P gain | Notes |
| --- | --- | --- | --- |
| 10 | 1 | 200 | Body |
| 11, 12 | 0 | 400 | Two head motors disabled |
| 13–16 | 1 | 300 | Other four head motors enabled |
| 17, 18 | Not read | Not read | Different model/control table; model read only |

Head mode 3, I/D zero. Temperatures 32–36 C, supply 7.4–7.5 V; hardware error
byte 1 has the previously documented Reachy supply-voltage interpretation.
The user reports no known changes by them or another session. The timing/cause
is unknown; do not attribute it to parallel work or assert hardware failure.
Raw readings: `/tmp/loopy-after-medium-motors-20260920.jsonl`.
Subsequent full-state head pitch -0.3693 rad (~-21.16 degrees); a single pose
is not proof of tracking or physical holding. No gain/torque recovery attempted.

## Offline follow-up

The real Gemini provider → RuntimeOutputs → Motion nod path queued successfully
and started a beat in a new fake-device regression. Added local body-tool outcome
logging without raw arguments, call IDs, transcripts or secrets, so the next
attended nod has an attributable result. 68 provider/output tests and changed-file
Ruff passed. This does not reproduce or resolve the live spoken system error.

LOW is requested but has not run. Physical holding/recovery is the immediate
prerequisite for another motion session. Sleep/tuck acceptance remains pending.

## Authorized supported recovery and one nod

The user authorized restoring P300 on 11/12, supported holding recovery and one
normal nod, then confirmed support before torque-off and upright/support before
enabling. All six head torque registers were verified zero after one explicit
mode-disabled command. Model1200, mode3 and original expected gains were checked;
only RAM P-gain address84 on IDs11/12 was written from400 to300 and read back.
No limits, offsets, EEPROM, firmware, body or antenna gains changed.

While still supported, the full measured head/antenna/body target was pinned;
then enabled once. All six head motors read torque1 and D/I/P0/0/300. User:
"Holding steadily; hands clear". A14-second read-only hold observation stayed
near pitch-7.63degrees and z-11.3mm (`/tmp/loopy-supported-hold-20260920.jsonl`).

Ran the known-good bounded nod, no media/cloud, one writer:
`/tmp/loopy-recovery-nod-20260920.jsonl`. Measured pitch span11.529degrees
(0.288to11.817),37pose samples, max sampled rotation error5.295degrees.
Normal completion. Post-run raw read at18:39SGT verified all six head motors
still torque1/P300. Lock free, no managed app, correct identity and ready backend.
This establishes recovery and this nod's measurements, not the cause/timing of
the earlier partial torque loss. User visual feedback on the nod is pending.

User subsequently accepted the recovery nod and continued holding: "Yes, nod and
holding look good", then "carry on". LOW run started around18:43SGT with the
same voice/video/attention/audio budgets. Preflight18:42:29SGT plus raw reads:
correct identity, free ownership, all six head torque1/P300. New six-minute bound,
manual wake; log `/tmp/loopy-attended-20260920-low-1843.log`. No transcript capture.

## LOW result and requested-nod refinement

User: "it did nod but too slow and the head was sort of mildly shaking lol?"
Then: "low effort is better btw". LOW is now the default in runtime config and
production CLI; Laomedeia stays. Logs show two "Queued nod." tool outcomes and
two holding utterances. Sampled runtime scope revision advanced0→1; no sampled
runtime/local/health fault. Physical movement was seen; no claim that queue
receipts alone establish arrival. Individual tool magnitudes were not recorded.

Stopped exact owned process413821 with SIGINT around18:45:30SGT. Normal closure,
status socket removed.18:45:45 correct identity/backend ready, lockfree/no app;
raw post-run head torque1/P300 on all11–16. No torque-loss recurrence in this
check. Temperatures32–36C. No raw media/transcripts saved.

Synthetic replay with changing speech sway reproduced extra pitch reversals and
roll oscillation superimposed on a requested nod. This demonstrates the mixing
behavior, not a reconstruction of the user's room/audio. Face corrections
already wait during authored nods. Narrow fix: tool-requested nod1.3seconds
(12degree curve peaks below30deg/s), smoothly duck speech sway over180ms edges,
continue consuming current audio samples and resume sway afterward. Automatic
nod timing and accepted face tracking settings are unchanged. Physical recheck
pending; the original spoken system-error cause remains unproven.

Offline refinement verification:259focused tests,486full tests (14pre-existing
GI/pkgutil warnings), changed-file Ruff and whitespace checks passed. New
regression drives changing speech samples through real Motion, checks the nod's
middle follows a single curve, and verifies speech sway resumes afterward.

Short LOW recheck starts18:50SGT,180second whole-app bound, primary CLI default
LOW now exercised. Same voice, camera, tracking and audio budgets. Preflight
18:49:44 correct identity/ready/free ownership; last raw head readings from
18:45 remain all enabled/P300. Log `/tmp/loopy-attended-20260920-low-nod-1850.log`.

## Improved nod, quiet tremble and local comparison

User accepted the shorter nod: "it is better now yes". They then reported
"tremble is a bit weird and happening even when no speech", clarifying it occurred
only while the app ran. Stopped owned process 432406 with SIGINT at about
18:52:35 SGT; normal closure. Three queued-nod outcomes and four holding phrases
were logged; no sampled runtime fault. Raw post-run readings still showed all
six head motors enabled/P300 (`/tmp/loopy-low-nod-post-motors-20260920.jsonl`).

Read-only stopped-hold sample: 50 observations, roll span 0.004 degrees,
pitch 0.005, yaw 0.008 (`/tmp/loopy-stopped-hold-20260920-1854.jsonl`). This is
measured steadiness of that hold, not proof that hardware cannot tremble under
changing targets.

Two bounded local comparisons used one writer, one camera reader, no cloud or
microphone recording, and unchanged gains/torque. Both retained the same idle
breathing in each phase. The first failed to acquire a face and is inconclusive
(`/tmp/loopy-quiet-compare-20260920.jsonl`). The requested repeat waited for a
stable face before 20 seconds of tracking and 20 seconds of frozen gaze.
It acquired a face and the user confirmed: "Yes, steadier with fixed gaze".

Repeat trace: `/tmp/loopy-quiet-compare-repeat-20260920.jsonl`. Tracking phase had
19 target changes; frozen phase had none. Excluding the first three seconds of
each phase, tracking yaw command/measured spans were 37.662/34.142 degrees;
pitch 20.947/20.577. Frozen yaw command span was zero, measured 0.612 degrees;
pitch command/measured spans were 1.248/1.448 degrees, with breathing still active.
The user was moving during tracking: these are NOT matched stationary-noise
measurements, nor evidence for changing motor gains.

## Exclusive motion and comfort-zone follow-up — offline only

User explicitly changed the composition rule: head motion must be either/or;
breathing or speech bobbing, if ever reintroduced, must take a turn rather than
mix with tracking/nodding. They then went AFK and authorized continued offline
work. This supersedes the earlier speech-sway duck-and-resume refinement above.

Implemented locally without a general director or additional writer:

- Tracking holds its accepted target within a 4-degree comfort zone. Small drift
  must persist across fresh frame timestamps for 150 ms; corrections leave a
  2-degree margin. At least 10-degree drift bypasses the extra dwell. Reused
  camera frames cannot mature the timer. This changes tolerance, not the lens FOV.
- One selected head/body path per tick. A gesture starts from a frozen commanded
  origin; mood, listening, speech and face updates cannot distort its path.
  Poses and looks own their transitions. A new conflicting nod/look request replaces
  the old path; it does not resume a suspended bit later. Independent antenna
  cues and scoped audio/task cancellation remain.
- Continuous head breathing and automatic speech onset/end bobs are removed.
  Primary app and Motion/Expression defaults disable speech sway. The retained
  opt-in primitive can only own an otherwise available head with tracking off;
  it cannot layer onto another movement. Audible samples still advance for
  discrete boundary cues, without a new delay line or replayed audio accents.
- Tracking waits through authored motion and for a post-settle camera frame.
  Recorded movement also owns the head until handoff; no camera overwrite of
  its head coordinates. Existing clamps/slew limits and the 1.3-second requested
  nod remain. The attention follower remains 18 deg/s, 60 deg/s², with 4 Hz
  correction admission, 15 Hz detection, 0.45 s freshness and accepted framing.

Final offline validation at about 19:21 SGT: 506 tests passed, 14 pre-existing
GI/pkgutil deprecation warnings. Changed-file Ruff and whitespace checks passed.
The default CLI preview reports no robot connection or cloud session. Synthetic
runtime rehearsal passed all six scenarios, with one fake motor writer and
cloud closure. Tests include changing camera/mood/speech during a full nod,
quiet-head stillness, fresh-frame resumption, new-command replacement, bounded
startup/clip handoffs, task-scoped cancellation and body lifecycle exclusivity.
Older assertions expecting simultaneous look/nod were replaced with antenna/nod
channel-isolation cases; startup tests now check bounds through the full authored
transition before tracking. No physical acceptance is claimed for these edits.

Shared-tree validation includes another session's sound/prompt/audio changes
which arrived after our last live app had loaded. Those files were preserved,
not edited here, and must not inherit that earlier live acceptance.

Final hardware observation was read-only at 19:06:59 SGT: expected identity,
ready backend without errors, no managed app, lock free; all head IDs 11–16
read torque 1, D/I/P 0/0/300. Raw file:
`/tmp/loopy-quiet-repeat-post-motors-20260920.jsonl`. No later hardware or model
session was started. Power remains on with enabled motors holding the head.
The owned idle managed terminal was closed. User is AFK: next physical check
waits for their return and should compare quiet tracking, a nod, and resumption.
Changes remain uncommitted; no push.

## Muse review fixes — offline, 20:26 SGT

The user requested fixes after the independently audited Muse review. Center
now uses one neutral head/body target and stays there; antenna cues remain
independent. The writer brakes a replaced/cancelled head path before starting
the next path, with one latest pending request and no suspended-bit replay.
Pending requests recheck expiry and effect ownership; interruption/sleep/fault
cannot let them start later. Revoking an old base lease preserves a newer nod.
Short poses retain their target until the final speed-limited command reaches
it. Special absolute poses ease in from the commanded origin. Requested nods
and looks preempt recorded takes instead of spending their timer invisibly.

Same-case numerical replays now show tracking → nod at 18 → 16.8 deg/s per
20 ms tick, and mid-nod cancellation at +22.156 → +20.956 deg/s; both brake at
60 deg/s² in these scenarios. Recorded-take interruption produces a
11.993-degree nod span; center ends at zero yaw/body/roll. These are commanded
paths, not observed hardware. Clamps/fault holding remain authoritative, and
this is not a universal acceleration guarantee. No control rate, gain, audio
budget or accepted gaze-framing change was made.

Final working-tree validation: **533 passed**, 14 existing GI/pkgutil warnings;
changed-file Ruff, whitespace check, offline preview and all six synthetic
runtime scenarios pass. The tests include real RecordedMove preemption, full
nod timing after braking, interruption inside compose, selective lease expiry,
sleep/fault precedence, exact comfort boundaries and optional-sway isolation.
Concurrent sound work is included in the suite but was not edited by this session.

Review and exact before/after evidence (retired; in git history at 139f75a).
Final source hashes and commands (retired; in git history at 139f75a).
No hardware/cloud conversation started; last physical observation remains
19:06:59 SGT above. User directed completion before handing ownership to
main-builder. The next attended check is quiet tracking, nod, interruption and
tracking resumption; recorded playback and physical lifecycle acceptance remain
separate. See final handoff (retired; in git history at 139f75a).
