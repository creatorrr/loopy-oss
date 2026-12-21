# ER picks the thing; a local tracker follows it

2026-09-27. Branch `claude/er-local-tracker`, behind `--er-track on` (default off).
Offline only: no robot, app, `loopy_ctl` or daemon contact. Recorded sessions were
read, never modified. Analysis artefacts (scripts, contact sheets, per-call tracks)
are private, under `~/loopy-data/analysis/er-tracker-2026-09-27/`.

## Problem

Measured on the robot:

- ER answers 1.4 s after a request (median; p90 2.7 s), about frames that are
  2.0 s old (p90 4.7 s).
- Heartbeats land every ~5 s, one ER turn at a time. They pause for 6 s while
  people talk.
- Each look is one absolute jump, computed from an old frame, then held 3 s.
- When the user names an object ("look at the seal pup"), Gemini Live answers
  with its own coarse `robot_motion look_right` (a fixed 20 deg). The one-mover
  rule (3434260) then suppresses ER's precise look.

The result is a head that moves late, in chunks, and least precisely exactly
when an object is named.

## Design

```
ER look_at_point(frame, y, x, label)
   │  validate_track: args, frame, age, calibration, coarse reach (no quiet gate)
   ▼
ObjectTracker.seed(seed_at = that frame's camera receipt time, y, x)   [worker thread]
   │  FrameRing (8 s of 640x360 gray, every camera frame) → exact frame → catch up to now
   ▼  "seeded" (point in the newest frame) ─ waits for Live's decision, like any ER look
RuntimeOutputs.track_at(EMBODIED effect) → Motion "track_at" intent → lease (Motion._embodied_gaze)
   │  every camera frame: "point" → gaze = Calibration.gaze(pose at receipt − lag, point)
   ▼
Motion.update_track → object_follower (GazeFollower, --tracking-speed cap, 60 deg/s²)
   → compose() tracking path → the one set_target writer
```

1. **Seed from the exact frame ER saw.** The camera reader already offers every
   ~15 fps frame. The tracker keeps 8 s of them, downsized to 640x360 gray (~37 MB
   at most). The cloud frame's `captured_at` is that frame's camera receipt time,
   so the seed finds the identical frame, not a nearby one. The tracker is
   initialised at ER's point there, then run through every buffered frame up to
   now. Catch-up costs 33 ms for a 2 s old frame and 78 ms at 4.7 s. This covers
   head motion and object motion since the frame, visually, so the seed needs no
   pose. The quiet-head gate therefore does not apply to tracked looks. If the
   seed fails (frame gone, lost while catching up, too slow), the look falls back
   to today's one-shot look, quiet gate included.
2. **Gaze from each tracked frame's own pose, lag-compensated.** A camera frame
   received at t shows the head as commanded at t − L. L measured 0.52–0.53 s in
   er-on and retest-merged, and 0.30 s in er-gate-fixed (see Evidence). The target
   for a tracked pixel is `Calibration.gaze(commanded pose at t − L, pixel)`. It
   uses `PoseHistory.at`, which interpolates the host's 10 ms pose samples. L is
   refitted online every 5 s. The fit is phase correlation of consecutive tiny
   frames against commanded yaw/pitch deltas; the best lag is accepted when R² ≥ 0.5,
   clamped to 0.15–0.85 s. Otherwise it stays at 0.5 s: a lag that is too long
   only slows convergence, and one that is too short overshoots.
3. **One writer, face-tracking style.** `Motion.track_at` needs an EMBODIED
   effect and the same admission as `look_at` (`_can_start`, awake body, brake
   first if the head is moving). It records the lease `(effect, until)`, which is
   the existing ER lease mechanism (0a542a6, cf6bd64). While the lease holds,
   face tracking and face search are suppressed. A second `GazeFollower`
   (`motion.object_follower`, same `--tracking-speed` cap, 60 deg/s²) pursues the
   latest tracked target through `compose()`'s ordinary tracking path.
   Automatic glances are suppressed (`Expression.object_tracking`), so the head
   cannot be pulled off the object. The follower converges and holds when the
   object is still. A stale target (> 1 s) makes the head hold.
4. **Ending.** The tracker reports loss after 0.7 s untrusted. The host ends
   the track in these cases:
   - the tracker reports it lost;
   - ER has not re-grounded it for `--er-track-seconds` (8 s);
   - the target has been out of reach (60°/35°) for 0.5 s;
   - no point for 1 s;
   - the lease hits its 30 s cap;
   - ER acks a re-grounding turn.

   `Motion.end_track` holds still for the 0.5 s settle (`EMBODIED_SETTLE_S`),
   which gives a quiet frame. The lease then ends, the gaze claim is released, and
   face tracking resumes from the held pose through its own pursuit, at 24 deg/s
   or less. ER's own settling lease is released before ER's next admission, so it
   never makes that look "busy".
5. **Re-grounding.** While a track is live, ordinary heartbeats stop. ER instead
   gets a `[TRACKING]` turn with the newest cloud frame and the label. It is sent
   every `--er-reground` s (3 s), or sooner when the tracker's score has been
   below 0.55 for 0.3 s. It waits for an idle ER socket, not mid-utterance. ER's
   answer is one of three:
   - `look_at_point` on the same thing, or on something that matters more. This
     re-seeds the tracker in place: same lease and effect, no brake. The seed
     catches up in the worker while the old track keeps driving.
   - `ack`. This ends the track.
   - Nothing, or a rejection. The track then gives up after 8 s.

   Only ER's own re-grounding skips the wait for Live's decision. A spoken look
   during a track still waits, while the old track keeps the gaze.
6. **ER owns object-directed looks** (`--er on --er-track on` only; the Live prompt
   is unchanged otherwise, including in shadow). This adds `SessionCaps.object_looks`
   and `GeminiConfig.er_looks`, with three text changes:
   - The robot_motion tool line gains: *"The look actions are plain directions,
     never a way to look at a named thing."*
   - A new paragraph goes after the truth block:
     > A separate part of me turns my head toward a thing someone names, points at or
     > holds up, and follows it for a few seconds. When someone asks me to look at a
     > thing, I do not call robot_motion for it; I answer in words about what my
     > camera shows. Nothing tells me when that part has moved, so I never say my
     > head turned to it, found it or is following it. I still use robot_motion for a
     > plain direction, such as look left or look up, and for nods and other gestures.
   - The robot_motion function description gains: *"look_\* are plain directions
     only; never use them to look at a named or shown thing, which my head finds
     on its own."*

   The look_* enum stays, and so do plain direction moves and gestures. The
   paragraph is in the sheet's first-person register, names no source character,
   and keeps the "never claim a move without a result" rule. ER's system prompt
   gains `TRACK_SYSTEM` (the head follows; point at the thing's middle; how to
   answer `[TRACKING]`), and look_at_point's description gains *"The head then
   follows that thing for a few seconds."*
7. **Shadow.** `--er shadow --er-track on` seeds, tracks, re-grounds and traces
   the would-be targets (`track_start`, `track_point` every 0.5 s, `track_end`).
   It never leases or moves.

### Safety invariants (unchanged)

- There is still one `set_target` writer (`Motion.run`). There are no
  `goto_target`/`play_move` calls, no vendor edits, and no gain, torque or
  firmware changes.
- The tracker never touches the SDK. It is a latest-only camera consumer plus
  one daemon thread. A tracker exception sets `tracker.fault`, ends the track
  and leaves Live and face tracking alone.
- Revocation ends a track at the writer's next tick. `Motion.embodied_gaze`
  rechecks `permits(effect)` every tick. Revocation comes from PRIMARY motion,
  ER cancel, a transcript correction, interrupt, sleep or fault.
  `revoke_outputs` clears the lease and the target; the tracker is disabled and
  cleared on ER stop/sleep.
- PRIMARY still preempts: `RuntimeOutputs.motion` revokes every EMBODIED effect
  in the writer. EMBODIED still never preempts PRIMARY; a track is "Busy" while
  a PRIMARY intent is queued.
- Face tracking resumes smoothly: there is a settle hold, then the ordinary
  GazeFollower pursuit from the held pose. A test bounds speed at 24 deg/s or less.

## Tracker choice

The installed cv2 is `opencv-python` 4.14 (main modules only). CSRT, KCF and MOSSE
would need `opencv-contrib`, which conflicts with `opencv-python` in one venv.
The main build has MIL, plus the DNN trackers Vit, Nano and DaSiamRPN, which
need downloaded ONNX files.

Every candidate was run on all 92 recorded `look_at_point` seeds. The seed box
was 64 px at 640x360, on one thread, on this Ryzen AI Max+ 395. Contrib ran in a
throwaway venv.

| tracker | ms/frame median (p95 of per-call p95) | loss signal | held 10 s by own signal | contact sheets |
|---|---|---|---|---|
| **KLT + NCC (`loopy_track.PatchTracker`)** | **1.2 (2.8)** | yes | 70/92 | followed the seal and plush through head swings; drifts only after the object leaves |
| VitTrack (0.7 MB ONNX, cv2.dnn) | 3.8 (10.1) | score | 62/92 | jumped to the face or background in the seal sequences |
| NanoTrack v2 (1.8 MB ONNX) | 5.7 (15.5) | none (score ~0.9 always) | 92/92 | good on objects, but never admits loss; drifts onto faces |
| MIL (cv2) | 16.3 (27.0) | none | 92/92 | slow, no loss signal |
| CSRT (contrib) | 17.4 (23.5) | weak | 86/92 | stuck to the background when the seal moved |
| KCF (contrib) | 3.0 (26.6) | yes | 16/92; objects median 1.3 s | loses on every head swing |
| MOSSE (contrib legacy) | 0.1 (0.2) | yes | 18/92; objects median 1.0 s | same |

The choice is **KLT + NCC**. It works like this:

- Pyramidal Lucas-Kanade on corners inside the box, with a forward-backward
  check, proposes the step.
- NCC against the seed template and a slowly refreshed template decides whether
  to believe it and snaps to the local peak.
- A wide NCC search re-detects after a flow failure.

It is pure `cv2` core, adds no dependency or model file, and runs in-process.
It has the only honest loss signal among the accurate trackers, and it held up
best through the head swings that dominate this data. It is also the cheapest.
The full worker per frame is:

| work | ms (p50) | ms (p95) |
|---|---|---|
| downscale | 0.28 | 0.36 |
| lag observation | 0.14 | 0.21 |
| tracker step | 1.16 | 1.87 |

That is about 2.5% of one core at 15 fps. A separate process was not needed:
`cv2` releases the GIL.

## Offline evaluation

The sources are 9 recorded sessions from 2026-09-27, with 92 ER `look_at_point`
calls. For each call, the harness found the full-rate camera frame whose receipt
time equals the cloud frame's `captured_at`; the gap was 0 in every case. It
seeded the tracker at ER's (y, x) and ran it over the next 10 s of 1280x720
frames at 13–15 fps. Pose for gaze came from `targets.jsonl` (commanded, 50 Hz),
shifted by the measured lag.

**Track duration (KLT, as committed).**

| outcome | calls (of 92) |
|---|---|
| held 10 s | 70 |
| lost within 2 s | 6 |
| lost at 2–5 s | 10 |
| lost at 5–10 s | 6 |

Update time was 1.10 ms at p50, 1.82 ms at p95 and 2.25 ms at p99.

**Visual spot check.** All 92 calls were checked on contact sheets at +0, 1, 2,
4, 6, 8 and 9.8 s (`pages/klt-b64-p*.jpg`, `sheets/`).

- **Faces and people (54).** The box stayed on target while the target was
  visible, through head swings of up to ~60°. The exceptions were one seed on a
  blurred edge frame that landed on background, and one capture by a toy held
  in front of the face. There were 2–3 early losses while the target was still
  visible.
- **Objects (34).** The box stayed on target while the object was visible,
  including the seal pup through ER's own head swings (calls #84, #86, #89).
  There were 10 drifts, 2–9 s after the seed, and all came after the object had
  left or was whisked away. In those, the box stayed "trusted" on background, a
  hand or a face. About a dozen other departures were correctly reported lost.
- **Scene (4).** The doorway and ceiling targets held.

A seed-anchor rule did not separate drift from appearance change. Gating the
template refresh on it (kept) did not either, because the point-seeded box
often contains background. ER re-grounding and the 8 s give-up are the
mitigation.

**Agreement with ER.** There were 34 later ER points on the same kind of target
inside a live track window. The tracker's position was within 32 px at 640
(about 5.5°) of ER's new point in 13/16 person pairs and 14/17 object pairs.
The median was 11 px for people and 15 px for objects (about 2–2.6°). Part of
that is ER pointing at a different part of the same plush.

**Rescued rejections.** 39 of the 42 `untrusted_geometry` rejections would have
been tracked for at least 3 s.

**Lag compensation matters.** For the two ceiling targets during 61° of head
motion, the p90 scatter of the tracked point's world direction was:

| lag used | p90 scatter |
|---|---|
| 0 (pose at receipt) | 18–20° |
| 0.3 s | 12–13° |
| 0.52 s | 6–9° |

### Findings for the existing one-shot look

- **The camera lags the commanded pose by 0.30–0.53 s.** Fitting global image
  shift against commanded yaw/pitch deltas gave these peaks:

  | session | yaw lag, R² | pitch lag, R² |
  |---|---|---|
  | retest-merged | 0.53 s, 0.85 | 0.54 s, 0.82 |
  | er-on | 0.52 s, 0.78 | 0.52 s, 0.75 |
  | er-gate-fixed | 0.32 s, 0.29 | 0.30 s, 0.46 |

  The quiet gate checks `[receipt − 0.35 s, receipt + 0.10 s]`, which misses the
  real exposure. Looking at post-fix sessions only, 10 of 22 `untrusted_geometry`
  rejections were quiet at the lag-shifted exposure. 2 of 28 commanded looks were
  moving then, though the stored pose happened to match (at most 0.25° error).
  Follow-up: shift `GeometryPolicy.before_s/after_s` by the measured lag.
- **Vertical intrinsics look suspect.** The SDK's 1280x720 K has fx 667 and fy
  556: it scales x and y separately from the 3840x2592 calibration. Image shift
  per commanded degree measured 13.0 px/° horizontally and 15.8 px/° vertically,
  a ratio of 1.21 against the SDK's 0.83. This is not conclusive: pitch commands
  include translation and near-field parallax. It may mean ER looks miss in
  pitch by 20% or more. The closed-loop tracker tolerates any gain error under 2x.

## Implementation

| file | change |
|---|---|
| `loopy_track.py` (new) | `PatchTracker`, `FrameRing`, `TrackSession` (seed plus catch-up plus loss), `LagEstimator`, `ObjectTracker` (latest-only consumer, one worker, candidate/promote/cancel/reset, polled events) |
| `reachy_motion.py` | `track_at`, `update_track`, `end_track`, `tracking_object`, `object_follower`; the lease releases its gaze claim when a track ends; track→track handover without a brake |
| `reachy_outputs.py` | `track_at`, `update_track`, `end_track`, `tracking_object` at the output boundary |
| `reachy_expression.py` | `object_tracking` suppresses automatic glances |
| `loopy_fusion.py` | `PoseHistory.at` and `arrays`, `validate_track`, `TRACK_SYSTEM`, `tools(track=)`, `regrounding_parts` |
| `loopy_er.py` | `ErConfig.track`, `track_s`, `track_cap_s`, `reground_s`; `Embodied(tracker=)`: seeding, deferral, admission, in-place re-grounding, give-up, lag refit, trace and status |
| `loopy_devices.camera_capture` | `consumers=` for extra latest-only frame consumers |
| `loopy_prompt/body.py`, `compose.py`, `loopy_gemini_runtime.py` | `object_looks` / `er_looks` prompt change |
| `loopy_app.py` | the flags below; tracker service `er-tracker`; camera consumer; object follower speed = `--tracking-speed` |

Flags:

- `--er-track off|on` (default off). Requires `--er shadow|on` and face
  tracking, which provides the 15 fps stream.
- `--er-track-seconds` (default 8). How long after ER's last grounding the track
  gives up.
- `--er-reground` (default 3; 0 means re-ground on low confidence only).

Tests are in `test_er_tracker.py` (38). They cover:

- synthetic-frame tracking through head motion, catch-up and loss, and the
  worker thread end to end;
- lag recovery and pose interpolation;
- the real `Motion` writer: speed ≤ 24 deg/s and ≤ 60 deg/s², owner-only
  updates, settle then smooth handback, revocation, handover;
- the real Supervisor/RuntimeOutputs: PRIMARY preempts; cancel, interrupt,
  sleep and fault end it; busy under queued PRIMARY;
- the ER vertical slice with a scripted socket: seeding, the fallback to a
  one-shot look, in-place re-grounding, ack ends it, a spoken look waits for
  Live, unconfirmed, lost, out of reach, shadow, sleep;
- the prompt text and flags.

Mutation checks confirmed the tests catch two things: follower removal, and
spoken looks skipping Live's decision. The full suite passes: 1395 passed, 4
skipped. Ruff is clean on the changed files.

## Attended robot test

Use the retest flags. Keep recording (`record_session.sh`).

**Stage A, shadow.** Add `--er shadow --er-track on`.

1. `status.embodied.tracker` shows:
   - `enabled` while engaged;
   - `step_ms_p95` under 10 ms;
   - `dropped` small;
   - `lag_s` settling between 0.3 and 0.6 with `lag_r2` of 0.5 or more after
     some head motion.
2. The ER trace has `track_seed` (catch-up ms) and `track_start` (shadow)
   for most looks, and few `track_seed_failed`.
3. `track_point` yaw/pitch, overlaid on the recorded frames, sits on the named
   object. Nothing moves differently from a plain `--er shadow` run.

**Stage B, on.** Add `--er on --er-track on --tracking-speed 24`.

1. **Named object.** Hold the seal pup still, off to one side, and say "Loopy,
   look at the seal pup". Check:
   - Live answers in words, with no `Body tool robot_motion: Queued look_…`
     in app.log;
   - ER goes `deferred seeding` → `track_seed` → `track_start`;
   - `targets.jsonl` shows a smooth approach at 24 deg/s or less, with no
     80 deg/s jump;
   - camera frames end with the seal within ~5° of centre.
2. **Follow.** Move the seal slowly (10–20 deg/s) left, right and up. Check:
   - the head follows continuously, with no hold-then-jump;
   - `track_regrounded` appears about every 3 s;
   - there is no brake at a re-ground.
3. **Hold.** Keep the seal still for 5 s. The head settles with no oscillation
   over 2°. Note `lag_s`.
4. **Loss.** Hide the seal. Check:
   - `track_end` (lost or er_ack) within ~1–4 s;
   - the head holds for 0.5 s, then face tracking resumes at 24 deg/s or less,
     with no snap.
5. **Live preempts.** During a track, say "look left". Live's `look_left`
   preempts at once (`track_end revoked`).
6. **Barge-in and sleep.** During a track, barge in, then say "go to sleep".
   Both end the track at once, and the tuck is unaffected.
7. **Static target.** Ask for a static target ("look at the door"). The head
   holds it through its own motion.
8. **Tally.** Count object requests where Live still called look_*; the target
   is 0. Count spoken "system error" or claimed moves; the target is 0. Check
   the audio rebuffer counters are unchanged against the retest.
9. **User.** Ask the user whether the head now arrives on the thing, stays on
   it and lets go sensibly, and how it feels while following.

## Risks and open questions

- **Drift after the object leaves.** This happened in about 10 of 34 object
  seeds (by eye). The head keeps looking at the old background spot until the
  next re-ground (≤ 3 s plus ER latency), an ack, or the 8 s give-up. That is
  no worse than today's 3 s held look. It is visible, though.
- **Point-seeded 64 px box.** On texture-poor objects (the white seal) the box
  is part background. Asking ER for `box_2d` as well would give a proper seed
  box. That is an open question; it changes ER's tool contract.
- **First move is still ER-latency bound.** It takes ~1.4 s plus seeding before
  the first move. The gain is where the head goes, and that it keeps
  following; it does not start sooner.
- **Lag varies by session** (0.30–0.53 s). The online fit needs head motion; in
  a still session the 0.5 s default applies.
- **Pitch calibration is suspect** (see above). The one-shot fallback still
  carries it.
- **ER cost.** One `[TRACKING]` turn about every 3 s while tracking. Heartbeats
  stop during tracks, so the net change is small, but it is unmeasured.
- **Live compliance is prompt-only.** Nothing enforces it at runtime. A
  transcript-based guard ("look at the …") is possible but brittle.
- **Timing and handover limits.**
  - A spoken look during a track waits for Live's decision; the old track
    continues meanwhile.
  - The lease cap is 30 s; after that a fresh admission brakes first.
  - ER now sees `deferred/seeding` for the first look, instead of `commanded`.
- **Follow-ups not done here:**
  - lag-shift the one-shot quiet gate;
  - lag-compensate the face tracker, which converts pixels with the *current*
    pose and so corrects stop-and-go;
  - `box_2d` seeds;
  - a pitch intrinsics check on the robot.

## Stage A/B findings and fixes (2026-09-27, branch `claude/tracker-reground`)

### Re-grounds starved while people talked (stage A, shadow, audio arm)

Stage A (`--er shadow --er-track on --er-arm audio`) had 4 tracks. 3 ended
"unconfirmed" at the 8 s window with 0–1 re-grounds each, although
`reground_s = 3`. The trace has 4 `regrounding` requests against 9 utterance
requests.

The causes are all in `Embodied._dispatch` and the turns around it:

- **A queued spoken request always went first.** `_dispatch` returned early
  while `_pending` was set. `_dispatch_regrounding` ran only when nothing was
  pending, so a steady flow of transcript requests (including audio fallbacks)
  took every idle socket.
- **Speech blocked re-grounds.** `_dispatch_regrounding` refused:
  - while `segmenter.active` was set;
  - while an audio request was open;
  - for 3 s after each utterance while `_awaiting_transcript` waited.

  Those gates were copied from heartbeats. There, "never take the socket
  just before a spoken request" is right.
- **Audio onsets took the idle socket first.** On the audio arm,
  `_audio_onset` began an audio turn whenever the socket was idle. That turn
  holds the socket for the whole utterance plus ER's reply. One, r10, timed
  out after 15.8 s.
- **ER turns are long.** ER calls `look_at_point`, then a trailing `ack`,
  then completes. So a turn lasts 3.4–5.6 s, about half of `track_s`.
- **Answers that confirmed the track were thrown away.** r3 pointed at the
  tracked face, but as a spoken look it waited for Live's decision. It was
  then rejected `superseded` by the next onset, 0.45 s before the track
  expired.
- **A re-ground in flight did not count.** For track 4, the re-ground went
  out at 32438.06. The window closed at 32438.27, while ER was answering.
- **The trailing ack ended a track.** For track 3 (r14), ER's trailing ack
  after its look ended the track as `er_ack`. That ack did not mean "gone".

| track | label | start | end | re-grounds | what held the socket when the re-ground was due |
|---|---|---|---|---|---|
| 1 | person's face | 32344.76 (r1) | unconfirmed 32356.73 | 1 (utterance r2) | speech (u2), then audio r3; r3's look at the face rejected `superseded` |
| 2 | stuffed seal | 32380.25 (r8) | unconfirmed 32392.99 | 1 (r9) | r9's trailing ack until 32388.87, then speech (u8) and audio r10 (timed out) |
| 3 | stuffed seal | 32410.53 (r12) | er_ack 32421.14 | 1 (r13) | quiet: re-grounds every 3.0 s as designed; r14's seed was lost in catch-up |
| 4 | person's face | 32430.27 (r15, deferred 5.3 s for Live) | unconfirmed 32438.27 | 0 | heartbeat r16, audio r17, speech (u14); the re-ground went out 0.2 s before expiry |

### Fix (`loopy_er.py`)

- **Priority for a due re-ground.** Once `reground_s` has passed since ER last
  grounded a live track:
  - its `[TRACKING]` turn goes before a queued spoken request, which keeps
    its place and has its wait restarted. Its frames' 10 s cap still applies
    when it is sent.
  - it goes before a new audio stream. The onset falls back to the transcript
    (`audio_fallback` reason `regrounding_due`).
  - speech in progress no longer blocks it.

  An early, low-score ("unsure") check still yields to speech, like a
  heartbeat. Spoken requests are delayed by at most one re-ground turn, and
  only when one is due.
- **Confirmation by location.** Any ER `look_at_point`, in any request and
  whatever its outcome, confirms the track if its point lies inside the
  tracker's 64 px box where the track was in the same frame. The track keeps
  a bounded history of trusted centres by camera receipt time.

  Confirmation moves `grounded` to that frame's capture time, and nothing
  else. It never moves the head, seeds, promotes or admits anything, so
  "a spoken look waits for Live" still holds.
- **In-flight grace.** A `[TRACKING]` turn sent since the last grounding holds
  its track past `track_s` until ER answers, for at most 3 s
  (`REGROUND_GRACE_S`; ER answered in 1.0–1.7 s in stage A).
- **Acks.** Only an ack that is ER's *action* on a `[TRACKING]` turn ends the
  track. A trailing ack after a look in the same turn does not.
- **Lost re-ground seeds.** If a `[TRACKING]` look's seed is lost in catch-up,
  the track ends as `reground_lost`. ER's answer could not be followed from
  its frame to now.

`track_s` keeps its meaning: a bound on following without ER's confirmation.
Loosening it to ER's cadence would let a drifted track run up to the 30 s cap
while people talk. The point check shows drift does happen.

Unchanged invariants:

- PRIMARY preempts;
- revocation, interrupt, sleep and fault end tracks at once;
- one writer;
- no vendor, gain, torque or firmware change.

### Point check (stage A)

`~/loopy-data/analysis/tracker-stageA-2026-09-27/` (`point_check.py`, one
contact sheet per track, `summary.json`; not in git).

Each traced `track_point` gaze was mapped back into the camera frame received
just before it, with the commanded pose (`targets.jsonl`) at receipt − lag. It
uses the stage A calibration: wireless K scaled to 1280x720, 12-term D, the
SDK's `T_head_cam`. Re-mapping every drawn pixel forward reproduces the traced
gaze to within 0.001°.

- **Track 1 (face), on target.** All 22 samples are on the face. It ended
  "unconfirmed" while on target.
- **Track 4 (face), on target.** All 15 samples are on the face. It ended
  "unconfirmed" while on target.
- **Track 2 (seal), drifted to the hand.** It was on the seal for about 6.5 s.
  The r9 re-ground at +4.7 s matched the tracker, 21 px off. For the last
  ~6 s (12 of 24 samples) the box sat on the fist holding the seal.
- **Track 3 (seal), hand, then seal, then shirt.** ER's seed was at the
  hand/seal edge. From +2.2 s to +3.3 s the box was on the hand. The r13
  re-ground (tracker 58 px off ER's seal point) put it back on the seal.
  When the seal left the view (+8.7 s to +10.3 s), it drifted onto the
  shirt.

So 2 of 4 tracks stayed on target, both faces, and both were lost to
starvation. Both seal tracks drifted: to the hand holding the texture-poor
seal, and to the shirt once the seal left. Timed re-grounds are what correct
this. Track 3's r13 did so.

ER's own looks against the track:

| look | track | offset from the tracker, px at 640 | inside the box? | notes |
|---|---|---|---|---|
| r2 | 1 | 10 | yes | |
| r3 | 1 | 18 | yes | would have confirmed track 1 |
| r9 | 2 | 23 | yes | |
| r13 | 3 | 64 | no | re-ground moved the track |
| r14 | 3 | 19 | yes | seed then lost: now `reground_lost`, 1.6 s before the old accidental `er_ack` |

### Reach: never command the head into the body (`reachy_expression`, `reachy_motion`)

> Superseded on 2026-09-28: these limits came from measured poses but were applied
> to commands, and the head still touched the shell. See "Reach recalibration"
> at the end of this document.

**Stage B** (`--er on`) drove the head into the body.

- The tracker followed the seal to gaze yaw 57.2° left, pitch 20.3° down.
- Motion clamped the command to yaw 50.0°, pitch 19.8°.
- The measured head stopped at yaw 31.0°, pitch 18.4°.
- The ~19° gap tripped the head tracking fault. It does not recover
  automatically.

Motor limits (URDF) allow yaw above 70° at pitch 20, so they do not explain
the stall. The SDK's MuJoCo model with its fine collision meshes shows the
head's underside meeting the body top; the contact yaw falls as pitch grows.
That model's line, shifted 7.46° in pitch onto the stage B stall, becomes
`REACH_CONTACT`. It contains every pose measured on the robot that day.
`research/measurements/head_reach.py` regenerates it.

**The motion audition** hit the body looking down. Contact came at a measured
pitch of:

- 28.9° (yaw −2°, z −4 mm);
- 22.9° (z −13 mm);
- 24.6° (yaw −16°).

There was no contact at 21.1° (z −13 mm), or at 12° or below. CLAMP allowed
30°.

Chosen limits:

- **`PITCH_DOWN_MAX = 20°`.** That leaves ≥ 2.9° below the lowest measured
  contact, even at z −13 mm. Pitch up keeps 30°. Within CLAMP z (±12 mm) the
  data needs no extra yaw or z term.
- **`|yaw − body| ≤ REACH_CONTACT(pitch) − 3°`.** For example 45.5° at
  pitch 10, 28.1° at 18.4, 25.5° at 20. Level or up, the reach is 55° and
  CLAMP's 50 governs.

Where the limits apply:

- **The writer**, on every target except the wake/sleep trajectories. It caps
  pitch first, then yaw at that pitch. On the way there it also never pitches
  further down while the yaw is outside.
- **Object-track targets** are clamped the same way.
- **ER** ends a track whose gaze leaves the reach as `out_of_reach`, after
  0.5 s, holding the last reachable target meanwhile. `validate_look` rejects
  a one-shot look beyond it as `out_of_reach`.

Body yaw is not used to extend reach. Motion has no body-yaw path for
tracking; the body only follows beyond 65° of head yaw. Adding one is a
separate behavior change.

### Tests (`test_er_tracker.py`)

They reproduce each failure. The behavioral ones fail on `origin/main` and
pass on the branch.

Re-grounding:

- continuous talk with a spoken request always queued;
- a re-ground in flight at the window's end;
- a spoken look inside and outside the box;
- a trailing ack;
- a lost re-ground seed;
- a speech onset when a re-ground is due.

Reach:

- the envelope against stage B and the audition;
- a track toward yaw 57 / pitch 20 never exceeds reach, and never exceeds the
  15° fault threshold against a simulated stall;
- the pitch-wide-yaw path;
- the pitch-down cap on `look_down`, `look_at` and a track, with pitch up
  still reaching −25°;
- ER ending tracks beyond reach, or below the cap, as `out_of_reach`;
- `validate_look` rejecting such looks.

Full suite: 1471 passed, 4 skipped.

### For the attended retest

1. **Re-grounds while talking.** Talk continuously during a track. In the
   trace, `[TRACKING]` requests should come about every 4–6 s (`reground_s`
   plus one turn), and spoken requests should still go in between. Look for
   `audio_fallback` reason `regrounding_due`, `track_confirmed` rows, and
   track ends other than `unconfirmed` while people talk.
2. **Seal drift.** On the seal, check whether a timed re-ground pulls a box
   that drifted onto the hand back to the seal. That is `track_regrounded`
   from a look outside the box.
3. **Spoken-request latency.** Check that spoken requests delayed by a
   re-ground are not dropped (`request_dropped`).
4. **Reach, in a slow supervised sweep.** Check that the head never touches
   the body:
   - pitch 0→20 at yaw 0;
   - yaw to the reach at pitch 10, 15 and 20.

   Then, with a track at the edge, check that no `head_tracking_fault`
   occurs. The yaw line rests on one stall; widen or tighten `REACH_CONTACT`
   from the sweep.
5. **Wake/sleep still reach the sleep pose.** It is below the pitch cap, and
   lifecycle trajectories are exempt.

## Reach recalibration (2026-09-28, branch `claude/reach-recalibration`)

Offline. Inputs: the attended reach sweep (`20260927T162447Z-reach-sweep`), the
three motion auditions (`153042Z`, `154206Z`, `154524Z`, `163139Z`), stage B
(`151709Z-tracker-B-on`) and every other recorded session of 2026-09-27.

### What the sweep showed

The user watched a slow sweep through the writer. Every hold, command → measured
(yaw/pitch, degrees; flat for 2.5 s or more):

| step | command | measured | note |
|---|---|---|---|
| centre (from sleep) | 0/0 | 0.0/4.4 | |
| down 5, 10, 15, 20 | 0/p | 0/p+2.3 … p+2.9 | from above |
| 25 requested | 0/20 | −0.2/22.6 | cap held |
| centre (from 20) | 0/0 | 0.4/5.8 | from below |
| p10 ±45.5 | ±45.5/10 | 42.9/12.0, −37.3/11.7 | stopped dead while the command went on |
| p10 back to 0 | 0/10 | +7.4, −6.6 | stays on the side it came from |
| p15 ±34.5 | ±34.5/15 | 27.4/18.8, −28.8/17.3 | |
| p15 back to 0 | 0/15 | +6.5, −7.1 | |
| p20 +25.5 | 25.5/20 | 15.0/26.2, roll 4.8 | watchdog abort, 10.4° |

The limits of 2026-09-27 were derived from measured poses and applied to
commands. The head sits lower than commanded, so the cap and the yaw line were
both too generous.

### Command vs physical: the servos, not the model

The daemon reports `head_pose = fk(present motor angles)` and drives the motors to
`ik(target)`, both with `AnalyticalKinematics`. Offline, `fk(ik(T))` returns `T`
to 0.01° and 0.02 mm. So any gap between command and telemetry is the motors not
reaching their goal. A kinematic model error would not show in the telemetry at
all, and the contacts were recorded in the same units, so the limits stay
consistent either way.

`head_joints` was not recorded (the daemon omits it unless asked). Inverting the
measured pose with the same model gives the per-motor error:

- `stewart_2` and `stewart_5`, a mirror pair, sit 3–9° short of their goal, always
  in the same direction. The error shrinks as the head looks down (6.9/−7.7° at
  centre, 2.9/−3.8° at pitch 20). That is load: gravity on the head.
- The other four sit within 2°, except right after a yaw move (up to 5°) on the
  side the move came from. That is friction.
- The hardware config runs every Stewart motor in position mode with PID
  (300, 0, 0). A P-only loop leaves a steady error of load/P, and friction turns
  it into a deadband.

In head terms, from 19 holds:

- **Pitch**: +2.3 to +2.9° deeper than commanded when approached from above,
  +4.4 to +5.8° from below, +3.0 to +5.2° after a yaw move (median +3.1°).
- **Yaw**: backlash of about ±7°. The head stops short in the direction it
  travelled (+7.4, −6.6, +6.5, −7.1 on returns to 0; ≤ 0.5° with no yaw move).
- **Translation**: x −1.9 to −5.8 mm (back), z −0.7 to −3.1 mm (down), roll ±2°.

### Which shortfalls were contact

The yaw shortfalls at the extremes (2.6–10.5°) have the same size as the ±7°
backlash, so their size alone does not decide. The raw-mesh model (below) does.
It gives each measured pose's distance from the shell:

- p10 ±45.5: 0.2 and 0.0 mm. p15 ±34.5: 0.4 and 0.0 mm.
- p20 +25.5, the confirmed contact: 1.0 mm. Stage B's stall: 0.0 mm.
- Every one of the 14 other holds: 7.8–17 mm.

Four "servo" stops landing within 0.4 mm of the shell while every free hold is
at least 7.8 mm away is not chance. The trajectories agree: at p10 −45.5 the head
tracked the command to −36° and stopped within 0.2 s while the command went on
to −45.5. **All four extremes were light contacts.** The ±7° left after a return to
centre is servo backlash (7.8–12 mm from the shell).

The measured asymmetry (+42.9 vs −37.3 at p10) is not the shell. The model's
shell is mirror-symmetric (99th percentile 0.06 mm). The two holds differ in
roll (−1.6 vs −1.3°), y and pitch, all servo error, and the model puts both at
contact.

### The full-pose model and its validation

`research/measurements/head_reach.py`, rewritten. It uses the SDK's MJCF (the
`head` site, 177 mm above the SDK head frame, as the MuJoCo backend does) and
computes the distance between the **raw visual meshes** of every head part and
the shell (`body_top_3dprint`) with coal's BVH. coal ships in the app's `.venv`
via `reachy-mini[all]`, even though `import placo` itself fails there.

Models rejected:

- **MuJoCo's collision colliders** (used on 2026-09-27). MuJoCo collides meshes
  as convex hulls, and the head collider is one hull that closes the head's open
  underside. The sleep pose, where the head rests on the shell, reads 8.3 mm of
  penetration; the sweep's contacts read −2 to +0.3 mm. It cannot separate
  contact from free.
- **`robot_simple_collision.urdf`** (placo). It uses boxes and cylinders, and
  fills in the rim's dips.

The raw meshes agree with every observation:

- The sleep rest reads 0.5 mm. Stage B reads 0.0; the sweep contact, 1.0.
- Audition `154206Z`: the three clips the user said hit (#2, #4, #13) read 0.6,
  0.0 and 0.0 mm. They are that run's three closest; the next is 1.0 mm.
- Across the 34 clips of the three rated runs, 9–10 reach ≤ 1 mm and three more
  1–2 mm. That is about 30–35%; the user estimated 30–40%.
- The first run (`153042Z`, no re-centring): 14 of 15 clips reach 0.0 mm, and
  from clip 5 on the head stays jammed on the shell (up to 6.4 s per clip).
- App sessions: only stage B and `evening` touched, both stuck at stage B's
  stall. The closest free app pose was 1.6 mm (retest-merged, pitch 6, yaw −43).
- An independent numpy/KD-tree check on dense surface samples agrees within
  0.1 mm.

Contact therefore reads 0–1.1 mm in the model.

### The envelope, in commanded units (`reachy_reach.py`)

- **Prediction.** For a command, the physical pose is taken as the command plus
  pitch +4° and z −2 mm. x's backward sag is not credited; at the new edges it
  only adds gap.
- **Check against the data.** Over the three auditions and the sweep, the
  measured pose's model gap minus the predicted gap, within 0.6 s, has a median of
  +2.1 mm and a 1st percentile of −1.5 mm.
- **`CLEARANCE_MM = 3.0`.** That is 1.1 mm for the model's reading at contact,
  plus 1.5 mm for the prediction spread, rounded up.
- **The table.** `assets/reach/head_clearance.npz` holds the predicted gap in
  0.1 mm (uint8, 55 kB) on these axes:
  - |yaw − body| 0–70 in steps of 5;
  - pitch −30 to 20, steps of 2.5;
  - roll ±20, steps of 5, signed toward the turn (the model is mirror-symmetric);
  - z −12 to 0 mm, steps of 3, with no credit for lifting;
  - x ±16 mm in the body frame, steps of 4.

  y is charged linearly at 0.2 mm/mm. Checked against the model on 4000 random
  commands: where the table says clear, the model gap is at least 2.8 mm, and the
  table is never more than 0.85 mm optimistic.
- **`PITCH_DOWN_MAX = 17` commanded.** The lowest contact seen was 22.9°
  measured (z −13 mm). At the cap the sweep measured 2.6–3.8° of sag, so the head
  stays at 19.6–20.8°, 2.1–3.3° above it. The table limits pitch further when z,
  roll or yaw bring the rim closer.
- **Cost.** 26 µs per check, and at most 44 µs for a full clamp. Every writer
  tick checks the goal and the slewed pose. A live mesh check (coal, 2.8 ms) is
  affordable but needless: the table is conservative against the model.

Reach, for a neutral head (roll, x, y and z at 0):

| commanded pitch | −15 | −10 | −5 | 0 | 5 | 10 | 15 | 17 |
|---|---|---|---|---|---|---|---|---|
| max \|yaw − body\| now | 50 (CLAMP) | 50 (CLAMP) | 41.7 | 32.9 | 25.5 | 19.2 | 13.5 | 11.3 |
| 2026-09-27 | 50 | 50 | 50 | 50 | 50 | 45.5 | 34.5 | 30.5 |
| where the head met the shell | | | | ≈ 47–52 (model) | | 37–43 (sweep) | 27–29 (sweep) | |

Where it applies:

- **The writer** (`Motion.step`, still the only `set_target` caller), on every
  goal except wake/sleep:
  1. Cap the pitch.
  2. If the pose is too close, shrink together, toward neutral, whatever holds
     the head toward the shell: the downward pitch, the downward z, and any roll
     or shift that narrows the gap. Shrink only as far as needed and keep what
     holds the head away. Past contact the model has no gradient, so all of them
     shrink. The yaw is kept, so a gesture keeps its shape at a smaller size.
  3. If that is not enough, bring the yaw in toward the body, again only as far
     as needed. Braking into the edge therefore stops there instead of being
     thrown back.
  4. On the way to the goal, try each move alone:
     - take the moves that widen the gap;
     - take a move that narrows it only if the head stays clear;
     - if nothing is clear, hold the head.

     From a pose already too close (after wake), keep going. All 300 realistic
     random goals arrive, and 299 of 300 CLAMP-corner ones. The last waits,
     clear, in a pocket every path to which passes the rim. No command in any of
     these runs is too close.
- **Object tracks** clamp as before: keep the pitch, bring the yaw in.
- **ER** (`out_of_reach`) and `validate_look` use the new `reachable`.

### What it costs

- **Gaze.** Level, the head turns at most ±33° instead of ±50°; at pitch 10, ±19°
  instead of ±45.5°. A person more than 33° to the side is not faced unless the
  body turns. The body only follows past 65° of head yaw, so it never helps now.
  A body-yaw assist for gaze would get the range back. That is a behaviour
  change, for the user to decide.
- **Hold poses.** On a straight gaze all are unchanged except two:
  - **sulk** (yaw 25, pitch 6, z −3 mm) predicts 0.6 mm: it touches. It keeps its
    turn and loses most of its droop (pitch 3.2, z −1.6 mm). A nod from sulk
    shrinks from 12° to about 1.5°.
  - **watch** (pitch 18) is capped at 17.

  Gaze room around a pose before it is clipped: neutral ±32°, perk ±50°,
  work/detective ±19°, glance ±11°, peek ±14°, lean ±11°, deadpan ±16°.
- **Gestures.** All are clear on a straight gaze (the closest is nuzzle, 7.8 mm).
- **Audition clips.** Of 34, 17 are untouched. Changed samples, by clip:
  - the hits: look_down_table 88%, glance_aside 91%, shy_duck 55%;
  - sleepy_yawn 83%, huff_turn 89% (x +12 mm forward), sneaky_wiggle 75%,
    motorcycle_bank 52%, tamper_sense 42%;
  - the "superb" keepers: tail_chase 61% (roll 16→7°, pitch 16→7° at its
    deepest), felting_counter 43% (pitch 15→6°, z −12→−5 mm), tether_pull 22%
    (roll 11→9°). over_shoulder is untouched.

### Trimming the ±7° centring error (sketch, not implemented)

- **Closed-loop trim in the writer.** `Motion.step` would keep a slow integral
  offset per axis from the daemon's `head_pose` (or `head_joints`): only at rest,
  bounded to ±8°, with a 1–2 s time constant against 0.2–0.3 s of telemetry lag.
  It stays inside the single writer. Risks:
  - Integrating into a contact pushes harder into the shell. Never trim toward
    the shell, and apply the envelope to the trimmed command.
  - Hunting in the deadband, a visible slow wobble. Stop at a tolerance.
  - The head tracking fault would have to compare intent with measured, not
    command with measured.
  - It depends on telemetry, so a Wi-Fi stall must freeze the trim.
- **Gravity feed-forward.** Command pitch −3° (x +3 mm, z +2 mm) to land where
  intended. Cheap and open-loop. Apply the envelope after it.
- **Consistent approach side.** Finish yaw holds with a small overshoot and return,
  so the error always falls on one side and can be pre-compensated. Suits
  discrete holds and gestures; tracking would show the extra micro-motion.
- **Out of scope:** raising the P gain or adding an I term. Those are motor
  gain changes.

### Tests

- `test_er_tracker.py`, reach block rewritten deliberately:
  - every commanded contact (sweep and stage B) is out of reach by more than
    10°, and the free holds are in;
  - the reach is monotone, about 33° level, and CLAMP governs looking up;
  - the cap is 17, with its physical margin;
  - the audition hits and a rolled, lowered pose are clamped clear; the hold
    poses are clear except sulk and watch;
  - the writer keeps every command clear under 40 random CLAMP-corner goals, and
    still arrives at each clamped goal;
  - the stage B track holds the new edge;
  - the wide-yaw pitch-down stays clear;
  - a level look at 40° is now rejected, and one at 30° still commanded.
- `test_motion_handoffs.py`: the nod from sulk now asserts the envelope-limited
  nod. A new test keeps the full 12° nod on a straight gaze.

### For the next attended sweep

`python research/measurements/reach_sweep.py run --apply` (65 steps, about 8 min).
It now records `head_joints` and `target_head_joints`.

1. **No touch anywhere.** The user says "touch" at any step. The steps: the reach
   edges at pitch 0, 5, 10, 15 and 17, both ways; 60° requested at pitch 10 (holds
   level at 32.9°); centre-and-down-17 from turned out; the two corners the writer
   must shrink.
2. **Margin actually left.** Run `head_reach.py check <session>`. The edge holds
   should read at least 3 mm; 6 mm or more means the margin can be relaxed.
3. **Servo error per motor**, from recorded joints (`reach_sweep.py analyze`):
   - confirm the stewart_2/5 load bias;
   - the yaw backlash against approach distance (the c0/c10 steps);
   - pitch 10 from above vs from below.
4. **Sag at the cap.** p17 should measure 19.3–20.8°.
5. The sweep cannot find the true contact line: the writer clamps every request.
   Widening the reach needs a separate, explicitly attended rim test.

## Worst-case envelope (2026-09-28, branch `claude/motion-safety-review`)

Cross-review S2 (`research/consults/2026-09-28-pending-fixes/`): the prediction above
(command + 4° pitch, −2 mm z) sat below the measured worst cases (+5.8°, −3.1 mm),
the ±7° yaw backlash was not modelled, and the table was up to 0.85 mm optimistic
against the mesh. The user chose to go to the worst case now and to relax it only after
a separately consented rim test.

### The table (`assets/reach/head_clearance.npz`, `research/measurements/head_reach.py table`)

- **Physical set per command:**
  - pitch +2 to +6°;
  - z −0.7 to −3 mm;
  - x 0 to −6 mm (back);
  - head yaw ±7° relative to the body.

  The gap is not monotone in any of them. Looking up, a shallower or more forward head is
  the worse one, and a backward x hurts poses that are already back. So each cell is the
  minimum over the set. It comes from a mesh grid at 1° in yaw and pitch and 2 mm in x:
  78 × 55 × 9 × 10 × 24 poses, 672 s on 32 processes, cached.
- **Interpolation.** Nodes are lowered by the largest optimism of any cell they are a
  corner of, measured on the 1° / 2 mm grid inside it. Before lowering, the worst was
  1.15 mm. 65,527 of 193,050 nodes were lowered. After lowering, the table is not
  optimistic anywhere on that grid. Storage is int16 decimm, rounded down.
- **Axes:**
  - pitch is now in 2° steps, so every node sits on the 1° grid;
  - x spans ±20 mm, since body-frame x reaches 17 mm with x = y = 12 mm and the body at 45°.
- **Out of range means touching.** A pose outside the table, in roll, z, x, y or pitch,
  now reads 0 instead of being clamped into the table (T2).
- **The file is checked at load.** `reachy_reach` compares the file with the SHA-256 in
  `assets/reach/README.md` and refuses a mismatch at import.

### Validation

- **`head_reach.py validate`** (now 4000 poses by default, 75% within a few degrees of
  their own yaw edge; the truth is the worst-case mesh gap from 600 physical poses per
  command):
  - 2170 poses read clear;
  - the worst-case gap there is at least 3.08 mm, and none is under 3;
  - the table reads a median 1.42 mm low and at most 0.27 mm high (off the check grid,
    in roll and z);
  - 1103 model-clear poses are refused.
- **Against the recorded poses** (the three auditions and the sweep, 1661 samples with a
  predicted gap under 10 mm, command taken 0.2 s before the sample): the measured pose's
  mesh gap minus the table's prediction has a median of +6.45 mm and is never negative.
  - It was +2.1 mm median and −1.5 mm at the 1st percentile with the old prediction.
  - No sample the table calls clear (≥ 3 mm) measured contact (≤ 1.1 mm).

### `CLEARANCE_MM` stays 3.0

The prediction spread is now inside the worst case (the recorded residual is never
negative), so the 3 mm is left for what the model does not capture:
- its own reading at real contact (0–1.1 mm);
- roll error (±2°);
- print tolerance and drift.

That is about 1.9 mm more than the old margin left for the same things.

### Reach now vs the old table

Neutral head (roll, x, y, z at 0), commanded pitch:

| commanded pitch | −30 | −25 | −15 | −10 | −5 | 0 | 5 | 10 | 15 | 17 |
|---|---|---|---|---|---|---|---|---|---|---|
| max \|yaw − body\| now | 7.5 | 50 (CLAMP) | 45.6 | 35.7 | 26.9 | 19.2 | 12.9 | 7.0 | 1.4 | not clear |
| old table | 50 | 50 | 50 | 50 | 41.7 | 32.9 | 25.5 | 19.2 | 13.5 | 11.3 |

- **Looking straight down.** Clear only to 16.3° commanded (`reachy_reach.PITCH_REACH`),
  under the 17° hard cap. `reachable`, `reach_clamp` and the assisted reach use it.
- **Idle roll.** The idle roll of 3° takes the +yaw side to 15.1° level and 4.8° at
  pitch 10, and the −yaw side to 25.5° and 9.6°.
- **Looking up to −30.** The back of the head nears the high back rim if the head sits
  6 mm back, so yaw there is held to ±7.5°.
- **Assisted reach.** Stances stay 2° inside CLAMP body. The reach is 62° level, 56° at
  pitch 5 and 50° at pitch 10, against 70, 70 and 64 before.

### What it costs

- **Hold poses.** On a straight gaze, sulk and watch are still the only unclear ones.
  - Sulk now loses all its droop and its turn is cut from 25° to the level edge (19.2°).
    A nod from sulk has no room left (it was 1.5°).
  - Watch goes to 16.3°.
  - Gaze room before a pose is clipped:
    - neutral, alarm, notice, anticipate and follow: ±19°;
    - perk ±40°, explorer ±36°, smug and counsel ±32°;
    - work and detective ±7°;
    - wistful and peek ±12°, night ±17°;
    - glance +0 / −12°, lean +18 / −50°, deadpan +12 / −31°.
- **Gestures.** All play on a straight gaze. Nuzzle now reaches the envelope (3.0 mm);
  it was 7.8 mm.
- **Nods.**
  - A 12° nod fits only within about ±5° of straight ahead at pitch 0.
  - From a turned idle pose the nod is cut to what the envelope leaves (8° at yaw 8).
- **Audition clips.** Of 34, only 6 are now untouched (17 before): startled, greeting,
  yes_nod, proud_perk, dance_groove and confident_turn. Changed samples, old table → new:
  - the "superb" keepers: tail_chase 64 → 91%, felting_counter 44 → 78%, tether_pull
    22 → 38%, and over_shoulder, untouched before, 0 → 10%;
  - also: cold_shoulder 0 → 92%, ack_micro_nod 0 → 88%, relieved_exhale 11 → 71%,
    rope_bridge 0 → 68%, quiet_correction 0 → 59%, disco 5 → 51%.

### Wake, sleep and unsafe starts (S3)

**Wake and sleep are staged** (`reachy_body.Body.request`). Both start the same way:
1. The head straightens over the body where it stands, every relative offset shrinking
   together ("lift" or "center").
2. A turned body then comes home with the head straight over it ("home").
3. Only then the unfurl, or the goodnight hold and the tuck.

**The shell rule covers lifecycle moves too** (`reachy_motion.Motion.step`), except the
tuck and the rest (`SEATING_PHASES`).
- A move that starts too close to the shell uses `reachy_reach.escape_shell`. It only
  takes moves that widen the gap; in contact, where the model has no gradient, it takes
  only moves toward neutral. That replaces "keep going".
- This covers a re-seed after an outage, a hold released by wake or sleep, or the writer
  starting on the rim.
- It latches and logs once per episode (`Motion.unclear_start`, `unclear_starts`).
- `reseed()` checks the measured pose and latches if it is unclear.

**Offline check:** `head_reach.py lifecycle`.
- It runs the real writer through wake and sleep from the extremes, scoring every third
  command with the worst-case mesh gap:
  - a turned body (assist, face at 55°);
  - a turned low pinned look;
  - a low rolled turned hold;
  - sulk;
  - a fault hold on the rim;
  - a turned fault hold, then woken;
  - a re-seed on the rim;
  - the plain wake from the shell.
- Travel may start too close but must only open the gap, and once clear must never come
  back within 1.5 mm. The tuck must close onto its seat without touching and opening
  again (a rim crossing).
- All 8 pass. The plain tuck and wake lines are monotone in mesh gap.
- A synthetic dip or rim return fails the check (tests).

### Body lag (S4)

**The body lag does not move the head relative to the body.**
- The daemon's IK uses the commanded body yaw (`update_target_head_joints_from_ik`
  with `target_body_yaw`), so the Stewart motors hold the commanded head pose relative
  to the body wherever the body is.
- In the two body auditions (`154524Z`, `163139Z`), the best-fit lag is the same for all
  three:
  - the body, 0.19 s;
  - the head's measured yaw relative to the measured body, 0.17–0.20 s;
  - pitch, 0.19 s.
- So the 0.2 s is a common command and telemetry delay. The relative yaw tracks its
  command within backlash (RMS 2.5–3.1° during fast body motion).

**What is implemented, as a margin until attended turns confirm the above:**
- A pinned ER look waits at the edge while the body turns. It also stays clear of the
  body as commanded 0.25 s earlier (`reachy_assist.BODY_LAG_S`).
- It sits up to 3° inside that edge, ramping with the body's speed (`turn_margin`).
- Non-pursuit goals are clamped against that body too.
- In simulation, pinned looks keep 3.0–3.7 mm against the lagged body.

**Face and object pursuit are not clamped against the lagged body.** Clamping a pursuing
head holds back the gaze that the stance is planned from, and the body stopped and
restarted 4–11 times per approach. Against the lagged body the pursuit reads 0.3–2.2 mm:
- face 45 level, 2.2 mm;
- face 45 at pitch 10, 0.3 mm;
- track 60 at pitch 5, 0.3 mm;
- hover at pitch 10, 0.5 mm.

It never reads contact in the model (tests assert > 0).

**Two latent profile bugs fixed along the way.**
- The assist's lead (3°) could exceed its half-reach comfort, which left no hysteresis
  where the reach is under 6°. The lead is now capped at half the comfort, and a still
  body needs a 2° stance change.
- A stance switched inside the braking distance was snapped onto, a stop of up to
  900°/s². It is now passed at ACCEL and returned to.

With the ~5° head reach at pitch 10, face tracking out to 45° now turns the body in
4–5 steps, with no reversals, instead of one move.

### Tracking fault (S5)

`Motion.tracking_allowance_deg()` is now used by `loopy_app.health_watch` and by
`main.py`:
- 15° base;
- 0.08 s of the head's speed;
- 0.3 s of the body's speed, authored or assist, held for 0.6 s.

A 35°/s turn allows 25.5°. A 20° error with the body still still trips after three
reads, and so does a jammed body during a turn.

### Tooling (S1, T1)

**`reach_sweep.py`:**
- There is no voice stop. Ctrl-C and the watchdog stop the sweep.
- The watchdog runs through the wake, every transition and hold, and recovery. It aborts
  on telemetry older than 0.5 s, on a dead writer, or on a sustained deviation from the
  lag-aware command history.
- An abort holds the command. The operator presses Enter for a slow recovery: straighten,
  come home, tuck, at half speed.
- Targets are logged off the writer's loop through a bounded queue, and drops are
  reported.
- `--interior` runs a short first pass. The sweep logs its plan.

**Analyzers.** `head_reach.py check` and `reach_sweep.py analyze` score *measured* poses
over every span:
- each step's transition and hold, the wake, any abort's hold and recovery, and the tuck;
- lifecycle phases are reported apart;
- a seated head (z < −25 mm) is reported as the seat inside wake and sleep, and fails
  anywhere else.

They report coverage, the largest telemetry gap, every excluded sample and any planned
span that never ran. They exit 0 PASS, 1 FAIL or 2 INCONCLUSIVE.

The 2026-09-27 sweep now reads FAIL: 0.0–0.4 mm at the p10 and p15 edges.

### For the attended sweep

- `reach_sweep.py sim` and `sim --interior` are clean.
- The straight-down cap now holds 16.3° commanded, so the head should measure about
  18.6–22.1°.
- Edge holds are at the new reach: 19.2° level, 12.9° at pitch 5, 7.0° at pitch 10 and
  1.4° at pitch 15.

## Worst case looking up (2026-09-28, branch `claude/worst-lookup-fix`)

Offline only: no robot, no app, nothing with `--apply`. The refined-model work
(`reach-refined-2026-09-28.md`) found that looking up, the head sits *higher* than commanded,
while the worst-case table above assumed it always sits 2–6° lower. On 416 recorded samples
(mostly commanded −19 to −22°) that table read up to 2.70 mm more gap than the mesh at the
measured pose. Nothing touched (closest 4.8 mm), but most of the 3 mm margin was spent. The user's
policy is to stay worst-case, so the table now covers it.

### The rise, from every recorded session (`head_reach.py rise`)

- **Data.** `servo_data`: every 2026-09-27 session with the writer's commands and telemetry, re-timed
  from the daemon stamps, without contact, the 3 s after one, or the seat. 19 sessions, 18,919
  samples (the jammed first audition is left out). The fit is in `worst-rise-fit-2026-09-28.json`.
- **Rise** = the lowest pitch commanded 0.10–0.35 s before a sample, minus its measured pitch.

  | commanded | samples (holds) | most rise, holds | transitions | median | most-up measured |
  |---|---|---|---|---|---|
  | −32.5 to −25 | 115 (10) | −1.6 | +3.1 | −1.7 | −29.2 |
  | −25 to −20 | 1,511 (1,334) | +5.1 | +6.4 | +0.9 to +4.5 | −27.7 |
  | −20 to −15 | 4,316 (3,576) | +8.9 | +9.0 | +1.8 to +5.0 | −26.9 |
  | −15 to −10 | 5,299 (3,773) | +9.8 | +9.8 | 0 to +1.9 | −22.8 |
  | −10 to −5 | 1,618 (837) | +9.9 | +11.0 | −1.6 to +2.0 | −19.9 |
  | −5 to 0 | 1,515 (648) | +5.0 | +5.2 | −0.8 to −0.5 | −10.1 |
  | 0 to 2.5 | 2,930 (2,358) | +5.2 | +5.2 | −1.1 | −5.2 |
  | 2.5 to 27.5 | 1,615 (991) | +0.3 | +2.9 | −3.9 to +2.3 | |

- **Why.** Gravity pulls a raised head further back, and coming down from a look up the head
  stops short. Two sessions held −19.8° measured for −10° commanded after coming down from −25°;
  one stuck at −15.6° for −5.8° after −19.3°. Level it held up to −5.2°.
- **Pitch-dependent, in two regimes.** Looking up it rises 8–11° with no consistent trend between
  −6 and −22 commanded; level up to 5.2°; down at most 0.8°, except 2.9° in 19 samples of an
  audition commanded past today's cap (23–25°). Past −24 the rises are smaller, but that is 115 samples and the head never measured above
  −29.2°, likely its own limit. That is not trusted: the rise is flat over every looking-up command.
- **Margin.** Fitted on one fold of sessions and tested on the other, the largest excess is 2.45°
  (leaving one session out: 1.11°). So 11.04 + 2.5 and 5.24 + 2.5, rounded up to the mesh grid's
  whole degree:
  - **14° higher** for a command at −1° or further up (`RISE_UP_DEG`);
  - **8° higher** at 0 or further down (`RISE_LEVEL_DEG`);
  - linear between.

  A pitch-by-pitch envelope (the largest rise at that command or any deeper one) was also tried. It
  reaches the same 11.04° from −9° up, but its held-out excess is 4.49°, at −6°, where it steps from
  the level rise to the looking-up one. The flat rise has no such step.
- **x and z looking up.** Judged at the command that best fits them:
  - x reaches −10.5 mm, against −6.4 level: 39 of 12,706 looking-up samples, one of them a hold.
    Those samples sat at most 6.7° above their command. When the head rose more than 8° (377
    samples), x was forward: median +1.9 mm, never behind +1.3.
  - z reaches −3.5 mm: 15 samples, none a hold. Level it reaches −3.3 (276 holds past −3), so
    looking up is no different.

  Neither set is widened. Those samples read at least 5.5 mm more than the new prediction, since
  the rise puts the head's worst case far higher than they sat. Widening x to −12 mm looking up
  would cost another 2° of looking up.

### The table (`assets/reach/head_clearance.npz`)

- Pitch set per command: from the rise above it to 6° below (`head_reach.pitch_set`). z, x and yaw
  are unchanged. The mesh grid now reaches physical pitch −44°: 78 × 71 × 9 × 10 × 24 poses. The
  new rows match the refined model's own mesh grid exactly where they overlap.
- Interpolation: nodes lowered by up to 2.33 mm (where the rise steps between −1 and 0), 36,327 of
  193,050; never optimistic on the 1° / 2 mm grid.
- SHA-256 `6cebdcd5ecb4acfb6229b59bbad9990e06274f1a7fbb18ab512d1f9f08cf1356`, 43,378 bytes. It
  stores `rise_deg` (14, 8) beside the sag sets.
- `CLEARANCE_MM` stays 3.0. The residuals below are never negative, so the 3 mm is still left for
  the model's reading at contact, roll, and print tolerance.

### Verification (offline)

- **`head_reach.py validate`** (4000 commands, 75% at their yaw edge, seed 7): PASS.
  - The table calls 1,261 clear (2,170 before: most looking-up commands no longer are).
  - The worst-case mesh gap there is at least 3.16 mm (0.5th percentile 3.30).
  - The table reads a median 1.42 mm low and at most 0.25 mm high off the check grid.
  - It refuses 949 poses the model would allow.
- **`head_reach.py lifecycle`**: 8/8 PASS, and `--model refined` 8/8.
- **`reach_sweep.py sim`**, full (66 steps under "worst") and `--interior`: every command clear and
  as expected, under both models.
- **`head_reach.py replay`**: every recorded measured pose against the table. The measured mesh gap
  minus the prediction (the lowest reading over the commands sent 0.10–0.35 s before) is never
  negative.

  | | samples | new table, least | old table, least | old table, negative |
  |---|---|---|---|---|
  | looking up (commanded < −5) | 12,785 | +0.49 mm | −2.70 mm | 3,341 (416 predicted under 10 mm) |
  | level (−5 to 5) | 4,816 | +1.88 mm | +1.27 mm | 0 |
  | looking down (> 5) | 1,602 | +1.61 mm | +1.61 mm | 0 |

  The least looking up is not a rise: the ER session, turned to −39° at −10°, sitting deeper than
  commanded (4.50 mm measured, 4.01 predicted).
- **Contacts.** No recorded contact would be allowed. Of the 1,721 contact samples, 253 lie in the
  worst-case set of a command sent 0.10–0.35 s before, and none of those commands reads clear. The
  other 1,468 lie in no command's set (the shell had pushed the head: the jammed first audition,
  the sweep's edges). Judged by the commands 0.15–0.25 s before, none of them reads clear either.

### Reach and what it costs

Max |yaw − body| (°), neutral head, by commanded pitch:

| pitch | −20 | −15 | −14 | −13 | −12 | −10 | 0 | 5 | 10 | 15 | straight-down cap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| before (33a51e5c) | 55.8 | 45.6 | | | | 35.7 | 19.2 | 12.9 | 7.0 | 1.4 | 16.3 |
| now (6cebdcd5) | 0 | 0 | 7.5 | 38.2 | 39.5 | 35.7 | 19.2 | 12.9 | 7.0 | 1.4 | 16.3 |

- **Looking up straight ahead** stops at **−14.3° commanded** (`reachy_reach.PITCH_UP_REACH`). It used
  to be CLAMP's −30 (7.5° of turn there, 60.5° at −25). Turned, the reach closes within a degree of
  that: 0 at −14.3, 35.5 at −13.5.
- **Gaze.** 36% of the recorded awake commands (141,349) looked up past −14.3. That is 93% in the
  first e00 baseline and 63–70% in the second, ER shadow and tuned-B3. Faces above Loopy are now
  looked at from −14.3 (−13.5 turned). ER looks past it are refused as out of reach.
- **POSES**, straight gaze:
  - dream (−16°, z −4 mm) is no longer clear. It is held at the limit, −14.3°, without its droop.
  - lean keeps its pose, but its gaze room the far way shrinks from 70° to 18.9° (11.8 → 11.5 the
    near way).
  - perk (−12°, z +4 mm) stays clear at 4.7 mm (was 10.4).
  - Every other pose, its clamp and its gaze room are unchanged, within 0.3° (sulk and watch as
    before).
- **GESTURES** play as before on a straight gaze. Nuzzle still reaches the envelope at its deepest
  (2.5 mm static, so the writer trims it, as before); the rest stay clear, 0.06–1.2 mm closer (the
  level rise).
- **Nods**: unchanged. A 12° nod from a level head gives 12.0, 11.7, 7.3, 3.2 and 0° at yaw 0, 5, 10,
  15 and 20. Sulk still holds at yaw 19.2 with no droop and no room to nod.
- **Audition keepers**, share of recorded commands the check refuses, before → now:
  - tail_chase 91 → 91%;
  - felting_counter 78 → 79%;
  - tether_pull 38 → 58%;
  - over_shoulder 10 → 12%.

  Others that look up: thinking_up 31 → 91%, confident_turn 0 → 72%, slalom_counter 3 → 52%,
  dance_groove 0 → 41%, gibbon_swing 41 → 64%. Untouched clips: 6 → 4 of 34 (greeting, proud_perk,
  startled, yes_nod).

### Writer (`reachy_reach`, `reachy_assist`)

- `pitch_up_reach()` is now `PITCH_UP_REACH` under "worst" (it was −∞, "CLAMP governs"). `reachable`,
  `reach_clamp` and the assisted reach use it, as they already did under "refined".
- **`ease_up_limit`.** At the looking-up limit a gaze out to the side gives up a little pitch (toward
  level, at most 3°) until its yaw fits, or the reach stops growing. Cutting the yaw to nothing was
  the alternative: a face at yaw 30 and pitch −20 had stayed at yaw 0. Now it is held at 30 / −13.5.
  `reach_clamp` and `assisted_reach_clamp` use it, under both models.
- **`escape_shell`.** In contact, where the model has no gradient, "toward neutral" for pitch is now
  less pitch either way. Before, looking further up counted as neutral.
- `pose_clamp` still does not shrink a look up: toward level is not monotone (turned, a head a
  little up clears the side rim better than a level one). A look past the limit falls through to
  `reach_clamp`, which caps it.

### The refined model's own looking-up floor

- It covers every recorded sample (the closest sits 0.74° inside it), with its 3.5° margin.
- Past −25° commanded it follows the thin data: it allows a rise of 6.2° at −25 and only 2.7° at −30.
  This model allows 14°.
- Its reach is 0 there for a neutral head, but with the head forward and lifted it calls some
  commands clear up to −29.7° commanded (14 of 20,000 random looking-up commands past −25).
- It is not fixed here: that needs the refined fit, table and checksum rebuilt, for an opt-in model.
  Its gap-space replay is never negative (+1.01 mm looking up).

### For the attended sweep

- New full-pass steps (`reach_sweep.py`), after the straight-down cap:
  - `up25-capped`: 25 up requested, held at −14.3;
  - `up-to-level`: back to level from there;
  - `up25-yaw±`: 25 up at yaw ±30, held at −13.5.

  The interior pass adds `i-up` at −7, half the limit.
- **Look for:**
  - no touch;
  - the measured pitch at the limit: near −14 commanded the head has sat up to 9° higher (−23°);
    the table allows 14° (−28.3°);
  - the mesh gap there, at least 3 mm;
  - after `up-to-level`, how high the head stays (up to 5° seen).
- `reach_sweep.py analyze` now fails a worst-model sweep if any sample rises past the rise
  (`rise_check`): the table would be optimistic there.
- **Relaxing** the 14° (a looking-up limit nearer −20) needs a separate, consented looking-up test,
  like the rim test: steps from −15 to −25 commanded, past this limit.

## Cross-review fixes: re-ground fairness and look admission (2026-09-28, branch `claude/pointer-er-review`)

From `research/consults/2026-09-28-pending-fixes/` (E1, S6; P1–P4 are in the Perceptron note).
Offline only.

- **E1a: an audio turn could not be pre-empted.** On the audio arm, an onset while the socket was
  idle opened an audio turn even when a re-ground would fall due during it. That turn holds ER's
  one socket for the whole utterance (up to 20 s) plus ER's answer. With speech starting 2 s after
  grounding, the track ended `unconfirmed` at 8 s (Codex's scenario, now a test). While a track is
  live and timed re-grounds are on, onsets now fall back to the transcript: `audio_fallback`
  reason `tracking`, or `regrounding_due` when the check is already due. A transcript request is
  one bounded turn that queues behind a due check. Without a live track, audio turns are as
  before.
- **E1b: repeated re-grounds could starve a spoken request.** When ER turns take longer than
  `reground_s`, or a check's seed is still catching up when its turn ends, a timed re-ground is
  due at every idle moment. Each one went ahead of the waiting spoken request and restarted its
  wait until its frames aged out. In the offline reproduction, 1 of 6 spoken requests went in
  26 s. Now at most one re-ground turn goes ahead of a waiting spoken request: once a `[TRACKING]`
  turn has ended since the request was made, the request goes next. An "unsure" check still never
  goes ahead of it. Offline (2 s ER turns, `reground_s` 1.5), every spoken request went. The
  longest wait was 3.0 s, never more than one check ahead, and the checks kept going.
- **S6: look admission with the body assist.** `validate_look` now takes `sustained` and `body`:
  - The wider assisted reach applies only to a sustained look. The assist turns the body only
    for sustained gaze (`Expression.gaze_sustained`), so any other look keeps the head's own
    reach. ER's looks are admitted as pinned EMBODIED looks, which are sustained, so `Embodied`
    passes `sustained=True`.
  - Reach is judged from the live body at admission, the body the writer turns the head from.
    That is the convention of `_reachable` (`Motion.gaze_reachable`) for tracks and seeds.
  - The gaze itself comes from the head pose at exposure; the body never enters it, since head
    yaw is in the world frame.
  - A deferred look is judged again when it resumes. ER seeds were already rechecked with
    `_reachable` at promotion.
