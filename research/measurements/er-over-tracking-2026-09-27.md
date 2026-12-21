# ER looks supersede local face tracking

2026-09-27. User request: "the face tracking and ER are conflicting — ER should
supersede face tracking." Offline change on branch `claude/er-supersedes-tracking`.
Not deployed and not tested on the robot. No robot reads or writes, and no app
start or stop, were made for it.

## Evidence

Private sources, read only: `~/loopy-data/sessions/20260927T093720Z-er-on/` and
`20260927T123925Z-er-audio-direction/`. I used `targets.jsonl` (every writer
target), `robot_state.jsonl`, `mic_16k`, `er_gate.jsonl` and `app_events.jsonl`,
plus the ER trace `er-shadow-trace-20260927.jsonl`. Both sessions ran with
`--er on`, face tracking at 24 deg/s, and main at e68fa5a.

**Commanded looks (writer targets).** There were 12 commanded ER looks: 9 in
er-on and 3 in audio-direction. Every one used the ordinary glance primitive,
`Expression.look` → `LookAway`, with a return target. That primitive travels
for 0.55 s, holds for `min(ttl - 1.2, 1.8)` = 1.8 s, then swings back over
0.65 s. The swing goes to the pre-look gaze, which is where tracking had the
face. Only then does face tracking resume. So in every uninterrupted look the
head started back toward the face about 2.35 s after the command, at up to the
80 deg/s yaw slew limit.

Two looks were cut short. Both times, local listening onset
(`Expression.hear_mic` → `interrupt` → `release_look`) released the ER look:

| Look | ER target | What happened |
|---|---|---|
| er-on r11 "plush toy held up" | -25.3 / -31.0 | The user began speaking at +0.55 s (mic RMS 0.068 against a 0.02 threshold). The look was released at +0.7 s and was back at -16.1 / -17.9 by +1.2 s. |
| er-on r16 "person's face" | -22.9 / -8.0 | Released at +1.5 s and back at the pre-look pose 0 / 0 by +2.0 s. At +3.0 s, tracking then drove to -13.4 / -11.0 at 24.4 deg/s. This is the "19 deg away 1.5 s later" look. |

ER and the tracker also disagreed about where the face was. For r16, ER put it
at -22.9 and the tracker at -13.4. For audio-direction r6, ER said 17.5 and the
tracker 24.9. For audio-direction r14 and r19 they agreed to within 1 deg of yaw.

**untrusted_geometry rejections.** There were 11 across both sessions. The
speeds below come from the app's own gate log, `er_gate.jsonl`:

- 3 came from the wake-up lift settling: 19 deg/s (two calls on one frame) and
  38 deg/s.
- 2 came from ER's own return swing, 165 and 167 deg/s. These are er-on r5 and
  r9: heartbeat frames captured while r4 and r8 swung back to the face.
- 6 came from face-tracking corrections while the person talked: 58, 8.6, 18,
  9.3, 35 and 13.5 deg/s. All of those frames were captured before their
  request was sent.

**ER duty cycle.** A request was outstanding for 52% of the er-on span and 66%
of the audio-direction span.

## Design

An admitted `Source.EMBODIED` look is now a *pinned* look plus a writer-side
gaze lease.

- **Pinned look (`reachy_expression.py`).** `LookAway` gains a `pinned` field.
  A pinned look uses the same quintic travel, which keeps the current velocity.
  It then holds its target until `start + look_ttl`, with no built-in return.
  Listening onset (`Expression.interrupt`) no longer releases it. This matches
  the existing admission rule: "an embodied look answers the person who just
  spoke; only local accompaniment yields to listening." Everything else still
  ends the look: a release (revocation or expiry through `release_channel`,
  which is the same eased 0.55 s return as today), a new head owner (`hold_head`,
  `go_pose`), `revoke_output`, sleep and fault. Non-embodied looks and glances
  are unchanged.
- **Gaze lease (`reachy_motion.py`).** Applying an EMBODIED `look_at` records
  `(effect, now + ttl + EMBODIED_SETTLE_S)`, with the settle set to 0.5 s.
  `Motion.embodied_gaze()` is true only while that time holds *and* the effect is
  still permitted. While it is true, face tracking and face search cannot drive
  the head: `gaze_face` is None and `attention_allowed` is False.
  `revoke_outputs` clears the lease, so interrupt, sleep, fault and wake all clear
  it. So do PRIMARY preemption and ER cancellation, because both revoke the effect.
- **Handback.** After the lease, the head is still at the ER target. Tracking
  resumes through the existing `GazeFollower` pursuit from the current pose, at
  most 24 deg/s and 60 deg/s². There is no fast swing back. The 0.5 s settle
  leaves a still frame at the target for the next ER heartbeat. It sits inside
  the extra second `loopy_er` already adds to the effect's lifetime, which is
  `look_ttl + 1`. A test covers that.
- **Unchanged.** There is still one `set_target` writer. There are no
  `goto_target` or `play_move` calls, no vendor edits, and no gain, torque or
  firmware changes. PRIMARY still preempts, and EMBODIED still never preempts
  PRIMARY. Shadow mode still never moves.

**Holding tracking still while ER has a request outstanding: not done.**
Geometry is bound to each frame's own recorded pose at send time. The quiet
gate checks `[exposure - 0.35 s, receipt + 0.10 s]`, and every
tracking-caused rejection above was a frame captured *before* its request was
sent. Holding still afterwards cannot rescue those frames. At a 52 to 66% duty
cycle, it would also switch face tracking off for more than half the
conversation. The follow-up that would help is to pick quiet frames when
building a request. The gate is computable then from `PoseHistory`, so
`eligible_frames` and the heartbeat frame choice could prefer quiet frames. The
other option is a gentler comfort zone while someone is speaking. The pinned
look already removes the two return-swing rejections, and the settle keeps the
first post-look heartbeat frame still.

## Tests

The new tests are:

- `test_motion_handoffs.py`:
  - The look holds at -25 / -6 against a face at +10 through `look_ttl` and the
    settle, even with a user speech onset at +1.2 s.
  - After the lease, tracking resumes with no snap: speed ≤ 24 deg/s,
    acceleration ≤ 60 deg/s², and it ends on the face.
  - Revocation hands the gaze back through the eased release, then tracking
    resumes.
  - A look without an EMBODIED owner is still a glance that listening releases.
- `test_outputs.py`, using the real Supervisor and RuntimeOutputs:
  - PRIMARY `look_right` revokes the ER look, ends the lease and wins the head.
  - Cancel, interrupt, sleep and fault each end the lease.
- `test_er.py`: through `Embodied`, the lease lasts `look_ttl + settle` and the
  ER effect stays permitted throughout.

A mutation check confirmed the new tests catch each old behavior: the look
not pinned, the tracking gate removed, listening releasing the pinned look, and
a settle longer than the effect margin.

## Attended retest

Use the same flags as `20260927T120157Z-retest-fixes`. Keep recording.

1. For each `er:` motion_command, the writer targets should reach the ER target
   within about 0.6 s and stay within 0.5 deg until +`look_ttl` (3 s). They
   should then stay still until +3.5 s. There should be no 80 deg/s swing at
   +2.35 s. After that, motion should be tracking pursuit at 24 deg/s or less.
   Check `robot_state.jsonl` for measured following.
2. Keep talking right after an ER look ("look at the toy … and what about…").
   The look must hold; before this change it released at 0.7 to 1.5 s.
3. Ask for a named Live move during an ER hold ("nod", "look up"). It must
   preempt at once.
4. Barge in while Loopy talks during a hold, then sleep during a hold. Both must
   end it; the tuck must be unaffected.
5. In `er_gate.jsonl`, compare heartbeat gate speeds right after looks. The 165
   deg/s class should be gone.
6. Ask the user whether the fighting is gone, and how the slower drift back to
   the face after an ER look feels.

## Risks

- **No automatic return.** If the person is out of view at the ER target, Loopy
  keeps looking there until ER, Live or a reappearing face moves it. The old
  glance always came back.
- **Held through new speech.** A held ER look is not revoked by newer speech,
  for up to `look_ttl + 0.5` s. Live motion still preempts it.
- **Busy window.** A second ER look is "busy" while the first holds, for 3 s.
  That is the same length as the old glance.
- **Slower tracking resumption.** Tracking resumes about 0.5 s later: the
  settle, plus Attention's reacquire.
- **ER and tracker disagree on the face.** When ER and the tracker place the
  face differently (up to about 10 deg here), that shows as a gentle drift
  after the lease.
- **Tracking rejections remain.** The untrusted_geometry rejections from
  tracking corrections are not addressed. See the follow-up above.
