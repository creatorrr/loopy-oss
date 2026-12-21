# Visual attention and live actions

2026-09-20. Detector choice accepted: MediaPipe 0.10.18, Python 3.12,
short-range BlazeFace, initially 320×240. See the [library decision](library-verdicts.md)
and [measured Pi results](measurements/face-perf-2026-09-20/README.md).
The first slice is implemented. On 2026-09-20, after several supervised
comparisons, the user accepted the lower framing, following and longer search
glance: “yes to all. let's lock it in.” The accepted baseline is 18°/s attention,
60°/s² acceleration, 4 Hz corrections, 15 Hz detection, 65% face-height aim and
one 14° search with 1.2 / 0.9 / 1.2 s travel/hold/return. Preserve this baseline;
a future speed-only comparison is separate from acceptance.

The final 60-second local run exited normally: 877 frames, 720 detections,
roughly 15 FPS / 48 Hz motion. One search had 14° commanded yaw span versus
11.67° SDK feedback span and was visible to the user. This does not separately
validate normal nod recognizability, conversational expressive looks or Gemini.
**288 tests and changed-file Ruff passed.** App stop/ownership and enabled
holding were verified at 16:18:51 SGT. See the [trial evidence](measurements/attention-live-2026-09-20.md)
and runtime interface handoff (retired; in git history at 139f75a).

Primary-loop decision: `gemini-3.8-live-extended-thinking` receives near-real-time
vision for scene understanding and conversational decisions. MediaPipe owns local
face observations; the existing composer owns all motion. Gemini can propose a
bounded look or gesture but does not close the continuous face-tracking loop.

Dependency integration: the SDK requires NumPy >=2.2.5, but MediaPipe 0.10.18
requires NumPy <2. Keep the detector in a single local worker environment; see
the [resolver evidence and decision](library-verdicts.md). Set it up with:

```bash
uv venv --python 3.12 .venv-face
uv pip install --python .venv-face/bin/python -r tools/dev/face-requirements.txt
```

`REACHY_FACE_PYTHON` can point at an equivalent prepared environment. The worker
loads the pinned local `assets/face/` model, receives one 320x240 frame at a time,
and returns boxes/confidences. It has no SDK or camera access. Startup, inference
timeout and cancellation belong to the app. Existing GStreamer reads pull fresh
samples; receipt timestamps are not exposure timestamps. Combined Pi overhead remains acceptance work. The shared latest-frame relay for
Gemini is implemented and tested offline; its combined live acceptance is pending.

### First-slice delivery, 2026-09-20

- `reachy_attention.py` owns frozen observations, spatial target continuity and
  selected-target visibility. It does not infer identity/speaker or mutate ease.
  `FaceTracker` publishes one latest observation; `Motion.step()` consumes it.
- Fresh observations after a settling window update calibrated gaze. A brief
  miss holds continuity, a larger neighboring face does not steal attention, and
  sustained loss gets at most one eligible glance before a quiet hold. Gaze is no
  longer scaled by familiarity.
- Procedural look-aways have bounded travel/hold/return, a short-lived orientation
  reference and varied direction, dwell, size and antenna asymmetry. Selection
  includes stillness, is seeded, avoids immediate repeats and uses audible phase
  changes. Ordinary look expiry restores attention; interruption returns once;
  sleep/fault removes the obsolete return. The fixed thinking yaw offset is gone.
- Nod/pose accents suspend visual correction; tiny speech offsets can coexist
  with fresh tracking. Head-follow no longer overwrites an authored body-yaw
  channel. Existing clamps, slew caps and the sole motor writer remain in place.
- The private detector worker is prepared in `.venv-face`. Parent NumPy 2.2.6 and
  worker NumPy 1.26.4 ran together. A public portrait returned one face on each of
  15 local calls (3.06 ms roundtrip p95); blank frames returned none. This laptop
  smoke check is not a new Pi benchmark or a real-room accuracy measurement.

Validation: **251 app tests passed**, with 14 existing GI/pkgutil deprecation
warnings; changed-file Ruff and `git diff --check` passed. The suite was run
outside the sandbox to avoid its known thread-executor hang, with synthetic
devices/providers and the local worker only. `test_attention.py` covers misses,
stale frames, two-face continuity, nod coexistence, real 20 ms speech feeds with
the 1600 ms reserve, look/return, interruption, sleep precedence, seeded variance
and worker cancellation. These offline checks started no physical or Live/model
session; the subsequent supervised local check is recorded above.

### Refinement after the 6/10 trial

The attention target now follows a damped trajectory at the existing motor tick,
with an18degree/s speed and60degree/s² acceleration limit on that component only.
The old half-step target correction is removed; the2degree noise deadband and
fresh/settled observation gates remain. Authored nod/look/pose offsets retain
their own timing, and reacquisition starts from the commanded pose. The image
aim now uses65% of face-box height:38%/50% still looked too tilted back in human
trials. This lowers the apparent gaze without an accumulating pitch offset.
The final comparison accepted this framing; see the current status above.

After one second of stable ordinary attention, loss may arm a single local
glance: wait1.2seconds since last sighting, yaw14degrees toward the last-seen side,
travel1.2seconds, hold0.9, return1.2 to the saved pre-search orientation. A centered
face supplies no side, so stays quiet. No repeated bid until stable sighting
re-arms it. Authored looks/gestures, sleep, disabled tracking/motion, stale camera
data and zero expressiveness suppress search. Interruption cancels it. A face
found during the scan brakes the glance in0.3seconds before fresh settled
tracking resumes; a new spatial candidate still requires acquisition dwell.
This reuses `LookAway` and the sole writer, with no new scheduler or detector.

Validation after refinement: **264 tests passed**,14 existing deprecation
warnings; changed-file Ruff passed. Added delayed/noisy-camera pursuit,
acceleration/speed, reacquisition, once-only return/re-arm, active search
interruption, stale/disabled/lifecycle gating and lower image-framing cases.
The first refined trial used10degree/s,40degree/s² and an8degree glance. It exited
normally with1182 frames and1002 detections; user rated it7/10, better but too slow
and the glance/nod insufficiently pronounced. The current faster/wider settings
above passed the same264 tests. A90-second comparison then exited0 with886
frames,746 detections and no reported tracking fault; user liked the faster
following but still could not see the search/nod clearly. The nod remains the full
12degree/1.6second command; `--gesture-delay` delays only robot-test gestures so
they can be judged after startup/tracking settles. No nod amplitude claim is
inferred from gesture admission alone.

The next measured revision tried22degree/s,6Hz corrections and15Hz detection.
It passed266 tests and exited normally with1318 frames/1130 detections. Fresh
frame processing rose to~15FPS, motion stayed~48Hz. Nod commanded pitch span
12.55degrees versus16.67degrees SDK feedback; search requested once at16:06:21,
14degree commanded yaw span versus6.93degree feedback during the glance. These
are sampled SDK pose spans, not optical ground truth or a diagnosed motor cause.
User found it less responsive, gaze still high, search not visible. Current
control restores18degree/s and4Hz corrections while retaining15Hz capture; search
keeps14degrees with the longer timing above. Post-run ownership/holding verified
16:07:26. The subsequent 16:17 comparison accepted the restored/lower-framing
profile; its evidence is recorded above and in the trial notes.

`FaceTracker.get_frame()` supplies a timestamp-checked, non-consuming latest
frame to Gemini when tracking is active, avoiding competing camera readers.
The robot-test observer logs decision changes and commanded/feedback pose spans
without saving images/audio; regular live sessions do not run that observer.

Next layer: refine the existing speech offsets and their per-axis weights through
procedural and recorded-move handoffs. This first slice does not claim complete
speech-motion blending or fix the existing prosody onset-delivery limitations.
Standalone Gemini startup and shared capture ownership are implemented and tested
offline. Production supervisor wiring belongs to the isolated robustness agent.
Conversational character/expressive-look acceptance and combined worker overhead
on the Pi remain; the lifecycle review fixes below precede physical wake/sleep
acceptance.

Independent Muse, Claude and Grok CLI reviews (retired; in git history at 139f75a)
are now available. They propose a smaller glance-and-hold first slice and flag
unverified camera-pose timing; their recommendations remain under discussion.

User direction after review: **keep expressive look-aways in the first slice**,
including during Loopy's speech. Automatic look-aways are part of character
acceptance, not deferred behind continuous-tracking perfection. Their exact
selection and timing below remain design proposals.

## Small first layer

### Boundary with concurrent lifecycle work

The lifecycle agent delivered commit `a76b0e43e7842160d6871f9b1d3c700bdb1a9184`:
real audio/motion cancellation, body states/baselines and wake-up/wind-down paths,
validated offline. Its handoff (retired; in git history at 139f75a),
[body contract](body-lifecycle.md) and [runtime contract](runtime-supervisor.md)
now supply the integration boundary; do not duplicate them. Separate turn/task
lifetimes, production Live adapter wiring and the wake detector remain pending.

The author reports 224 passing tests for the isolated commit tree and 226 for its
then-combined working checkout, plus Ruff and offline demos. This attention
handoff review checked interfaces, not those test results independently. The
current checkout already includes the later `b1bb52c` comparison commit; preserve
newer shared changes rather than restoring the runtime commit's whole files.

- Lifecycle work owns the named body baseline and whether ordinary attention and
  expression may run. Wake-up, wind-down and the tucked sleep hold take precedence
  over face tracking, looks, invitations and conversational idle poses through the
  existing composer. Preserve higher-priority physical fault handling.
- Attention work owns detector observations, target continuity and expressive
  look-away/return beats while the body permits them. Observation may continue
  during a lifecycle transition, but cannot pull the head out of a tucked pose
  or change cloud-session state.
- Revoking conversational output cancels its queued and active gestures, including
  any scheduled return from a look-away. The resulting body target comes from the
  current lifecycle mode: interruption while awake returns to attention; wind-down
  continues toward sleep. A useful background task can survive speech interruption
  according to the lifecycle agent's task policy, without continuing its old bit.
- A waking body and a ready cloud session are separate facts. Attention resumes
  only when the body permits it; cloud availability alone cannot interrupt the
  wake routine. Physical tucked pose alone does not prove cloud resources closed.
- The sleep baseline has one owner. Future dreaming antenna accents can be small
  local offsets around it through the same composer; future snoring uses the same
  audio-output owner. Neither needs a cloud session or another motor writer.

Use the delivered interfaces:

- `motion.body.snapshot` provides frozen `state`, `phase`, `baseline` and
  `generation`. Ordinary attention composes through the existing awake expression
  path only (`BodyState.AWAKE`, also respecting enabled/paused/parking gates).
  Other body states override that path. There is no separate attention-permitted
  flag to keep synchronized.
- `RuntimeOutputs(supervisor, audio, motion)` binds one output revoker; its
  `watch()` follows lifecycle snapshots without draining semantic effects/results.
  Binding initially holds the supplied body pose; it is not a late attachment
  mechanism for an already active robot session.
- `outputs.motion(effect, ...)` uses existing semantic actions and per-channel
  leases. A new valid nod/look preserves ongoing prosody and compatible held
  channels; expiry only releases the original owned behavior. This resolves the
  ordinary-action-versus-revocation concern raised during attention design.
- Actual scope revocation calls `Motion.revoke_outputs()` and
  `AudioBridge.request_interrupt()`. Keep `finish_flush()` in teardown. Future
  look-away return work and refined speech offsets must participate in that same
  revocation, never survive through an independent timer/queue.
- Future local sleep cues can retain `body.sleep_generation` and recheck
  `body.permits_sleep(token)`. Cloud closure, body commanded arrival, measured
  physical arrival and motor torque remain separate facts.

No second supervisor or general priority broker. The runtime agent's completed
cross-review (retired; in git history at 139f75a) confirmed
two outstanding lifecycle issues: premature antenna unfolding on wake-to-sleep
reversal, and explicit sleep after provider fault leaving the body held. Repair
and test these before physical lifecycle acceptance. They do not prevent offline
attention implementation; preserve the delivered scope and cancellation APIs.

Joint acceptance: sleep during an expressive look-away must cancel its return;
a visible face must not undo the tuck; wake must not replay the old gesture; a
spoken interruption while awake must return attention without unnecessarily
cancelling a still-useful background task once the pending turn/task split is
implemented. Current `Supervisor.interrupt()` still invalidates jobs as well as
outputs; do not claim task preservation yet. New tucked/wake poses still need
supervised physical acceptance; this note starts no robot activity.

### Data flow

Keep the existing `Motion` / `Expression` composer and sole `set_target()` writer.
Use a latest observation for continuous visual attention and the existing bounded
action path for discrete live-model proposals. Do not put every camera update
into the live model's effect queue or make cloud responses necessary for tracking.

```text
camera → detector → latest face observation → local attention ─┐
microphone activity / scheduled audible playback ──────────────┤
live semantic actions → supervisor scope/expiry gate ──────────┤
                                                             ↓
                                               existing motion composer
                                                             ↓
                                                   one motor writer
```

Use the current `Scope(epoch, revision)` and effect admission/consumption checks
when wiring the supervisor. These are available offline contracts, not already
connected production behavior. Camera observations have their own capture time
and sequence; they are not conversational requests invalidated by every interrupt.

## Separate three facts

**Visibility:** visible, briefly missing, absent. A timestamped latest observation
contains candidate boxes/confidences and image coordinates. Keep a selected target
through short occlusion; on prolonged loss release gaze toward a quiet hold.
Use a small local box-position/overlap association, not an identity-recognition
system. Prefer the current plausible target over switching to the biggest face
every frame. Do not label the selected face as the speaker without evidence.

**Engagement:** whether Loopy is in an addressed interaction comes from the
conversation lifecycle and audio/turn activity. A face disappearing does not
end a conversation; a face appearing does not open a cloud session. Expose visual
presence separately from the supervisor's QUIET/LISTENING/RESPONDING phase.

**Familiarity:** conversation-level ease, not a face detector's identity verdict.
Brief misses and local target reacquisition cannot reset it. Explicit evidence of
a new interlocutor can change it. Retention across separate conversations remains
a later policy; do not add persistent identity or memory here.

## Composition on this body

Reachy has no independently moving eyes. Looking is visible head motion; do not
chase pixel noise or fake eye saccades by twitching the whole head. Compute gaze
from camera geometry, while treating exposure-time head-pose alignment as
unverified. In the first slice, hold the gaze baseline during authored head
accents and use fresh observations after settling; do not steer from stale
image errors or assume current commanded pose is exposure-time compensation.

| Situation | Gaze and expression contract |
| --- | --- |
| User speaking | Head yaw/pitch mostly retain the selected attention target; antennas, modest roll/height and stillness carry expression |
| Nod or invitation | Small authored head accent around the current gaze target; reduce visual correction during the accent so tracking does not erase it |
| Expressive or explicit look-away | Temporarily own gaze with an expiry; detector keeps observing; return smoothly, then refine toward a fresh target |
| Expressive held pose | Preserve the pose's existing gaze policy; an interruption releases its gaze override and cancels the old bit |
| Face briefly missing | Hold continuity, reduce confidence; no new-person event or repeated greeting |
| Prolonged absence | Release toward a quiet local hold; conversation remains possible via audio |

Use existing clamps and slew limits after composition. Antennas are expressive
channels, not tracking actuators. Base yaw can follow sustained orientation later;
do not recruit it for every correction or compete with a gesture's body channel.
Head translations remain small expression offsets, not locomotion or reaching.

## Variance without more machinery

At a meaningful transition, choose from a small weighted set including a silent
hold. Vary hold duration, response delay, antenna asymmetry and modest amplitude
within already accepted bounds. Keep the choice stable for the beat and avoid
immediate repeats; seed randomness for offline replay.

Listening favors stable attention and occasional small acknowledgment. Speaking
can allow more look-away/check-back variation at actual audible boundaries. Care
and joint work favor quiet attentiveness; play can be broader. Familiarity scales
the tendency, not camera confidence. Tracking deadbands and association remain
deterministic. No independent periodic random head-motion loop or new mood engine.
Exact probabilities, durations and amplitudes remain tuning proposals.

## Expressive look-aways belong in the first slice

Use a small `look → hold → return` beat through the existing composer. Examples:
a brief upward/aside glance while working through an answer, a dry sideways look
followed by a check-back, or a contented glance elsewhere while waiting. Vary
direction, dwell and antenna lead at beat selection, then hold the choice. Include
staying with the person; do not trigger a look on every turn or run a periodic loop.

The live action stream may propose a look during speech; it need not wait for the
utterance to finish. Phrase-specific timing requires a real phrase/audio alignment;
use scheduled audible turn phase when only that is available. A packet boundary
or arriving transcript is not a dramatic beat. Listening favors attention, with
fewer and smaller departures; care/work favor the quiet variants.

Tracking yields yaw/pitch for the whole authored beat. If the camera turns away
from the face, treat the resulting visibility gap as expected self-motion, not
proof the person left. Preserve engagement and ease without claiming continued
visual contact. Keep a short-lived pre-look settled head orientation as a
provisional return point (not stale image coordinates). Return toward it smoothly,
then refine with fresh evidence; if it has expired or no target reappears, hold
quietly rather than search repeatedly. An interruption cancels the remaining bit
and starts the return to attention immediately through the existing slew limits.
The interrupted bit does not resume. Return timing and target retention need
physical acceptance, especially when the person moves during the look-away.

## Live action contract

Reuse existing semantic tools first (`nod`, directional look, `track_face`,
`play_invite`). The local composer decides how to realize them with the current
target and interaction phase. Avoid exposing joint trajectories to the model.
Retain scope, expiry and deduplication on delayed actions; check them again at
dispatch. A queued receipt is not physical completion.

Speech-linked accents follow the existing scheduled audible playback clock, not
transcript or packet arrival. Automatic turn-end gestures remain conditional on
the turn still being current. An interruption cancels pending/active old gestures,
blends into listening and never restarts an interrupted invitation. Existing
once-per-session/no-repeat-when-ignored invitation rules remain in force.

Send the live model concise visual state changes or a current summary when useful,
not every detection. Describe uncertainty honestly: presence, position and recent
loss are available; identity, emotion and who is speaking are not established by
this detector. The model can propose a temporary attention change, but cannot
rewrite observed visibility or familiarity directly.

## First slice and physical acceptance

1. Replace the detector and publish observations without expression mutations.
2. Add the small visibility/target-continuity policy; preserve conversation ease.
3. Feed its gaze target through existing expression composition, including
   expressive/explicit look expiry, nod coexistence and interruption cancellation.
4. Tune a few expressive look-away/return and held-attention variants within this
   same first slice, after the ownership transitions work.

Replay face dropouts, two candidate faces, stale observations, a look-away followed
by interruption, and an invitation interrupted during its hold. Verify no identity
claim, ease reset, target oscillation or stale action replay. Then inspect normal
light tracking quality and motion with the user: a nod stays recognizable while
tracking, short occlusion feels continuous, and Loopy can look away and return
without appearing mechanically locked to a face. Keep this separate from provider
selection, supervisor implementation and on-robot deployment work.

Explicitly accept an expressive look-away during speech, expected face loss from
the look, the person's movement while out of view, and interruption during the
away hold. The result should read as a deliberate aside and attentive return.

## Stretch bonus: speech-driven head motion

User requested gentle output-speech-driven movement suggesting the physical
rhythm of speaking. Keep this as a stretch refinement of the existing prosody
path, separate from the required expressive look-aways. No new lip/eye mechanism,
model, audio consumer, delay line or motor writer.

Current code already feeds scheduled audible PCM into `Expression.hear_playback`
and `Prosody`. It uses upstream `SwayRollRT` for voice/loudness-modulated sway,
has an onset-triggered `beat_nod` path, and estimates an F0 slope. The F0 slope
is carried in samples but currently has no motion consumer. These are code
observations, not acceptance of the proposed speaking style. The upstream sway
uses oscillators scaled by loudness, so perceived naturalness still needs tuning.

Start with a smoothed speech-energy envelope and selected emphasis pulses:
small head pitch/height accents with gentle settling into the current held pose.
Measure relative dynamics in the output PCM; changing the speaker volume control
should not make every sentence more emphatic. Use sparse accents and short holds
rather than one nod per syllable. Rising/falling *vocal pitch contour* may later
bias a very small tilt/lift if the existing estimate is stable; ignore unreliable
or unvoiced estimates. Raw acoustic frequency must never become a mechanical
oscillation frequency. These motion mappings are design suggestions, not measured
human speech-motion laws or validated amplitudes.

Compose this as a low-amplitude secondary offset around the current gaze or
expressive look-away. Deliberate gestures and lifecycle routines retain priority;
speech motion can be attenuated during a larger nod or look transition. Do not
classify every tiny speech offset as a large head accent and thereby suspend
visual updates for an entire spoken reply. Settling removes the speech offset;
it does not return the whole head to neutral or cancel the expressive hold.

User clarification: interpolate speech movement with movements queued by other
parts of the loop. At each existing motion tick, evaluate the active base/gesture
trajectory and the due speech offset, smoothly blend their weights, then enforce
the final pose constraints. Queued future actions do not contribute early. A new
look or posture begins from the current composed pose; no neutral reset, abrupt
weight switch, or replay from an obsolete pose. Preserve velocity continuity at
handoff where the existing interpolation supports it; a slew cap alone is not
proof that the result will feel smooth.

Compatible motion can coexist: speech accents ride along a look-away trajectory
or held pose. When an authored nod uses the same axis, lower the speech component
on that axis and restore it gradually afterward. Keep one active primary per
conflicting channel and small secondary offsets; do not average incompatible
targets or sum every queued action. Adding an ordinary valid motion action must
not flush ongoing speech/prosody as if an interruption occurred. Actual revocation
still removes obsolete work immediately, with the body following its bounded
transition into the current mode. Apply the same composition contract when
recorded takes are enabled rather than assuming they pass through the procedural
expression path. No extra queue or general animation framework is needed.

Accept a spoken look-away followed by another queued pose, a nod during speech,
and interruption or wind-down mid-transition. There should be no snap, doubled
nod, speech-motion restart on ordinary action admission, or stale return gesture.

Align motion to the existing admitted, scheduled audible playback. Interruption,
sleep and cancelled output revoke the pending prosody too; future snoring or
non-speech sounds should not automatically activate conversational speech motion.
Verify real small PCM feeds, skipped motion ticks and once-only onset delivery
when implementing, in addition to smooth onset/offset and interruption. Then
compare the same short utterances with the refinement on/off: quiet statement,
emphasis, rising intonation, pauses and a spoken look-away. The user judges
whether it reads as gently speaking rather than bobbing. Measure incremental
on-Pi processing cost; the face benchmark did not validate this refined path.
