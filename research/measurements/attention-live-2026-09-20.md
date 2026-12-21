# Local attention and nod trial — 2026-09-20

The user was present and confirmed Loopy was upright with head and antennas clear
for a two-minute local face-tracking/nod check. Technical execution completed;
the user rates tracking6/10 and requests refinement. Nod visibility was not
separately confirmed in the feedback.

Checkout HEAD: `6aaad3bf5eaf444a04c4a1461df6c4b8dfee3319`, with uncommitted
first-layer attention changes and other preserved shared work. MediaPipe 0.10.18
ran in the prepared laptop `.venv-face` worker; the robot supplied WebRTC media.
This was not a Pi-hosted application benchmark or a Gemini conversation.

Command (no model connection or `.env` loading in robot-test mode):

```sh
GST_PLUGIN_PATH="/opt/gst-plugins-rs/lib/x86_64-linux-gnu${GST_PLUGIN_PATH:+:$GST_PLUGIN_PATH}" \
MPLCONFIGDIR=/tmp/loopy-attention-mpl \
.venv/bin/python main.py --robot-test --seconds 120 --gesture nod \
  --no-moves --no-cue-llm --playback-buffer-ms 1600
```

## Execution and evidence

All times SGT. Preflight15:32:34: expected hardware ID `configure-your-reachy`,
daemon ready/no backend error, local lock free, no managed app, motors already
enabled, volume100. The first process exited1 at15:33:07 before Motion started:
`Speaker stream did not become steady (0 packets/s); reconnect before starting conversation`.
Cause was not established. A fresh15:33:29 preflight confirmed the same state.

One reconnect succeeded: media ready15:33:50 at97 speaker RTP packets/s;
`Gesture nod: Queued nod.` at15:33:53 after settling. This confirms admission,
not measured nod amplitude. The user was cued to move left/right and briefly
cover/uncover their face. No room images or audio were saved.

The configured120-second test exited0; the final log at15:35:48 reported:

- Camera frames1166; face detections1026. These are cumulative counts, not
  ground-truth detection accuracy or proof of selected-target continuity.
- Latest periodic motion rate47.9Hz; camera increments around99 frames per
  ten-second report. No watchdog/tracking fault or inference timeout was logged.
- Ease rose0.29 to1.00 across periodic reports without a logged reset. No
  frame-level visibility/occlusion transition trace was captured.
- Mic116.2seconds, peak0.99997, dropped-frame counter285 already present in the
  first report and unchanged thereafter. No speech was generated or played;
  this run supplies no speech continuity, barge-in or acoustic acceptance.

Post-stop15:36:07: identity still matches, daemon ready/no backend error, lock
free, no managed app, volume100, motors enabled. The app exited and retained
motor torque to support the head. No torque/gain changes or sleep/wake routine.

## Human feedback and next refinement

User feedback:

> i'd rate it 6/10 but it does work
> feels a bit jittery when i move my head around and it tries to follow
> the face is tilted upward a tad more than if a "person" was looking back at me
> finding my face again after hiding and re-appearing is ok but not super fluid

They also asked whether sustained face loss should trigger a short scan and
return if nobody is found. This is a design question; no search routine was
implemented or physically tested in response.

Code inspection found correction targets change at most4Hz, halfway toward the
latest estimate, while the motion-speed gate pauses corrections during movement.
Those discrete corrections are a plausible contributor to stop/start following;
no synchronized frame/pose trace was captured to establish a cause. Current aim
is at38% of face-box height, an approximate eye location. The reported upward
bias needs a framing/calibration adjustment and a visual check, not an assumed
detector failure.

Next pass: smooth attention-target transitions while retaining stale-frame and
authored-motion gating, lower the apparent gaze, and ease into reacquired gaze
from the current orientation. A proposed subsequent reacquisition gesture would
wait through brief occlusions, glance once toward the last-seen direction, then
return gently to the saved conversation orientation if still absent. Seeing the
face again would blend back to tracking. It must not trigger from an intentional
look-away or repeat while the person remains absent. No full search subsystem.

Remaining acceptance includes clear normal nod visibility and the refinements
above. Expressive look-aways, speech-motion blending, multiple faces and Gemini
integration were not tested.

## Source hashes sampled immediately after the run

SHA256 (not a complete frozen snapshot of the shared checkout):

| Path | SHA256 |
| --- | --- |
| `main.py` | `2cfaec5633c654c64c97d92c7f4724dbf304f85d8c44b119c80243f5125271df` |
| `reachy_attention.py` | `e85df0dad60f17d88223274c3efba9657fc55784398248d8d08175bfcd6a7e00` |
| `reachy_face_worker.py` | `7143e1c0745f43a39ed46a587d96cc00acbb1c53aee665000326cff85d51ce8a` |
| `reachy_motion.py` | `1ff6807775ffe9c46f0a415f1cbbbe9515416fb61eaa8fbf36c00a29f0d49e81` |
| `reachy_expression.py` | `b5a100e7e851e8cb8a4cc07948edaec07494896f6adca555d99d5c20cd5e250a` |
| `tools/dev/face-requirements.txt` | `ee4c2b71efeef396972e75ee5bebfc0340928c7e9788ab3fb522bad6f3774429` |
| `assets/face/blaze_face_short_range.tflite` | `b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f` |

## First refinement comparison — 15:49 SGT

User approved the refinement after the6/10 feedback. Attention used damped
following limited to10degree/s and40degree/s²; image aim moved from38% to50% of
face height. Sustained loss could trigger one8degree glance (0.8s travel,0.4s
hold,0.9s return).264 offline tests and Ruff passed before physical comparison.

Same120-second robot-test command as above. Preflight15:48:11 was healthy/free,
motors already enabled. Initial session60011 exited1 at15:48:36 before motion:
GStreamer reported a signalling receiver gone and speaker RTP remained0packets/s.
Fresh preflight15:49:02 confirmed healthy/free/holding. One reconnect succeeded,
session36994: media ready15:49:21 at96packets/s, nod queued15:49:24.

User feedback:

> better, 7/10. following speed still low, i think i did see the single search glance and the nod but it wasn't wide enough nor pronounced

This is partial acceptance, with qualified recognition of glance/nod. Gaze
height was not separately rated. Final15:51:18: exit0,1182 frames,1002 detections,
latest motion rate47.9Hz, no reported tracking fault. Mic115.8seconds, peak1.0;
282 dropped mic frames already present in first report, unchanged subsequently.
No generated/playback speech. Stop verified15:51:37: identity matches, ready/no
error, free lock, no managed app, volume100, motors enabled supporting the head.

Source SHA256 sampled during this run:

| Path | SHA256 |
| --- | --- |
| `main.py` | `2cfaec5633c654c64c97d92c7f4724dbf304f85d8c44b119c80243f5125271df` |
| `reachy_attention.py` | `3f90ba4f15dcb96cbf5af568b04b9ef51c07ecacda71336296be17653256f497` |
| `reachy_motion.py` | `ee3595293717a026feedfce41e69c763fb58576154c5d79ec2e8bbbe53274c1e` |
| `reachy_expression.py` | `7a1382e76691efc23ed5ea3ea81d6fc3560ef11d938012454db75eba1ebbbea9` |
| `test_attention.py` | `b322ab8c14836e93c72a718ac1f5fc61145194b88b3b1b7a11041bc2d368af52` |

After this feedback, attention speed/acceleration increased to18degree/s and
60degree/s² with its corresponding observation-motion gate, and glance widened
to14degrees (1s travel,0.55s hold,1s return).264 tests and Ruff pass again. No
general motor slew/clamp, torque or gain changes. Nod command was confirmed
full12degrees/1.6seconds in code; a robot-test-only `--gesture-delay` option allows
later visible demonstration before considering any waveform/amplitude change.

## Faster/wider comparison — 15:55 SGT

Same local command with `--seconds 90 --gesture-delay 12`. Preflight15:54:34:
expected identity, ready/no error, free lock, no managed app, enabled motors,
volume100. First connection succeeded; media ready15:55:17 at96packets/s.
Session66458 queued the normal12degree/1.6second nod at15:55:32, after the user
was cued to watch it. Attention18degree/s,60degree/s²; one14degree search glance.

Exited0 at15:56:46:886 camera frames,746 detections, latest motion47.8Hz, no
reported tracking fault. Mic86.9seconds, peak0.96255, dropped frames854. In this
local test the incoming mic queue is consumed only after the delayed gestures;
the counter rose496 to854 during that initial period, then stayed unchanged.
No generated or played speech; these numbers do not validate audio continuity.

Verified15:57:03: identity matches, daemon ready/no error, local lock free, no
managed app, volume100, motors enabled to support the head. Process inspection
found no remaining robot-test app or face worker. No torque/gain/lifecycle changes
or saved room media. Human feedback:

> search glance not noticeable, did it happen? delayed nod also too subtle if happened. faster is much better, scope for a wee bit faster still and a smidge higher fps if possible

The logs prove nod admission but did not record search decisions or measured
gesture spans. No claim that the glance visibly executed is justified.7/10
applies to the prior10degree/s,8degree-glance revision only.

Source SHA256 sampled during this run:

| Path | SHA256 |
| --- | --- |
| `main.py` | `7ccec1b17b5c2a838a7adfa2bf536eb2f9b352a16a8a4ca14b6b3b9b449df27b` |
| `reachy_attention.py` | `71d0bf6ce50dc71f2560b68e3d3fffec85baad820f4f22344167e4c42a8b9bbc` |
| `reachy_motion.py` | `a649934435a7b9368a12adae070e19d8c60475e806b516716b8e5ee568350a50` |
| `reachy_expression.py` | `7785e778fbc2667a1d75c790633bec00472dcaf6be799ee946f2915914805d38` |
| `test_attention.py` | `fb72c345dd65cb21f5f8331007790c2df32d1707592f13d8e77927266aa9ad26` |

Next measured revision: attention22degree/s,60degree/s², visual corrections up
to6Hz, detector polling up to15Hz on fresh samples. Nod12degrees and search14degrees
unchanged. Local robot-test observer records search admissions/visibility and
commanded versus cached SDK feedback pitch/yaw spans at20Hz; no second writer.
It also drains test mic input during the gesture delay. Initial offline suite
attempt timed out(exit124); verbose retry with stack-dump/kill deadlines passed
266 tests in9.90seconds with14 deprecation warnings. Ruff passed. The intermittent
stall was not reproduced or diagnosed by that successful retry.

## Measured15FPS comparison — 16:05 SGT

Preflight16:04:58 was healthy/free, enabled motors, volume100. Same90-second
local command with delayed nod. Session5323 connected first attempt: media
ready16:05:19 at96packets/s. Final16:06:48: exit0,1318 camera frames,1130 detections,
~147–148 frames per ten-second report (~15Hz), motion47.8Hz. Mic86.8seconds,
9 dropped frames already present in first report and unchanged; local observer
now drains the test mic queue during delay. No speech/model/audio-quality test.

Measured gesture evidence (20Hz sampling of commanded pose and cached SDK pose
feedback; not synchronized external optical measurement):

- Nod queued16:05:33.31 samples: commanded pitch span12.55degrees, feedback16.67;
  commanded pitch[-12.50,0.05], feedback[-20.68,-4.01]. No measured weak-nod
  conclusion follows from these spans; its visual recognizability remains poor.
- Face lost at16:06:20, last box center0.795, search armed, no listening signal.
  Exactly one search admitted16:06:21 and finished16:06:23.50 samples: commanded
  yaw span14.00degrees versus feedback6.93. Pitch stayed near the upper-tilt
  command bound[-30.00,-29.35], feedback[-32.83,-31.22]. This is a limited-pose
  observation, not a diagnosed collision, gain issue or hardware fault.
- No repeated search during absence. Face visible again16:06:30; search count
  remained1. No watchdog fault. Earlier in the run the detector retained a face,
  so search was appropriately not requested.

User feedback:

> gaze is still tilted a tad too back/upward. it feels less responsive than before. no search movement afai could see

Stop verified16:07:26: expected identity, ready/no error, free lock, no managed
app, volume100, motors enabled supporting head. No gain/torque/vendor changes.

Source hashes sampled immediately afterward:

| Path | SHA256 |
| --- | --- |
| `main.py` | `06746295b31ee709c6c42b4b2ba7d7b9e4eaaf539c781800fa86549718722f2f` |
| `reachy_attention.py` | `bd2fd4f1481169749712d62faeefa8c19825f151e59cba8076f78605b4546fc4` |
| `reachy_motion.py` | `e5d9df430d057ac83ec23761a2054bccd21ca51d11b10d0f167346be859f0e29` |
| `reachy_expression.py` | `7785e778fbc2667a1d75c790633bec00472dcaf6be799ee946f2915914805d38` |
| `test_attention.py` | `533ed059a2abec44b8a0403688095e281e43cd1f4239b385a172c099a97db4b8` |

Subsequent offline refinement restores18degree/s and4Hz corrections, retains
15Hz detector polling, changes face aim50%→65%, and lengthens the14degree search
to1.2s travel/0.9s hold/1.2s return. Installed SDK ray geometry was inspected and
already excludes camera translation from the direction calculation; no vendor
edit or guessed calibration-offset workaround. Current framing/timing still
needed human comparison, completed below. Separate Gemini startup wiring was
delegated per user and is now complete offline.

## Accepted lower-framing baseline — 16:17 SGT

User verdict after the final comparison:

> yes to all. let's lock it in. is it safe to make it faster?

The question specifically covered lower framing, following feeling closer to the
earlier good run, and visibility of the longer search from the side. Preserve
18°/s attention speed, 60°/s² acceleration, 4 Hz corrections, 15 Hz detection,
65% face-height aim, and a single 14° search with 1.2 / 0.9 / 1.2 s timing.
No further speed increase has been applied. A future 18→20°/s comparison can
change speed alone, retaining acceleration, cadence, bounds and motor gains;
it has no physical acceptance yet. The previous 22°/s plus 6 Hz correction run
felt worse, so increasing speed alone cannot promise better responsiveness.

Preflight 16:16:42: expected identity, ready/no error, free lock, no managed app,
volume 100, motors already enabled. Command, in the prepared media environment:

```bash
.venv/bin/python main.py --robot-test --seconds 60 \
  --gesture nod --gesture-delay 12 --no-moves --no-cue-llm \
  --playback-buffer-ms 1600
```

Session 79636 connected on the first attempt; media ready 16:17:05 at 96 speaker
RTP packets/s. Local robot test only: no model/cloud calls or saved room media.
The robot-test observer sampled commanded pose and cached SDK pose at 20 Hz;
these are not synchronized optical measurements.

- Normal nod queued 16:17:18, 31 samples: commanded pitch span 11.8° versus
  feedback 7.68°. Command pitch [-17.48, -5.67], feedback [-21.33, -13.65].
  Commanded yaw span 0°, feedback 12.5°; these windows include residual movement
  and coupling, so they do not establish an isolated nod response or diagnosis.
- The first absence at 16:17:11 had last box center 0.52; no directional search
  was requested for this centered disappearance.
- Later loss had last box center 0.777: missing 16:17:26, absent 16:17:27.
  Exactly one search ran 16:17:27–16:17:30. Across 64 samples, commanded yaw span
  was 14° versus feedback 11.67°. Commanded pitch span 1.3° versus feedback 4.34°;
  command pitch [-24.03, -22.73], feedback [-28.99, -24.65]. The user saw the
  search. Posture also changed between trials; the larger measured response
  cannot be attributed solely to the longer timing.
- Face visible again 16:17:34; no repeated search. Final 16:18:05: exit 0,
  877 frames, 720 detections, roughly 148 frames per ten seconds, motion 47.6 Hz.
  Mic 57.9 s, 14 dropped input frames already present in the initial counter;
  no output speech, so this is not a speech-continuity check.

Final verification 16:18:51 SGT: hardware ID `configure-your-reachy` matches, daemon
ready/no error, app lock free, no managed app, volume 100, motors enabled holding
the head. Application stopped; not torque-off or power-off. No gain, torque,
vendor or lifecycle changes. No further physical session started.

Combined tree validation before this trial: **288 tests passed**, 14 existing
GI/pkgutil deprecation warnings, 10.00 s; changed-file Ruff passed. Gemini default
startup and shared camera relay were included in those offline tests. General
nod visibility, conversational expressive looks, Gemini integration, full speech
blending, multiple faces and wake/sleep remain separate acceptance cases.

Source SHA256 sampled immediately afterward (not a complete checkout snapshot):

| Path | SHA256 |
| --- | --- |
| `main.py` | `1bc609a71e711f698365d9d9de4b5ffc8e08a9d6206f2796417fb539e436684e` |
| `reachy_attention.py` | `71d0bf6ce50dc71f2560b68e3d3fffec85baad820f4f22344167e4c42a8b9bbc` |
| `reachy_motion.py` | `e7bb2fec2faf1bd63090f2eabeba10de6fce38fac46a6e8ebc07ac54e3d56f9f` |
| `reachy_expression.py` | `01d892f7401eb1198faaca0fd8bcaedf4d2ac84f44d54784b56ccabe997a0520` |
| `reachy_face_worker.py` | `7143e1c0745f43a39ed46a587d96cc00acbb1c53aee665000326cff85d51ce8a` |
| `test_attention.py` | `037c5ddedb0b84d408d0e10b5a30a42f9be4057264fdf65daa2798614397905c` |
