# Visual sensor dashboard — 2026-10-11

The approved dashboard preserves the 768x432 camera inside a 768x768 Live
payload, with measured Loopy pose, approximate camera view, calibrated-only
sound direction and recent voice lanes below it. Person/voice aliases replace
internal tracker IDs. The native camera geometry remains available to ER and
tracking. Floor projection and focus/exposure tuning remain deferred.

## Implementation evidence

- 216 focused Python tests passed, including JPEG/PNG wire-byte equality with
  the operator preview, square dimensions, native ER geometry, immutable camera
  pixels, URDF antenna mirroring, stale measurements, alias resets, echo and
  calibration gates, qualitative summaries, and full local telemetry recording.
- Ruff passed for modified Python. Viewer JavaScript passed `node --check`.
- Synthetic constant-image rendering (50 runs, native overlay plus square JPEG95):
  median 9.51 ms, p95 11.69 ms. This isolates rendering, not end-to-end camera
  latency or an attended real-scene performance verdict. The prior HUD latency
  gap remains deferred by the user.

## Interpretation probes

Gemini 3.8 Live extended thinking, MEDIUM thinking and medium media resolution;
two seconds of ingestion time before each question. One sample per case is
diagnostic smoke, not an accuracy estimate or an unbiased model comparison.

The initial paired probe used a fixed recorded camera frame with synthetic
telemetry. Legacy HUD answered 12/12; initial dashboard answered 10/12, missing
head-down and folded-antenna direction. No improvement claim is supported.

Arrows, a side-view head-tilt inset and short qualitative labels improved those
readings, but further synthetic-only runs still showed occasional antenna and
overlap mistakes. Voice bars were stacked on a shared time axis. Concise context
now repeats head tilt, head-relative antenna direction and computed recent
overlap in words/booleans; raw angles remain in local recordings. Face/voice
association stays explicitly unknown.

Automatic approval review rejected a repeat upload of the recorded camera
image. Subsequent probes use only generated geometric shapes and simulated
sensor values; no recorded imagery or telemetry is read or uploaded by them.
Probe artifacts and intermediate results are in `/tmp/loopy-dashboard/`.

Final synthetic-only smoke: 10/10 correct (head yaw left/right, pitch up/down,
antennas up/down, sound left/right, overlapping speech, unknown face/voice
association). This includes the concise context and follows iterative tuning;
it is not a held-out comparison or physical calibration result.

## Managed loading

Normal manager restart completed asleep, preserving saved settings revision14.
Session: `~/loopy-data/sessions/20261011T074814Z-managed/`. Runtime reports
`dashboard-v1`, SDK view geometry, 768x768 output, no host/local/health or
perception faults, and unaccepted calibration. Downloaded actual local JPEG
preview is 768x768. HUD notes contain separate full and Live contexts.
This verifies loaded rendering while asleep; it does not establish attended
camera quality or live conversation delivery after this restart. No wake was
issued. Existing JPEG95, MEDIUM thinking and medium media resolution persist.

## User preview

`/tmp/loopy-model-view/watch-loopy.html` contains 20 reconstructed square frames
at their original cadence, rebuilt from original camera images and matching
recorded sensor contexts in session `20261011T070438Z-managed`. These dashboard
images were not sent in that original session. The original sent-frame replay
is preserved as `watch-loopy-original.html`; `dashboard-manifest.json` stores
source paths, contexts and hashes. No media is committed to Git.

Sound direction remains unknown in the replay because calibration is not
accepted. Track names reflect tracking continuity rather than person identity.
Physical pose correspondence, directional calibration and live conversation
remain attended acceptance work.

## Readability revision after operator replay review

Dashboard v2 removes repeated pose/silence headers, uses uppercase Duplex text,
moves person badges below boxes, and replaces `VIEW SOUND` with direct camera
and torso arrow labels. Signed measured degrees appear for head yaw/pitch/roll,
torso yaw and antenna joints. Three horizontal bars estimate remaining command
room from the existing clamps and shell model, holding other axes fixed; a
one-degree contiguous scan stops at the first rejected candidate. Percentages
use the commanded pose and current allowed span, while readouts use measured
pose. Unknown/invalid command geometry abstains. This does not change motor
targets, limits, gains or control authority.

Frame104's second voice was a170ms,0.548 mean-activity interval; the first was
950ms at0.951. The publication gate now requires mean score0.65 after merging,
retaining the80ms minimum and strong overlap. The original model logits gate
is unchanged. Raw replies are recorded as `diarization_raw` notes so rejected
evidence remains available. Rebuilt replay applies this same publication gate
to the saved intervals and retains original sensor evidence in its manifest.
This fixes that labeled false positive; broader accuracy is still untested and
quiet real activity can be filtered out.

The direction poller reported speech=false in this frame, independently of
diarization. Calibration is also unaccepted. No direction was invented from a
speaker ID: recent voices now show `DIRECTION UNCALIBRATED` when appropriate.

Validation:227 focused regression tests passed, followed by20 HUD/recorder
checks including a newly added raw-reply preservation test. These sets overlap;
their counts are not additive. Ruff and viewer JavaScript syntax checks passed.
Managed restart completed asleep with revision14 preserved in session
`20261011T115025Z-managed`; `dashboard-v2`, score0.65 and no host/perception/
diarization faults verified. Local JPEG preview downloaded as
`/tmp/loopy-dashboard/deployed-v2.jpg`. No model API calls or wake issued for
this revision; live interpretation and acoustic acceptance remain untested.

Frame-label follow-up: `FRAME N / X.X MIN AWAKE` replaces the abbreviated frame
tag. First engaged camera observation anchors the live monotonic timer; sleep
clears it, while scope-only changes retain it. Replay reconstructs the start
from recorded engaged-state samples.38 focused checks passed, plus Ruff and
viewer JavaScript syntax checks. Loaded asleep in `20261011T115803Z-managed`
with saved revision15 preserved; local preview includes the timer context
(unknown/omitted while asleep). No wake issued.
