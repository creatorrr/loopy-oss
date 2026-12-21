# Loopy perception HUD

## Current Live dashboard — 2026-10-18

Gemini Live receives a 768x768 canvas: a 768x432 camera region above a measured
pose drawing, top-down view diagram and recent voice activity. Camera
pixels are resized before composition; the completed square is not resized
again. JPEG quality95, optional PNG compression6 and 1/0.5 FPS pacing follow
the current video settings. Native camera-coordinate consumers (including ER)
keep the native JPEG and its own frame context.

The camera has five degree labels on each ruler, positive right/up: horizontal
`-40, -20, 0, +20, +40` in a dedicated 44-pixel HUD row below the camera; vertical
`+30, +15, 0, -15, -30` at the camera's left edge. There are no tick marks or
center crosshair. Locations are computed from native SDK intrinsics/distortion
at initialization; labels outside the actual field of view are omitted and
unknown geometry has no ruler. These are camera-relative angular offsets,
not absolute `look_*` targets or guarantees of available movement. The pose/view
panels are compacted below the ruler; the final canvas remains 768x768.

Displayed head-turn, head-tilt and torso degree readouts use positive right/up
as well. Native SDK telemetry, geometry, motion limits and motor commands keep
their existing conventions; the display boundary converts signs explicitly.

The selected robot emotion appears as one compact badge above the camera/torso
legend, for example `JOY +0.7`. The signed number is valence, not intensity.
There is no heading or placeholder when no emotion is set. It uses the same
frame-matched embodiment state as model context; the legend explicitly says
this is Loopy's selected emotion, not inferred human affect. The native Pi
sensor header includes the same badge.

Sound direction is hidden by default in both the camera HUD and Pi. Enable it
with `--hud-sound-direction` or saved `hud_sound_direction=true` in advanced
settings. This exposes the direction heading/legend/status and, only with
accepted matching calibration, the sound sector. The flag does not bypass
calibration or change speech/voice activity lanes. Enabled in saved settings
on 2026-10-18 (revision 28, applied, asleep). Since the same day, the
top-down dashboard and Pi views draw the sector's front/back mirror as a thin
amber arc opposite the main sector, and the camera label reads
`SOUND sector F/B`: the linear array cannot distinguish front from back, so
no view asserts an unambiguous source. Calibration remains unaccepted
(see measurements/audio-direction-calibration-2026-10-11.md), so during
speech no sector is drawn. The dashboard image never announces missing
sound/view with UNCALIBRATED or NO VIEW text (absence is drawn as nothing;
that status remains only in Pi operator data, per user direction 2026-10-18).

Anonymous person badges use `Person` for one visible person, adding `Person 2`,
`Person 3`, etc. only to distinguish people visible together. Numbers are reused;
they are display labels, not identity or continuity claims. Confirmed recognized
names take precedence. Tracking IDs remain separate diagnostic data.
This display-only change passed 40 HUD/dashboard/voice checks. Replaying the
recorded HUD metadata replaced 13 successive letter labels with `Person` on
all 18 single-person frames; tracker IDs and recognition decisions were not changed.
Voice 1/2 badges occupy a separate namespace; audio-generation resets allocate
new names. Two-second bars show delayed intervals, including overlap, and do
not associate voices with faces. Bars share a horizontal time axis; more than
four voices use a second group of lanes. Echo suppresses voice and sound indicators.

The pose schematic uses the pinned URDF's antenna joint frames and measured
head transform/body yaw. View rays come from the SDK intrinsics, distortion and
head-to-camera transform; they remain approximate until attended calibration.
Sound sectors remain suppressed until accepted calibration matches the native
capture dimensions. Unavailable geometry/telemetry is shown explicitly.
Calibration refers to the native camera, never the 768x768 presentation canvas.

Readability revision: uppercase Duplex lettering, person badges below their
boxes, measured signed angle readouts, and no idle speech/status repetition.
Head turn, head tilt and torso bars estimate command room with other axes held
fixed, bounded by controller clamps and the shell model. Percentages measure
distance from the current command to each end as a fraction of the current
contiguous allowable span; they are not measured physical clearance. Bounds
use a conservative one-degree scan. Missing/unclear command geometry shows
`RANGE UNKNOWN`. The adjacent angle readouts remain measured telemetry.
Yaw/torso are base-frame, positive left; pitch positive down. Antennas are
head-relative joint angles. During detected recent speech, a missing projection
shows `DIRECTION UNCALIBRATED` or `DIRECTION UNAVAILABLE`; an uncalibrated bearing
is never drawn as an aligned sound arrow. Camera and torso arrows are labeled
directly, replacing the ambiguous `VIEW SOUND` heading.

The speech strip's right-hand label reads `FRAME N / X.X MIN AWAKE`. The timer
starts at the first engaged camera observation, uses monotonic frame time,
survives scope/interrupt changes, and resets on sleep. It is omitted when no
awake interval is known. Historical replay estimates the start from recorded
engaged-state samples rather than treating the first replay frame as wake.

`VideoObservation.jpeg/context` retain native geometry and full diagnostic
metadata. `live_jpeg/png`, `live_context` and `camera_rect` carry the separate
Live presentation. Local recording now saves full per-frame HUD telemetry and
display mappings in `notes.jsonl` (`kind: hud`), alongside the exact outbound WebSocket media.
The provider receives a dashboard legend and concise frame context instead of
the numerical telemetry dump. Head tilt, antenna up/down and speech overlap
also get short qualitative summaries: API smoke tests found the small diagrams
alone ambiguous. The existing `hud_preview` command returns the
same selected-format bytes as Live, with `mime_type` and `camera_rect`; its
historical `jpeg_base64` chunk key carries either encoding. The preview CLI
chooses the matching .jpg/.png extension. Explicit native video export remains
camera-only and preserves its existing geometry.

Preview metadata also includes bounded, versioned `dashboard` state for the
[Pi live sensor modules](pi-operator-ui.md#live-sensor-modules). It is generated
off-loop from the same frozen HUD snapshot, stored as immutable JSON, and kept
separate from provider context. It includes measured pose, pose wire segments,
command ranges, camera bearings, calibrated sound bearing, track boxes/aliases,
voice intervals and awake duration.

Floor meshes and focus/exposure changes are deferred. No added detector,
camera reader, device writes or motor authority. See the [dashboard measurement
note](measurements/visual-dashboard-2026-10-11.md) for offline/API/deployment evidence.

`--hud off|preview|on` controls a sparse camera overlay and frame-matched text.
Default is `off`; the first rollout uses `preview`. In preview, the private
operator socket exposes annotated images while upstream providers receive raw
images. In `on`, Gemini Live and Robotics ER receive annotated frames. Local
face detection, identity crops, behavior reads and object pointing retain raw
pixels. Enrolled recognition is optional; Diwank's reviewed gallery is configured
as of 2026-10-11, with anonymous IDs for unmatched tracks.

Anonymous audio speaker tracking is now available independently through
`--diarization preview|on`; see [speech diarization](speech-diarization.md).
Its recent intervals are separate from visual person identities.

## Runtime boundaries

`camera_capture` remains the only camera reader. It fans out immutable BGR
frames, with a source sequence and local receipt time. The existing 1 FPS JPEG
stream carries the source sequence and original dimensions. `Perception` owns
one bounded tracking/render worker, latest-only input, and eight seconds of
small grayscale history. It draws on a private JPEG copy without cropping,
rotating or changing projection. At most eight boxes appear, with face tracks
prioritized. IDs survive supported optical flow; loss, ambiguity, negative face
evidence and lifecycle transitions invalidate them. Names expire after five
seconds without a fresh recognition result and are never inferred from audio.
Identity concentration is not advertised as calibrated correctness probability.

Measured head pose, body yaw and right/left antenna positions come from a
passive `/ws/sdk` subscription. It sends no commands. Commanded targets remain
separate in the companion JSON. The existing direction poller feeds both ER and
HUD, independently of whether ER is enabled. Speech playback and a short echo
tail suppress the sound indicator. None of these workers has actuator authority.

FIBO runs in its own single worker against a local server. One `<detect>` request
is in flight, with no thinking, retries or revision passes. Results retain the
exact input sequence and are propagated through retained frames using checked
optical flow; unavailable history or uncertain flow discards the result. FIBO
full-body boxes never become identity crops. With face detection enabled, that
fast detector owns all person IDs. Optional service errors appear in
`status.perception.faults`; they never stop capture or the host.

Annotated delivery has a 150 ms grace period after raw JPEG publication, then
falls back to raw. FIBO and identity are never awaited by the camera or sender.
Gemini keeps its 1 FPS ceiling and existing slower rate during audible speech.
Companion text uses idle-only `clientContent` with `turnComplete=false`; the
visible `F<number>` and JSON frame ID establish association, not network order.
ER puts the corresponding text and image together in its immutable frame bundle.
The background research task path remains a raw snapshot consumer in this first
rollout; HUD annotation delivery is implemented for Live and ER.

## Local setup and preview

Local moving-video export is separate from the model's 1 FPS feed. While Loopy
is awake, capture up to 30 seconds from the existing camera reader at native
resolution (currently 1280×720), with an explicit request:

```sh
.venv/bin/python tools/diagnostics/loopy_hud.py record --seconds 10 --fps 15 --output /tmp/loopy-hud.mp4
```

This records new frames with their measured receipt timestamps, draws the HUD
at native size, and writes a silent H.264 MP4 plus a `.json` report of actual
capture rate and gaps. It does not capture another microphone/camera stream,
change upstream resolution or send extra model frames. One local render is
admitted at a time. The private `hud_capture` command pins at most two JPEGs
for four seconds so chunked downloads survive ongoing camera updates. Sleep
and lifecycle changes invalidate captures. No recording runs automatically.
Local export applies JPEG compression once at quality92. Container output is 30 FPS, with held frames
preserving actual camera timing; this does not invent extra camera samples.

### Historical higher-resolution Gemini input (superseded 2026-10-11)

The user selected higher-resolution upstream video. The shared camera encoder
now retains native Wireless frames at 1280×720 (maximum edge1280, original
aspect ratio) and quality90, rather than the old 640×360/quality75 input.
The HUD draws directly from the matching immutable camera pixels when available
and encodes once at quality92; a delayed frame falls back to its source JPEG.
Text/strokes scale with image size. Raw/annotated consumers still share one
reader and exact source-frame IDs.

Gemini Live setup explicitly requests `generationConfig.mediaResolution =
MEDIA_RESOLUTION_HIGH` for camera sessions. The Live rate remains at most1FPS,
with the existing speech throttle. This increases image detail and visual token
allocation; it does not make Gemini consume the local 15 FPS recording.
Google's [Live capability guide](https://ai.google.dev/gemini-api/docs/live-api/capabilities#media-resolution)
documents that control. 193 focused regressions passed; the real API accepted
HIGH and correctly read frame404 from a synthetic native 1280×720 HUD JPEG.
That probe used no robot footage/audio. Initial immediate cross-stream prompting
did not see the frame; a second probe allowed the asynchronous video input to
arrive before its question. Report: `/tmp/loopy-combined-test/high-resolution-api.json`.

Deployment verified in managed session `20261010T180350Z-managed`: the actual
upstream HUD JPEG is 1280×720, initial rendering p95 36.8 ms and delivery p95
40.7 ms, host fault null, asleep with wake listener ready. The first reload
failed robot connectivity during startup; read-only identity/state verification
and a managed start restored the app. These startup timings do not establish
performance during an active conversation or FIBO workload.

Native export checks: 112 focused HUD/host/Gemini tests passed, including source
immutability, exact capture frame IDs, sleep fencing, fixed chunks, and a real
1280×720 H.264 export of a synthetic moving target. Physical capture rate still
requires measurement while the local export runs.

An existing awake recording also supplied 146 native 1280×720 frames over
10.58 seconds (13.70 distinct camera frames/s). Re-ran the face detector and
overlaid receipt-matched recorded body telemetry, leaving gaps explicitly
unavailable. The 10.67-second H.264 replay is
`/tmp/loopy-combined-test/loopy-native-replay.mp4`; it is an offline reconstruction,
not a new live recording or a 30 FPS camera claim. The new live recorder was
loaded into the app but no operator wake arrived during the capture window.

The optional dependencies are `uv sync --extra hud`. Use the installed model
launcher separately from the robot session; it does not stop or replace any
existing local decision service:

```sh
.venv/bin/python tools/diagnostics/loopy_fibo.py fetch
.venv/bin/python tools/diagnostics/loopy_fibo.py serve
```

Pinned model/harness revision:
`briaai/fibo-scene-analyzer-gguf@4ad25696db1a094154521943ae411a618c03bd73`.
Q4_K_M is the initial candidate, with the matching F16 projector. The fetcher
records harness SHA256s in `~/loopy-data/models/fibo/release.json`; the adapter
verifies them before importing the publisher's native grammar harness. No
weights, enrollment images or camera media belong in Git. The launcher binds
127.0.0.1:8092, uses one slot, and supports the installed AMD ROCm runtime or an
explicit `--server` binary. Q4 and Q8 performance have separate acceptance.

Set **Perception HUD → preview** in Pi's existing feature catalog and Apply, or:

```sh
loopy --json status
# Use the current config revision from status; this restarts the app asleep.
loopy apply --revision CURRENT_REVISION --set 'hud="preview"'
.venv/bin/python tools/diagnostics/loopy_hud.py preview --output /tmp/loopy-preview.jpg
```

The preview command reads bounded chunks over the existing private control
socket and also writes a `.txt` companion. Images are only saved on explicit
request. `status` contains counts, faults, calibration state and render/delivery
p95, never images or recognized names. Missing FIBO still permits person/body
preview. Recognition additionally needs `--identity-gallery` pointing to the
existing external `loopy_identity.Gallery` manifest, local reads service and
face detector. The operator enrolled Diwank on 2026-10-11 and approved sharing
the local model with Behavior Shadow. See the
[enrollment measurements](measurements/face-enrollment-2026-10-11.md) for the
reviewed gallery, local checks and remaining robot-camera validation.

## Calibration and acceptance

Create a template outside Git:

```sh
.venv/bin/python tools/diagnostics/loopy_hud.py calibration --output /tmp/loopy-hud-calibration.json
```

Keep `accepted=false` until the attended checks pass. Supply the accepted file
with `--hud-calibration` (or `hud_calibration` in saved settings). Bind it to the
robot hardware ID, capture resolution and a dated version. A resolution mismatch
suppresses projected sound. Recheck after changing the camera pipeline or mount.

1. Check that raw/HUD views have identical geometry and that positive measured
   yaw, pitch and right/left antenna labels agree with physical observation.
   The camera currently provides receipt timestamps, not exposure timestamps.
2. Record slow head movement and estimate camera receipt delay against measured
   telemetry. Prior experiments found substantial delay; do not reuse a guessed
   number or the actuation-compensated focal lengths as optical calibration.
   Set `camera_delay_s`; telemetry selected at that estimated exposure must be
   within 150 ms, and direction within 250 ms. JSON distinguishes receipt-only
   association from estimated-exposure alignment.
3. With the robot quiet, speak from known left/front/right positions at several
   head/body angles. Identify the microphone bearing reference (`head`, `body`,
   or `base`) and mounting offset. Fit horizontal FOV from image geometry and
   choose conservative angular uncertainty (default ±20°). Verify rear and
   out-of-view sources are labeled outside the view. Audio is a sector, never a
   speaker identity or an image point. Echo-contaminated and uncalibrated sectors
   are suppressed. No compass heading, metric depth or precise range is claimed.
4. Check delayed detections, occlusion, crossings, multiple people, empty frames,
   service failure, sleep/wake and camera loss. Uncertain associations must lose
   their IDs/names. Test recognition separately before connecting enrollment.
5. Measure p95 JPEG-publication-to-HUD latency below 50 ms during conversation,
   alongside audio continuity and tracking. Benchmark Q4 and Q8 on the same
   held-out local frames, recording latency, validity and useful box quality.
6. Compare raw, text, HUD and hybrid on identical clips/questions (person position,
   object relations, own head/antenna pose and coarse audio direction). Score
   usefulness and incorrect associations, then enable `on` for attended Live/ER
   evaluation. Rendering success does not establish model-usefulness or physical
   acceptance.

Replay creates four comparison arms locally, without cloud requests:

```sh
.venv/bin/python tools/diagnostics/loopy_hud.py replay clip.mp4 \
  --events sensor-events.jsonl --output /tmp/hud-comparison
.venv/bin/python tools/diagnostics/loopy_fibo.py benchmark --images frame1.jpg frame2.jpg \
  --output /tmp/fibo-q4.json
# Separately fetch/serve --quant Q8_0 and repeat the identical image set.
```

Replay events are JSONL keyed by 1-based `source_frame`. Optional `body` uses
`values: [roll,pitch,yaw,body,right,left,x,y,z]` plus `received_at` (degrees/metres);
`direction` uses `bearing`, `speech`, `received_at`. `detections` contain `name`,
`kind` (`person` or `object`) and normalized `box: [x0,y0,x1,y1]`. Delayed detections
specify `source_sequence` and `source_at`. All timestamps use the clip's monotonic
origin. Replay does not invent identity labels or physical calibration.

## Evidence

- 287 focused Python tests pass, including real-host lifecycle, same-frame
  provider context, raw preview isolation, chunked preview, and continued capture
  and rendering while FIBO is deliberately stalled. Ruff and diff checks pass.
- Broad Python run: 1,991 passed, three skipped, three failures. The two stale
  tests were corrected to account for the existing hardware facade's
  `pause_motion` property and the already-approved early mirrored antenna
  unfold; both pass in isolation. The coordinator availability failure passed
  its isolated rerun. The full suite was not repeated after those corrections.
- The pinned publisher harness passed a local fixture-server integration check:
  one native grammar-constrained `<detect>` completion and correct coordinate
  decoding. This is protocol evidence, not model inference quality.
- Synthetic 150-frame, 15 FPS replay: render p50 2.15 ms, p95 3.66 ms on this host.
  This excludes inference, capture and network latency. Artifacts are under
  `/tmp/loopy-hud-validation/replay/`; the renderer retains 640×360 geometry.
- Three-second passive live telemetry probe: 200 retained samples, no faults;
  head remained tucked. This verifies read access and parsing, not calibration.
- Preview deployed in saved config revision 3, session
  `~/loopy-data/sessions/20261010T145907Z-managed/`, same control/coordinator sockets.
  Live preview render p95 8.2 ms / JPEG-publication-to-HUD p95 11.1 ms over its
  first 17 frames. Raw upstream delivery retained; robot remains asleep. An
  refresh `20261010T150828Z-managed` reached 299 frames with delivery p95 7.8 ms.
  Final deployed refresh is `20261010T151414Z-managed` (initial delivery p95
  12.3 ms), with explicit anonymous/FIBO readiness status. A health-read timeout
  refused one final restart without stopping the healthy backend; a controlled
  retry completed, and the resulting host and perception faults are null.
  An initial startup attribute error was corrected, with real-host lifecycle and
  optional-service containment regression tests added (99 focused tests passed).
- Q4 fetch is running independently; `/tmp/loopy-hud-validation/finish_q4.py`
  waits for the pinned weights, starts a separate local server on 8092, and
  benchmarks two saved local frames without any upstream transmission. It writes
  `fibo-q4.json`, `fibo-q4-server.log`, and `fibo-q4-process.json` under that private
  directory. Inspect the report before claiming inference or deadline acceptance.
- FIBO inference, Q8 comparison, physical alignment and upstream usefulness:
  pending. Do not report them as accepted from the offline checks.

Sources: [RoboHarness](https://openreview.net/forum?id=PIHNFu6t1M)
(local `research/RoboHarness.pdf`),
[FIBO model](https://huggingface.co/briaai/fibo-scene-analyzer),
[official GGUF and harness](https://huggingface.co/briaai/fibo-scene-analyzer-gguf).
