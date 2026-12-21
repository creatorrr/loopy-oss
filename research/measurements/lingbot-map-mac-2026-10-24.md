# LingBot-Map on the local Mac

Follow-up: the tested scripts, native Mac patch, dependency snapshot and latest
workflow are now saved in [../lingbot-map/](../lingbot-map/README.md). The
[2026-11-01 guidance note](lingbot-map-room-guidance-2026-11-01.md) records the
subsequently accepted point-cloud correction and surface fills. This note
retains the original setup and early experiments.

Date: 2026-10-24. Native macOS inference completed on public office images and
a user-recorded room scan. The user confirmed recognizable room geometry.
Manual metric calibration is prepared; metric accuracy, Loopy localization
and object memory remain unverified.

## Results

Host: Apple M5 Max MacBook Pro, 36 GB unified memory, macOS 27.2. Python 3.10.20,
PyTorch 2.12.1, native MPS, float32, automatic MPS-to-CPU fallback disabled.
The Linux/OrbStack shell only launched native Mac processes.

| Run | Frames / input | Inference | Sampled peak MPS driver allocation | Outcome |
|---|---|---|---|---|
| Initial streaming | 16 requested, contiguous | Stopped after 12 frames | 18.32 GiB sampled | Reached the deliberately imposed 18.25 GiB allocation cap |
| Windowed smoke | 16 contiguous, 518×294 | 11.40 s / 1.40 FPS | 12.95 GiB | Passed; 152,292 exported points |
| Larger windowed run | 64, every third image through source frame 189, 518×294 | 59.07 s / 1.08 FPS | 13.39 GiB | Passed; 609,168 exported points |

The successful 64-frame runner took 69.17 s including model load and exports,
excluding Python imports. Model load was 4.58 s. These are single runs, not
latency distributions. Window overlap repeats some inference; FPS is the
number of unique input frames divided by inference wall time. No real-time
camera throughput claim is made.

Memory was sampled every 100 ms through `torch.mps.driver_allocated_memory()`;
it is not an exact peak or total system consumption. It includes allocator/
driver overhead, whereas tensor allocation peaked around 6.21 GiB in the
64-frame run. Process maximum RSS was 9.20 GiB. These unified-memory accounting
figures overlap and must not be added. The initial failure was at the trial's
cap, not proof that all 36 GB had been exhausted. The cap remained in place for
both successful runs.

Successful settings: SDPA, eight-keyframe windows, four-frame overlap, two
initial scale frames, KV window eight, camera refinement four, predictions
offloaded to CPU. The implementation uses overlapping frames to initialize
subsequent windows. The model retained float32 throughout; bfloat16 was not tried.

## Output checks and limits

- All predicted depths, confidences, camera extrinsics and intrinsics were
  finite; all predicted depths were positive.
- Saved depth/pose/image arrays, a colored PLY, compact cloud arrays, metrics
  and a static preview. Export keeps confidence values at or above the median
  and samples one in eight retained pixels. This is a display filter, not
  calibrated correctness probability.
- Inspected the input/depth/point-cloud preview. The office aisles and camera
  turn form a visually coherent layout; no ground-truth geometry was supplied.
- Started the saved-result Viser viewer, verified HTTP 200 and a browser
  WebSocket connection, and opened it on the Mac. Both viewer and auxiliary
  playback service bind to loopback (ports 8765 and 8775). No model is loaded
  by the viewer.
- The public-example trials involved no robot connection, camera capture,
  motor command or Loopy runtime change. Camera follow-up is described below.

Frozen metrics: [initial failure](lingbot-map-mac-2026-10-24/loop-16.json),
[windowed smoke](lingbot-map-mac-2026-10-24/loop-16-windowed.json),
[64-frame result](lingbot-map-mac-2026-10-24/loop-64.json).

## Reproduce on native macOS

The isolated installation and larger artifacts are outside this repository:
`/Users/diwank/loopy-model-trials/lingbot-map-20261024/`.

```sh
cd /Users/diwank/loopy-model-trials/lingbot-map-20261024
.venv/bin/python run_trial.py --frames 64 --stride 3 --mode windowed --window 8 --name loop-64
.venv/bin/python preview_trial.py --name loop-64
# If the existing viewer has stopped:
.venv/bin/python view_trial.py --name loop-64 --port 8765
```

View at `http://localhost:8765`. The runner exits and unloads the model after
export. The viewer loads saved arrays and can be run independently. Logs and
`viewer.pid` are in the installation directory. Exact installed dependencies
are in `installed-requirements.txt`.

## Provenance

- [Upstream](https://github.com/Robbyant/lingbot-map), commit
  `7ae07810ddac6f449f856ca0f6260ab3e1dcaa84`; this is the community wrapper's
  compatible pinned revision, not the newer main reviewed in the survey.
- [Mac wrapper](https://github.com/donalleniii/lingbot-desktop-mac), commit
  `df5e5f02969b558cad7d7adfbc7dce55e7484713`. Applied its MPS/viewer patch and
  copied its presentation helper; additionally bound both services to localhost.
  The wrapper's installer and desktop application were not run.
- `lingbot-map-long.pt` from Hugging Face revision
  `204754b72bb24f561f8d7e7e1e4e4cd9e809adf9`, 4,632,303,465 bytes.
  SHA-256 verified:
  `832bc82cbae0bc9bbe946ef5ee1f7226abd8c0e183ccf8beddbb3d133576f409`.
- Inputs: the pinned upstream `example/loop` office sequence. This is public
  example material, not the user's room or a recorded Loopy stream.

The useful next validation is a room walkthrough with measured references,
followed by registration of Loopy's own camera to that saved map. Current
results support an offline experiment on this Mac, not continuous room-state
tracking or meter-accurate answers.

## Follow-up: local Mac camera capture

On the user's request, added a local capture page at `http://localhost:8766` in
the same isolated installation. Camera access begins on an explicit button
click; no audio is requested. It captures at most 64 unmirrored JPEG frames at
about 2 Hz, stops the camera, and lets the user review/discard or reconstruct.
The eight-frame-window MPS runner now accepts an image folder and records
whether its source was public examples or browser camera input. New capture
directories are unique and owner-only; private images/results stay outside Git.
The capture viewer uses loopback ports 8767/8777, preserving the example viewer.

Browser integration checked with Playwright/Chrome using a fake webcam fed
public office images. Final check: eight recorded frames, no audio track,
video track ended after Stop, actual MPS inference completed in 3.78 seconds,
viewer HTTP 200, no capture-page JavaScript errors. Also checked the initial
camera-off state, rejection of unauthenticated/empty submissions, and shutdown
of the service's owned viewer. This is synthetic webcam evidence; the physical
camera permission flow was not exercised by the automated test. The service
was reset to an idle page before opening it for the user.

Sources in the isolated installation: `camera_capture.py`,
`camera_capture.html`, `check_camera_flow.py`; result: `camera-flow-check.json`.

## User room result and manual calibration

The user subsequently completed a real Mac-camera capture and reported that
the reconstruction was mostly correct despite limited recording. They identified
their bed, balcony/curtains and storeroom/door in the result. This is qualitative
user acceptance of recognizable layout, not a measured geometry result.
The saved run `camera-20261024T112823Z-b38d45` contains 49 frames at 518x294,
42.74 seconds of inference, and 466,395 exported points. Private captures and
geometry remain in the isolated installation, outside Git.

At the user's request, added `calibrate_trial.py` and `calibration_geometry.py`
in that installation. The separate viewer binds to `127.0.0.1:8768`, loads
saved geometry without inference, and supports:

- Selecting scale endpoints in the 3D cloud, with original-image crosshairs,
  recorded source pixels and undo.
- Entering a measured length in centimetres; selections retain raw coordinates.
- Fitting a floor from at least three non-collinear points. The first point
  projected onto the fitted plane defines the origin; the direction to the
  second defines +X. +Z is up and +Y completes a right-handed frame.
- Extra floor points for consistency checks, reversible up direction, and an
  optional independent measured span which is not used to fit scale.
- A resumable private draft and versioned metric PLY/NPZ exports with source
  hashes, reversible similarity transforms and rigid OpenCV camera poses.
  Scaling changes camera centres and depth scale, not camera rotation matrices.

Reference supplied by the user: TV width is about 5.5 iPhone 16 Plus **long
edges** (the user corrected an initial short-edge answer). Apple's nominal
phone height is 160.9 mm, giving 88.495 cm; the viewer is prefilled with 88.5 cm.
This is an approximate phone-based measurement, with case/placement effects
unmeasured. Selected TV endpoints must match the measured span.
[Apple specifications](https://support.apple.com/en-us/121030).

Validation: seven known-geometry checks passed for scale/orientation recovery,
camera projection invariance, inverse coordinate transform, independent ruler,
right-handed up flip, degenerate inputs and front-surface point picking.
Playwright exercised actual scene clicks, floor selection, save, page reload
and undo on the **public office sample with synthetic measurement inputs**;
metric export round-trips and camera matrix inverses passed, with no browser
JavaScript errors. These synthetic selections do not calibrate the real office.
The private room viewer loaded successfully with 88.5 cm and no selected points;
its real endpoint/floor selection and independent measurement remain manual.
Browser evidence is `calibration-browser-check.json` outside Git.

```sh
cd /Users/diwank/loopy-model-trials/lingbot-map-20261024
.venv/bin/python calibrate_trial.py --name camera-20261024T112823Z-b38d45 --port 8768 \
  --initial-distance-cm 88.5 --reference 'TV width'
```

`room-calibration.pid` records the launched process. Selections and exports
live under `results/<scan>/calibration/`; original reconstruction files are
unchanged. Three points define a plane exactly, so zero floor-fit residual is
not evidence of room accuracy. No Loopy localization or robot access is part
of this calibration step.

### Calibration interface revision after user feedback

The user reported that floor picking, undo/redo and changing status at the top
made the initial interface hard to use and possibly buggy. Preserved their two
rough TV endpoints and 88.5 cm measurement in private backups before changing
the interface. No floor points had been confirmed at that time.

The active interface is now `calibration_workbench.py` / `.html` plus
`calibration_session.py` in the isolated installation. The main page remains
at localhost:8768; its separate Viser canvas uses loopback port 8780. Changes:

- Large captured-photo selection with zoom/pan and frame browsing; each point
  has an explicit preview and confirmation. The preview uses that source pixel's
  predicted depth; low confidence/depth edges are flagged, not called accurate.
- Independent Set/Replace controls for F1/F2/F3 and the two distance endpoints.
  Replacing a floor point does not clear other floor points.
- Persistent undo/redo for confirmed edits and measurements; cancel only
  discards the preview. State revisions reject stale edits from another tab.
- Fixed status and confirmation areas, always-available Save progress, and
  a separate complete-map export action.
- Cloud and camera stay fixed while editing. Only the metric grid/axes change;
  explicit Align view to floor reorients the view. This avoids repeated camera
  transform composition during rapid undo/redo, which made the preview recede
  in testing.

Six session regression tests passed, covering legacy migration, exact photo
projection, independent floor replacement, undo/redo across session reload,
stale previews, partial save and invalid inputs. Browser checks on the public
sample exercised real photo clicks, cancel, replacement, undo/redo after page
reload, A/B preservation, zoom/pan without selection, Escape, fixed layout,
export, receipt of 3D geometry and a 1280x800 laptop layout. No page JavaScript
errors. Screenshots were inspected after the geometry-delivery check.

Switched the private room to the new interface and verified its input values
and source hashes match the switch-time backup exactly. Save progress wrote a
version-2 draft without changing any selections; private-scene delivery and
page startup passed. The user subsequently reported that the interface is
"much better", while asking for more recording time and better reconstruction
quality. Metric accuracy remains unverified. Reports are outside Git:
`workbench-browser-check.json`, `workbench-migration-check.json`.

Current restart command:

```sh
cd /Users/diwank/loopy-model-trials/lingbot-map-20261024
.venv/bin/python calibration_workbench.py --name camera-20261024T112823Z-b38d45 \
  --port 8768 --viewer-port 8780
```

### Longer recordings and adjustable capture rate

The original 64-frame ceiling was a capture-page limit. The revised local
capture page offers 64/128/256 frames and 0.5/1/2 saved frames per second,
independently of the smooth camera preview. Default: 128 frames at 1 FPS,
about 2 minutes 8 seconds. At 256 frames, 1 FPS gives about 4 minutes
16 seconds; 0.5 FPS gives about 8 minutes 32 seconds. The first frame is
immediate, with small browser scheduling delays. Recording can stop early.

Settings lock during capture and while captured frames await processing.
The display shows the selected duration, elapsed time and remaining frames;
the Stop button fits a 1280x800 window. Preview and capture use the same
centered 16:9 view. The server accepts up to 256 frames / 128 MiB, validates
finite increasing timestamps, and saves requested/measured sample rates and
duration. Older tabs without rate metadata remain accepted. Camera/audio
behavior, eight-frame inference windows and the MPS cap remain in place.
Input images stay on CPU until needed by a window; model memory is released
before geometry export.

Long-sequence validation used 256 distinct public Oxford frames, centered
to 16:9 to match the camera path's 518x294 model input:

| Check | Result |
| --- | --- |
| Inference | 332.98 seconds, 0.77 frames/second |
| Total runner time, excluding Python imports | 358.26 seconds |
| Sampled peak MPS driver allocation | 13.50 GiB |
| Numerical geometry | All checked arrays finite; all depth positive |
| Filtered/subsampled exported points | 2,436,673 |

An initial 256-frame test using the original taller Oxford images (518x392
model input) hit the 18.25 GiB MPS cap during the first window. It failed
after 23.89 seconds. The cap was not raised. This is evidence for the
widescreen path, not for arbitrary image sizes or unlimited sequence length.
Both success and failure metrics are retained alongside this note as
`oxford-widescreen-256.json` and `oxford-256.json`.

Three HTTP regression checks covered full 256-frame persistence, private
file permissions, rate/duration metadata, invalid limits/timestamps and
older-tab compatibility. Chrome's fake webcam verified real 0.5/1/2 FPS
sampling intervals, settings locking, audio off and camera shutdown. An
accelerated-clock check stopped the actual sampling/UI code at exactly 256
frames, with no page errors. These use public/synthetic fixtures and do not
establish improved physical room geometry. More overlapping viewpoints may
fill gaps; extra frames alone do not guarantee sharper surfaces or reduce
accumulated pose drift. Reports remain outside Git.

The revised fake-camera end-to-end check captured eight frames, ran the actual
MPS model (3.97 seconds inference), opened its saved viewer, and verified the
finished progress count with no page errors. The 256-frame viewer separately
loaded and delivered 31.7 MB of scene messages to Chrome; its screenshot showed
the cloud rendering, with rough/distorted geometry. That is rendering/capacity
evidence, not reconstruction-quality acceptance.

Deployed the revised service at localhost:8766 and restored the user's latest
completed 59-frame scan (`camera-20261024T122537Z-4fcbca`) on localhost:8767.
The prior page token was retained during the switch so already-open tabs can
still submit their frames; reload is needed for the new controls. Verified the
deployed duration choices, camera-off state, laptop Stop-button position and
restored job identity in Chrome. The separate calibration workbench remained
running against its original 49-frame scan, with its saved selections untouched.
Temporary test servers were stopped. Local reports:
`camera-flow-check.json`, `capture-controls-check.json`,
`long-scan-deployment-check.json`.
