# LingBot Map room reconstruction diagnosis — 2026-11-01

The user rejected the new room reconstruction as badly distorted despite a
careful, roughly three-minute recording. The screenshots show layered surfaces
and a warped room. This overrides the earlier capacity-only success; finite
depth/poses and a rendered cloud are not geometry acceptance.

## Preserved input and baseline

The private installation is `/Users/diwank/loopy-model-trials/lingbot-map-20261024`.
The input scan is `camera-20261101T060317Z-25a8e7`. Original images, predictions,
viewer and prior-room calibration remain unchanged. No robot access is involved.
All image-derived artifacts and experimental predictions stay outside Git.

- 196 JPEG frames, 960x540 capture, 518x294 model input.
- Requested 1 FPS; measured 0.96157 FPS over 202.793 seconds.
- Frame intervals: 1.034–1.041 seconds, median 1.040 seconds; no long gaps.
- Baseline: float32 MPS, CPU fallback disabled, `lingbot-map-long.pt`, eight-frame
  windows, four-frame overlap, two initial scale frames, every frame a keyframe.
- The baseline stitches 48 windows. Inference took 187.00 seconds.

Stable timing rules out capture stalls as the explanation. It does not establish
that 1 FPS provides enough overlap during camera turns.

## Image consistency audit

`diagnose_room.py` extracts SIFT matches and uses image-only fundamental-matrix
RANSAC before consulting predicted poses/depth. It then unprojects points from
one frame and projects them into the matched frame. This is a consistency
diagnostic, not metric ground truth. Repeated textures, moving objects,
occlusion, and limited spatial coverage remain caveats.

Saved `extrinsic` matrices are **world-to-camera**: the geometry helper and
viewer invert them. The first exploratory evaluator incorrectly treated them
as camera-to-world; its numbers were discarded. All figures below use the
corrected convention. Existing calibration code already uses the right
convention and was not changed.

- Usable correspondences in 186 of 195 consecutive pairs; median 144.5 inliers.
- Median within-pair feature displacement: 89.7 pixels (17% of frame width).
  The 90th percentile is 203.6 pixels (39%). Some pairs have much larger jumps.
- Median of pair-median reprojection errors: 2.71 pixels overall.
- Inside windows: 2.30 pixels; across the four-frame output boundaries:
  **7.67 pixels**. The average fraction within five pixels drops from 84.0%
  inside windows to 36.9% at joins.
- Seven tentative revisit pairs: median pair-median error 9.79 pixels.
  Some revisit candidates were selected visually from a contact sheet, then
  required image-only geometric inliers. This small sample is not a loop-closure
  accuracy benchmark.

This supports two contributing mechanisms: insufficient temporal overlap on
some turns, and extra inconsistency at the joins of very short reconstructions.
It does not establish that a higher FPS alone would fix the map.

## Upstream fix examined

The installed base revision is `7ae07810ddac6f449f856ca0f6260ab3e1dcaa84`
(2026-06-25), with the previously recorded community MPS patch. A later
[SDPA fix](https://github.com/Robbyant/lingbot-map/commit/b8231a4fc984) makes
non-keyframes respect `_skip_append`. The baseline uses `keyframe_interval=1`,
so that fix does not explain this reconstruction and was not applied as a
speculative cure.

## Bounded reprocessing experiments

Experiments use a separate `run_diagnostic.py`; the live capture runner remains
unchanged. Every experiment retains the 0.65 MPS allocation limit.

- Continuous 518-pixel inference with four spatial-cache frames ran out of MPS
  memory around frame 22.
- A reduced-resolution attempt initially failed because constructing the model
  at 336 pixels mismatched the checkpoint's learned position-embedding shape.
  Corrected by constructing at 518 and letting DINO interpolate the embeddings
  to the smaller input; checkpoint weights were not modified.
- Continuous 336-pixel input, including cache clearing, still exhausted MPS
  memory around frame 123.
- Experimental masked padding rounds growing cross-frame attention lengths to
  multiples of 2048, reducing the number of distinct MPS attention shapes without
  dropping context. Four numerical checks against unpadded MPS attention passed;
  maximum absolute difference was 8.05e-7. This is tested in the diagnostic runner
  only, not a general validated upstream patch.
- The padded 336-pixel run finished: 43.43 seconds inference, 55.22 seconds total,
  6.72 GiB peak MPS driver allocation. Its median adjacent reprojection error
  worsened to 33.78 pixels and its preview remained distorted. Rejected as a
  geometry improvement despite its successful execution.

Private evidence lives under the baseline result's `diagnostics/` directory,
and in separate result directories and logs bearing `stream-*` suffixes.

## Final comparison and next capture

The full-resolution padded continuous run completed all 196 frames in 126.88
seconds of inference (146.73 seconds total), with 10.13 GiB peak MPS driver
allocation. It reduced error at the former chunk-boundary pairs from 7.67 to
4.31 pixels, but worsened overall adjacent-pair median error from 2.71 to
5.20 pixels and tentative revisit error from 9.79 to 27.22 pixels. It was
therefore rejected as an overall improvement. Removing resets is not a
demonstrated cure; the constrained spatial context and sparse observations
remain limitations. No alternate geometry replaced the user's baseline.

Only the current session's capture HTML preset was changed to 2 FPS, retaining
the 256-frame maximum. Its previous HTML was backed up. A short 20–30-second
capture of one area with slow sideways translation and common static landmarks
is the proposed controlled next test. A higher-FPS capture is still needed to
test the sampling hypothesis: missing intermediate views cannot be recreated
from the saved one-FPS JPEGs. The model runner and allocation limit were not
changed for live captures. The failed and successful experimental outputs are
preserved separately for review; the full-room map is not accepted for metric
calibration or localization.

## Follow-up capture at 2 FPS

`camera-20261101T062519Z-5a13b6` contains 115 frames over 59.274 seconds,
requested 2 FPS with a 128-frame limit. Measured sampling was 1.92327 FPS;
intervals were 0.514–0.521 seconds, median 0.520 seconds, with no capture stalls.
The unchanged eight-frame windowed runner completed inference in 106.86 seconds,
export in 120.64 seconds total, and had the viewer ready after about 130 seconds.

The image audit now accepts an explicit source capture (`--base`), so this
comparison uses correspondences extracted from the new images. The hand-picked
revisit candidates from the earlier scan are restricted to that earlier scan.

| Local consistency diagnostic | Earlier 1 FPS capture | New 2 FPS capture |
| --- | ---: | ---: |
| Adjacent pairs with usable matches | 186 / 195 | 114 / 114 |
| Median feature displacement, pixels | 89.70 | 24.08 |
| Median adjacent reprojection error, pixels | 2.707 | 1.490 |
| Median boundary reprojection error, pixels | 7.674 | 2.489 |
| Median inside-window reprojection error, pixels | 2.297 | 1.307 |
| Mean matched points within 5 pixels, adjacent pairs | 72.4% | 90.9% |

The static preview shows a coherent rectangular room outline and recognizable
furniture arrangement, with some layered/doubled boundary surfaces remaining.
Only two generic long-range candidates pass the image filter; their median
error is 13.85 pixels. That sparse sample does not establish global alignment
and is not comparable to the earlier seven partly hand-picked revisit pairs.

This is evidence of improved overlap and local consistency for this capture,
not a controlled FPS-only comparison: route, duration and views also changed.
User visual acceptance, metric scale and Loopy registration remain outstanding.
Private contact sheets, preview and correspondence reports remain alongside
their respective reconstructions outside Git. Both original scans are retained.

## Surface quality rejection and display comparison

The user judged the 115-frame result better but far below the earlier room:
walls and furniture remain poorly formed and lack detail. Objects staying in
place while orbiting the viewer is not evidence of correct geometry; any static
point cloud has that property. The local consistency measurements above do not
override the user's rejection of reconstruction quality.

Live comparison with the earlier accepted 49-frame room confirmed identical
518x294 model input, checkpoint, FP32 precision, eight-frame windows, two scale
frames and eight-frame spatial cache. No resolution downgrade explains the
difference between rooms.

The installed viewer has two concrete presentation problems:

- Its presentation patch overrides the default tiny point size with a fixed
  0.01078-unit square sprite. This is roughly six times the fine point size
  calculated from this scan's median depth and focal length.
- `init_conf_threshold=50` is accepted but unused by `PointCloudViewer`;
  rendering actually uses an absolute confidence threshold of 1.5. That retains
  90.7% of this scan's predictions, not the most confident half. Its constructor's
  downsample argument is also ignored by the slider, which initializes to ten.

A separate local `view_quality.py` offers a fixed-view comparison of coarse
display and fine circular points, with an explicit confidence percentile,
density, size, source-image and single-frame inspection. Fine defaults retain
the most confident half and every third selected point: 2,918,967 points.
The first browser screenshot reveals more furniture and wall texture, but
layered wall surfaces remain. This is a display improvement, not repaired depth.

An additional reconstruction (`camera-20261101T062519Z-5a13b6-window32`) uses
32-frame windows, four-frame overlap, spatial cache eight, two scale frames and
the previously tested masked attention padding/cache clearing. Input images,
resolution, precision and checkpoint are unchanged. It completed in 90.46 seconds
of inference, 105.35 seconds including export, at 11.62 GiB peak MPS driver memory.
Median adjacent reprojection error improved modestly from 1.490 to 1.293 pixels;
error on the former four-frame boundary pairs fell from 2.489 to 1.588 pixels.
The two tentative revisit pairs did not improve (13.847 to 14.332 pixels), and
the preview still shows doubled surfaces. It remains an experimental comparison,
not a replacement accepted as accurate. No new recording was required.

The expanded comparison viewer runs locally on port 8770 with both versions;
the original saved-result viewer remains on 8767. Chrome automation verified
coarse/fine switching, reconstruction switching, the selected-camera viewpoint,
and returning to the room overview without page errors. Screenshots and the
browser report live in the baseline scan's private `diagnostics/` directory.
Both reconstructions were visually inspected from the same overview. More
context does not remove the doubled wall geometry. The main capture runner is
unchanged; no inference job remains running after these comparisons.
