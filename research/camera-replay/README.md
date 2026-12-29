# Loopy camera replay

Generate paired RGB-D episodes for a fixed-base Reachy Mini. Loopy sees a mug, looks away, and gets up to three looks to center it again. While the mug is out of view it either stays in place, shifts left, or shifts right. A single initial target box is available to every policy. Replaying the return motion alone solves the stationary case.

<p align="center">
  <a href="../../docs/illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="../../docs/illustrations/small/second-thoughts-still.webp">
    <img src="../../docs/illustrations/small/second-thoughts.webp" width="400" alt="A brass key turns into a teaspoon in a thought bubble. Loopy looks away, then does a double take.">
  </picture></a>
</p>

## First run on the M5 Max

The 2026-11-21 run produced 72 episodes across 24 layouts and 11,742 distinct saved RGB-D observations. Every episode shares its pre-relocation frames with its paired variants. The table shows successes on the eight held-out seeds in each scene.

| Scene and condition | Pose-only return | RGB template finder | Same finder with blank frames |
|---|---:|---:|---:|
| Synthetic desk, stationary | 8/8 | 8/8 | 0/8 |
| Synthetic desk, relocated | 0/16 | 13/16 | 8/16 |
| Captured room, stationary | 8/8 | 8/8 | 0/8 |
| Captured room, relocated | 0/16 | 14/16 | 8/16 |

With blank frames the finder exhausts its three looks and finishes facing right. The balanced left/right relocations give that fixed sequence eight successes out of sixteen. The failures of the RGB finder are exported alongside successful trials. These counts describe three discrete look actions, one mug, and the two scene setups.

The complete 486-frame seed-0 layout was regenerated in each scene. RGB, depth, masks and the action graph matched byte-for-byte or value-for-value as appropriate. Maximum rendered body yaw speed was 33.49°/s. The near/far marker displacement attributable to the optical offset measured 10.11 px, within 0.47 px of the independent projection. Maximum off-center depth error on the calibrated plane was 0.085 mm.

On the separate camera recording, 31 of 75 frames localized. Across the 727 held-out feature matches in those frames the median reprojection residual was 1.47 px and the p95 was 319.71 px at 518×294. Of those matches, 598 landed within 5 px and 86 exceeded 50 px. Median reconstructed coverage across localized frames was 86.1%. Depth-checked photo color yielded a median absolute RGB error of 45.74 on a 0–255 scale, versus 45.93 for surfel colors alone. Room imagery has visible holes and inconsistent surfaces, particularly near the tabletop. These measurements leave physical room fidelity unresolved.

## Run on the Mac

Run from the repository root with the native simulator environment. From OrbStack, prefix each Python invocation with `mac`. Generation is offline and does not start a robot daemon, read a webcam or call a model API.

```sh
sim_python="$HOME/.local/share/loopy/simulator-venv/bin/python"
"$sim_python" research/camera-replay/run.py generate
"$sim_python" research/camera-replay/run.py check
"$sim_python" research/camera-replay/run.py recorded-views
"$sim_python" research/camera-replay/run.py score
"$sim_python" research/camera-replay/run.py clips
"$sim_python" research/camera-replay/run.py replay --port 8859
```

On OrbStack, the equivalent interpreter argument for `mac` is `/Users/diwank/.local/share/loopy/simulator-venv/bin/python`. The viewer opens at [localhost:8859](http://127.0.0.1:8859/). Select two relocation variants and up to three look actions for each, then play or step the synchronized frames. The shorter clip holds on its last frame. Toggle the visible mug in green and missing room coverage in magenta. The head-pose caption uses degrees.

The default output is `~/loopy-data/experiments/camera-replay-v1` on the executing host. The walkthrough defaults to `~/loopy-model-trials/lingbot-map-20261024`; `--room-root` and `--output` accept explicit paths. For a small public-geometry smoke run, use `generate --scenes desk --layouts 1 --output /tmp/loopy-camera-desk`. Completed layouts are staged individually and reused only when the run signature matches. Use a separate output directory when changing inputs. The captured room, derived frames, example clips and recorded-view photographs belong in private local storage.

## How to read the data

- `dataset.json` identifies the two scenes, calibration, source hashes, package versions and the authored tabletop-to-room transform. The timed-goal sampler and motion envelope are imported from this checkout, including its timed pose-goal implementation. The same 12 seeded layouts run in both scenes. Seeds 0–3 are for development and 4–11 are held out together with all their forks.
- Each layout's `episode.json` contains one shared prefix, an action graph for each possible mug relocation, and the poses of all observations. The ordered frame IDs on an edge form a clip. Append edges by skipping the duplicated first frame at each junction. `clip_times_ms_by_length` gives exact edge-relative timestamps. Edges can be traversed in both directions.
- Each observation has a 640×360 JPEG, a 16-bit axial depth PNG in millimetres (zero means missing), and an 8-bit flag PNG. Bit 0 denotes known background coverage, including empty sky for the synthetic scene. Bit 1 denotes a visible rendered mug fragment. Evaluator visibility uses pixels with both bits set. Unknown background under an inserted mug remains marked. The synthetic desk has complete scene coverage; the room uses the confidence-filtered walkthrough with bounded surfel footprints and depth-checked color from source photographs.
- Frames carry the 25 Hz timed-goal reference sampled every other tick, the full camera-to-tabletop pose, target mask statistics and simulated time through their clip index. The renderer composes the SDK optical mount with the head pose. Body yaw participates in the reach check and is already accounted for in the base-relative head command. The room's virtual base sits at the measured tabletop edge. Its placement is authored for this experiment.
- `scoring.run_policy(folder, episode, variant, factory)` runs another local baseline on the same graph. The factory receives the initial BGR image and an exclusive-end target box. Its `choose(bgr, camera_rotation, action_bearings, used)` returns an unused `left`, `return`, or `right` action, or `None` to finish. Decisions happen at the endpoints. The visual baseline matches the initial RGB crop at three scales and chooses the bearing closest to the detected ray. The blank control receives black frames after initialization.
- Success requires at least 50 supported visible mug pixels and a final mask centroid within 5° of the optical axis. `scores.json` includes every action sequence, final error, success, and split aggregates. `clips` exports H.264 comparisons of the two policies for each held-out visual failure and one relocated success per scene. See `examples/index.json` for the outcomes.

## Validation

`check` compares rendered off-center depth on a known tilted plane and observed marker centroids with an independent OpenCV projection. It exercises the 3D optical offset using near and far markers, checks occlusion by moving a block in front of the mug, and checks deterministic RGB on a repeated render. It verifies all frame files, endpoint mask counts and depth, and identical JPEG, depth and coverage at each invisible relocation. It regenerates a complete layout per scene and compares every RGB, depth, mask and frame-graph entry. The generator takes Loopy’s existing transition duration, checks clearance, and verifies every 25 Hz sample against the per-axis slew limits.

`recorded-views` reserves the separate 75-frame fixed-base camera recording. It uses SIFT matches to the walkthrough and estimates each query pose on two thirds of spatial tiles. The other tiles supply disjoint evaluation matches. The report includes failed localizations, behind-camera matches, pooled median and p95 residuals on forward matches, and supported-image color error. Every localized photograph is saved beside its rendered view. The recording has estimated camera intrinsics. These results measure cross-capture consistency and appearance; physical robot registration, tracking and exposure timing require a separate capture.

## Atlas draft and refined comparison

The trial sends the same 16 ordered walkthrough views, camera poses and metric axial depths to both reconstructions. The local baseline uses the original full walkthrough, so only the draft–refined pair has matched reconstruction inputs. The separate 75-frame recording stays local. Its 31 previously localized photos and the eight held-out planner layouts keep their original poses. The two successful jobs cost $5.50 in total at the published rates. [World Labs task and pricing](https://docs.atlas.worldlabs.ai/posed-images-to-splats)

Run from the checkout on the Mac with the simulator Python, Node 20+ and Chrome. Set `WLT_API_KEY` in the environment or the checkout's ignored `.env` for `submit`. Set `CHROME_PATH` if Chrome is installed elsewhere.

```sh
trial="$HOME/loopy-data/experiments/camera-replay-atlas-v1"
sim_python="$HOME/.local/share/loopy/simulator-venv/bin/python"
replay=research/camera-replay
"$sim_python" "$replay/atlas_trial.py" prepare --output "$trial"
npm ci --prefix "$replay/atlas-view"
node "$replay/atlas-view/render.mjs" "$trial" fixture
"$sim_python" "$replay/atlas_trial.py" submit --output "$trial"
node "$replay/atlas-view/render.mjs" "$trial" draft
node "$replay/atlas-view/render.mjs" "$trial" refined
"$sim_python" "$replay/atlas_trial.py" evaluate --output "$trial"
```

- `prepare` selects overlapping walkthrough views before reading the holdout. It writes registered RGB/EXR files at 1280×720, the frozen evaluation cameras, and the original hole masks and nearest-observed-pixel controls under `control/`. The current 31 photos contain 790,321 missing pixels in total. Nearest fill has a median per-photo absolute RGB error of 44.13 on a 0–255 scale.
- `prepare` also exports `room.json` with the tabletop placement for live simulation. For an existing frozen trial, run `atlas_trial.py export-room`. Loopy can then load the trial directory with `--sim-room` and render new views as the simulated head moves. [Simulator instructions](../../docs/operation.md#use-a-local-room-as-the-simulator-camera)
- `submit` uploads the 16 RGB/depth pairs as private project assets, then passes their IDs to each task. It saves asset IDs by input hash and persists separate idempotency keys and operation IDs in the private trial directory. Rerunning the command resumes the same jobs. The renderer uses the returned draft SPZ and the highest splat count returned by refinement. Each render has a receipt tying it to the SPZ and camera manifest.
- `fixture` loads a one-point SPZ through the same Spark binary loader and calibrated camera. It verifies the alpha centroid within 0.25 pixels at two known projections, (74.0, 33.6) and (64.0, 52.4), including a translated camera with 90° roll.
- `evaluate` checks registration against the 16 source images. Each arm needs at least eight views with ten feature matches within five pixels and median displacement at most five pixels. A failed check writes `alignment.json` and stops scoring.
- In `results.json`, compare `all_holes_mae` against nearest fill. Pixels an arm leaves uncovered use nearest fill for this metric. Read it alongside the fraction of each original hole filled, the fraction of original support retained, color error on shared support, and symmetric edge distance in pixels. Each matched PNG in `comparisons/` shows the photo with holes marked, local rendering, draft, refined, and the original photo, left to right. Photo poses are estimates, so registration error can contribute to color and edge error.
- The three-way tilted replay is `three-way.mp4`. Its tabletop flow residual compares tracked texture motion to the motion predicted by the original metric depth and poses. Track counts show how much of the surface supported the measurement. The return-to-start error measures deterministic revisit consistency. Planner scores use the same three policies, original foreground geometry, depth test and visibility labels. Per-frame `-fill.png` masks record new background coverage separately from the original support flags.

### Live comparison on 2026-11-21

Both Atlas jobs completed using the same 16 RGB-D views. Draft passed the source alignment criterion in 15 of 16 views and refined passed in 13. The table reports medians across the localized holdout photographs. Edge distance was measurable for 30 draft photographs and 31 refined photographs.

| Held-out measure (lower is better) | Local with nearest fill | Atlas draft | Atlas refined |
|---|---:|---:|---:|
| RGB error inside original holes (0–255) | 44.13 | 29.21 | 27.05 |
| RGB error on shared known pixels (0–255) | 45.74 | 36.98 | 35.67 |
| Symmetric edge distance on shared known pixels (px) | 4.37 | 6.18 | 2.80 |

Refined supplied color for 786,960 of 790,321 original hole pixels (99.57%) and beat nearest fill in 28 of 31 photos. It beat draft inside holes in 24 photos. The private example `photo-64-comparison.png` uses the photo with the median nearest-fill error. Refinement recovers the broad ceiling and doorway in that view and adds a dark ceiling detail absent from the photograph.

On the 85-frame tilted replay, tabletop feature-track p95 residuals were 0.68 px locally, 1.10 px for draft and 0.65 px for refined. The usable track counts differed (15,975, 4,428 and 5,491 respectively). The visual finder succeeded on 14/16 relocated episodes locally and 15/16 for each Atlas version. It succeeded on all eight stationary episodes with each renderer. Across all three, pose-only succeeded on 0/16 relocations and blank RGB succeeded on 8/16. These comparisons use the frozen simulated mug and original geometry labels. The generated background is appropriate for appearance variation, with the original depth and masks providing geometric supervision.
