# LingBot room mapping experiment

Tools tested on the native M5 Max / 36 GB Mac. Commit `c3823cd` preserves the
original exact runtime snapshot; later changes extend that saved version.
The user judged the walkthrough point-cloud correction and surface-fill
comparison “really good”, then visually accepted the fixed-base annotation and
object-box experiment on 2026-11-01 with the same assessment. Metric accuracy
and registration of Loopy's camera remain separate work.

The workflow is: camera recording → LingBot reconstruction → longer-context
comparison → measured scale and marked planes → corrected cloud and inferred
floor/wall fills. It runs independently of the robot and Loopy's motor loop.

## Contents

| Files | Purpose |
| --- | --- |
| `tools/camera_capture.py`, `.html` | Local browser capture; 64/128/256-frame limits and 0.5/1/2 FPS choices |
| `tools/run_trial.py` | Bounded native-MPS reconstruction and saved predictions |
| `tools/run_diagnostic.py` | Larger-context experiment, including masked SDPA padding/cache clearing |
| `tools/view_trial.py`, `view_quality.py`, `preview_trial.py` | Saved-cloud viewers, fine rendering and static inspection |
| `tools/diagnose_room.py` | Image correspondences and geometric consistency diagnostics |
| `tools/calibration_geometry.py`, `calibration_session.py`, `calibration_workbench.*` | Metric transform, persistent picks/undo and photo-based calibration |
| `tools/structure_geometry.py`, `structure_session.py`, `structure_workbench.*` | Bounded floor/wall planes and optional upright/right-angle constraints |
| `tools/surface_cloud_geometry.py`, `surface_cloud_trial.py` | Reversible point correction, inferred fills, comparison UI and separate exports |
| `tools/annotation_tool.py`, `annotation_workbench.*` | Source-photo pixel overlays, validation and revisioned human/agent editing |
| `tools/annotation_fleet.py`, `annotation-worker-prompt.md`, `annotation-fleet-roles.json` | Isolated Codex CLI annotation workers, status and mechanical merge |
| `tools/annotation_support.py`, `annotation-revision-prompt.md` | Read-only source-photo confidence diagnostics and evidence-bounded revision loop |
| `tools/annotated_cloud.py`, `annotated_viewer.py` | Arbitrary bounded plane patches, conservative curved-surface duplicate cleanup and comparison |
| `tools/object_boxes.py` | Separate named object boxes fitted to retained observed points |
| `tools/check_*.py` | Geometry, session, capture and browser checks; fixture requirements below |
| `tools/calibrate_trial.py` | Earlier 3D-picking interface, retained for provenance |
| `tools/deploy_capture_update.py`, `camera_capture_next.html` | Historical capture-page deployment helper; not needed for normal use |
| `source-manifest.json` | SHA-256 and size of every saved tool; current installable source version |
| `accepted-fixed-base-run.json` | User acceptance, exact result/settings, and hashes of 125 private source/evidence/output files |
| `requirements-macos.txt` | Exact installed package versions, excluding the editable upstream checkout |
| `patches/` | Complete tested changes against pinned upstream, including the presentation helper |
| `install_tools.py` | Copy/check tools in an external trial directory, backing up differing source files |

The source snapshot is intentionally kept together: tools locate `app/`,
`results/`, `captures/` and their HTML siblings relative to their own files.
**Install into an external trial directory before running them.** This avoids
writing private media into the repository and preserves the tested paths.
The installer never starts/stops services or changes captures, picks or results.

## Use the existing Mac installation

Current data directory:
`/Users/diwank/loopy-model-trials/lingbot-map-20261024`.

From this repository, first verify the snapshot against that installation:

```sh
python3 research/lingbot-map/install_tools.py \
  /Users/diwank/loopy-model-trials/lingbot-map-20261024 --check
```

No copy is necessary if it matches. For a new external directory, or to install
this snapshot, omit `--check`. `--dry-run` lists changes without writing.
Differing existing scripts are backed up under `tool-backups/` before replacement.
Run native Mac Python, rather than the OrbStack Linux interpreter, for inference.

The visually accepted reconstruction is
`camera-20261101T062519Z-5a13b6-window32` (115 frames). The correct calibration
is `surfaces-20261101T071208Z-7ab6a5`; it preserves the user's **outer wooden
tabletop edge**, not the inner stone inset. The default correction/fill trial
delivered for review is `trial-20261101T072215Z-e89e6b`, with initial export
`export-20261101T072219Z-39fdae`. Later UI saves may create newer versions.
The exact slider state at the user's acceptance message was not recorded.

Restart individual tools only when the corresponding service has stopped:

```sh
cd /Users/diwank/loopy-model-trials/lingbot-map-20261024

# Capture UI: localhost:8766 (baseline reconstruction uses eight-frame windows).
.venv/bin/python camera_capture.py

# Fine/longer-context comparison: localhost:8770.
.venv/bin/python view_quality.py \
  --name camera-20261101T062519Z-5a13b6 \
  --variant camera-20261101T062519Z-5a13b6-window32 --port 8770

# Existing picks and floor/wall guidance: localhost:8771, embedded viewer 8781.
.venv/bin/python structure_workbench.py \
  --name camera-20261101T062519Z-5a13b6-window32 --port 8771 --viewer-port 8781

# New versioned correction trial and comparison: localhost:8772.
# This recomputes the postprocessing from saved predictions, not model inference.
.venv/bin/python surface_cloud_trial.py \
  --name camera-20261101T062519Z-5a13b6-window32 \
  --surfaces surfaces-20261101T071208Z-7ab6a5 --port 8772
```

Run each long-lived server in its own terminal. They bind to loopback. Do not
run the historical deployment helper merely to open an existing viewer.
It stops/replaces a capture service and was written for a specific migration.

## Fresh installation

These commands use the saved, tested revisions rather than current upstream.
The dependency list is a native-macOS environment snapshot, not a portability
claim for Linux, Windows or other Python versions. No model weights, upstream
checkout, private photos or generated geometry are stored here.

```sh
REACHY_REPO=/path/to/reachy
LINGBOT_TRIAL_ROOT="$HOME/loopy-model-trials/lingbot-map"
python3 "$REACHY_REPO/research/lingbot-map/install_tools.py" "$LINGBOT_TRIAL_ROOT"

git clone --no-checkout https://github.com/Robbyant/lingbot-map "$LINGBOT_TRIAL_ROOT/app"
git -C "$LINGBOT_TRIAL_ROOT/app" checkout --detach 7ae07810ddac6f449f856ca0f6260ab3e1dcaa84
git -C "$LINGBOT_TRIAL_ROOT/app" apply --check "$REACHY_REPO/research/lingbot-map/patches/macos.patch"
git -C "$LINGBOT_TRIAL_ROOT/app" apply "$REACHY_REPO/research/lingbot-map/patches/macos.patch"

cd "$LINGBOT_TRIAL_ROOT"
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r "$REACHY_REPO/research/lingbot-map/requirements-macos.txt"
uv pip install --python .venv/bin/python --no-deps -e ./app
```

Download and verify the checkpoint from native Python:

```sh
.venv/bin/python - <<'PY'
import hashlib
from huggingface_hub import hf_hub_download
path = hf_hub_download(
    repo_id="robbyant/lingbot-map", filename="lingbot-map-long.pt",
    revision="204754b72bb24f561f8d7e7e1e4e4cd9e809adf9", local_dir="checkpoints")
h = hashlib.sha256()
with open(path, "rb") as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
        h.update(chunk)
assert h.hexdigest() == "832bc82cbae0bc9bbe946ef5ee1f7226abd8c0e183ccf8beddbb3d133576f409"
print("Checkpoint verified")
PY
```

Fresh dependency installation/download has not been repeated for this archival
step. The upstream patch was checked and reconstructed against clean files at
the pinned revision; the archived tools were compared to the running install.

## Repeat with another room

1. Start the capture UI and explicitly enable the camera. The successful newer
   room capture used about 60 seconds at 2 FPS, yielding 115 usable frames.
   Move slowly with overlap and some sideways translation; more time/frames
   alone did not produce a better reconstruction. Review the diagnostic note
   below before attempting a long full-room loop.
2. Build the baseline from the capture page. Preserve its capture/result ID.
3. Run the longer-context alternative with a **new result name**. Example for
   the 115-frame capture (substitute the ID and count for another recording):

   ```sh
   .venv/bin/python run_diagnostic.py \
     --image-folder captures/camera-20261101T062519Z-5a13b6/frames \
     --source-kind browser_camera --frames 115 --mode windowed --window 32 \
     --kv-window 8 --scale-frames 2 --bucket-sdpa --clear-mps-cache \
     --name camera-20261101T062519Z-5a13b6-window32-new
   ```

4. Compare fine rendering with `view_quality.py`. Default upstream point sizes
   can obscure available detail. The longer-context result was preferred here,
   but it did not solve all revisit/loop consistency errors.
5. Open `structure_workbench.py` on the selected result. Enter a physical edge
   length and choose its endpoints. Mark spread-out floor and wall points;
   different photos are allowed. Check another measured span independently.
   Export the surface fit. Do not move a correct physical endpoint merely to
   improve the check; the table's wooden border caused exactly this mistake.
6. Run `surface_cloud_trial.py` with that result and exported surface ID. Use
   original/corrected/filled modes at the same viewpoint. Highlight affected
   points, adjust strength/range and surface toggles, then save a separate copy.

The MPS runners use FP32 and a 0.65 allocation fraction, with CPU fallback
disabled. The 32-frame experiment uses a specific masked-padding workaround
for attention/cache behavior; simply increasing a window in the baseline
runner is not the same configuration. Choose fresh result names because the
early runner scripts are experiment harnesses, not a versioned job database.

## Scan from Loopy's intended position

The `fixed_base` capture profile is an experiment in what a camera can reconstruct
while looking around from approximately one spot. It uses the same learned
model, with the preferred 32-frame context and fine point rendering. It does
**not** constrain the predicted camera positions or align them to the existing
map. A fixed robot base also does not mean an exactly fixed camera center:
turning and tilting an offset camera introduces small translations.

The running experiment uses capture port **8773**, separate from the normal
walkthrough page, and its result opens on **8783**. If the service is stopped:

```sh
cd /Users/diwank/loopy-model-trials/lingbot-map-20261024
LOOPY_CAPTURE_PROFILE=fixed_base LOOPY_CAPTURE_PORT=8773 \
  LOOPY_CAPTURE_VIEWER_PORT=8783 .venv/bin/python camera_capture.py
```

Use one reconstruction at a time across capture pages. The camera starts only
when the user enables it. The profile defaults to **128 frames at 2 FPS**:

1. Place the **webcam lens** near the intended robot eye position and height.
   Mark that spot if useful. The laptop body's center is not the camera center.
2. Keep the lens near that spot; small natural movements are fine. Start on a
   detailed view, turn slowly about 60 degrees left, sweep through to about
   60 degrees right, then return to the starting view. Aim for 45–60 seconds.
   Keep the lid angle steady for the first trial; no full turn is required.
3. Stop and build. This page runs `run_diagnostic.py` directly with window 32,
   KV window 8, two scale frames, masked SDPA padding and MPS cache clearing.
   Results and raw captures receive new IDs. Existing maps/picks stay separate.
4. Inspect geometry and the source-camera views before applying plane/fill
   corrections. Check whether the estimated camera centers remain clustered,
   and whether revisiting the starting direction agrees. A panorama-like
   appearance alone does not establish correct depth or metric scale.

With exact rotation about the optical center, images provide no translational
parallax for depth triangulation. The learned model may still predict depth,
but this test has less geometric evidence than a walkthrough. Furniture hides
surfaces from this position. Later matching these images to the existing room
map is a separate localization experiment; that registration is not implemented.
See [Handling Pure Camera Rotation in Keyframe-Based SLAM](https://schmalstieg.github.io/pdf/Schmalstieg_258.pdf)
for the geometric distinction between rotational observations and triangulated
3D landmarks; it is not a LingBot performance benchmark.

The capture metadata records `capture_profile`, `reconstruction_profile` and
`position_constraint_applied: false`. `check_capture_profiles.py` covers both
runner/viewer routes using mocked child processes. The capture validation was
also run under both profiles, and an isolated Chrome check verified the defaults
and that opening the page does not request camera access. These checks validate
setup only; the user's fixed-position recording and its result are still pending.

## What the final correction does

At the initial 90% strength / 25 cm range, about 588,000 of 2.9 million points
move, by at most 15 cm. Eligibility requires membership in a marked patch,
proximity to its plane and a compatible depth-derived normal. Pulling tapers
at the distance boundary. Furniture is not semantically segmented, so inspect
the highlighted points before relying on the result.

Fills are separate inferred meshes bounded by the marked polygons, optionally
colored from nearby scan evidence. They can extend beneath furniture. They do
not establish empty space, hidden object state, unseen room boundaries or
newly observed texture. The source point cloud, depths and camera poses stay
intact; a separate cloud contains the actual point changes.

One table edge sets scale. The correct bookshelf check remains 8.85% short;
this is not a measured global error bound. Better measurements can refine
scale later, but a single scalar cannot repair local shape distortion. No
Loopy camera registration or continuous room tracking has been implemented.

## Agent annotation and object layers

The user requested that the primary agent **only build tools, iterate prompts
and oversee the process**. It must not choose points, edit proposals, tune
individual corrections or act as the geometry reviewer. The division of work is:

- Three independent **GPT-6.1 Terra / xhigh** CLI contexts annotate room surfaces,
  table/seating, and bookshelf/other objects in separate workspaces.
- A separate Terra operator validates and mechanically merges completed
  proposals, runs correction/object-box tools, and sends annotation errors back
  to the originating annotator. It preserves each earlier version.
- A separate Terra reviewer inspects source-photo overlays and actual before/
  after results. Acceptance, partial coverage and rejections are its decisions.
- Tool/prompt changes respond to concrete failures, without the primary agent
  supplying corrected coordinates or deciding which surface is physically right.

The first Sol annotation attempt was superseded at the user's request. The
Terra workers' actual `turn_context` records were verified to contain model
`gpt-6.1-terra` and effort `xhigh`, rather than relying solely on command flags.

### Source-only task inputs

The user's current reconstruction screenshots are held out from annotation
prompts and few-shot examples. Workers inspect the current **raw camera photos**
and overlays of their own selections. Older-room examples are allowed by the
user but are not required or supplied in this first fleet. Private photos,
proposals, worker logs and reconstructed results remain outside Git.

Coordinates always use the original 960×540 photographs with zero-based frame
indices. The correction code maps them to the saved 518×294 predictions using
pixel-center resizing. An image coordinate grid, numbered vertices, explicit
surface modes and JSON validation avoid fragile 3D mouse picking. The editor
provides undo/redo, revision conflicts, backups and an explicit reload of CLI
edits. Agent scripts can operate directly on JSON and render overlays.

The schema distinguishes a flat `plane` from a curved `reference_surface`.
Bookshelf board faces may be planar; cubbies and curved chair backs are not a
single plane. Material boundaries alone do not establish different heights.
The table's outer wooden border is flat and its measured outer edge is 1.17 m;
do not substitute a stone-inset edge or invent an unmeasured height offset.

### Reproduce the workflow

Install the tool files into the external trial root using `install_tools.py`.
Prepare a source task with native Mac Python; the subsequent CLI workers run
under Linux and use the existing repository venv's Pillow for overlays. Keep
the venv interpreter path intact: resolving its symlink loses its packages.

```sh
# Native Mac Python. Use a fresh external directory each time.
R=/Users/diwank/loopy-model-trials/lingbot-map-20261024
SCAN=camera-20261101T074411Z-f27319
mac "$R/.venv/bin/python" "$R/annotation_tool.py" prepare \
  --root "$R" --name "$SCAN" --workspace "$R/annotations/source-task-NEW"

# Linux, from this repository. No screenshots are attached to the CLI prompt.
.venv/bin/python "$R/annotation_fleet.py" launch \
  --fleet "$R/annotations/terra-NEW" \
  --source-workspace "$R/annotations/source-task-NEW" \
  --prompt-template research/lingbot-map/annotation-worker-prompt.md \
  --roles research/lingbot-map/annotation-fleet-roles.json \
  --model gpt-6.1-terra --effort xhigh --python "$PWD/.venv/bin/python"

python "$R/annotation_fleet.py" status --fleet "$R/annotations/terra-NEW"
python "$R/annotation_fleet.py" merge --fleet "$R/annotations/terra-NEW"
```

Merge refuses incomplete workers, conflicting IDs, conflicting scale references,
crossed polygon boundaries and mismatched source identity. The operator, not
the tool-building agent, consumes the printed merged-workspace path:

```sh
mac "$R/.venv/bin/python" "$R/annotated_cloud.py" \
  --root "$R" --name "$SCAN" --annotations "$MERGED/annotations.json"
mac "$R/.venv/bin/python" "$R/object_boxes.py" \
  --trial "$TRIAL" --annotations "$MERGED/objects.json"
mac "$R/.venv/bin/python" "$R/annotation_workbench.py" \
  --workspace "$MERGED" --port 8774
mac "$R/.venv/bin/python" "$R/annotated_viewer.py" \
  --trial "$TRIAL" --objects "$BOXES_JSON" --port 8775
```

When fit anchors are skipped, the operator can export diagnostics in each
worker's workspace and resume that original worker with the revision prompt:

```sh
mac "$R/.venv/bin/python" "$R/annotation_support.py" \
  --root "$R" --workspace "$R/annotations/terra-NEW/room" --frames all
```

This produces a new `support-*` folder with overlays and a JSON report. Numbered
anchors map to the exact predicted pixels, with depth validity and the same
global-median confidence gate used for explicit plane fitting. The report never
changes proposals or thresholds. Confidence helps find supported observations;
it does not prove surface identity or correct geometry. An annotator may retain
a skip if the same physical face has insufficient support. Revision events must
append to the original `worker-events.jsonl`, so status/merge sees the latest
turn rather than its earlier completion. Wait for the resumed turn to start and
complete before merging; launching a process is not proof that it has started.

The new pipeline leaves points in their original reconstruction frame. A valid
scale reference supplies approximate metric metadata and a displacement cap;
it does not register the camera to Loopy or establish metric accuracy. Plane
correction requires polygon, reference-depth, normal and distance agreement.
Overlapping eligible corrections abstain. Curved-surface processing only
suppresses nearby inconsistent back layers under conservative evidence gates;
it does not flatten the object. Zero strength preserves all original points.
Inferred fills are separate meshes and start hidden in the comparison.

Object silhouettes are separate from correction regions. Boxes are fitted from
the corrected, retained points actually observed inside those silhouettes.
They use an up-aligned orientation and robust bounds; their center, axes, sizes,
supporting frame IDs and confidence notes are exported. An incomplete silhouette
or missing backside yields incomplete observed extent, not a measured full-object
dimension. Open shelves and gaps between chair legs can include background;
the independent reviewer must assess those boxes before they are used.

Additional checks:

```sh
python "$R/check_annotation_fleet.py"
mac "$R/.venv/bin/python" "$R/check_annotation_support.py"
mac "$R/.venv/bin/python" "$R/check_annotation_workbench.py" --browser
mac "$R/.venv/bin/python" "$R/check_annotated_cloud.py" --browser
mac "$R/.venv/bin/python" "$R/check_object_boxes.py"
```

The tests use isolated synthetic workspaces, mocked worker launches and separate
browser servers. They establish tooling behavior, not correctness of an actual
room annotation. The live fleet records and independent review remain private
under `annotations/terra-fixed-base-20261101/`.

### First fleet outcome

The user subsequently visually accepted this result on 2026-11-01: **“this is now
really good. please save everything to the repo”**. The earlier independent
Terra review gave a **partial** technical verdict; its coverage limitations are
preserved alongside that acceptance. Trial `annotated-20261101T081223Z-7227e9cd` and object export
`objects-20261101T081229Z-0df1edd8` are preserved in the external installation.
The comparison is on `localhost:8775`; the source-photo workbench is on `8774`.

The operator reports bounded changes to a patterned-wall patch and a tabletop
tile, but the review did not establish a clear overall room repair. Five wall
regions remained skipped for insufficient reliable anchors. The original
annotator disabled one blue-wall correction after the reviewer isolated a
visible regression with a same-camera toggle. Revised bookshelf observations
excluded the two confirmed contaminated background patches, using visible board
support; this is still an incomplete observed extent, not the full shelf shape.

The reviewer checked unchanged unassigned points and bounded displacement.
All 75 source photographs and the prediction file retained their hashes. All
11 initial/revision annotation turns were independently checked in CLI
`turn_context` records as `gpt-6.1-terra` with `xhigh` effort. Detailed decisions
and artifact hashes live in the private fleet's `review.json` and
`operator-report.json`. The primary agent built tools and revised prompts;
the delegated workers, operator and reviewer made the annotation and correction
decisions. Metric accuracy, complete room geometry and Loopy registration remain
unestablished by this experiment.

### Reopen the accepted fixed-base result

The complete accepted-run inventory is in
[`accepted-fixed-base-run.json`](accepted-fixed-base-run.json): source scan,
merged annotation workspace, correction parameters, object export, prompt and
review provenance, file sizes and SHA-256 hashes. The 125 listed private files
were verified at archival time, including both artifact manifests and the
matching merged surface/object documents. All 45 runtime tools matched their
committed source. Exact client camera position and viewer toggle settings at
the user's acceptance were not captured.

The data remains under the existing external trial root. To reopen the saved
outputs when these ports are no longer running, use two terminals on the Mac:

```sh
R=/Users/diwank/loopy-model-trials/lingbot-map-20261024
SCAN=camera-20261101T074411Z-f27319
TRIAL="$R/results/$SCAN/annotation-corrections/annotated-20261101T081223Z-7227e9cd"
BOXES="$R/results/$SCAN/annotation-corrections/object-boxes/objects-20261101T081229Z-0df1edd8/boxes.json"
"$R/.venv/bin/python" "$R/annotated_viewer.py" \
  --trial "$TRIAL" --objects "$BOXES" --port 8775
```

```sh
R=/Users/diwank/loopy-model-trials/lingbot-map-20261024
MERGED="$R/annotations/terra-fixed-base-20261101/merged-20261101T081215Z-c9f749fe"
"$R/.venv/bin/python" "$R/annotation_workbench.py" \
  --workspace "$MERGED" --port 8774
```

These commands read existing results; they do not rerun the model or correction.
From the Linux workspace, prefix the native Python commands with `mac`. The
earlier reproducibility commands regenerate separate versioned outputs from the
preserved annotations when needed. The repository stores source, prompts,
settings, summaries and hashes; private media, annotations and geometry remain
in the external trial directory under the established storage policy.

## Validation and fixture requirements

Run these from the external directory, using its Python:

```sh
.venv/bin/python check_calibration.py
.venv/bin/python check_capture_limits.py
.venv/bin/python check_capture_profiles.py
.venv/bin/python check_surface_cloud.py
```

They cover synthetic geometry and local capture validation without accessing
the robot. `check_calibration_session.py` additionally needs the saved public
`results/loop-16-windowed` fixture. Browser harnesses have hardcoded fixture
IDs/ports and may change a running viewer's global settings or annotations.
Use a **separate test installation and ports**, never the user's active room
workbench. `check_camera_flow.py` also needs `synthetic-camera.y4m` generated
from public images and performs real model inference. That media is excluded.

The historical `check_surface_cloud_browser.py` is a record of the exercised
flow, not an unattended acceptance suite: the large WebSocket messages can
stall its Python transport during a long run. Camera/export checks were also
completed in shorter fresh-browser runs. Exact scripts are preserved rather
than silently presenting a rewritten test as the one that ran.

Private screenshots, picks, audit arrays and reports remain under the external
installation. Source hashes in `source-manifest.json`, pinned dependencies and
the patch make this source snapshot reviewable without those private files.
`validation.json` records the original archive checks at `c3823cd`;
`fixed-base-validation.json` records the subsequent capture-profile checks;
`annotation-validation.json` records the fleet, geometry, support and browser
checks. A native-Mac numerical issue was isolated to spurious Accelerate matrix
product flags; the new geometry path uses explicit non-BLAS contractions with
finite-result checks rather than suppressing warnings.

## Notes and provenance

- [Model survey and intended Loopy roles](../embodied-models-2026-10-24.md)
- [Mac setup, capture and calibration history](../measurements/lingbot-map-mac-2026-10-24.md)
- [Reconstruction and rendering diagnostics](../measurements/lingbot-map-room-diagnostics-2026-11-01.md)
- [Surface fitting, correction, tests and accepted result](../measurements/lingbot-map-room-guidance-2026-11-01.md)
- [Upstream patch provenance and license](patches/README.md)
