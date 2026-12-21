# Room surface guidance trial — 2026-11-01

## Current result

The user assessed the corrected point cloud and inferred floor/wall fills as
“really good” on 2026-11-01 and requested that the notes and scripts be saved
in the repository. Visual acceptance is now established for this experiment;
metric accuracy, hidden-state reasoning and Loopy camera registration remain
unverified. The exact slider values at the acceptance message were not saved.

The reproducible source snapshot, dependency pins, upstream patch and runbook
are in [../lingbot-map/](../lingbot-map/README.md). The final delivered trial
is `trial-20261101T072215Z-e89e6b`, initially exported as
`export-20261101T072219Z-39fdae`, using the restored outer-table-edge surface
export `surfaces-20261101T071208Z-7ab6a5`. Private recordings and geometry
remain outside Git in the Mac installation. The following sections preserve
the experiment's decisions and corrections in order.

The user judged the finer display a huge improvement and particularly preferred
the longer-context reconstruction. This is qualitative acceptance of the
comparison, not metric accuracy validation. The selected source for this trial
is `camera-20261101T062519Z-5a13b6-window32`, containing the same 115 captured
frames as the prior comparison. No further recording or model inference is
required for fitting surface proxies.

The user supplied two physical references: center table 117 × 117 cm and
bookshelf 8 × 8 feet (243.84 × 243.84 cm). The workbench uses one table edge for
scale and offers the bookshelf width or height as an independent check. These
measurements and the user's image endpoints are now saved. No reference or
calibration from the previous room was reused.

## Local implementation

Files live in the private Mac installation:
`/Users/diwank/loopy-model-trials/lingbot-map-20261024`.

- `structure_geometry.py`: plane fitting, rejection of nearly collinear marks,
  bounded convex-hull patches, optional walls upright to the fitted floor, and
  optional Wall 2 perpendicular to Wall 1.
- `structure_session.py`: reuses the established photo-depth picking,
  revision checks, preview/confirm, persistent undo/redo and atomic autosave.
  New selections and versioned exports live in the selected scan's
  `structures/` directory. The fine display uses the most confident half of
  predictions and every third retained point. Source predictions are unchanged.
- `structure_workbench.py` and `.html`: local UI on port 8771, embedded Viser
  scene on 8781, with independent original-cloud and fitted-surface layers.
  The original comparison viewers remain available. The initial photo is 43,
  which shows the center tabletop and bookshelf.
- Exports contain `surfaces.json` and `fitted-surfaces.ply`, with provenance,
  constraints, marked points, residuals, coordinate transform, units and the
  independent measurement check. An export without scale is explicitly in
  reconstruction units. Raw depth, camera poses and the source cloud are not
  geometrically corrected by this trial.

These are inferred surface patches over the scan. Filled regions do not prove
free space, hidden object state or unseen surface geometry. Three points define
a plane exactly; four or more spread-out samples provide a consistency check.
Perpendicular-wall fitting is optional and starts off. Fitting works before
metric scale is supplied.

## Validation

Geometry checks cover known plane normals/area, nearly collinear rejection,
upright/perpendicular constraints, and correct projection of the fine cloud.
The latter agrees with the existing saved-geometry projection within 5.5e-8
raw units in a sampled frame.

An isolated browser session with synthetic selections over saved private
images checked preview/cancel, fitting without scale, independent replacement,
undo/redo after reload, all three overlays, relative and metric exports,
coordinate transforms, layer visibility, provenance and 1280 × 800 layout.
A checkbox save flicker found during testing was fixed. A separate follow-up
verified that C/D checks persist and export without changing scale or surfaces.
No page errors remained. Private screenshots and reports are under
`checks/structure-workbench-20261101/`, outside Git. No test selections were
copied to the live workbench.

## First user export

The user saved `surfaces-20261101T065522Z-0d3a81`, revision 39, under the selected
scan's `structures/` directory. It contains eight floor marks, seven Wall 1
marks, six Wall 2 marks, table scale endpoints and bookshelf check endpoints.
The export is in metres with floor-aligned axes: origin at the first floor
point projected onto the fitted floor, +X toward the second floor point and
+Z up. This origin is not Loopy's position. The scale is 4.757859728 metres per
raw reconstruction unit. Both upright and perpendicular wall constraints
were enabled by the user.

Selected-point residuals around the fitted surfaces are:

| Surface | RMS | Maximum absolute residual |
| --- | ---: | ---: |
| Floor | 9.43 cm | 17.93 cm |
| Wall 1 | 10.90 cm | 19.83 cm |
| Wall 2 | 3.53 cm | 6.25 cm |

Separately fitted unconstrained wall normals are 89.15 degrees apart. This
supports trying the right-angle prior, but is not independent room geometry
validation. The bookshelf check measures 232.59 cm against 243.84 cm supplied
by the user: 11.25 cm short, or 4.61%. It was not used to fit scale.

Private photo plots show the floor and wall marks on plausible intended
surfaces. They do not reveal obvious furniture selections that explain the
scatter. Two reference details need refinement before treating the scale
check as settled: bookshelf D in photo 40 is at image row 1, so the full top
endpoint is not clearly visible; table B in photo 43 appears on the wooden
front face below the tabletop edge. Prefer a bookshelf width with both outer
edges visible, and A/B on the endpoints of the same tabletop edge. Keep the
surface marks rather than deleting points just to reduce the residuals.

The audit did not change any picks, exports or source geometry. Its report
and photo plots are in the private Mac directory
`checks/structure-workbench-20261101/export-audit-065522/`. Remaining attended
work is to refine the two measurement references and assess the overlays.
Metric accuracy and Loopy's registration in this coordinate frame have not
been established.

## Revised user export

`surfaces-20261101T070633Z-fe3b2a` (revision 45) replaces A/B using photo 41
and C/D using photo 39. Surface marks and constraints are unchanged. The new
scale is 4.393079195 metres per raw unit; the bookshelf check is 222.73 cm,
21.11 cm (8.66%) short. Smaller metric plane residuals in this export result
only from the changed scale, not better surface agreement.

The new bookshelf photo shows the full height at the chosen endpoints. Table
B still appears on the front wooden face, at pixel (273, 254), below the
tabletop corner near (274, 240). Browser checks at device pixel ratios 1 and 2,
and zoom factors 1 and 3, confirmed the click-to-source-pixel mapping. Preview
requests were intercepted in the isolated test page; no user state changed.
The displayed JPEG uses the same prediction image as the depth array.

A diagnostic candidate at the visible tabletop corner was chosen visually,
not by minimizing the bookshelf error. Its coordinates, resulting check and
marked close-up are saved under the private Mac directory
`checks/structure-workbench-20261101/export-audit-070633/`. This candidate has
not been applied to the live draft or either export. Remaining user action:
replace B at that corner; keep the surface marks and revised bookshelf span.

## Endpoint correction and working export

**Superseded: the assistant misidentified the outer tabletop corner. See the
user clarification below; this adjustment must not be used for calibration.**

The user's next export, `surfaces-20261101T070932Z-dda9e7` (revision 47),
placed B at (273, 251), still below the marked tabletop corner. Its bookshelf
check was 222.25 cm, or 8.85% short. To avoid another manual picking cycle,
the assistant moved only B to (274, 240) in photo 41 using the workbench's
revision-checked preview/accept API, then exported
`surfaces-20261101T071001Z-4c717d` (revision 48). This was a working export
before the user's clarification below; previous exports remained intact.

The corrected scale is 4.546255828 metres per raw unit. The independent
bookshelf check is 230.49 cm versus 243.84 cm: 13.35 cm (5.47%) short. This
single-span discrepancy is not a room-wide accuracy bound. Plane RMS values
are 9.01 cm for the floor, 10.41 cm for Wall 1 and 3.38 cm for Wall 2. Their
raw fits have not changed; the metric residuals reflect the new scale.

Validation compared live state and the new export with the user's revision
47: only B changed, source identities match, the original export is bytewise
unchanged and Undo reports `Set B`. Private provenance is saved in
`checks/structure-workbench-20261101/export-audit-070932/correction.json`,
including explicit assistant attribution. No further point selection is
needed for this surface-fitting pass. The remaining scale discrepancy is
unresolved; this is approximate geometry, not validated precise positioning
or a registration of Loopy's camera.

## User clarification: restore the outer wooden border endpoint

The user clarified that the checkered stone surface is inset into a flat
wooden tabletop border of the same color as the vertical sides. Their B
selection is the correct outer endpoint. The assistant had mistaken that
horizontal border for the vertical face and moved B to the stone inset
corner. Earlier photo interpretations and requests to move B were wrong.

Moving B increased every metric length by 3.7076%, from 4.383726257 to
4.546255828 metres per raw unit. It did not change raw reconstruction shape
or detail. The apparently improved bookshelf check did not validate the
incorrect endpoint; a check must not dictate where a physical endpoint lies.

The assistant used Undo to restore the user's revision-47 inputs exactly,
then saved a new version. Live inputs, export transform and surface geometry
were checked for exact equality with `surfaces-20261101T070932Z-dda9e7`.
The restored bookshelf check is 222.25 cm versus 243.84 cm, an unresolved
8.85% shortfall. The original user export remains bytewise unchanged.
Private `checks/structure-workbench-20261101/export-audit-070932/restoration.json`
records the new export identity and supersedes `correction.json`. Use the
restored outer-edge calibration for subsequent work; do not reinterpret B
from the low-resolution photograph or tune it to improve the check.

## Separate point cloud correction and surface fills

The user authorized modifying a separate cloud and filling the floor/walls.
The source is the restored outer-edge export
`surfaces-20261101T071208Z-7ab6a5`, revision 49. No measurements or annotations
were changed. The initially verified comparison trial was
`corrections/trial-20261101T071837Z-2d7d4f` under the selected scan. It uses
`surface_cloud_geometry.py` and `surface_cloud_trial.py` in the private Mac
installation. The comparison viewer is `http://localhost:8772`; the original
annotation workbench and reconstruction viewers remain available.

The same median-confidence, every-third-point cloud contains 2,918,970 points.
Normals are estimated from smoothed depth in each source photo, rejecting
strong depth discontinuities. A point is eligible only if its projected
position is inside a marked surface's convex hull, its distance to that plane
is at most 25 cm, and its normal is within 30 degrees of the plane normal.
This is geometric gating, not semantic furniture segmentation. Each point is
assigned to at most one plane. Default strength is 90%, tapering smoothly to
zero at the outer distance limit. Movement is along the plane normal only.

At the default settings, 588,088 points move, with maximum displacement
14.98 cm. All ineligible points remain byte-for-byte identical in the exported
point arrays. Selected-point plane RMS changes are:

| Surface | Before | After |
| --- | ---: | ---: |
| Floor | 7.57 cm | 1.31 cm |
| Wall 1 | 9.11 cm | 3.07 cm |
| Wall 2 | 4.26 cm | 0.78 cm |

These reductions follow from projecting points toward the selected planes;
they are not independent evidence of room accuracy. The 8.85% bookshelf
discrepancy remains recorded and unresolved. Camera poses are not optimized.

Separate planar fill meshes are triangulated on a 3.5 cm grid within the
marked hulls. Colors are averaged/interpolated from nearby eligible surface
observations, fading to a neutral median surface color beyond local support.
This can fill underneath furniture but does not extend walls across unmarked
doorways or invent additional room boundaries. Fills have a 3 mm visual
offset behind each plane to avoid overlap flicker. They render on both sides.

The viewer offers original, corrected, and corrected-plus-filled modes without
changing camera position; strength and distance controls; individual surface
toggles; affected-point highlighting; neutral or sampled fill colors; and
viewpoints from the original photos. A ceiling cutaway applies only to the
viewport. The save button writes separate versioned corrected-cloud NPZ/PLY,
inferred-surface PLY, and provenance JSON. The base comparison NPZ preserves
original metric points, colors, normals, source-frame indexes and membership.

Synthetic checks cover distance/normal/hull rejection, unchanged furniture
examples, zero/disabled identity, normal-only bounded movement, polygon
winding, and bounded planar fill geometry. An actual-cloud audit verifies
finite coordinates, unchanged ineligible points/colors/source indexes,
nonincreasing selected-point residuals, source export hash preservation and
maximum tangential numerical error below 2.5e-7 m. Initial browser inspection
found a camera-position ordering bug (Viser translates look-at when position
changes); setting the target last fixed the blank first view. Private checks
and screenshots live in `checks/surface-cloud-20261101/`. The user subsequently
accepted the visual result, as recorded at the top of this note.

Browser checks exercised all three comparison modes, highlighting, surface
visibility, fill coloring, strength/range controls, the recorded-camera view,
and the versioned export button without page errors. The UI export was read
back and its entire point array compared with the correction computed from
its saved settings; they matched exactly, with the user's B and source export
preserved. A long automation run was interrupted while its Python transport
parsed accumulated large cloud messages, then the remaining camera/export
checks completed in a fresh browser. Viewer settings are shared across
clients; future mutating UI checks should use an isolated port. The delivery
process was restarted after testing to restore the default 90% strength,
25 cm range, sampled fills, ceiling cutaway and highlighting off. The active
delivery trial is identified by `corrections/latest.json` and its export by
the trial's own `latest.json`; earlier test trials remain preserved.
