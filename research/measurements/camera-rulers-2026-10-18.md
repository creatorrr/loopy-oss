# Camera rulers and optional sound direction — 2026-10-18

Implemented the reviewed five-label rulers in the deterministic renderer.
Horizontal labels (-40, -20, 0, +20, +40) occupy a 44-pixel HUD row below the
unchanged 768x432 camera region. Vertical labels (+30, +15, 0, -15, -30) sit
beside a line twelve pixels from the camera's left edge. UP/DOWN use larger,
dark-backed labels beside the end values, avoiding overlap. No tick marks, center
crosshair, FOV heading or explanatory sentence is drawn. Pose/view geometry is
compacted below the new row; the canvas remains 768x768.

Pixel positions are solved once from native intrinsics/distortion. Unknown
geometry is not fabricated; labels outside a narrower field are omitted.
Rulers describe camera-relative angular offsets, not absolute motion targets.
Head/body numerical displays in both the image and Pi use positive right/up;
SDK telemetry, motion targets and geometry retain their native convention.

`--hud-sound-direction` / saved `hud_sound_direction=true` enables the experimental
direction heading, legend/status and calibrated sectors. It defaults false,
including against an older metadata endpoint. Existing calibration and echo
gates remain. Speech activity and speaker labels are independent of this flag.

Validation: 34 focused HUD tests and 79 host/session/CLI/recording/prompt tests
passed, as did all 154 coordinator/Pi tests and the TypeScript build. The final
JPEG/PNG boundary tests include both ruler arrays. Checks cover geometry-dependent
positions, sign conversions, immutable source pixels, absent sound labels by
default, opt-in calibrated sectors, saved argument propagation and Pi parsing.
This is offline/protocol evidence; no motion or acoustic accuracy is implied.

The actual renderer was run on recorded frame104/source1081 with its matching
measured body and voice metadata. Artifact: `/tmp/loopy-rulers/frame-104.png`.
Source: `~/loopy-data/sessions/20261011T070438Z-managed/`; source recordings remain
outside Git. The artifact uses the current renderer rather than the earlier
generated visual mockup.

Managed rollout completed at saved revision23, preserving the existing
settings. The reloaded manager exposes the new advanced flag. Backend session
`~/loopy-data/sessions/20261018T115016Z-managed/` reports `dashboard-v3`, asleep,
no runtime/perception faults and `sound_direction=false`. The live preview
metadata contains all five labels per axis and camera rect `[0,0,768,432]`.
Existing Pi windows must `/reload` after any settings draft is finished.

Readability follow-up: visually inspected the saved render, then inset the
vertical line from 3px to 12px and moved UP/DOWN beside the end numbers with
opaque backing. Regenerated and visually checked the same recorded frame;
two focused rendering checks, Ruff and diff checks passed.
Loaded asleep with no fault at revision24, session
`~/loopy-data/sessions/20261018T115748Z-managed/`; other settings preserved.
