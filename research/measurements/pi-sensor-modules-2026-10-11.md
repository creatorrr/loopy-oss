# Pi live sensor modules — 2026-10-11

Added a native Loopy Pi sensor widget and `/loopy hud` expanded view. All data
is read from the existing private Python preview endpoint; no camera reader,
model session, motor writer or device command is added. Native pose geometry
comes from the pinned antenna CAD and the same measured frame snapshot as the
image HUD. Camera/sound geometry, controller range estimates, anonymous tracks,
voice spans and awake timer retain the existing calibration/echo/unknown gates.

The expanded view includes native Braille diagrams, bars and lanes; `I` requests
the selected-format image when the terminal supports graphics. Unsupported
graphics or JPEG-to-PNG conversion keeps native diagrams. UI-only visibility
uses `/loopy hud on|off|status`. No sensor events are appended to Pi chat/model
history. Polling is bounded and read-only; detach aborts it.

Validation:

- 69 focused Python tests passed: native/Live pixel boundaries, JPEG/PNG preview
  byte equality, matched operator metadata, lifecycle, recording and HUD gates.
- 151 coordinator/Pi tests passed, including private socket image assembly,
  malformed-data rejection, safe labels, narrow-terminal widths, stale data,
  graphics fallback, the real Pi extension loader, widget visibility, detach,
  and absence of telemetry entries/model requests.
- TypeScript build, targeted Prettier and Python Ruff checks passed.
- Actual Pi1.1.0 was opened in an isolated ephemeral PTY. The current real
  backend was unavailable during an existing settings operation; stale-state
  presentation and `/loopy hud` entry/exit worked.
- A separate private synthetic fixture then drove changing frames/awake time,
  pose/cone/box diagrams, range bars and voice lanes in actual Pi. This is UI
  integration evidence, not live acoustic/physical acceptance or image-protocol
  validation in the user's terminal. Text preview: `/tmp/loopy-pi-hud-preview.txt`.

The user's existing Pi window was left intact because its settings panel had
a pending change. Manager revision16 was observed starting its local model;
that pre-existing operation was not interrupted. New Pi windows load the built
extension; the existing window needs `/reload` after finishing its settings.
No robot wake or model prompt was issued for this task.

Final readiness check: that pending revision16 startup completed normally,
managed/asleep with idle manager. `hud_preview` now returns the new structured
dashboard from the running backend; no competing restart was needed. The
existing Pi settings panel remains untouched and requires `/reload` afterward.
The actual Pi HUD client then read advancing real frames31→32 with measured
pose and uncalibrated direction, while asleep. Native text capture is at
`/tmp/loopy-pi-hud-live.txt`; no image upload, model request or motion occurred.
