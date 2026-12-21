# Bundled controls — implementation and validation

Implemented the approved Loopy launcher, persistent configuration manager,
Pi feature/setup/hardware views, local drafts with revision-checked Apply,
explicit live/restart catalog, dependency handling, doctor, and direct basic
control fallback. Installed `~/.local/bin/loopy`. The user requested latest Pi;
the project now pins the verified npm release **1.1.0** for Pi and its matching
Chord, agent-core, AI and TUI packages. The global installation is unchanged.

## Offline evidence

- 233 affected Python regression tests passed. After final stop-ack and
  configured-motion changes, the focused session/hardware suite passed all
  18 cases, including both enabled and disabled application motion.
- 133 Pi/coordinator tests passed against Pi 1.1.0, including the real extension
  loader, draft isolation, Apply, terminal sizing and large catalog responses.
- TypeScript build, Prettier, Python Ruff, shell syntax and diff whitespace pass.
- Real child-process test kills the manager, confirms the fake backend survives,
  sends a direct wake, and starts a replacement manager without replay.
- Tests cover revision conflicts, durable IDs, stale state, pricing expiry,
  no antenna targets while released, overload rejection and measured-pose
  pinning before writing resumes.

## Live evidence

Opened Pi 1.1.0 in a real PTY; automatic dashboard and view navigation work.
Refreshed existing user pane `%2` in `am_b1a1899f` with `--continue` and the new
manager endpoint. Its dashboard reports connected/asleep.

The first adopting restart exposed a coordinator that closed before its stop
acknowledgement. The original app exited 0 and released its socket. Stop now
verifies socket absence, released robot lock and recorded process termination
without resending. A separate runtime-path issue was found and fixed: manager
paths now follow saved configuration even when the backend socket is absent,
and the singleton lock belongs to the config directory. The temporary two
managers were stopped by verified process identity; the backend was preserved.

Final managed restart receipt `900477d5-930d-4ebf-98d1-0d8c10369667` completed
ASLEEP. Current recording:
`~/loopy-data/sessions/20261010T140303Z-managed/`.
Current manager `/tmp/loopy-1000/session.sock` owns the backend lifecycle;
the existing control and coordinator endpoints are unchanged.

Read-only doctor passes environment, Pi/build, configured credentials/assets,
pricing, disk, both sockets, manager, and robot identity. Final hardware
inspection `7d7b5078-aff8-43f0-a0c6-83b45853fb7a` completed: motor IDs10–18
all torque ON, error byte1, no overload. No gains, firmware or torque setting
was changed. Host is asleep, fault-free, and Live is closed.

## Acceptance boundary

No physical wake or torque-release cycle was performed for this rollout.
The user can now perform those directly in the panel; successful command
receipts are not proof of measured movement or acoustic acceptance. The
earlier right antenna resting-position change also awaits awake observation.
Wake detection remains visibly OFF until a suitable model/manifest is selected;
the control panel does not fabricate a ready detector.


## Focused TUI polish

Implemented the approved Pi overlay: semantic theme colors and selection, grouped
Overview controls with responsive columns, aligned feature settings and draft
markers, contextual help, editable values using Pi Input, and details for full
remedies/receipts/Doctor output. Freshness now covers Overview and motor errors;
request admission is not rendered as completed motion. Keyboard paging keeps
actionable selection visible; tabs and both width/height resize retain it.

Validation: the final full coordinator suite passed all 145 tests, including
selection visibility after height-only resize in the embedded history tabs.
The focused dashboard/session checks also passed after column/tab polish. TypeScript build,
Prettier checks and git diff checks passed. A real Pi TuiMainScreen/ProcessTerminal
PTY using simulated data exercised 140x42 -> 62x22 resizing, Features, Apply
cancellation, editing a value containing shortcut letters, help, details, and
return to chat. Zero backend/robot commands were dispatched. Dark/light theme
and escape sanitization are covered by tests. Terminal frame previews and the
PTY transcript were written under /tmp/loopy-ui-*.

The earlier tmux pane %2 was no longer present during the read-only refresh check.
The compiled extension is available to a new `loopy tui` or Pi `/reload`, followed
by `/loopy`. No backend restart or physical acceptance was performed for this
presentation-only change.
