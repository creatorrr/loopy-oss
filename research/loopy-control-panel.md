# Loopy CLI and Pi control panel

Install once from this checkout:

```sh
./scripts/install_loopy.sh
```

Run `loopy` to start asleep or attach to the running backend and immediately open Pi chat with the live Loopy feed. Startup continues in the manager; `/loopy` shows progress while the local model loads. `loopy tui` opens only the UI. Another terminal opens another Pi
client, with an independent draft; it does not replace the existing terminal.
Closing Pi leaves the backend running. Nothing is installed at login.

## Live chat

User speech, Loopy replies, returned thinking summaries and operational events
appear in Pi chat. Streaming text appears above the input; completed entries
join scrollback. These are display-only entries, excluded from Pi's model
context, and receiving them never starts a model turn. `loopy` and `loopy tui`
open chat; `/loopy` opens the control panel. Closing the panel restores the feed.

`/loopy feed on|off|status` controls this window's display. Other windows and
robot recording are unaffected. The read-only watch connection resumes with a
cursor; replay is deduplicated and gaps are shown explicitly. A slow or absent
viewer cannot block the robot. Routine audio packets, frames and heartbeats are
not printed. Interruptions and disconnects do not masquerade as completed speech.

Setup includes **Live video detail**, **Live thinking summaries**, and **Live
image format**. Defaults are medium, on, and PNG, and changes require Apply's
normal restart. Live images are prepared from source/HUD pixels outside the asyncio
loop at up to 768×432. PNG uses lossless compression level 6; JPEG uses quality 95. Delivery stays at
1 FPS, dropping to one frame per two seconds while speech is audible. Local
tracking and native exports keep their original resolution. Frame bytes are bounded at 4 MiB;
failed or stale frames are skipped with diagnostics. Existing frame-rate and
freshness limits remain. Thinking summaries are shown only when Gemini emits
text marked as thinking; enabling the setting does not guarantee such output.

## Controls

The controls open in a centered, themed panel over Pi chat.
Tab / Shift+Tab or 1–7 change views, arrows select, Space changes a switch or choice,
and Enter edits a value or invokes a control. `a` previews Apply, Enter confirms
once, and Esc cancels. `r` rechecks readiness; `d` runs Doctor. Esc closes the
panel. `/loopy` reopens it inside ordinary Pi chat. `?` shows the full keymap;
`i` opens the selected setting’s full description, remedies, and the latest command
receipt or Doctor results. PgUp/PgDn scroll. Esc from help, details, Apply, or
a value editor returns to the panel without closing it.

Overview groups robot, session, autonomy, and pending-change controls. Selection
is highlighted, with an explanation of the selected action. Wide terminals show
status beside the controls; smaller terminals stack content. The panel adapts to
terminal resizing and keeps the selected row visible.

Features aligns Desired, Loaded, and Status values. On/Off is a setting, while
Ready/Active/Blocked describes runtime state. Draft and pending changes show
restart requirements. Stale telemetry becomes Unknown everywhere, including
motor error readings. Manager connectivity and robot telemetry are shown
separately. Requested commands are distinguished from completed operations;
full receipts remain available through Details.

Overview has Wake, Sleep, Interrupt, Start, Stop, Restart and autonomy controls.
Features shows the requested value, loaded value, observed state, and whether
the change requires restart. Setup contains advanced values and asset paths.
Hardware separates measured torque from application motion: inspect, release
both antennas, enable from measured positions, sleep/release all, and recheck
after a power cycle. It never changes gains or automatically clears overloads.
Existing Tasks, Memory and Timeline views remain available.

Edits live in the current Pi window until Apply. Closing the panel retains them;
exiting Pi discards them. Apply validates the complete configuration and checks
its revision before changing the runtime. It lists every restart-causing change
and explicitly identifies adoption of a backend started outside the manager.
Restart tucks first and leaves the replacement asleep. If tucking/shutdown
cannot be confirmed, no replacement is started. Interrupted work is never replayed.

Off means disabled in the loaded configuration. Ready means enabled but idle,
including while asleep. Active, Paused, Blocked and Fault describe the actual
component. Missing/stale samples are Unknown, not a frozen green indicator.
Blocked features retain their requested setting. Fix the stated dependency,
Retry to check it, and Apply to load it; other available features still work.

## CLI

```sh
loopy status
loopy wake
loopy sleep
loopy interrupt
loopy config
loopy --json status
loopy --id my-request apply --revision 0 --set sounds=true
loopy receipt my-request
loopy hardware inspect
loopy hardware release_antennas
loopy hardware enable_motors
loopy doctor
loopy logs
loopy restart --adopt
loopy stop
```

Read the current revision from `loopy config`. Apply accepts repeated `--set`
values or `--config FILE` containing a complete settings object. Invalid or
stale submissions do not interrupt the current session. Background operations
return a receipt ID; inspect it with `loopy receipt ID`. After an uncertain
outcome, retain the same ID rather than creating a second request.

Doctor checks identity/reachability, both existing sockets, manager health,
Python and Pi installation, build freshness, credentials, wake assets, pricing,
and recording disk space. `--no-robot` omits the robot network probe. It makes no
paid model call and reports problems without repairing them implicitly.

## Ownership and recovery

The manager owns process lifecycle and saved configuration, never an SDK handle.
The Python host remains the sole motor writer. Settings are private under
`~/.config/loopy`; sockets stay in the existing private runtime directory.
`LOOPY_CONFIG_HOME`, `LOOPY_RUNTIME_DIR` and `LOOPY_SESSION_ROOT` override these
locations for isolated tests. Backend output survives manager death.

Status/wake/sleep/interrupt can reach the Python control socket without the
manager. No mutation changes route after an ambiguous send. Original direct
request IDs and epochs are recorded privately. `loopy ensure-manager` recovers
the manager without restarting the robot; its old in-flight operations become
Unknown and are not replayed. Ownership uses process start identity and command
line, never a PID file alone. A backend launched elsewhere stays unmanaged until
an explicit adopting restart.

Configured local behavior services use the existing structured-read launcher
in managed mode. Matching external services are reused but never stopped by
Loopy; model mismatches are explicit. Missing wake assets or credentials do not
become working switches. Model training and firmware updates are out of scope.

The project now pins Pi, Chord, agent-core, AI and TUI to **1.1.0**, verified from
the npm registry on October 10. The global installation is unchanged.
Research pricing was rechecked on October 10 against the
[model rates and multipliers](https://developers.openai.com/api/docs/models/gpt-5.6-luna)
and [tool pricing](https://developers.openai.com/api/docs/pricing). The bundled
card expires October 17. Expiry blocks that research route and is never silently
extended; a new reviewed card can be selected in Setup.

Explicit Sleep and Interrupt use Python directly when the control socket is
configured, including when other receipts are unresolved or a research command
is still pending. They retain those receipts and do not replay them. Wake and
other mutations still require unresolved outcomes to be reconciled.

## Research worker

Setup includes **Research worker model**, **Research reasoning effort**, and
**Research speed**. These control background research and memory consolidation,
separately from live conversation and local behavior. Apply loads them together
with the matching research pricing card.

GPT-6.1 Sol supports low, medium, high, xhigh and max effort. Higher effort gives
reasoning more room within the worker's bounded response budget. Speed choices
are default (standard), fast (2x standard token pricing), and ultrafast (6x).
The verified card scales token-cost reservations for that tier; web search's
per-call fee is unchanged. An unsupported/unverified tier is blocked instead of
silently using a different tier. Daily spending limits remain in force.
