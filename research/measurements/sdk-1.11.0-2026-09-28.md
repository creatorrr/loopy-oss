# Reachy Mini SDK 1.11.0 — 2026-09-28

The user requested the PyPI SDK upgrade after starting the Chord TUI trial.
The candidate was built and tested in a separate environment, leaving that
active app on SDK 1.10.0 while it was being used.

## Scope and compatibility

- Project pin: `reachy-mini[all]==1.11.0`. The targeted lock update changes only
  the SDK package/version metadata; no unrelated package versions change.
- Upstream submodule aligned to release `v1.11.0`, commit
  `22dae6da569d888f15a73aef8fcbbe16ee95f66c`. No vendor files edited.
- Official wheel SHA-256:
  `5a1b59c9c1657c1a1a859e281a9fe543dedc91fd298cfb185c542801fc67ec79`.
- The SDK no longer requires SciPy transitively. Loopy declares and uses SciPy
  directly, so that dependency is retained. NumPy, ONNX Runtime and the separate
  MediaPipe `.venv-face` environment retain their existing versions.
- The installed 1.10 and official 1.11 wheel have byte-identical WebRTC client,
  GStreamer audio, media manager, WebSocket client, camera helpers and recorded
  moves. Preserve Loopy's buffering, queue and steady-clock fixes.
- SDK `create_head_pose()` now uses NumPy rotation helpers. A comparison of
  10,000 random application-range rotations against SciPy found maximum matrix
  error `6.66e-16`.
- Between the former vendor pin and this release tag, the only changed source
  file is `media/audio_control_utils.py`; the geometry and mesh sources used for
  the checked-in clearance tables are unchanged. Tables and motion limits are
  not regenerated or relaxed by this upgrade.
- An independent SHA-256 comparison of all 309 installed robot-description and
  mesh files between the 1.10 and 1.11 packages found no changed, added or removed
  files.

The release's boot, hardware encoding, TURN and daemon head-tracking improvements
need an upgrade on the robot. Updating the laptop client does not activate them.
Our local attention controller also retains its accepted aiming behavior; do not
add the daemon's new tracking offset to it. The unchanged client wire interface
permits a 1.11 client with the observed 1.10 daemon, with a version warning; this
is source compatibility evidence, not physical acceptance of that combination.

## Validation and rollout

The isolated environment contains SDK 1.11.0 and can import system GStreamer
1.24.2 through the pinned PyGObject bindings. Its installed package set and all
other package versions exactly match the active app environment; only the SDK
differs. `pip check` reports no broken requirements.

The full offline application suite passed: **1,936 passed, 4 skipped** in
275.83 seconds, with 12 upstream GI/pkgutil deprecation warnings. This includes
the real Python/Node/Pi integration with synthetic transports. Live audio,
camera and motion acceptance remain separate.

Do not run `uv sync` against an environment used by an active app: first stop
that app, then synchronize from this lockfile. Robot-daemon installation,
firmware, motor gains and torque changes are outside this client upgrade.

Sources: [official release](https://github.com/pollen-robotics/reachy_mini/releases/tag/v1.11.0),
[dependency declaration](https://github.com/pollen-robotics/reachy_mini/blob/v1.11.0/pyproject.toml),
[PyPI artifact metadata](https://pypi.org/pypi/reachy-mini/1.11.0/json).

## Approved installation and recorded restart

The user approved the restart window. The previous recorded TUI app was verified
ASLEEP before SIGTERM to its recorded, identity-checked PID. It exited 0 at
12:49:05 UTC; its repaired read-only poller exited too. The robot owner lock was
verified free, hardware identity matched, and no managed app was active.

Main fast-forwarded to `f866520`; the submodule checked out the release pin.
The hash-verified wheel was installed without dependencies while no app owned the
robot. The resulting 172-package environment exactly matched the full-suite
candidate. `uv pip check` passed and system GStreamer 1.24.2 imported. Focused
startup, recorder and media checks in main passed: **148 passed**, with 12
upstream GI/pkgutil warnings. The independent face-worker environment was left
unchanged.

The same trial options restarted at 12:51:02 UTC, initially ASLEEP:

```bash
research/feasibility/record_session.sh chord-tui-sdk111 -- \
  --run --host reachy-mini.local --socket /tmp/loopy-1000/control.sock \
  --coordination chord --coordination-socket /tmp/loopy-1000/coordination.sock \
  --coordination-promote interaction --coordination-promote cognition \
  --coordination-promote memory \
  --coordination-research-pricing coordinator/config/research-pricing-2026-09-28.json \
  --behavior off --er off
```

Session: `~/loopy-data/sessions/20260928T125102Z-chord-tui-sdk111/`, app PID
`3769519`. Initial and subsequent private status confirmed ASLEEP, closed Live
resources, healthy Chord, connected robot/fresh microphone, available camera,
and no local, motion or health faults. The actual console's `--once` attachment
succeeded. The recorder now contains valid `app_status.jsonl` values through the
custom socket; the laptop microphone recorder is active. Raw data remains local.
No wake command or research task was issued by the rollout agent. Default LOW,
800 ms reserve, 600 ms VAD, worst reach and body-assist off are preserved; wake is
manual and autonomy is not promoted.

This confirms client installation, SDK network/media startup, recorder coverage
and console connectivity with the unchanged 1.10 daemon. It does not establish
new audible, vision-reasoning or physical motion acceptance. The robot remains
tucked with enabled motors; no daemon/firmware installation, torque or gain change
was performed. Nothing was pushed.
