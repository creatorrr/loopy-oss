# Wake listener stopped after full cycle: SDK connection failure

> Follow-up (2026-09-27, branch `claude/network-blip-recovery`): the latch below
> now lifts automatically after independent verification, from the measured pose,
> with bounded retries; long outages can wait instead of exiting. Incidents,
> design and attended test: [network-blip-recovery-2026-09-27.md](network-blip-recovery-2026-09-27.md).

## Offline repair after investigation

User authorized code fix, commit and push, explicitly no application to the bot.
`loopy_app.motor_writer` catches SDK ConnectionError/TimeoutError/WebSocket closure,
latches motion disabled, clears pending motion and holds the local body state.
It keeps the existing clock/composer loop ticking without further target writes.
No reconnect, failed-target replay, automatic motion re-enable or torque change.
Unexpected programming exceptions remain fatal.

`LoopyHost` reports `motion_fault=sdk_connection_lost` separately from fatal
local/health faults. Status/log diagnostics include a timestamp, SDK alive flag,
socket state/close code, receive-thread state, microphone age and body/runtime
phase. SDK state receipt age is unavailable in the existing client; it is not
invented. No exception message, close reason, URL or credentials are logged.
Recovery requires a verified host restart from measured pose. A wake request
while motion is unavailable opens voice only and cannot resume a stale gesture.

Existing capture and identity/ownership health services remain active. A capture
failure, ownership/identity mismatch or other fatal service failure still closes
the host. Guarded motion failure does not change the provider scope or flush
healthy audio. Normal sleep still closes cloud work and rearms the local detector.

Validation:112 focused tests passed, including actual off-loop WakeService
activation and retained opening audio after failure; awake/asleep/winding-down
failures; transport recovery without motor retries; fatal identity/ownership/
capture failures; programming exceptions and cancellation. Ruff/diff checks pass.
Final full suite: **1,313 passed,3 skipped**,14 existing GI deprecation warnings.
Startup-wiring regression verifies the real entry point selects the guard.
Nothing started on the robot.

Updated localhost reproduction defaults to the guarded service; `--unguarded`
retains the original failure path. Saved guarded result: host running before and
after transport recovery, only one failed write attempt, no cleanup until explicit
operator stop, motion still disabled. Private result:
`wake/local/connection-investigation-20260927/guarded-heartbeat.json`.

## Original investigation

User requested investigation with app kept stopped. No app/cloud/media startup,
motor command, torque change, daemon restart or OS/network change was performed.

## Observed failure

App log `wake/local/robot-motion-smooth-20260927/app.log` ends with
`service=motor-writer exception=ConnectionError`, then a RuntimeError exit.
Owned process exit1; local control unavailable; no app/face-worker process remains.
Final log modification and robot media cleanup are around07:41:47UTC. App was
started without a duration timeout. No final runtime/body snapshot was captured,
so the exact position relative to the user's sleep request remains unknown.

Read-only check at07:45:05UTC: expected robot identity, daemon ready/no error,
motors enabled, no managed app, ownership free. This was application failure,
not intended sleep or evidence that the robot powered down.

## Confirmed mechanism and offline reproduction

Installed SDK `reachy_mini/io/ws_client.py`: `_check_alive()` repeatedly calls
`is_connected()`, which clears a heartbeat event and waits at most1s for another
valid state message. A missed window sets `_is_alive=False`; `send_command()`
raises ConnectionError at its next call. It does not establish permanent TCP
failure. The same socket can become healthy on a later heartbeat.

Our `Motion.run()` sends a target every tick even when holding asleep. The
exception escapes the motor task. `loopy_app.serve()` treats any local service
failure as fatal, closes the host including the wake worker, then removes the
status socket. Normal provider sleep has no direct SDK disconnect call; SDK/media
closure belongs to whole-app cleanup after the service failure.

Reproduce using a real installed SDK client, localhost fake state server, actual
Motion.run and actual app supervisor (fake audio/host cleanup boundaries):

```bash
.venv/bin/python tools/diagnostics/probe_sdk_heartbeat.py
```

Pausing state messages until a missed heartbeat window reproduces the identical
motor-writer ConnectionError. WebSocket remains OPEN throughout; app cleanup runs;
resuming state messages restores SDK health on the same socket. This proves the
app can turn a recoverable state-stream pause into loss of wake listening. It does
not prove whether the original run had a brief pause or permanent socket closure.

## Current read-only observations

-45s passive SDK subscription (no commands/media/cloud) received6741 valid
  messages, maximum message gap217ms, no gap above1s, no unhealthy transitions.
  This quiet observation does not reproduce the loaded voice/video session.
-Windows socket snapshot:62 BOUND total,17 owned by dllhost. No evidence of the
  historical ~15k BOUND/socket-exhaustion condition in this current snapshot.
-Robot journal tail retrieved via `/logs/ws/daemon`: SDK/media cleanup near the
  failure; repeated DNS lookup failures for `turn.fastrtc.org` afterward, while
  an existing central relay connection continues. DNS/Internet reachability is
  a separate issue worth checking, not proof of the local SDK failure cause.
  The100-line tail starts07:41:46UTC and lacks the lead-up to the failure.
-SSH global trust entry was stale. The presented fingerprint matches the prior
  user-approved pin; verification in a private known-host file succeeded, but
  noninteractive public-key authentication was unavailable. Global trust unchanged;
  no password attempts. Used the documented read-only daemon log endpoint instead.

Private evidence under `wake/local/connection-investigation-20260927/`:
`offline-heartbeat.json`, `passive-sdk.json`, `daemon-tail.log`. No human audio or
images captured; no credentials loaded. Diagnostic script Ruff passes.

## Repair recommendation from investigation (implemented above)

Separate motion transport failure from microphone/wake lifetime. Immediately
withdraw motor writes and revoke pending motion on SDK loss; retain local status
and wake/voice only while identity/ownership and fresh microphone health permit.
Do not retry stale trajectory points, ignore health checks or automatically
re-enable motion after a reconnect. Explicit verified recovery should resume from
measured pose. Preserve fail-closed handling for actual ownership/identity loss.

Add bounded timestamped SDK diagnostics: last valid state age, receive-thread
alive, socket state/close code, body phase and supervisor state at failure. Current
logs retain exception type only. A new attended run is needed to determine the
initial interruption mechanism and verify wake stays available with motion withdrawn.
