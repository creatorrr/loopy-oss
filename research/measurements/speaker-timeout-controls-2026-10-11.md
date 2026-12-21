# Wake-time speaker timeout and retained controls — 2026-10-11

The attended attempt at 06:35 UTC woke Loopy, then both the Python control
socket and coordinator socket disappeared. The recorded app exited 1 after
a TimeoutError in AudioBridge._reset -> VerifiedPlayerClear. The speaker
service raised `Speaker flush failed`; serve treated it as a fatal peripheral
exit and closed the host. No PCM was played according to the final counters.
This proves the application exit path, not the cause of the daemon HTTP delay.

The manager remained reachable. Restored the backend, then used its own
hardware park operation (541d3dbe-e632-4f1f-a20a-55ca86bc67fa) to tuck it.
The new session was asleep; a later read-only identity/pose check confirmed
that it was tucked. No torque/gain/daemon changes were used.

Fix: microphone/speaker service failures latch voice unavailable until restart
while preserving control, coordination, the output observer, and the sole
motor writer. Explicit Sleep remains admitted and can wind down the head.
Other fatal service failures retain existing fail-closed behavior. An idempotent
remote speaker-clear transport failure retries once on a new connection;
non-success HTTP responses and a second transport failure remain real faults.
Audio flush errors are retrieved without dumping background tracebacks, and
the barrier still prevents unacknowledged audio playback.

193 focused tests passed, including a real Unix control socket: wake, injected
speaker failure, readable fault status, accepted sleep, and explicit shutdown.
Device tests cover successful retry and persistent failure. Selected Ruff and
git diff checks passed. The next physical wake remains a user-observed trial.

Loaded via managed restart receipt b392f056-4ea0-41cb-9afc-7f7cb0f766f1.
Recording: ~/loopy-data/sessions/20261011T063821Z-managed/. Runtime ASLEEP and
independent read-only identity/pose verification reports tucked. Revision 8 and
video/thinking configuration retained.
