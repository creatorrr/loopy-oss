# Network blips and outages: verified motion recovery and a robot-unavailable state

2026-09-27. Branch `claude/network-blip-recovery` (from main 692cee8). Offline implementation
and tests only: nothing was started on the robot, no request went to reachy-mini.local, no running
app was touched. Evidence is read-only from `~/loopy-data/sessions/`. Physical acceptance is
pending the attended test at the end of this note.

Supersedes the "never automatically re-enable motion" rule in
[sdk-connection-loss-2026-09-27.md](sdk-connection-loss-2026-09-27.md) and
[robust-runtime.md](../robust-runtime.md): motion now comes back automatically, but only after
independent verification, from the measured pose, with bounded retries.

**Changed on 2026-12-26**, after a loss in the middle of a dance (section A below is as it was built in September):

- The 3 s window begins with a pose that arrived in it, and every message in it is compared with that one. The first movement ends
  the window, and the next begins 0.1 s later. Before, only the first and the last pose were compared, the first was from before the
  loss, and after a window that had failed a whole second passed. What waited in the daemon's queue shows the dance, so the first
  window after a loss often ends within 0.1 s.
- After the daemon's answer one more message has to arrive, and the pose taken up is that one.
- With the streaming body, a head and torso within 5 degrees and 1 cm of the last command, awake when the link went, and clear of the
  shell go on from the measured pose without the lift. Everything else is lifted as before.
- Loopy hears on while the link is gone. A hold outlasts the loss, and a stop or "hold still" said during it counts afterwards. Told to
  sleep before she lay or during the loss, she lies down afterwards from the measured pose, where she used to be held as she was. Only
  with the streaming body. Never woken since the start, lying already, or put to sleep by the app itself after a long outage, she is
  held as ever.
- A search for a thing ends with the link and does not go on by itself.
- Once she can move again the voice gets one quiet line, "Your body was gone for seven seconds. The Wi-Fi had dropped."

## What the recordings show

Five SDK heartbeat losses were recorded today. The brief named three; 10:08:48 and 14:16:48 were
also found. Times come from the `at_unix_s` field of each `Motor transport unavailable` line,
aligned to the recorders' host-monotonic clock.

| UTC | Session | App / body | Last tuck or wake | Link around the fault |
|---|---|---|---|---|
| 08:50:58.2 | `083301Z-er-shadow` | asleep / asleep | tuck finished 4-6 s before | two back-to-back 2 s HTTP connect timeouts from -4.9 s to -0.9 s; camera gaps of 0.4-0.6 s and mic gaps of 0.2-0.5 s in the same window |
| 09:24:26.9 | `092004Z-er-gate-fixed` | asleep / asleep | tuck about 30 s before | HTTP down from -1.5 s and never back; app stopped by the robot-health service at +13 s (exit 1) |
| 10:08:48.7 | `093720Z-er-on` | asleep / asleep | awake 27 min before | 2 s connect timeouts at -5.4 s and -1.4 s; camera frames gapped 0.5-2 s repeatedly from -14 s to +7 s |
| 14:01:01.3 | `134621Z-er-tuned-B` | asleep / held | never woken (14.7 min in) | 2 s connect timeout from -3.6 s to -1.6 s, a 1 s one ending at +0.1 s |
| 14:16:48.6 | `140134Z-er-tuned-B2` | asleep / held | never woken (15 min in) | 2 s connect timeout at -5.8 s, 1 s ones to +1.9 s |

In all five, the diagnostics read `sdk_alive=false, socket_state=OPEN, receiver_alive=true`. The
last target went out 20 ms before the failing write, and none followed: the guard latched as
designed and motion stayed dead until someone restarted the app. The daemon's
`/api/daemon/status` HTTP failures that the brief cites for the 14:01 session (host-monotonic
27206.9 and 27281.9) came 11-13 minutes before that fault. They show the same background loss, but
they are not its trigger.

How long the blips lasted. The SDK sets `_is_alive=False` only when a whole one-second check
window passes without a state message. That puts the state-stream gap at 1 s or more. In the four
transient cases, HTTP connections completed again within about 1-2 s of the fault, so the gap was
probably 1-3 s. Each fault sits at the end of a 3-6 s burst of connection failures (2 s connect
timeouts, which means two SYNs lost in a row). WebRTC media gapped in the same window. The link
was lossy for those few seconds; this was not an SDK or daemon failure.

No correlation with tucks or traffic.

- All five faults happened asleep, with cloud sessions closed and no playback, so the laptop's
  traffic was at its lowest. The recordings are about 90% asleep anyway, so this is not evidence
  of a cause.
- Two faults followed a tuck (by about 5 s and about 30 s). Two came with no motion at all in the
  session. The motor writer streams 50 Hz targets identically whether asleep or awake.

The clear correlation is with a session-level loss regime. It shows up in the recorders' 10 Hz
`/api/state/full` polls, each a new TCP connection. In 12 of 16 sessions, about 9-13% of connects
take a 1 s SYN retransmit and 1-2% time out at 2 s. In the other four sessions (08:25, 09:06,
09:20 until its outage, 13:06), it is 0%. All four transient faults fell in lossy sessions: about
1 per 80 minutes over about 325 lossy minutes, and 0 in about 32 clean minutes. That clean
exposure is too short to compare.

- Lowering the poller to 4 Hz for `141831Z-er-tuned-B3` left the fraction unchanged (12%), so the
  poller rate is not the cause.
- Both ends are wireless: a MediaTek MT7925 Wi-Fi 7 card on the laptop, and the robot.
- WSL runs `networkingMode=consomme`, which terminates and re-originates every guest TCP/UDP flow
  on the Windows host.
- A Wi-Fi burst and a stall in that user-mode proxy look the same from inside WSL. The attended
  plan below includes a cheap way to tell them apart.

The 09:24 outage was not simply "robot off the network" at first. WebRTC camera and microphone
data kept arriving for 12.9 s after the last good HTTP read, until the app exited, while TCP
connects to port 8000 timed out. At the start, only the daemon's TCP services (HTTP API and SDK
WebSocket, both on port 8000) were unreachable. The health service stopped the host 15 s after the
last verified read, although the microphone was fresh. The user power-cycled the robot afterwards.

## Mechanism (installed SDK 1.10.0; no vendor edits)

- `WSClient._check_alive` loops: clear `_heartbeat`, wait up to 1.0 s for any valid message, set
  `_is_alive`, sleep 1.0 s. `send_command` raises `ConnectionError` while `_is_alive` is false.
  It recovers by itself on the same socket at the next window that sees a message.
- The daemon's per-client queue holds 100 messages and drops the oldest. After a stall, the client
  first drains stale but valid state (the robot was holding still), then fresh state.
- Targets written in the second or two before `_is_alive` flips sit in the TCP send buffer and
  reach the daemon in a burst when the link returns. That ends at the last pose we commanded,
  which the latch then holds. This happens with or without any recovery logic.
- The `websockets` sync client pings every 20 s and gives up 20 s later. A link outage longer than
  about 20-40 s therefore also closes the SDK socket, and the SDK has no reconnect.
- The WebRTC media client has no reconnect either. Whether its session survives a long outage is
  unknown; the attended test measures it.

### Raising the SDK heartbeat tolerance

This is not possible through a supported surface.

- `ReachyMini(timeout=...)` is only the connection timeout.
- `WSClient.is_connected()` hard-codes `timeout=1.0`, and there is no setting or environment
  variable for it.
- It could be overridden without editing vendor files: an instance-level `is_connected`, or a
  `_connect_single` override in `HeldPolicyMini` that builds a `WSClient` subclass. Both depend on
  private members (`_heartbeat`, `_connect_single`) that can change in any SDK release.

It would also make things worse in one way: a longer tolerance means more targets buffered during
the stall and a bigger stale burst on recovery. The app-level recovery below makes the change
unnecessary, so it is not done.

## A. Verified motion recovery (default on; `--no-motion-recovery` restores the latch)

`loopy_link.MotionRecovery` runs as the `motion-recovery` local service. It never writes a target.
It acts only when motion is latched by a link reason (`sdk_connection_lost`,
`robot_health_unavailable`, `robot_unavailable`). Every other withdrawal is now labelled and never
lifted:

- `motor_control_changed`
- `head_tracking_fault`
- `motor_telemetry_unavailable`
- a local fault

It does nothing while the host is in the robot-unavailable state (B).

One verification pass (about every 1 s while latched) requires, in order:

1. Runtime in ASLEEP, OPENING, ENGAGED or CLOSING (not FAULT), and budget left.
2. A usable SDK socket. If the socket is closed or its receiver thread has ended, or it has stayed
   silent for 30 s, and a fresh daemon read passes, the client is replaced. The new
   `WSClient(host, 8000)` must connect, deliver state and report the same `hardware_id`; a
   different id is fatal. The old client is then disconnected. Replacing the client is never
   permission to move: the next pass verifies from scratch. At most 3 replacement attempts per 10
   minutes.
3. Fresh SDK state for a 3 s window, with no gap over 0.5 s. This is read through the client's
   public `head_pose_received` event, which nothing else uses after connection, so the SDK's own
   heartbeat is untouched. The window is longer than one SDK alive cycle. After it, the SDK's
   `_is_alive` must not be false.
4. A fresh daemon read through the same `health_snapshot` checks:
   - same hardware id
   - no other managed app
   - daemon running and ready
   - `control_mode == "enabled"`. If motors are not enabled, recovery is blocked for good (torque
     is never touched here).
5. A measured pose that is:
   - still: two SDK head samples across the window within 1.5 degrees and 5 mm;
   - consistent: SDK and daemon HTTP head within 3 degrees and 5 mm, and SDK and HTTP antennas
     within 6 degrees;
   - complete and finite;
   - inside sanity bounds that the tucked pose satisfies.
6. The health service's latest periodic read succeeded, and nothing above changed during the
   awaits.

Then, synchronously on the loop:

- `Motion.reseed(measured)` adopts the measured pose. It sets zero velocity, forgets queued,
  active and pending motion and old trajectories, and holds the body there.
- `enabled = True`: the same `Motion.run` resumes, and its first write is the measured pose.
- By state:
  - Asleep, closing or held: stays held where it is. There is no new trajectory, and a mid-tuck
    fault stays partly tucked until the next wake or sleep.
  - OPENING or ENGAGED: `wake_body()` runs the ordinary min-jerk wake trajectory from the measured
    pose (lift, unfurl, settle). Tools come back when it completes, through the existing capability
    notice.

Bounds:

- At most 3 recoveries per 10 minutes.
- Two consecutive recoveries that fault again within 10 s make it give up.
- Giving up, or a block, keeps the latch for the rest of the run, with
  `notice=motion_recovery_exhausted|motion_recovery_blocked:<reason>; restart_after_recovery`.

`motor_writer` now loops: on a transport error it latches as before, notes the fault, and re-enters
the same `Motion.run` with writes disabled. There is still exactly one writer. There is no
`goto_target` or `play_move`, and no gain, torque or firmware change.

Status gains:

- `motion_recovery`: `state` (idle, waiting, recovered, exhausted or blocked), `reason`, counters,
  budget left and time latched.
- `robot_link`: `state` (connected, degraded or unavailable), `reason`, `waiting_for`,
  microphone fresh or stalled, and whether a speaker clear is pending.
- `wake.paused`: the reason the listener is not armed.

The recovery also adds `recovered_from`, `latched_s`, `measured_vs_latched_head_deg` and `resume`
to the diagnostics.

## B. Robot-unavailable state (`--robot-outage wait`; default `exit`)

The health service classifies read failures:

| Failure | `exit` (default) | `wait` |
|---|---|---|
| transport or timeout / incomplete telemetry, microphone fresh, under 15 s since last verified | voice grace, motion withdrawn | same |
| same, past the grace or with the microphone stale | stop (exit 1) | robot unavailable, keep polling |
| daemon answers but not running or ready (`RobotDaemonUnavailable`) | stop | robot unavailable |
| wrong hardware id, another app owns the robot, daemon backend fault, HTTP error status | stop | stop (also when it is first seen after an outage) |

While unavailable, `LoopyHost.enter_robot_unavailable`:

- stops ER;
- closes cloud work with an ordinary `runtime.sleep()`. It is not a cloud fault:
  `last_cloud_fault` and `local_fault` stay empty;
- withdraws motion;
- pauses the wake listener and refuses wake requests with `robot_unavailable`. A wake-word hit is
  dropped.

The status socket stays up. Health is polled every 3 s. The wake detector gets its audio only from
the robot microphone, so nothing can be heard while the robot is away: listening is paused, and
`wake.paused` and `robot_link.waiting_for` say why (`robot_unreachable`, then
`robot_microphone_unavailable` if the robot answers again but its audio has not returned).

Two fail-closed paths get a policy with `wait`:

- The single microphone reader does not raise after 5 s of silence while robot health is failing
  or the robot is unavailable. If robot health verifies after the silence began (robot fine,
  microphone dead), or the silence lasts 10 s without a verdict, it still stops the host.
- A robot speaker-queue clear that fails with a transport error while health is failing is
  deferred rather than killing the speaker service, and is retried before re-arming. A refusal
  (non-2xx) stays fatal.

Return:

1. On the first successful read, identity and ownership are re-verified. A pending speaker clear is
   retried.
2. The wake listener re-arms only when robot microphone audio is fresh again (< 1 s) and the
   runtime is asleep and closed.
3. Motion then recovers separately through A. That includes replacing the SDK client, which a long
   outage has usually closed.
4. If the robot answers but its microphone has not returned 30 s later, the host stops with
   `local_fault=robot_microphone_unavailable` ("restart required").

In-process WebRTC media rebuild is not implemented. It would need rewiring of `AudioBridge`, the
camera reader and the player-clear path, so the bounded exit is the honest outcome when media does
not recover by itself.

### Why B stays behind a flag for now

A is on by default. Its only physical actions are writing the measured pose (no motion), or the
standard wake trajectory from the measured pose when the user is engaged. Both are behind
six independent gates, and the worst case is the old latch.

B's worst case is roughly today's behaviour: an exit, only later. But B changes three deliberately
fail-closed paths (health grace, microphone stall, speaker clear). It has only been exercised
against fakes, and whether the WebRTC session survives a long outage is unknown. Recommendation:
run the attended test with `--robot-outage wait`, then flip the default if the long-outage case
re-arms wake without a restart.

## Safety arguments

- One writer. Recovery only mutates `Motion` state on the event loop while writes are disabled. The
  existing `Motion.run` stays the only caller of `set_target`. Replacing the SDK client is an
  attribute swap between ticks while writes are disabled, and the dead client is disconnected.
- No stale replay:
  - The latch already cleared queued and pending motion.
  - `reseed` also drops the trajectory origin and velocity.
  - The first write after recovery is the measured pose, which the robot is already holding and
    which is stable across 3 s and agreed by two channels.
  - The unavoidable TCP burst from before the latch ends where the latch holds, before
    measurement.
- Torque, gains and firmware are never touched. Motors that are not enabled block recovery
  permanently.
- Hard failures stay fatal:
  - a different hardware id (HTTP or the reconnected SDK status);
  - another app owning the robot;
  - a daemon backend fault;
  - HTTP refusals;
  - a dead microphone while the robot is healthy;
  - a returned robot without its microphone after 30 s;
  - programming errors in any service.
- Bounded: recoveries and SDK replacements have per-window budgets and give up into the latch.
  Logging is one line per state change.
- Health faults are never relabelled as cloud faults. Status shows `health_fault=robot_unavailable`
  and `robot_link.state=unavailable`; `last_cloud_fault` is untouched.

Residual risks:

- An engaged robot that faulted mid-gesture sees the pre-latch TCP burst replay about 1-2 s of
  trajectory when the link returns. The recovery lift then starts from wherever that burst ended.
- A mid-tuck fault leaves the head partly tucked until the next wake or sleep.
- SDK replacement depends on `mini.client` staying a plain attribute and on
  `WSClient`/`head_pose_received` (public in 1.10.0).
- Recovery reads `_is_alive`, `_ws` and `_recv_thread` only through `getattr`, as the old
  diagnostics did. If a future SDK hides them, the freshness window still gates recovery.
- A speaker clear deferred during a degraded but engaged period stays pending until the next
  successful flush. The robot could play the tail of an interrupted reply.

## Offline verification

- `test_motion_recovery.py` (45 tests, real host, supervisor, outputs, Motion and health watch;
  fake SDK link, daemon reads and audio):
  - re-seed and hold asleep, with the first resumed write equal to the measured pose, never the
    stale origin;
  - an engaged lift from the measured pose;
  - every verification gate keeping the latch (stale stream, SDK flag, health unverified, moving,
    disagreeing, incomplete or out-of-range pose, antennas, the health watch's latest read);
  - disabled motors blocking;
  - the recovery budget, and a recovery that does not hold;
  - non-link withdrawals never recovered;
  - FAULT runtime and local fault deferring;
  - a dead or silent SDK socket replaced only after verified health, within budget; identity
    mismatch fatal;
  - B entered instead of exit, and an engaged outage closing cloud as a sleep;
  - re-arm only with a fresh microphone, and exit when it never returns;
  - identity, ownership, fault and HTTP errors fatal both before and during an outage;
  - a restarting daemon being an outage only with the flag;
  - microphone-stall and speaker-clear policies.
- Nine hand mutations of the key lines (re-seed, lift, eligibility, outage classification,
  freshness gate, wake refusal, stall verdict, fault note, re-seed source) each fail at least one
  test.
- `tools/diagnostics/probe_sdk_heartbeat.py --scenario blip|reconnect|outage|all` runs the installed SDK
  client against a loopback fake daemon. It is wrapped by three tests in `test_motor_transport.py`.
  The fake robot rests 6.7 degrees from the writer's initial command.
  - blip: a 3.0 s state pause latches after 1.99 s. The socket stays OPEN, there are no writes
    while latched, and motion resumes 2.52 s after state resumes. The first command is the measured
    pose (0.000 degrees), and the host and wake listener stay up.
  - reconnect: after a server-side close, the client is replaced (second connection) and verified,
    and motion resumes 3.0 s after the drop at the measured pose.
  - outage: unavailable 1.0 s after health and the microphone stop (listener paused
    `robot_unreachable`, wake refused `robot_unavailable`, state asleep). The SDK socket then
    closes. After the return, the wake listener re-arms in 0.5 s, and the SDK is replaced and
    motion resumes at the measured pose in 3.3 s.
  - The original latch reproduction is still the default scenario.
- `test_loopy_app.py`: the real entry wiring with and without `--robot-outage wait` and
  `--no-motion-recovery` (service set, recovery handle, audio policies installed only with
  `wait`), and the offline preview reporting both policies.
- Full suite (`.venv/bin/python -m pytest -q -p no:cacheprovider`): 1,416 passed, 4 skipped,
  14 existing GI deprecation warnings. Ruff passes on every changed file.

## Attended test plan (main session; needs the user)

Run from a worktree of this branch with the existing recorder, which logs `app_status.jsonl` every
2 s, so the new `motion_recovery`, `robot_link` and `wake.paused` fields are captured:

```bash
research/feasibility/record_session.sh net-robust -- --run <usual flags> --robot-outage wait
```

1. Passive A, no intervention. Leave it asleep with recording for 1-2 h; lossy sessions produce
   about one natural fault per 80 min. Each `Motor transport unavailable` line must be followed
   within about 10 s by `Motion recovered after sdk_connection_lost ... holding measured pose`.
   `robot_state.jsonl` must show no head motion above 0.5 degrees across the recovery, and the
   first `targets.jsonl` entry after it must match the measured pose within about 1 degree. Then
   say "Hey Loopy": the wake lift, a nod and the sleep tuck all work without a restart.
2. Induced blip, asleep. The laptop cannot block only the robot's traffic without admin rights: WSL
   has no sudo, and a Windows firewall rule needs elevation. Toggle the laptop's Wi-Fi instead, for
   about 3-5 s:
   - Windows quick settings; or
   - in a Windows terminal, `netsh wlan disconnect`, wait, then
     `netsh wlan connect name="<profile>"`. Believed not to need elevation; check once.

   This drops cloud traffic too, which is fine asleep. Expected:
   - latch;
   - possibly `robot_link=degraded` for a few seconds;
   - recovery about 3-6 s after the Wi-Fi returns, holding;
   - wake still listening throughout if media survived.
3. Induced blip, engaged. Same toggle mid-conversation. Voice may drop while Wi-Fi is off, but it
   continues within the 15 s grace if it returns. Motion latches, then lifts gently from wherever
   the head is (the ordinary wake trajectory) and tools return. Watch for any snap. The pre-latch
   TCP burst is the only expected jump, and it is short.
4. Long outage, asleep. Wi-Fi off for 60-90 s. Expected:
   - `Robot unavailable (...); cloud closed, motion off, wake paused` within 1-15 s;
   - `loopy_ctl status` answers with `robot_link.state=unavailable` and `wake.paused=robot_unreachable`;
   - a wake is refused with `robot_unavailable`.

   After Wi-Fi returns:
   - `Robot reachable again ...`, then either `Robot verified again; asleep with the wake listener
     re-armed` (WebRTC survived: say "Hey Loopy" to confirm), or, 30 s later, exit with "Robot
     returned without its microphone; restart required" (WebRTC did not survive: record it; the
     restart path is unchanged);
   - `SDK control socket replaced` and `Motion recovered` (the socket will have hit its 20-40 s
     keepalive).
5. Optional, only with explicit consent: power-cycle the robot while the app waits. Expect
   `RobotDaemonUnavailable` while it boots. If motors come up disabled: `Motion recovery blocked
   (motor_control_not_enabled)`; the app never enables torque. The microphone probably does not
   return, so it exits after 30 s.

Pass for flipping B's default: step 4 re-arms wake without a restart, no step shows unexpected
motion, and step 1 recovers every natural fault.

Optional diagnostic (Wi-Fi or WSL proxy): during a lossy session, run a Windows-native probe
beside the WSL recorder, for example `Test-NetConnection reachy-mini.local -Port 8000` in a loop. If
Windows also sees the 1 s connects, it is the radio or AP. If only WSL does, it is the consomme
proxy, and `networkingMode=mirrored` would be the thing to try.

## Files

- `loopy_link.py` (new): `SdkLink`, `MotionRecovery`, `RecoveryConfig`, `OutagePolicy`,
  measurement verification.
- `loopy_app.py`:
  - `--no-motion-recovery`, `--robot-outage`;
  - the `motor_writer` loop;
  - `health_watch` outage classification and permanent fault labels;
  - `RobotDaemonUnavailable`;
  - wiring of the `motion-recovery` service and the audio policies.
- `loopy_host.py`: the robot-unavailable state, wake gating, return verification, stall and clear
  verdicts, the `robot_link`, `motion_recovery` and `wake.paused` status fields.
- `reachy_motion.py`: `Motion.reseed`, `pose_from_measurement` (shared with `initial_pose`).
- `reachy_audio.py`: optional `stall_policy` and `flush_policy`, `mic_stalled`, `clear_pending`.
- `tools/diagnostics/probe_sdk_heartbeat.py`: the blip, reconnect and outage scenarios.
- Tests: `test_motion_recovery.py` (new), `test_motor_transport.py`, `test_loopy_app.py`.
