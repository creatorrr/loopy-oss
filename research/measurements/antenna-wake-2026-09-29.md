# Left antenna did not follow wake targets — 2026-09-29

The user reported that only Loopy's **own right** antenna rose on wake, then
returned the app to sleep. Offline comparison of the existing recording agrees:
the application commanded **both** antennas to unfold, while the measured left
antenna remained near its folded position. The initial offline comparison made
no robot connection. A subsequent read-only daemon-log check found repeated
**left_antenna Overload Error** reports (see below). No movement command, motor
setting change or app restart was performed by this investigation. The app was
later stopped cleanly for exclusive read-only register access (see final section).

Private source: `~/loopy-data/sessions/20260929T055318Z-pi-ui-reconnect/`, using
only `targets.jsonl`, `robot_state.jsonl` and `app_status.jsonl`. Analysis is
bounded to recorded host monotonic time 3270 s (06:01:10 UTC); the live recording
continues independently. No transcripts or media are included here.

## Measured evidence

The writer passes `[right, left]` converted from degrees to radians to
`ReachyMini.set_target`. SDK 1.11.0 documents the same order and serializes the
two-element antenna list unchanged. The daemon's `antennas_position` is present
position in radians; the table below converts both sources to degrees.

Each row is a daemon position sample while the closest recorded application
target is the quiet awake endpoint. Thus ongoing asymmetric expressions are not
being mistaken for the wake trajectory.

| Wake | UTC measured sample | Host time (s) | Command right / left | Measured right / left |
|---|---|---:|---:|---:|
| First | 05:59:30.426 | 3169.566656 | −9.998 / +9.998° | −10.020 / +174.287° |
| Second | 06:00:39.925 | 3239.065903 | −9.998 / +9.998° | −10.020 / +173.760° |
| Latest | 06:00:54.730 | 3253.870908 | −9.998 / +9.998° | −10.020 / +169.189° |

Nearest target times differ by less than 5 ms for these rows. HTTP read latency
was 27–46 ms; timestamps are host receipt/request timing, not synchronized motor
exposure. These settled samples distinguish a large sustained following failure
from ordinary sampling lag. They do not establish exact motion latency.

During the latest wake window (host t=3250–3257 s, 337 recorded commands and 28
daemon samples), right commands span −174.752 to +3.485°, and right measurements
span −174.551 to +2.021°. Left commands span +174.752 to −17.699°, but left
measurements span only +168.486 to +169.189°: **0.703° of measured travel**.
At the awake endpoint the left error is approximately **159.2°**. The first two
wakes also leave the left near folded: only 0.440° and 0.264° measured left
travel across their respective wake/awake windows.

The latest sampled lifecycle is waking/lift at 06:00:52 UTC, waking/unfurl at
06:00:54, awake at 06:00:56, winding_down/goodnight_hold at 06:00:58,
winding_down/tuck at 06:01:00, and asleep at 06:01:02. These are 2-second status
samples and commanded lifecycle states, not evidence of physical arrival.
Settled sleep samples at host t=3262–3265 s have median positions
right −173.848°, left +168.662°, versus sleep targets −174.752°, +174.752°.

Recorded aggregate control mode remains `enabled`; motion, health and host
fault fields are null throughout these cycles. Aggregate mode does not verify
individual antenna torque. The existing angular tracking check concerns the
head, so a null fault is not proof that both antennas tracked.

## What is and is not established

- The left target is present with the expected sign, order and unit conversion.
  Both sides get the large unfold command after the head lift; this is not an
  intentionally one-sided wake animation.
- The failure is downstream of the recorded application target, but these
  recordings contain no antenna motor goal, per-motor torque, load/error or
  voltage registers. They cannot distinguish transport/daemon application of
  the left goal from a disabled, obstructed or otherwise nontracking servo.
- Client SDK is 1.11.0 and daemon is 1.10.0. The mismatch is a known condition,
  not a demonstrated cause. The serialized two-element target and good right
  following provide no evidence here of a swapped list or global units error.
  No matched before/after antenna test establishes an SDK regression.
- The user's physical observation and the present-position evidence agree.
  A future diagnosis should inspect left goal versus present position and
  per-motor state before a recovery change. This note does not authorize torque
  cycling, gains, manual repositioning or another physical test.

## Read-only daemon follow-up — 06:08 UTC

The expected hardware identity was rechecked and the app remained ASLEEP with
closed Live resources and null host/motion/health faults. The deployed API schema
advertises `with_target_antenna_positions`, but a request with that flag omitted
the target field from its response. It returned present right -173.848 degrees,
left +168.662 degrees and aggregate `enabled`. No per-motor target can be inferred
from the missing field.

A bounded five-second connection to `/logs/ws/daemon` collected the recent log
tail plus new lines. There were 19 entries identifying **left_antenna** with
**Overload Error**, with daemon timestamps 06:08:18 through 06:08:36 UTC.
This is the collected tail's interval, not the fault's first occurrence.
Raw logs remain private alongside the recording in
`antenna-daemon-read-20260929T0609Z.jsonl` (135 lines, mode 0600).

This establishes a motor overload fault despite the host's null fault fields.
The checked upstream hardware configuration includes overload in shutdown mask
52. The [Robotis XL330 control table](https://emanual.robotis.com/docs/en/dxl/x/xl330-m288/#shutdown63)
describes protective torque shutdown for this fault and requires a motor reboot
after shutdown. Protective shutdown is consistent with the missing response;
the left motor's actual torque register has not yet been read. A reset would
require a coordinated recovery, not a blind enable write.

The cause and onset of the overload remain unestablished. The first two failed
wakes predate the user's reported manual nudge, so the nudge cannot explain the
initial following failure. No basis yet exists to blame the SDK update, a
particular sleep target, mechanical interference or motor damage.

## Follow-up: the two retries and manual movement

The user subsequently clarified: "just tried 2 more times just to be sure, in
the second - i moved the left antenna a bit". Rechecking the recording through
**06:04:56 UTC** found no fourth or fifth wake: these are the second and third
cycles already tabulated above. The final cycle has a manual-intervention
confound and must not be treated as an untouched independent motor test.

Between 06:00:47.705 and 06:00:48.960 UTC, while the commanded left sleep target
remained +174.752°, measured left position changed from +173.672° to +168.486°
(about 5.19°). This is consistent with the reported nudge, but the recording
does not independently timestamp the user's hand. It explains why the third
cycle begins several degrees away from the earlier folded position. The final
wake still did not unfold the left antenna; it stayed near +169° despite +10°
awake targets. The first two cycles already establish nontracking before this
intervention. No later fault or additional wake appeared in the checked range.

## Diagnostic options identified before live reads

The local SDK hardware configuration and setup tool agree on **right antenna
ID 17**, **left antenna ID 18**, also unchanged in the local v1.10.0 tag. Both
configuration entries specify position mode 3 and P/I/D 200/0/0, distinct from
the head's P300. These are source defaults, not verified live register values.
The SDK's set_target signature says `[right, left]`; a REST endpoint docstring
and rerun visualizer instead label the array left/right. Those labels conflict;
do not use that docstring to reverse the writer or select a motor. ID/name
configuration, writer order and the user's observed right movement agree here.

1. Inspect the deployed daemon's OpenAPI schema, then, if supported, request
   `/api/state/full?with_target_antenna_positions=true`. The local v1.10.0 and
   current source support it. Compare **presence** and values of
   `target_antennas_position` against `antennas_position`; an ignored query or
   missing field does not establish any goal. This separates app targets from
   daemon targets, but still does not read the motor's actual goal register.
2. The read-only daemon log websocket is `/logs/ws/daemon`. The backend logs
   named motor hardware errors at its periodic error check; a null aggregate
   status error does not guarantee that no per-motor error has been logged.
3. A bounded read of ID 18, with ID 17 as a comparison, can obtain model/firmware,
   torque enable, hardware error, operating mode, goal/present position and
   current/PWM/voltage/temperature. The existing helper's bridge route is
   `/api/move/ws/raw/write`, but its allowlisted packets use **READ opcode 0x02**
   only. Verify the model before interpreting the control table. The
   `tools/diagnostics/reachy_motor_readings.py` CLI takes the exclusive application owner
   lock: **do not run it beside this live owner or bypass that lock**. Coordinate
   a clean stand-down first, or deliberately integrate bounded diagnostic reads
   with the current owner under an appropriate reviewed interface. No such
   integration existed at this stage; the clean stand-down and diagnostic reads
   were subsequently performed as recorded below.

No read-only REST route exposing the complete per-motor torque/goal/error
register set was found in the local daemon sources. Existing aggregate status
and antenna present positions cannot settle that distinction alone.

## Direct registers after clean stand-down — 06:22 UTC and later

The user confirmed no external obstruction. Full-stop was requested only after
fresh status verified ASLEEP. The socket closed before the reply arrived, so
the operator client correctly classified the outcome as unknown; no retry was
sent. The recording's `exit.json` then established exit 0 at **06:22:20 UTC**,
PID22068 was gone and the control socket absent. The register helper acquired
the exclusive owner lock and passed identity/readiness/managed-app checks.

Initial identity reads found **model1190, firmware53** on both antennas. The old
helper supported only model1200 and correctly skipped further interpretation.
Official [XL330-M077 documentation](https://emanual.robotis.com/docs/en/dxl/x/xl330-m077/)
verifies model1190 and the same diagnostic register layout. The helper now
allows exactly these two models, and also reads Startup Configuration60 and
Shutdown63. Every packet remains allowlisted **READ0x02**; no write/reboot
instruction was introduced. Unknown models still receive identity reads only.

| Readback | Right ID17 | Left ID18 |
|---|---:|---:|
| Torque enable | 1 | **0** |
| Hardware error byte | 1 | **33 (overload bit32 plus voltage bit1)** |
| Voltage | 7.4 V | 7.4 V |
| Temperature | 41 C | 42 C |
| PID (D/I/P) | 0/0/200 | 0/0/200 |
| Drive mode / operating mode | 0 / 3 | 0 / 3 |
| Startup configuration / shutdown mask | 0 / 52 | 0 / 52 |
| Present current | -14 mA | 0 mA |

All six head motors remained torque-on with D0/I0/P300. Bit0 voltage status also
appears on those motors; the daemon explicitly tolerates the robot's supply
through 7.8V and shutdown mask52 excludes that voltage bit. Do not reinterpret
the shared bit as evidence of a new supply failure or change voltage limits.

The left motor's actual torque-off overload latch is now confirmed. Its goal
and present registers both read3967 at this post-stop snapshot; agreement while
torque-off is not following evidence. No overheating bit was present.

Private register captures alongside the session:
`antenna-registers-20260929T0623Z.jsonl` and
`antenna-registers-m077-20260929T0626Z.jsonl`, mode0600. Filenames identify capture
artifacts and are not precise acquisition timestamps.

No reset, torque change, gain change or new physical test has occurred. A normal
user-operated power cycle while tucked is the proposed recovery; verify motor
configuration/state afterward before app restart. A custom ID18-only reboot
would need goal pinning and restoration of RAM settings: notably M077 factory
D400/P400 differs from Reachy's D0/P200. No such recovery tool was added or run.

Validation: six focused offline protocol tests passed (0.81s), covering both
known model layouts, unknown-model identity-only behavior, robot identity
mismatch and rejected read ranges. Stub transport assertions check every emitted
packet is READ0x02. Ruff and diff checks passed. These validate the diagnostic
reader; physical recovery and tracking acceptance are still pending.
