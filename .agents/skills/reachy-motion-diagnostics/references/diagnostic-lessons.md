# Motion diagnosis: evidence before escalation

## Read the system at the right layer

1. **Identity and ownership:** use the expected hardware ID, ready backend,
   no managed app/daemon move, and the local app lock. A free local lock cannot
   rule out a client on another machine. Daemon “ready” is not motion health.
2. **Mode and torque:** aggregate `enabled` was once stale while the head looked
   limp. Read individual torque registers when this distinction matters.
   Later torque=1 readings cannot reconstruct the original limp event.
3. **Command delivery:** compare intended joint goals with actual motor goal
   registers. One instrumented ramp matched within0.1 degree while actual
   joints lagged; this narrowed that run to behavior after goal delivery.
4. **Tracking:** compare goals with present positions and requested Cartesian
   pose with measured pose. FK/IK roundtrip agreement establishes model
   consistency; it does not show that physical horns or linkages match it.
5. **Physical behavior:** ask what the user saw and whether the head holds
   unassisted. Sending a measured holding target and receiving HTTP200 is not
   evidence of holding. The useful hold check was user release plus20seconds
   of stable readings, and applies only to that tested posture.

Positive pitch means down here. Resting into the front shell is a lowered sleep
posture, not Cartesian neutral. Record xyz and body/head yaw as well as pitch.
The six-motor parallel neck distributes load differently across poses; the
largest joint error moving between IDs/directions weakens localization to a
particular pair. It does not logically prove every motor is healthy.

## Avoid manufacturing a regression with the test

Before changing gains, reproduce the prior working waveform at a comparable
pose. Check the original code/output to establish whether the quoted motion
range is sensed position or the client's target. In this session the earlier
-2.53 to+10.62-degree range was read from `/api/state/full`, not `Motion.pose`.

The original protocol: old controller commit
`7e9bddd74b3950ccf09807f8e83cc6c6ec05ef17`, 50Hz writer, face tracking off,
three-second center settle, `submit("nod",15)` capped to12 degrees over1.6s,
three seconds of pose observation, then parking. Its replay measured an
11.08-degree span with original settings. Previous4-degree slow commands had
produced only0.70 degrees; this was not a sound basis for declaring the neck
unable to move normally.

Specific confounds to avoid:

- **Changed initial pose:** sagged, yawed, low-head lifts load the mechanism
  differently from an upright nod. Different conditions require qualified
  conclusions, even when both commands say “pitch.”
- **Changed speed/amplitude:** small slow probes explore different control and
  friction behavior. They are not inherently a better regression test.
- **Changed stopping rule:** the tiny recovery probes stopped at6–8 degrees
  while the app's established watchdog baseline is15 degrees (current
  expressions add a velocity allowance). Do not silently compare those stops
  as equivalent. A tighter gate for reaching a comparable starting pose is
  an experiment prerequisite, not evidence of a hardware fault.
- **Retaining sag:** after aborting, pinning the measured pose may be appropriate
  for that stop, but it retains sag. Repeating from the resulting lower pose
  contaminates the comparison and can make a sequence look progressively worse.
  Log endpoints before any holding-target rewrite; stop recycling these trials.
- **Confounded gain experiment:** P300 versus P400 started at different poses.
  Smaller error did not establish a tuning fix. Restore and read back every
  original gain after an explicitly approved one-off change. That approval
  does not authorize another trial.
- **Sparse effort measurements:** settled low current/PWM does not prove the
  motor never reached higher effort during the move. Timestamp each sample;
  report the sampling limitations rather than calling sampled maxima true peaks.

An approved assisted upright recovery can be more informative than repeated
failed lifts: the user supports the head, torque off is verified, they position
it comfortably, then enable at measured pose and verify holding after release.
Only do this when specifically authorized and coordinated with the user.
Never enable toward an old zero target or disable an unsupported head casually.

## Register and API lessons (verify model/version first)

For this model1200 head and the daemon observed on2026-09-19:

| Address | Meaning | Interpretation used |
|---|---|---|
| 0, length7 | Model and firmware | Model at0–1; firmware at6, **not2** |
| 10–11 | Drive and operating mode | Head observed0/3 |
| 64 | Torque enable | Verify all six head IDs11–16 |
| 70 | Hardware error flags | Interpret using model table and deployed daemon |
| 80/82/84 | Position D/I/P | Head observed0/0/300; body differs |
| 100/102 | Goal PWM/current | Check runtime settings as well as configured limits |
| 108/112 | Profile acceleration/velocity | Zero was the established configuration |
| 116 | Goal position | Signed32-bit ticks |
| 124/126 | Present PWM/current | Signed16-bit values |
| 132 | Present position | Signed32-bit ticks;4096 ticks/revolution |
| 144/146 | Voltage/temperature | Voltage in0.1V units |

The helper validates model, response ID/length/CRC, error status and byte
stuffing; all packets are protocol2 READ opcode0x02. It refuses arbitrary
addresses/IDs. SDK and serial bridge traffic share the robot; keep reads bounded
and serialized, and retain one target writer.

The firmware was53; an initial “0” was a reporting-address bug, not a firmware
change. The voltage-error bit was set at7.4–7.5V. This deployed Pollen backend
tolerated that intentional higher supply up to7.8V; do not generalize this to
another model, firmware or voltage. Overheat/overload flags were absent.
The manufacturer P default400 is not the robot's intended P300 configuration.
Low P-only effort is consistent with following error; it neither proves a bad
controller nor authorizes raising gains/current.

Sources: [ROBOTIS XL330 table](https://emanual.robotis.com/docs/en/dxl/x/xl330-m288/),
the pinned SDK/backend source and repository motor config. The deployed1.10
`FullState` lacks `target_head_pose`; a newer query parameter can silently do
nothing. Use live OpenAPI and supported register reads instead of treating a
missing field as evidence that no target exists. `/logs/ws/daemon` was the
working log route, not `/api/logs/ws/daemon`. A short log window is not complete
boot history. Strict SSH host-key mismatch must not be bypassed just to obtain
data already available through the identity-checked existing daemon API.

## Audit parallel changes without blame

Compare the exact working commit, changed writer/units/config/vendor pin, and
the timing of first symptoms. The earlier limp report predates expression
integration; the old writer was unchanged through the audio fix commit. The
new expression code did not run during the direct REST probes. These facts
weaken that specific cause; they do not acquit every earlier live command.
Without a full command log, retain that uncertainty. Correct unsupported
causal claims in handoffs rather than propagating them as instructions.

Grok/Muse reviews in this session were explicitly requested and received the
same approved packet read-only. Their consensus did not add measurements. One
useful challenge—whether the old range was only a target—was resolved from the
original executed script. Preserve raw review text with subsequent corrections;
do not turn reviewers' suggested tests into physical authorization.
