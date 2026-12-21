# Earlier antenna unfold — 2026-10-10

The user found full manual antenna travel at tucked S, but rearward shell
interference at some upright/turned head positions. The initial normal wake
reproduced left ID18 overload after a clean power cycle: left travelled from
-169.8 to -128.6 degrees then fell back to -153.1 and stopped. Post-stop read:
torque0/error33, versus right torque1/error1. This does not establish the exact
contact point or exclude another mechanical cause. Face tracking was gated
while the lifecycle was still waking.

User requested antennas begin shortly after departure from S. `reachy_body.py`
now delays antenna interpolation by 0.2s within the lift, rather than unfolding
after lift/home. Both curves remain minimum jerk, with duration accounting for
the antenna delay and rate limits. Tracking still waits for lifecycle completion.
Physical arrival is not part of that gate. Sleep reversal holds current antenna
angles during head centering. Focused body tests: 12 passed; Ruff/diff clean.
A broader run reached 152 passes then hung during camera async cleanup; isolated
camera/runtime runs also hung and were stopped. No full-suite pass is claimed.

## One requested slow powered trial

After a second user power cycle, expected identity verified; all nine motors
were initially torque0/error1, normal gains unchanged. User reported bumping
the right antenna; fresh measured starting angles were used: right -170.77,
left -174.46 degrees. Normal daemon enable pinned current positions; all nine
read torque1 without overload before movement.

One Motion.run writer, no app/cloud/media/face tracking. Head angular caps5deg/s,
translation8mm/s, antenna caps45deg/s; actual segment duration about10s plus
home/settle. Numeric trace: `/tmp/loopy-slow-wake-1791637973763829424.jsonl`.
Total commanded interval13.46s. Antenna commands first exceeded0.1deg change
at0.60s/right and0.58s/left (after the0.2s onset and eased acceleration).
Nineteen register snapshots, including pre/postflight, found no overload.
Measured final antennas right6.15/left-20.83deg after idle expression settling;
head pitch1.61deg, yaw4.24deg, z-2.54mm. All nine motors remain torque ON,
app stopped, no tracking. User visual verdict is pending. This one slow trial
does not establish normal-speed or turned-head clearance.

## Operator direction finding

After the slow trial the user reports both antennas rotating clockwise from
their viewing position; one should rotate anticlockwise. The trace agrees that
both commanded angles increased: right from-170.77 toward-10, left from-174.46
toward+10. Canonical folded values are right-174.75 and left+174.75; starting
the left near the negative end therefore changes its interpolation direction.
This supports investigating starting-angle/path handling. It is not evidence
for reversing the left motor globally or treating+/-180 as interchangeable
without checking the servo's position limits. No new movement or correction
has been applied. User acceptance of the slow wake remains negative for direction.

## Right-antenna shaking while holding

User reported right-antenna shaking after the motion-only writer stopped. Four
read-only samples over about0.55s showed fixed goal2118 and present positions
2116,2118,2120,2116 (0.35deg sampled range), with current changing sign. Both
antennas had error1, no overload. This is consistent with servo hunting around
a fixed target, not evidence of changing application commands. Sampling does
not establish full amplitude or cause. Both antennas were detorqued and direct
registers verified torque0 for IDs17/18, with all head/body motors still torque1.
No gains changed. User confirmation that shaking stopped is pending.

## Mirrored direction correction

The servos use single-turn position mode with raw limits0..4095; the motor
controller forwards antenna joint positions without mirroring. A left start
near-175 cannot be treated as+185: a continuous decreasing path to+10 would
leave the permitted range. Added `wrong_wake_fold`: refuse right>90 or
left<-90 at wake, including before host provider startup. This prevents the
wrong-side folded origin from silently selecting the opposite sweep. Normal
park from upright restores canonical right-negative/left-positive folds.
19 focused body/host tests passed; Ruff/diff clean.

Performed one requested slow normal fold followed by mirrored wake, no cloud
or tracking. Folded measured right-174.73,left+174.64; final measured
right-10.63,left+13.62. Both commanded wake curves were monotonic in opposite
directions. No monitored overload. Held the exact awake endpoint instead of
letting idle expression poses alter the result. Both antennas then detorqued
and verified OFF; head/body remain ON. User visual verdict pending.
Numeric trace: `/tmp/loopy-mirrored-wake-1791638155661828736.jsonl`.

Primary references checked: Robotis XL330-M077 operating mode and position
limits (https://emanual.robotis.com/docs/en/dxl/x/xl330-m077/), Pollen motor
controller `set_antennas_positions` forwarding to IDs17/18
(https://github.com/pollen-robotics/reachy-mini-motor-controller/blob/main/src/controller.rs).

## Full-app follow-up

User accepted the mirrored direction fix through Pi wake/sleep, but reports
right-antenna shaking again while awake. Recorded awake holds place the right
at about+3.9 to+5.6deg, with listening transitions through near zero. At inspection
the app was already ASLEEP: right target constant-174.752deg and 24 recent
measured samples all-174.727deg. No live shaking inferred at that sleep pose.
Upstream troubleshooting documents backlash-related jitter near vertical and
suggests a resting offset. A larger awake rest bias is a candidate change, not
yet applied or physically validated. No torque or gain changes for this report.

## Right resting-position change

User requested a larger rest offset. Changed only the right component of the
rest pose from-2 to+18deg; left remains-26deg. With default expressiveness and
neutral mood, familiarity scaling yields right12.6..19.2deg rather than the
observed near-vertical4..6deg hold. Listening and deliberate gestures still
use their existing curves, so this is not a global forbidden-angle rule.
Gains, wake/sleep poses and left rest unchanged. 91 expression/body/persona
tests pass; Ruff/diff clean. Reloaded ASLEEP with normal motion on the same
Pi sockets, recording `~/loopy-data/sessions/20261010T132416Z-right-rest-bias/`.
Runtime/coordinator healthy; physical shake reduction awaits user's next wake.
