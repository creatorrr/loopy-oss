# Timed pose goals in the Reachy Mini simulator

Robotics ER planned five scripted turns on each of two controller configurations. Both used
the pinned v4 residual generator on Apple MPS with seed 123. The existing controller asked the
v8 intent model to interpret ER's gesture instruction and retained its dedicated centering action.
The experiment gave ER a structured pose-goal tool. Loopy resolved each target against the
measured starting pose, checked the eased reference, sampled v4, and constrained the residual
to the moving axes between waypoints. The single motion writer played each admitted trajectory.

Each turn ran in a fresh SDK mockup with a synthetic JPEG and a scripted transcript. The
mockup applies targets to its joints and reports the head pose through forward kinematics.
The harness sampled that pose about every 20 ms through playback and settling.
The comparison used the same five utterance and initial-pose pairs in both configurations.

| Spoken target and initial pose | Timed pose goals | Previous controller |
| --- | --- | --- |
| Absolute yaw +17° from +6° | +17.00°, other head angles and body within 0.02° of start | Generation rejected, stayed at +6.00° |
| Absolute yaw +17° from −8° | +17.00°, other head angles and body within 0.02° of start | Generation rejected, stayed at −8.00° |
| Absolute yaw +17° from yaw +6°, roll −4°, pitch +1°, body +3° | +17.00°, other head angles and body stayed within 0.02° of start | Generation rejected, yaw stayed at +6.00° |
| Straighten from roll −12°, pitch +3°, yaw +7° | Settled at 0° on all three axes | Dedicated centering action settled at 0° on all three axes |
| Nod twice slowly, pause one second between nods | Pitch peaks 14.99° and 15.00°, 1.18 s near the starting pitch between them | Pitch peaks 7.43° and 7.09°, 0.15 s near the starting pitch between them |

For the pause measurement, “near” means within 0.5° of the starting pitch. This includes the
ends of the approach and departure. Both nods had to exceed 3° prominence and the final pitch
had to return within 0.5° of start. The previous controller generated a two-cycle nod with a
two-to-four-second total duration. Its intent carried no separate pause. On the absolute-yaw
turns its worker returned `unsupported_or_infeasible`.

The first tool schema exposed one optional field per axis. On the tilted-start case ER supplied
zero roll and pitch, leveling the head by 4°. The final tool takes a list of axis/value pairs.
In the replay ER listed only yaw. For the repeated nod, it proposed four pitch targets relative to
the starting pose in the order +15°, 0°, +15°, 0°. It assigned 0.8 s of travel to each leg and a 1.0 s hold
at the first return. The table reports the final tool's replay.

This trial measures gesture selection and mockup playback on these scripted turns. Conversational
timing, how the motion looks in the viewer, and tracking under physical load need separate observation.
The operating guide includes the comparison command and the viewer launcher. [Simulator instructions](../../docs/operation.md#try-timed-pose-goals)
