# Physical shell contact during Gemma v53 face following

On November 30, the physical Reachy Mini Wireless ran `trial-v53-mapped-pursuit` through the native Mac app with SDK 1.11.0 and daemon 1.15.1. The operator attended the wake. The test used local spoken commands, 4 FPS policy images, face following, tilt and distance mirroring, idle motion, the default worst-case shell model and the tracking watchdog in monitor mode. The measured head rose from −44.1 mm to −5.5 mm and face following became active.

## Observations at the stop

| Source | Observation |
| --- | --- |
| Operator | Reachy froze with the head visibly touching the shell and the power light still on. |
| Last available tracking sample | Head orientation error 19.91°, with a speed-adjusted allowance of 16.10° and one consecutive miss. |
| Last command retained by the writer | Head yaw −34.89°, body yaw −36.98°, pitch −13.20°, roll 0°. Lateral displacement −3.22 mm, with zero forward or vertical displacement. |
| Offline evaluation of that command | The same shell table used by the writer predicted a 3.77 mm gap. Its minimum is 3.00 mm. The physical gap and the measured pose at first contact are unknown. |
| Mac runtime | At 15:41:25 PST the SDK reported a motor connection error while the app was engaged. Motion was disabled. The recovery service recorded stale SDK state and zero recoveries. The daemon health service then failed. Direct HTTP checks from the Mac timed out. |

The operator confirmed switching Reachy off and seeing the power light go out. The app had already begun shutdown when the operator socket received the stop request. Its cleanup remained pending with the robot unreachable. The trial's Mac process group was closed, the private control socket was removed, and the writer lock was verified free.

The evidence establishes contact and an SDK link failure. Their order and the hardware cause remain unresolved. The tracking sample and final command have separate sampling times. Individual motor errors, torque state and the final measured pose were unavailable after link loss. Before resuming motion, check the physical clearance and, when powered and reachable, read the daemon state and all nine motor registers. A future attended replay should record measured head and body poses alongside the writer commands so that relative yaw and clearance can be checked along the path.

## Read-only checks after power returned

The operator reported freeing the head, reconnecting the power cable and switching Reachy on. They heard a brief whir before it settled. At 15:46 PST the Mac verified the physical hardware identity, daemon 1.15.1, a ready backend and approximately 50 Hz control. Loopy was stopped, the app lock was free and the daemon reported no app or move running.

All nine motor registers reported torque off and zero present current. Temperatures ranged from 29 to 37 °C. The sole hardware error bit was input voltage on all nine, at 7.2–7.3 V. The daemon reported no backend error. The vendored decoder tolerates this bit at voltages up to 7.8 V. The measured height was −50.5 mm, pitch +18.5°, head yaw −26.6° and body yaw −27.2°. Two pose snapshots agreed within rounding. The checks read state without activating the motors.

These readings describe the plugged-in robot after reboot. The hardware does not expose remaining battery charge through the API, and authenticated access to the previous boot journal was unavailable. Battery depletion before the freeze remains possible. [Reachy Mini battery and motor troubleshooting](https://huggingface.co/docs/reachy_mini/en/troubleshooting)

## Centered reset and v53 reload

The operator requested an attended wake and tuck, followed by a fresh v53 run. The single-writer reset used the established lifecycle with face tracking and learned gestures off. The operator had freed the head and reconnected power. All nine motors started with torque disabled and reported torque enabled after the tuck. The reset kept torque enabled during handoff to preserve the centered starting pose. [Reset telemetry](/home/diwank/loopy-data/sessions/20261130T234739Z-v53-reload.aVY57C/trace.jsonl)

| Measured position | Head height | Head yaw | Body yaw |
| --- | ---: | ---: | ---: |
| Before reset | −50.5 mm | −26.6° | −27.2° |
| Settled after waking with tracking off | −3.4 mm | −0.7° | −1.8° |
| Centered tuck before reload | −44.0 mm | −2.0° | −1.5° |

The native Mac app loaded the same v53 mapped checkpoint, silent System 2 stub, local voice listener, face following, mirror tilt, distance mirroring and idle motion. The retest used its default calm state with arousal 0.35 and exploration 0.20. The earlier run used arousal 0.85 and exploration 0.90. The operator first said “Looks natural this time,” then described the comparison as “in some ways it feels better and in others worse than before.” The changed starting pose, power connection and demeanor prevent attributing that difference to any one change.

Two telemetry windows covered 184.5 seconds, including 174.6 seconds with the policy awake. The first observer exited after 54.7 seconds. A second observer continued sampling the same app session. Across 691 awake samples, face following was active in 603. The logs recorded zero runtime faults or tracking-watchdog misses in the sampled intervals. In 95% of awake samples the largest difference between a commanded and measured head angle was at most 8.8°. This measures motor following, not how closely the gaze tracked the person. At capture end the app was engaged, the local listener was ready and all movement remained under the running v53 session. [First telemetry window](/home/diwank/loopy-data/sessions/20261130T234739Z-v53-reload.aVY57C/reload.jsonl) · [Second telemetry window](/home/diwank/loopy-data/sessions/20261130T234739Z-v53-reload.aVY57C/reload-continuation.jsonl)

## v53 with the previous v48 demeanor

The operator described calm v53 as more expressive, with worse verbal commands, a continuing mismatch between torso yaw and head gaze, and mixed changes to tilt imitation. They were unsure about sound following. These observations describe the calm run before the settings change.

At the operator's request the same awake v53 session switched to the curious state recorded for the v48 physical trial. The live controller confirmed valence 0.45, arousal 0.85 and exploration 0.90. Both trials used 4 FPS policy images, the silent local System 2 stub and local voice listener, mirrored head tilt, distance mirroring and idle motion. This matches settings across the two checkpoints without recreating prior camera and microphone inputs. The comparison capture includes requested and measured angles, tilt responses, local speech admissions, sound onsets and admitted room-sound plans. [Live settings](/home/diwank/loopy-data/sessions/20261130T234739Z-v53-reload.aVY57C/curious-live-status.json) · [Telemetry](/home/diwank/loopy-data/sessions/20261130T234739Z-v53-reload.aVY57C/curious-comparison.jsonl)

With v48’s demeanor restored, the operator judged face tracking worse and described v53 as more curious and expressive. Audio responsiveness remained disappointing. In the 60-second capture the local listener registered three utterances and admitted one command. The body policy registered three abrupt increases in microphone level and admitted one room-sound plan. Those counters represent different events. All three level rises occurred while face pursuit was inactive and the tracker reported the face absent. The room-sound plan came later. The counts alone cannot identify an intended clap or assign a response latency. Face pursuit was active in 33 of 238 samples, and face visibility was absent in 167. The observer recorded zero runtime faults.

An offline check of the live direction encoder with the same fresh 35° left bearing produced a lateral component of 0.574 when the daemon flagged speech and 0.0 otherwise. The impact handler retains heading during a startle. A clap can therefore generate a reaction without supplying a direction for a turn. [Direction encoder](../../src/loopy/contracts/sound_direction.py) · [Impact response](../body-gym/body_gym/social_startle.py)

The operator chose Loopy's right for a greeting followed by a clap and confirmed a visible turn, while remaining unsure which cue caused it. The additional observer sampled the raw microphone bearing, speech flag, policy state and joint-derived pose at roughly 4 Hz. At 29.65 and 31.42 seconds it sampled speech bearings of 41° and 50° to the robot's right. Measured head yaw moved from 3.8° right at the first reading to 19.4° right 0.76 seconds later, then to 33.2° right at 32.43 seconds. Face following was inactive throughout that interval. Earlier in the same recording the app admitted two room-sound plans. The greeting and clap have no independently timestamped labels, so the response to each individual cue remains unresolved. [Right-side audio and movement trace](/home/diwank/loopy-data/sessions/20261130T234739Z-v53-reload.aVY57C/right-cues.jsonl)

## Wave probe

The operator reported that a verbal wave request and a spontaneous hand wave both failed. A typed “Wave back” reached the live policy without speech recognition. The app admitted zero new plans during that directive, and reported a clearance rejection for a request. During the retry the local listener registered utterances without admitting a new spoken command. The typed probe owned the body for 20 seconds, which suppressed visual mirroring during that interval. The original hand gesture detector did not expose counters to distinguish missing landmarks from a missed classification.

At the failed pose, v53’s gesture rehearsal tested the measured pitch of −13.57° against a clearance table calibrated in commanded coordinates. The writer was commanding −12.06° pitch. The updated physical wave path conditions the learned beats on sensed state, anchors the relative targets to the writer pose and rehearses with the same measured and commanded poses as the writer. Its ordinary final checks of clearance, timing and kinematics still run against the current state at admission.

The captured failing pose yielded a four-beat wave spanning 5.55° roll and 2.73 mm height in offline playback. Across 32 equally spaced awake samples from each of three recorded physical windows, 8 of 96 previously produced a wave that passed writer rehearsal. The correction passed on 50 of 96, including all 8 former successes. These are repeated samples of observed poses, not 96 independent greetings. New visual counters expose eligible frames, usable landmark windows, positive windows and emitted greetings without retaining camera images. [Wave trace](/home/diwank/loopy-data/sessions/20261130T234739Z-v53-reload.aVY57C/wave-probe.jsonl) · [Offline pose comparison](/home/diwank/loopy-data/sessions/20261130T234739Z-v53-reload.aVY57C/wave-compare.json) · [Mirroring training objectives](../body-gym/social-mirroring-plan-2026-11-30.md)

## Wave retest on the robot

The operator approved the reload and stayed beside Reachy. The previous session tucked to a measured height of −44.0 mm and released the writer. The Mac restarted the same v53 checkpoint with the wave correction, woke it and restored curious valence 0.45, arousal 0.85 and exploration 0.90.

The operator saw Loopy respond once to “wave back” and saw no reply to their silent hand wave. The local listener admitted a command at 24.12 seconds into the recording. At 24.63 seconds the writer admitted a four-waypoint wave. During the next 1.27 seconds, measured head roll ranged from −3.76° to +9.19° and height from −5.47 to −0.80 mm. No motion fault was sampled.

By 52.99 seconds the visual reader had sampled 135 distinct exposures and obtained 17 usable four-frame landmark windows. At the end of the three-minute trace it had sampled 468 exposures, obtained 27 usable windows and emitted zero greetings. None of the scored windows was classified as a wave. The recording has no independent timestamp for the hand motion. It establishes that a visual wave cue never reached the action policy during this interval. It cannot distinguish a cropped hand, missing or unreliable landmarks, and a gesture that the classifier failed to recognize. [Retest telemetry](/home/diwank/loopy-data/sessions/20261130T234739Z-v53-reload.aVY57C/wave-after.jsonl)
