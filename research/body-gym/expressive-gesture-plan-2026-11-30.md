# Loopy’s next System 1 experiments

**Experiment protocol, 2026-11-30.** Budget one supervised fit on Gemma 4 E4B, with a second fit reserved for recognizing a person’s wave. Test idle yaw balancing separately in simulation. The decision at the end is which behaviors deserve an attended physical trial.

## What should change for someone interacting with Loopy?

| Situation | Desired response | Close comparison |
| --- | --- | --- |
| Loopy says an affirmative “yes,” or someone asks it to nod | One legible down–up pitch beat and a small vertical follow-through. A quiet yes gets a smaller nod. | Quoting the word, hearing someone else agree, or replaying microphone echo should leave the current activity in charge. |
| Loopy becomes happy | Lift the head, soften into a dip, then recover. Strong delight can add a second buoyant beat. Quiet pleasure can stay small. | The strawberry remark and the ginger celebration are separate examples. Sustained positive valence should not restart a celebration every decision. |
| A person waves, or asks Loopy to wave back | Roll to one side, bob vertically through a reversal, tip back and settle facing the person. Vary the starting side. | A held puppy tilt, a yes nod, someone touching their hair and an object moving past a face all look different from a social wave. |
| Loopy rests while looking off-center | Gradually share the turn between the torso and the neck while keeping the same subject in view. | An exploratory glance deliberately changes gaze. Returning to a comfortable joint posture has its own measurement. |

The reference is the everyday v48 timing-only checkpoint **with the current checkout’s tracker, voice, impact and idle assists**. Record the checkpoint manifest, working-tree patch including untracked assists, launch settings and input cadence before replay. A bare historical v48 would miss the behavior you just tested. Preserve the graded strawberry movement, the preferred ginger movement, and the slight preference for listening B as human reference clips. The earlier sideways wiggle often read as curiosity. [Checkpoint selection](../measurements/body-gym-convergence-2026-11-24.md) · [Ginger comparison](../measurements/body-gym-joy-movement-2026-11-24.md) · [Strawberry comparison](../measurements/body-gym-quiet-pleasure-2026-11-24.md) · [Listening comparison](../measurements/body-gym-listener-rhythm-2026-11-24.md)

## Before either fit

1. Replay v48 through the normal Mac worker with file-fed audio and the local System 2 stub. Use six pose-stamped camera views at nominal 4 fps, distinct room and own-playback audio, the same face assists, and the gym’s 50 Hz writer. Keep starting pose, room, audio, personality and random seed paired across controllers. [Camera cadence](../measurements/body-gym-camera-cadence-2026-11-24.md) · [Action contract](CONVERSATION.md)
2. Render the proposed teachers from front and three-quarter views. Include a synchronized head-camera inset. Audition the candidates silently first, then with the original speech. If the teacher itself reads as the wrong gesture, revise it before training. A lateral wiggle with large antenna travel can satisfy a motion score and still look curious.
3. Freeze train, development, test and reserve manifests by source performance, person/voice, phrase family and room. All crops, mirrored clips, gain changes and starting-pose variants of one performance belong to one split. Reserve fresh inputs for a possible second run. Keep future audio, final transcripts, actor labels and simulator ground truth on the scoring side.

## Run 1 — learn the three movements

Fit a supervised waypoint head on frozen E4B features, starting pose, current plan, personality and mode strengths. Train the head on responses to admitted cues, with examples of continuing or yielding. Teach the explicit wave request through the command path. Supply a known wave cue only in the diagnostic that isolates motor execution. Score spontaneous waving separately through the ordinary camera path. This distinguishes a model that missed the person waving from a model that recognized the wave and produced an unreadable motion.

Generate about 1,200 positive training trajectories, balanced across nod, happiness and wave-back, plus 600 matched controls. Mix reviewed performances with parameterized demonstrations. Vary starting height, pitch, body yaw, side, arousal, personality and interruptions. Include off-center poses reached while following a face. Use up to four sparse absolute waypoints per packet with travel and hold times. Rehearse the **whole trajectory** with the actual writer and kinematic checks. Log rejected teachers and their starting poses. An infeasible example near the shell can teach a smaller gesture or a defer. Raw third-party trajectories need the same rehearsal. [Prior motion fitting](../measurements/body-gym-motion-shapes-2026-11-24.md) · [Waypoint timing](body_gym/waypoint_timing.py)

**Primary test.** Use 40 fresh matched positive episodes per family and 120 paired controls. Report all attempts, including misses, writer rejections, interruptions and incomplete returns. Give separate results for a supplied cue and the full causal controller. The following are proposed targets to freeze before fitting.

| Measure | Target for a candidate |
| --- | --- |
| Movement at ordinary intensity, measured on the simulated body | At least 36/40 positives per family complete the intended shape in the supplied-cue test. A nod reverses through at least 6° of pitch. Overt happiness lifts and settles through at least 4 mm of head height. A wave has at least 8° of roll excursion and a vertical reversal spanning at least 4 mm. Report quiet pleasure separately. |
| Gaze, timing and finish | Return within 3° of initial heading for a stationary subject. Report elapsed time from the causal cue to the first 2° or 2 mm of movement, median and p95, plus missed onsets. For cues supported by v48, target at most one 4 fps frame of additional p95 delay. For own speech also report onset relative to audible playback. |
| Expressivity | Compare matched low, medium and high strengths. Look for larger beats with strength and readable differences in tempo. Track antenna peak speed, total travel, head reversals and end-of-gesture oscillation against v48. Show blind, order-swapped clips with an “equivalent/unclear” option. Retain the preferred baseline movement if a larger candidate reads worse. |
| Control and interference | At most 2/120 unintended new gestures, zero starts under explicit hold, zero repeated waves from the same continuous greeting, and every admitted training candidate’s held-out execution passes independent writer replay. Also replay spoken left/right tilt, face pursuit, lean-in/back, clap over room noise, stop, release, negation and own-audio echo. Compare failures and onset distributions against the identical baseline trials. |

Use the rubrics and existing judges to flag clips for review. Human readability decides whether the new movement is worth using. The prior ginger judges showed order effects, so an aggregate judge score alone would be a poor training reward for this round.

## Run 2 — recognize a wave, only if the cue is the bottleneck

Use the second fit only if Run 1 produces a readable wave from a supplied cue and the ordinary camera path misses greetings or reacts to lookalikes on development data. Fit a small temporal readout over E4B’s recent visual features, exposure poses and available tracker evidence. A face box or “face moved left” caption identifies a person’s location. The positive evidence should come from visible hand movement over time. Evaluate a camera-only input against camera plus live tracker evidence by masking the latter on matched replays.

Use full-frame staged wave sequences in the generated rooms and separately sourced, consented human clips. Include both hands, varying distance, partial visibility and a moving robot camera. Pair them with pointing, reaching, hair adjustment, head tilts, passing objects and camera pans. Group by performer and original take. Timestamp the earliest prefix a reviewer can identify as a wave. Count once per greeting and re-arm only after it ends. If real held-out clips are unavailable, label the result simulator-only.

On the reserve panel aim for at least 34/40 correctly returned waves, at most 2/80 false waves and a median measured response within 1 s of recognizable evidence. Report misses, p95, duplicate responses and results by distance. If the motor audition fails, spend the remaining effort revising the demonstrations and documenting the failure. A second fit requires the visual bottleneck above.

## Idle experiment — balance yaw without losing the subject

For base-relative camera heading `g` and torso yaw `b`, relative neck yaw is approximately `g − b`. Giving the joints equal weight makes `b² + (g − b)²` smallest at `b = g/2`. Looking 30° right with the torso straight should gradually approach 15° torso and 15° neck. Looking straight ahead with a twisted torso should relax both toward zero. Camera orientation and projected target position are the final measurements. [Yaw frames and clearance](../../src/loopy/motion/reach.py)

Compare the current idle swivel with the same swivel plus a slow change to its center. Start with an 8–12 s time constant, a 2°/s cap on the center, and seeded intermittent windows with smooth entrances and exits. In an eligible interval use `Δb = (g/2 − b) × (1 − exp(−dt/τ))`, scaled by the window envelope. Hold the underlying gaze, derive the next step from the attainable center, and discard elapsed idle time on interruption. An explicit hold, active gesture, tracking correction, new sound or exploration glance takes priority on the next writer tick. Test a stable tracked face as well as an empty room.

Run matched 45 s simulations at 0°, ±15° and ±30°, with the torso starting on both sides of the balanced pose, plus near-clearance cases. Repeat with ten seeds and interrupt mid-adjustment. Target at most 1° of added camera-heading drift and 2% of frame width in added target displacement. For unconstrained starts outside a 2° deadband, halve the **center’s** imbalance within 15 s of integrated active damping time. Report wall time as well. Check for a jump on release, any motion queued during hold, and any delay to the higher-priority response. Run the winning gesture candidate with damping both off and on so a quieter posture cannot hide a gesture regression. [Existing idle behavior](../../src/loopy/motion/idle.py)

## Execution and decision

Use the Texas 8×H100 machine for feature extraction, the candidate fit and independent replay shards. Store manifests, source snapshots, seeds, weights, attempt-level traces and clips under `/lambda/nfs/diwank-reachy-texas/loopy-expressive-gestures/`. Small output heads can fit on one GPU. The Mac simulator supplies the wall-clock comparison with the deployment worker.

Review three short paired clips first: a conversational yes, the ginger remark, and a person waving while Loopy already tracks their face. Add one accelerated idle comparison with the camera target overlaid and one real-time interruption. Record separate decisions for each gesture, visual recognition and yaw damping. The final stage would be a short attended trial of the selected candidates, with measured motion and the observer’s reading recorded separately.
