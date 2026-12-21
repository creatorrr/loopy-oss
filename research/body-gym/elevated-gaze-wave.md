# Training a wave from elevated gaze

Use the frozen v57 visual reader to decide when someone waved. Train the wave-specific motor head to choose four timed pitch, roll and height waypoints from the measured pose and the writer's last commanded pose. The current regression already reads pitch, roll, head-to-body yaw, height, style and mode strength. Its five fallback attempts alter amplitude or height. At the four desk replay poses, none cleared the shell model.

## Teacher feasibility

An offline teacher tried four waypoints from each v57 cue in the two December 4 desk takes. It pitched a little toward level, rolled to one side, rolled to the other with a pitch beat, and returned to the original pitch and roll. It also offered two roll directions and small height adjustments. Only packets accepted by the regular writer rehearsal were passed to the 50 Hz simulator. The head started 13.8–14.1° above level. Each accepted trajectory stayed within 4° of its initial pitch, swept 13° of roll and commanded its initial gaze at the endpoint. The minimum predicted clearance was about 3 mm at these near-boundary starting and ending poses.

All four cues produced a simulated roll-and-bob. The first measured 3° roll and 1° pitch change occurred 0.39–0.52 s after the visual cue, including the wait for the next 4 Hz body observation. Face tracking resumed at 1.51–1.64 s. A paired replay with the same face observations and no wave supplies the baseline gaze. Half a second after handoff, the simulated yaw and pitch were each within 0.01° of that baseline over the following quarter second in all four cases. The camera projection and linkage are modeled, and these four postures come from two takes of the same person. This is a teacher demonstration. [Feasibility replay](/home/diwank/loopy-data/experiments/loopy-wave-matched-v59/wave-motor-audit/feasibility.json) · [Paired gaze replay](/home/diwank/loopy-data/experiments/loopy-wave-matched-v59/wave-motor-audit/return-to-gaze.json)

## Proposed supervised run

1. Sample recorded and simulated starts across elevated, level and downward gaze. Cross them with head-to-body yaw, height, roll and differences between the measured and commanded pose. Keep every sample from one recording session in the same split. Treat the four desk cues above as development examples. Reserve fresh pose histories for acceptance.
2. Search for a readable wave from each start with the normal writer, linkage and clearance checks at every interpolated tick. Check the path from both the commanded and measured state. Rank feasible candidates by time to visible movement, roll-and-bob size, duration and temporary gaze deviation. Preserve ordinary v53 waves at starts where they already work. Label defer when no candidate passes or a higher-priority hold owns the body.
3. Distill the best feasible trajectories into the wave rows of the existing motor regression. Fit timed waypoint and phase errors, including beat-to-beat changes and endpoint error. Evaluate the entire predicted path again at inference. Select between a replay-only control and the fit that adds elevated-gaze teachers on held-out sessions. Compare both with the frozen motor head and with the teacher ceiling.
4. In closed-loop replay, measure cue-to-motion delay, readable excursion and release time. Score reacquisition against a paired tracking-only trace of the person's current bearing. Include a moving face, a face leaving view, interruptions, holds and repeated cues. Retest level-gaze waves, verbal wave requests, tilts, own-speech nods, sound turns, listening and idle gaze. A physical motor trial supplies separate evidence once the simulator shows an advantage.

Run a matched ablation for published motion references. The Reachy Mini preview index links each render to its original pose sequence. The community `hello` recording spans 4.99 s, 13.5° of head roll and 10.2° of pitch. Audition its greeting alongside the synthetic teacher. If a readable beat is present, extract its relative timing and displacement, retarget it to each starting gaze and check the full path with the writer. Match training row count and starting poses across the synthetic-only and reference-assisted fits. Compare visible wave recognition and gaze recovery on held-out starts before retaining it. [Pinned greeting trajectory](https://huggingface.co/datasets/Anne-Charlotte/anne-charlotte-moves/blob/87cd4fe6a0265588ce5afc78ba9a215e30005ff1/data/hello.json)

## Retrospective wave scores

Each row uses its saved operating threshold. Public hits use the same 17 timed events, and public false replies use the same 219 negative clips. The original desk column covers four events in the development replay. The December 4 recordings contain four more events. The v55, v56 and v58 results on those two recordings are retrospective. V57 and the selected v59 fit were also compared in the original blind test.

| Reader | Public hits | Public false replies | Original desk hits / extras | December 4 desk hits / extras |
|---|---:|---:|---:|---:|
| v55 original threshold | 6/17 | 1 | 0/4 · 0 | 0/4 · 0 |
| v56 desk-adapted | 12/17 | 9 | 3/4 · 1 | 4/4 · 1 |
| v57 RGB plus mesh | 13/17 | 5 | 4/4 · 1 | 4/4 · 0 |
| v58 frontal plus oblique | 12/17 | 12 | 4/4 · 0 | 4/4 · 2 |
| v59 matched clips | 13/17 | 5 | 4/4 · 1 | 4/4 · 1 |

On the archived v55 Atlas test split, every reader missed all 12 positive clips and triggered on none of the 36 controls. V58 caught four of six Kimodo test waves, whereas v57 and v59 caught two. These are clip-level checks on different material from the timed public events. [Cross-version event scores](/home/diwank/loopy-data/experiments/loopy-wave-matched-v59/wave-motor-audit/version-scores.json) · [Older clip suites](/home/diwank/loopy-data/experiments/loopy-wave-matched-v59/wave-motor-audit/older-clips.json)

For broader behavior the available paired comparisons cover different version ranges. V48 and the v50 language candidate produced identical sampled trajectories in 19 paired replays covering speaking, listening, holds and object attention. The later expressive gesture candidate's affirmative nod started 0.20 s later than v48 in a matched Mac replay. In matched curious settings the operator judged v53 more expressive and its face tracking worse than v48. The v57–v59 fits changed the visual wave reader, and their training runs did not rerun the full historical voice, sound, object and personality suite end to end. [V48–v50 comparisons](../measurements/body-gym-convergence-2026-11-24.md) · [Expressive movement comparison](../measurements/body-gym-expressive-gestures-2026-11-30.md) · [Physical comparison](../measurements/body-gym-v53-physical-contact-2026-11-30.md)

## Completed run

V60 performed the elevated wave in all four development desk replays and the four intervals in the separate older desk take. The selected greeting-assisted head reached 24/80 on fresh elevated simulated starts, up from 12/80. [Training, ablation and published-motion results](../measurements/elevated-wave-2026-12-04.md)

## Follow-up experiment with a stationary person

V60 missed two physical waves when the commanded neck yaw was 28–33° from the torso and Loopy was looking up. Keep v60, the v57 reader, and the quiet trial settings fixed. Add a low-priority adjustment during a sustained, visible face fixation. Ease the torso toward the acquired camera heading. Allow up to 2° of temporary pitch relief at elevated gaze, then restore the fixation. A moving or missing face, a gesture, speech or a new body owner ends the adjustment.

Replay each missed starting pose through the 50 Hz writer, including lagged torso clearance and linkage, followed by the unchanged v60 wave. Measure torso travel, horizontal and vertical gaze error, wave admission and response to a moving face and interruption. Run a quiet attended trial with puppy-tilt mirroring enabled. Check the first and repeated high-gaze wave, reacquisition after the operator steps sideways, and a separately held head tilt. Log measured angles and the observer's impression before using these movements as supervised labels.

### Standing-person follow-up

The attended torso trial lost the operator when they stood. Rehearse a seated person rising in the projected Reachy camera, with a short top-edge dropout and a competing scene-motion proposal. When one associated face is high in the image, give the writer its last calibrated bearing for a brief reacquisition window while fresh frames continue. Keep sound, explicit instructions, waves and tilt reactions available. Check the same deployed pursuit weights with the correction disabled and enabled, and verify that stale or ambiguous faces release the correction. Keep the robot tucked during diagnosis.

### Expressive wave choices

Keep v60's posture-conditioned wave as the starting motion. Compare a bashful one-antenna greeting, a buoyant double waggle, and a broad, leisurely sweep. Shape the head rhythm and antenna timing together, return to the acquired pose, and prefer choices that differ from the last two admitted greetings. Bind that history to writer admission so a discarded proposal does not use up a variation. Preserve explicit instructions, startle, speech and ongoing greetings. Check repeated visual and verbal requests, writer clearance, actual timing and head/antenna excursions at the two standing-trial poses. Render the three trajectories for perceptual comparison before any hardware trial.

The operator found antenna gestures alone too slight. Require at least 10° of fitted roll travel or an 8° bow with at least 2° of roll. Test a bow toward level, optionally bringing the torso under the gaze, at the archived poses where the neck wave failed. Score how many postures support three different head-led replies and log an unserved greeting if its posture cannot support one. Keep the antennas as accents.

### Faster physical greetings

The operator recognized several greetings in the attended quiet trial and found them slow and subtle, particularly the last. Compare each admitted greeting from the nearest pre-admission measured and commanded pose. Measure the time after admission to a 3° head change, first 0.4 s of head travel, peak pitch and roll, duration and residual gaze error. Try an earlier head accent and an asymmetric roll in tight postures, preserving the clearance, slew, affect and explicit tempo rules. Check the 96 archived poses as well as these new starts before selecting a correction.
