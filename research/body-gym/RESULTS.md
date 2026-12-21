# First System 1 training run

The audio-native Gemma policy met the 250 ms warm inference target on the M5 Max. It failed the held-out pursuit test. On the 16 library pursuit episodes its mean target-centering error was 24.4°, compared with 21.2° for a stationary robot and 9.4° for the demonstrator.

## Closed-loop behavior

Each controller ran the same 128 six-second library episodes. Scores below are reward per simulated second. The timed column delivers predictions on the 50 Hz simulation clock using the recorded Mac latency trace. The other columns deliver actions at the beginning of each decision. All four controllers submitted zero invalid actions.

| Task | Hold still | Expert | Gemma | Timed Gemma |
|---|---:|---:|---:|---:|
| Pursuit | 0.496 | 0.738 | 0.458 | 0.462 |
| Group | 0.571 | 0.898 | 0.554 | 0.555 |
| Occlude | 0.492 | 0.734 | 0.552 | 0.553 |
| Switch | 0.474 | 0.684 | 0.395 | 0.398 |
| Interrupt | 0.772 | 0.885 | 0.751 | 0.765 |
| Express | 0.307 | 0.862 | 0.312 | 0.312 |
| Listen | 0.957 | 0.941 | 0.831 | 0.836 |
| Idle | 1.000 | 1.000 | 1.000 | 1.000 |
| All | 0.634 | 0.843 | 0.607 | 0.610 |

The timed policy discarded 28 stale responses after a System 2 update. In the 16 listening episodes, the measured pitch reached the acknowledgment threshold after speech in 16 expert runs, one instantaneous Gemma run, and zero timed Gemma runs. Holding still scores highly through the quiet portions of a listening episode, so aggregate reward overstates acknowledgment performance.

The writer modified the instantaneous reference on 19,178 of 38,400 timed-policy ticks. This count includes ordinary slew limiting. The measurements come from an ideal SDK kinematic plant. Motor tracking on a physical robot was outside the experiment.

## Paired sensory tests

On 16 pairs, mirroring the trajectories kept the prompt, speech and pose fixed. The expert changed requested yaw by 35.2° on average. Gemma changed it by 0.84° and chose the correct direction of change on 8 of 16 pairs. On 16 pairs with the same words delivered at different pitches and speeds, the expert changed requested pitch by 5.80° and Gemma by 1.65°. Gemma chose the correct direction on 14 of 16 pairs. These are fixed-observation interventions. The closed-loop listening result above measures whether the robot actually nodded.

The following comparisons use the same first 16 test seeds and the frozen checkpoint. The miniature overlays the latest camera frame with the robot CAD view. Shuffling replaces current and historical pose across episodes in a batch. The color-assisted mode initializes Loopy’s patch tracker from visible red or blue pixels, runs the observer at 4 Hz and invokes Gemma at 1 Hz.

| Condition | Mean reward |
|---|---:|
| Standard | 0.591 |
| Zero audio | 0.593 |
| Black images | 0.565 |
| Shuffled pose | 0.592 |
| 1 fps camera | 0.605 |
| Miniature overlay | 0.588 |
| Mirrored trajectory | 0.604 |
| Fast speech | 0.595 |
| Slow speech | 0.593 |
| 1 Hz Gemma with measured latency | 0.595 |
| 1 Hz Gemma with pixel tracker | 0.712 |

On the eight procedural MuJoCo episodes the expert scored 0.868 and Gemma scored 0.618. The training demonstrations used the six-room Atlas split. The desk provides a separate rendering check.
The frozen checkpoint scored 0.558 over the 64 validation episodes in the pottery studio.

## Checkpoint and data

The H100 trained Gemma 4 E2B-it with rank-8 language LoRA and a waypoint head for 256 steps. Two samples from each of 512 training episodes gave 1,024 decisions. All 12,288 training decisions are retained in the corpus. The final checkpoint was evaluated directly. An additional eight fresh training-room episodes contain 192 expert corrections at student-visited states for subsequent experiments.

The M5 Max benchmark processed six 320×180 RGB frames, two seconds of mono audio, the directive and numeric history on each call. Twenty synchronized warm calls on one listening observation gave a median of 211 ms and p95 of 217 ms. Camera capture, rendering and transport are outside this timing.

The local experiment directory is `~/loopy-data/experiments/body-gym-v1`. The persistent H100 copy is `/lambda/nfs/diwank-reachy-utah/body-gym-v1/v2`.

| Artifact | Contents |
|---|---|
| `gemma-body-adapter.tar.gz` | LoRA, action head, model revision, axis scales, split manifest and replay command |
| `episodes.tar.gz` | 64 pilot, 512 train, 64 validation and 128 test episodes with policy frames, PCM and receipts |
| `source-video.tar.gz` | All 768 head-camera videos with mono audio, checked against measured pose on re-enactment |
| `test/`, `timed/`, `ablation/`, `assist/`, `desk/`, `validation/` | Per-episode scores and review clips |
| `bundle/` | Split audit, paired sensory results, Mac observation and latency trace |
| `corrections/` | Executed student actions and separately labeled expert proposals |

The side-by-side library demo pairs the head camera with Loopy’s measured exterior view. Separate head-camera, exterior, expert and assisted clips are available in the Mac folder `~/Movies/Loopy Body Gym`.

## Spoken head tilts

In the Mac library-room mockup, Gemini Live accepted a synthesized spoken request
to tilt right. The original checkpoint produced zero new waypoints over the next
18 seconds. Measured head roll stayed within 0.1° of level. An early roll-only
correction reached 9.2° right. During the reversal, the head was turned about
20° relative to the torso and the writer's shell clearance limited left roll
to approximately zero.

The H100 correction uses the same Gemma 4 E2B-it backbone, LoRA and original
action head. The additional readout learns sparse timed waypoints from 360
labeled or routing examples. These include mirrored instructions from the same
observation, near-miss requests such as turns and antenna gestures, and 91
examples prepared by moving the simulator into a starting pose. The tilt
demonstrations bring the torso toward the measured head heading, raise the head
slightly, and bring pitch toward level. Runtime inference uses Gemma for both
the movement choice and the numeric targets.

| Check | Original checkpoint | Tilt checkpoint |
|---|---:|---:|
| Gym trials holding ≥6° on the requested side for the final second, both directions from three starting headings | 0/6 | 6/6 |
| Gemini Live, measured roll after spoken right then left requests | 0.0° right in the reproduction | +7.9° right, −8.5° left |
| Mean reward on the same first 16 prior library episodes across eight task families | 0.5913 | 0.5913 |
| Mac inference time, median / p95 over 20 warm calls in the same setup | 258 / 270 ms | 251 / 269 ms |

On the wording and observation test set, 32 of 40 tilt or level examples
selected the requested axes and predicted roll within 3° of the demonstration.
All 64 other examples used the original action head. On validation, 20 of 24
tilt or level examples passed and one of 48 other examples selected the new
head. Wording still matters, particularly for requests to straighten up.
Each of the 16 prior episodes matched its original reward; the wider prior
suite has 128 episodes. The Mac probe used synthesized microphone input and
the real Gemini Live service, with speaker output muted. Interrupt cleared
the active gesture and the worker resumed with fresh observations.

The manifests, adapter, gym results and simulator measurements are under
`~/loopy-data/experiments/body-gym-v1/tilt-v1`. The H100 copy is under
`/lambda/nfs/diwank-reachy-utah/body-gym-v1/tilt-v1`.

## Full dashboard and legacy tilt demonstrators

The H100 ran the tilt checkpoint on the same 16 library seeds with six raw
frames, then with the sensor dashboard as a seventh image. Mean reward was
0.5913 and 0.5829 respectively. Both held the requested tilt in all six
turned-start trials and submitted zero invalid plans on the 16-episode suite.
Group framing rose from 0.601 to 0.795, while idle fell from 1.000 to 0.677.
There were two episodes per task family. These are inference-time results on
a checkpoint trained with raw frames. The simulator enables the dashboard
with `--body-hud`.

On the Mac, 20 alternating warm requests through the simulator's private
inference worker used one scripted right-tilt instruction, the same home-office
camera observation and silent audio. Median / p95 wall time was 512 / 601 ms
with six frames and 589 / 757 ms with the extra dashboard. This timing includes
packing, transfer and decoding.

Two previous controllers received identical mirrored text requests from a
level head in separate SDK mockups with the same initial training-room JPEG.
The Gemini Robotics ER pose-goal arm requested one second of travel. The
ER-to-Qwen gesture-intent arm generated approximately six seconds of playback.

| Teacher | Measured left / right roll in SDK mockup | Largest roll error across gym decision timestamps |
| --- | --- | --- |
| Robotics ER timed goals and residual generator | −15.0° / +15.0° | 0.83° |
| Robotics ER instruction, Qwen gesture intent and residual generator | −14.7° / +15.9° | 0.16° |

The importer restored the measured antenna starting angles, used the admitted
ER waypoints, and represented each Qwen roll curve as successive one-second
plans. The four training episodes contain 104 decisions including continuation
labels. Each reproduced the final hold. All four replayed through the source-video
exporter, and eight sampled examples with dashboards completed an SFT forward
and backward pass. This pilot measures a single starting head pose and two
wordings. The current Gemma checkpoint predates these examples.

The pilot, comparison video, dashboard sample and training episodes are in
`~/loopy-data/experiments/body-gym-v1/hud-v1`.

## 24-family supervised baseline

The [expanded curriculum](DIVERSE.md) contains 4,608 training, 576 validation and 576 test episodes. The H100 fit used 36,864 presentations from 31,045 distinct training decisions. The final composite loss was 0.500 on 1,152 sampled validation decisions. On 3,456 decisions from the test room, waypoint F1 was 0.786 and axis-mask F1 was 0.807. The previous tilt-trained checkpoint scored 0.566 and 0.472 respectively.

| Controller | Full gestures matched, out of 180 | Final poses matched, out of 180 | Mean reactive reward, 108 episodes | Conversational tilt holds, out of 6 |
| --- | ---: | ---: | ---: | ---: |
| New Gemma | 41 | 61 | 0.602 | 5 |
| Previous Gemma | 10 | 17 | 0.501 | 6 |
| Hold still | 18 | 18 | 0.572 | — |
| Trajectory teacher | 180 | 180 | 0.839 | — |

The four controllers ran the same 288 closed-loop library episodes and submitted zero invalid plans. The new baseline matched eight of twelve torso turns. It improved car pursuit from 0.507 to 0.635 and group framing from 0.424 to 0.721. It matched zero of twelve full trajectories for each of single nod, shake, scan, redirected gesture and timed greeting. Looking toward a person fell from 0.638 to 0.322. In the separate conversational tilt test, the new model stayed level for the rightward request starting at +19.2° measured yaw.

On 144 paired episodes, adding the sensor HUD increased full gesture matches from 25 to 27 out of 90 and mean reactive reward from 0.605 to 0.616. Both input configurations matched 36 final poses. On four recorded observations through the Mac simulator worker, median / p95 latency over twenty warm calls was 209 / 212 ms with six raw frames and 247 / 250 ms with the extra dashboard.

Plan reissue is a measurable failure on some gestures. For a head shake the teacher issued three plans per episode, while Gemma averaged 21.6. The next training experiment can collect teacher corrections on student-visited states, including when to finish or continue the current movement. The local experiment directory `~/loopy-data/experiments/body-gym-diverse-v1` contains the complete per-family report, both controllers’ measured rollouts and a 45-second teacher/model comparison video.

## E4B with student-state corrections and sound direction

The [correction collector](SPATIAL.md) recorded 3,600 E2B decisions in 120 episodes. All replayed with matching camera, mono audio, teacher labels and measured poses. Training used the 2,400 decisions from the four training rooms together with 4,608 sampled decisions from the original curriculum. The fit updated two action heads on frozen E4B features. The best of 30 epochs was epoch 8, with validation loss 0.792.

Each controller ran the same 20 new held-out library episodes. The sound task asked Loopy to lift the antenna on the speaking side and relax both during silence. The score uses post-action measured antenna angles after two consecutive equal side readings. Passing a mirrored pair requires success on at least half the scored speech steps on each side.

| Controller | Full head shakes | Plans per shake | Correct antenna during speech | Both antennas relaxed in quiet | Mirrored pairs passed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original E2B | 1/12 | 18.5 | 0/48 | 60/104 | 0/4 |
| E4B with direction | 9/12 | 28.5 | 22/48 | 100/104 | 2/4 |
| Same E4B with direction input masked | 9/12 | 28.5 | 0/48 | 32/104 | 0/4 |
| Corrective teacher | 12/12 | 3.0 | 48/48 | 104/104 | 4/4 |

E4B passed both front and rear mirrored pairs in one of the two held-out groups. In the other group it usually moved the requested antenna too little. Passing a rear pair demonstrates correct side indication. Front and rear speakers on the same side have the same target. E4B also kept issuing plans after a shake could have finished.

On the 144 matched episodes from the original 24-family suite, E4B matched 21/90 full gestures and 29/90 final poses. E2B matched 25/90 and 36/90. Mean reward on the 54 reactive episodes was 0.563 for E4B and 0.605 for E2B. Both submitted zero invalid plans. The E2B baseline received broader training and attention LoRA. These scores compare two complete training recipes.

Median / p95 latency through the Mac simulator inference worker over 20 warm calls per configuration was 276 / 282 ms raw and 325 / 330 ms with the HUD for E4B. E2B took 203 / 206 ms and 246 / 250 ms on the same four observations. The gym runs decisions at 250 ms intervals and the simulator writer interpolates at 50 Hz. All directional and motion scores above come from simulation.

The checkpoint, dataset archive, per-episode scores, measured antenna plot and replay source are in `~/loopy-data/experiments/body-gym-e4b-spatial-v1`. The matching persistent H100 directory is `/lambda/nfs/diwank-reachy-utah/body-gym-e4b-spatial-v1`.

## E4B tilt during a Gemini Live conversation

On the Mac simulator, Gemini passed “Roll and tilt head further to the right and hold.” From a −28.5° starting heading the original E4B moved roll from +1.4° to +8.4° and yaw from −28.5° to −14.0°. A second instance of the viewer's MuJoCo joint mirror, listening to the same daemon, settled at +8.5° roll and −14.0° yaw. The room camera uses the mockup's measured head matrix. This trace covers the repeated request. The user's first observation preceded the trace.

The separate `e4b-tilt-v2` checkpoint adds a learned tilt readout to the spatial E4B model. The readout is trained on matched left/right captions, turned starting poses and unrelated commands, using the same context-conditioned logits that it receives during inference. In a held-out room replay using the starting posture and wording from the attended test, the corrected model held +11.2° roll with 0.1° maximum yaw drift. Mirroring the wording gave −6.3° roll with 0.1° drift. The simulated visuals and audio in this replay come from the gym.

On the six existing conversational tilt cases, the correction held the requested side for the final second in all six, up from four on the same E4B checkpoint. Maximum yaw drift was 0.8° across the six. The held-out spatial suite still matched 9/12 head shakes, indicated the speaking side on 22/48 steps, and relaxed in quiet on 100/104 steps. On the same 144 general library episodes, full gesture matches went from 21 to 22 of 90, final-pose matches held at 29 of 90 and mean reactive reward held at 0.563. See `~/loopy-data/experiments/body-gym-e4b-tilt-v2/` for the before/after trajectories and the Mac repeat.

### Torso alignment in the Mac simulator

With a file-backed microphone supplying synthesized speech, Gemini passed the
exact instruction “tilt head to the left” to the v2 controller. It requested
−9.96° of roll and +23.21° of torso yaw. The daemon measured only −0.29° of roll.
Replaying that waypoint from the same initial pose reproduced −0.29°. Changing
only the torso target to the measured head heading produced −9.96° of roll.

The v3 checkpoint adds a torso alignment fit from 1,280 training observations
and their demonstrator targets. It applies when the learned tilt readout selects
the torso axis. With the same synthesized request and Gemini directive, the Mac
daemon measured −10.0° at the last sample. The corresponding right request
reached +13.1°. In a fresh Gemini conversation, the two requests ended at
−10.0° and +8.8° with less than 0.1° of yaw drift. The six held-out gym cases
all held the requested side, with maximum yaw drift of 0.65°. Across the same
144 general episodes, both v2 and v3 matched 22/90 full gestures and 29/90
final poses. Mean reactive reward was 0.563 and neither produced an invalid plan.

Two live trials still missed the spoken request. On the first left request
after a cold start, the body controller admitted no tilt and the head stayed
level. In another conversation Gemini sent a right directive for synthesized
left speech, and the body controller followed it. The private voice traces,
paired angle plot and captured replies are under `private-voice/` in the
experiment directory above. The Mac checkpoint is `~/loopy-body-gym/e4b-tilt-v3`.
