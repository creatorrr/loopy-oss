# Loopy System 1 body gym

The v62 wave trial has a complete downloadable checkpoint, four historical comparison checkpoints, and room and motion training data. [Downloads and Mac trial instructions](releases/v62.md)

The [room release](https://huggingface.co/datasets/diwank/loopy-body-gym-oss) includes 14 generated rooms and 768 replays. For a standalone example run `loopy sim --desk` or follow the [training cookbook](../../notebooks/README.md). The [supervised training datasets](https://huggingface.co/datasets/diwank/loopy-body-sft-oss) include matched acting rows and audio, listening postures, celebration trajectories, and the frozen tilt readout splits.

Train a body policy for a stationary Reachy Mini with a moving head camera. A policy decision proposes absolute poses with transition and hold times. The existing Loopy writer advances the simulated body at 50 Hz. The camera follows SDK inverse/forward kinematics. Everything in this package runs offline from the robot.

The v53 simulator trial adds learned face pursuit to the existing expression heads. The Mac comparison includes exact BF16 embedding lookup, packed weights and NVIDIA Bolt. [Training, ablations and measured results](../measurements/body-gym-pursuit-and-precision-2026-11-30.md)

The first H100 training run and Mac latency measurements are in [the evaluation report](RESULTS.md).
The [24-family curriculum](DIVERSE.md) includes the larger dataset, the trajectory teachers, the two-stage Gemma fit and the matched closed-loop evaluation.
The [E4B pilot](SPATIAL.md) adds corrections from student-visited states and a numeric microphone-array direction input.
The [social gesture experiments](../measurements/body-gym-expressive-gestures-2026-11-30.md) add a vertical nod, a happy bob, a camera-triggered wave-back and a measured idle yaw adjustment. The opt-in visual checkpoint uses the same isolated MediaPipe environment as the face tracker.
To talk to Loopy while this checkpoint drives its simulated body, follow
[the Gemini Live simulator instructions](../../docs/operation.md#run-gemini-live-with-the-trained-gemma-body-controller).

<p align="center">
  <a href="../../docs/illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="../../docs/illustrations/small/a-beat-behind-still.webp">
    <img src="../../docs/illustrations/small/a-beat-behind.webp" width="400" alt="In the light of a yellow desk lamp, Loopy and her shadow take turns waving an antenna.">
  </picture></a>
</p>

The [conversational curriculum](CONVERSATION.md) adds role-tagged speech, nine-axis actions, matched situations and a closed-loop evaluation for the Gemma E4B simulator controller. The [personality expansion](PERSONALITIES.md) applies eight movement styles to matched conversations.

For offline comparisons of two executions of the same intended gesture, run
`python -m body_gym.grounded_timing pairs.jsonl`. Each row gives measured
`left_s` and `right_s` onsets and an independently established `cue_s` on the
same playback clock. A missing onset means that side never moved. Set
`resolution_s` to the timing precision of the observation. Use `quiet: true`
for known negative examples. An unresolved cue yields a null preference.
The output includes signed onset lags. The [audio-swap study](../measurements/body-gym-recorded-phrases-2026-11-24.md)
compares this measurement with end-to-end audio-video ratings.

## Try a rollout

Install the repository and research package in the same Python 3.12 environment. The simulator uses the Reachy Mini SDK and its platform dependencies, OpenCV, and the `espeak-ng` executable. Recording also uses `ffmpeg`. Install the training extra for Gemma and the desk extra for MuJoCo.

```bash
pip install -e . -e 'research/body-gym[train,desk]'
export BAKES="$HOME/loopy-data/experiments/body-gym-v1/bakes"
```

```python
import os
import gymnasium as gym
from body_gym.teacher import demonstration

env = gym.make("body_gym:LoopyBody-v0", bakes=os.environ["BAKES"], split="test")
obs, _ = env.reset(seed=30000, options={"family": "pursuit", "room": "library"})
while True:
    action = demonstration(env.unwrapped, obs)
    obs, reward, terminated, truncated, receipt = env.step(action)
    if terminated or truncated:
        break
env.close()
```

To run the trained policy, load `body_gym.policy.Policy("cuda", checkpoint_directory).eval()` once and call `predict(policy, [obs])[0]` at each decision. Apple Silicon uses device `mps`. The checkpoint includes the adapter and body head. The base model must be present in the Hugging Face cache at revision `4adf15748de9e1a0097b6274cee9c15836c41c37`.

### Reproduce the learned head-tilt correction

<p align="center">
  <a href="../../docs/illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="../../docs/illustrations/small/pear-pressure-still.webp">
    <img src="../../docs/illustrations/small/pear-pressure.webp" width="400" alt="A pear tips to one side. Loopy tilts in reply, then straightens up while the pear is still leaning.">
  </picture></a>
</p>

The tilt checkpoint adds a supervised waypoint head to the original frozen Gemma
policy. It reads the directive's token embeddings, the original multimodal
prediction, and measured pose. A learned score selects the proposed waypoints.
The Gemini tool still sends only text and affect.

```bash
python -m body_gym.train_tilts "$ORIGINAL_ADAPTER" "$EPISODES" "$BAKES" tilt-run
python -m body_gym.evaluate_tilts tilt-run "$BAKES" tilt-rollouts.json
```

The three JSONL manifests in `tilt-run` identify the source episode and decision
or the seeded room and preparation trajectory. Left/right pairs share the same
scene, microphone samples, measured pose and affect. Each numeric label specifies
roll, pitch, height and torso yaw so the writer can clear the shell while tilting.
A null label trains the selector to defer to the original policy. The trainer
saves the new weights as `directive_head.pt`. [Measurements](RESULTS.md#spoken-head-tilts)

## Policy contract

| Input | Contents |
|---|---|
| System 2 | System prompt, latest directive, issue time, epoch and affect. Use the reset option `system` for a custom prompt. `env.unwrapped.instruct("Watch this one.", target=(frame_s, (x, y)), affect="curious")` cancels the current trajectory and returns the new epoch. A target can also be a normalized box in a retained frame. The optional evaluator arguments `task` and `primary` select a new reward task and car identity. |
| Camera | Six RGB images at 320×180 with capture times and nine-component exposure poses. Four recent frames and two older frames share the image budget. A timestamp of −1 marks padding. Pursuit publishes at nominal 4 Hz, quiet tasks at 1 Hz, quantized to the 12.5 Hz source clock. |
| Audio | Two preceding seconds of mono 16 kHz PCM, zero-padded at episode start. Deterministic recorded speech varies words, voice, timing, pitch and speed. Each dataset split has its own voices and phrases. |
| Proprioception | Current measured roll, pitch, yaw, body yaw, right and left antennas in degrees, then x, y and z in metres. The observation includes the admitted plan and remaining execution time. Enable `miniature=True` to add a CAD rendering of the same measured pose. |

The fixed action contains `count`, a 4×7 binary axis mask, normalized absolute `target` values, and four `[travel_seconds, hold_seconds]` pairs. Axis order is head yaw, pitch, roll, torso yaw, height, right antenna and left antenna. Scaling uses Loopy’s existing axis limits. Playback uses the existing timed pose parser and eased trajectory sampling. The maximum horizon is two seconds. Omitted axes carry through and count zero continues the current trajectory.

One `step` advances about 250 ms. To model inference in flight, call `schedule(action, obs["epoch"], delay_s)`, then advance the environment with an empty action. The world, sound, camera and writer continue advancing until delivery. An instruction change cancels queued movement and invalidates late results. The reward integrates over simulated seconds. An invalid proposal incurs a penalty and preserves the previously admitted trajectory. Each receipt includes the command and simulated measurement.

## Rooms, demonstrations and playback

Bake each local Atlas release room from its SPZ, camera calibration, placement and source depth. The batch baker expects a parent directory of room folders. Both the neutral and offset perch are supported. The Spark dependencies are the same as the simulator’s room camera.

```bash
scripts/loopy-sim setup-room
python -m body_gym.bake "$ROOM_RELEASE/rooms" "$BAKES"
python -m body_gym.corpus "$BAKES" "$RUN/episodes" --workers 12
python -m body_gym.audit "$RUN/episodes" "$RUN/bundle"
python -m body_gym.sources "$BAKES" "$RUN/episodes" "$RUN/source-video"
```

The fast Atlas background rotates a wide SPZ reference view. It approximates background parallax from small head translations. The foreground cars and blocker use the full camera transform including translation. Visibility comes from the final rendered instance mask. The MuJoCo desk is available through `procedural=True`. The 3D car trajectories are scripted and the kinematic plant assumes ideal actuators. The static people in the generated rooms are scenery.

For additional settings, run `research/camera-replay/expand_rooms.py OUTPUT REACHY_CAMERA_JSON` from the checkout with the project Atlas key. This writes simulator-ready rooms, resumable operation receipts and room-disjoint splits. Pass `--splits OUTPUT/splits.json` when baking `OUTPUT/rooms`. The gym samples entries from the resulting `BAKES/room-splits.json`. The corpus generator crosses room, perch and scenario before repeating them with new seeds. Existing bakes without a manifest use the original six-room catalog.

<p align="center">
  <a href="../../docs/illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="../../docs/illustrations/small/copycat-still.webp">
    <img src="../../docs/illustrations/small/copycat.webp" width="400" alt="An orange kitten peers over the rim of a box and tilts its head. Loopy leans in to match it.">
  </picture></a>
</p>

The [mirroring experiments](experiments/social_mirroring) use `room_clips.py actors SOURCE CACHE` to extract KTH performer mattes with the face-worker environment and `room_clips.py render BAKES CACHE OUTPUT` to generate room-disjoint clips. The clip catalog records source performance, actor-presence interval, camera sweep and perch. People from the original room splat stay still. Recorded performers occupy a fixed plane in the scene. `score_clips.py CLIPS WAVE_READER_NPZ RESULTS_JSON` evaluates the installed wrist-and-elbow reader at 4 FPS on the held-out composites. The action labels describe each source clip as a whole. Real desk performance requires a separate evaluation.

To train the visual readout, add `--training-landmarks CACHE_DIR` to the scorer. Run `fit_wave.py INSTALLED_NPZ KTH_LANDMARKS CLIPS CACHE_DIR OUTPUT`. It fits two last-layer readouts with equal numbers of positive and negative training examples across the two experiments. One fit uses the original video features. The other substitutes room-composited windows for half the examples in each class. Both choose their decision threshold on validation actors and rooms.

The eight six-second training scenarios cover single-target pursuit, group framing, occlusion, switching targets, interrupting a plan, expression, listening and rest. The composite `demo` scenario chains blue-car pursuit, a spoken turn and group framing. The four training affects change pose targets and timing. The external instruction API also accepts independent valence and arousal controls for the demonstrator. The released SFT run uses the four named affects.

Each episode directory contains a manifest, lossless policy frames and a float WAV. The manifest records the observation, expert proposal, admitted plan, actual command and simulated measured result. The policy receives the observation alone. The source-video exporter re-enacts the actions, verifies the recorded measured pose after every decision and muxes the original audio into the 12.5 Hz video. The split audit checks seeds, rooms, per-episode causal timestamps and frame references.

## Reproduce training and evaluation

```bash
hf download google/gemma-4-E2B-it --revision 4adf15748de9e1a0097b6274cee9c15836c41c37
python -m body_gym.train "$RUN/episodes" "$RUN/adapter"
python -m body_gym.package "$RUN/adapter" "$RUN/bundle/splits.json"
python -m body_gym.evaluate "$BAKES" "$RUN/adapter" "$RUN/test" --modes hold teacher model
python -m body_gym.evaluate "$BAKES" "$RUN/adapter" "$RUN/demo" --family demo --episodes 1 --modes model --record 0
python -m body_gym.benchmark "$RUN/adapter" "$RUN/bundle/bench.npz" "$RUN/bundle/mac-benchmark.json" --device mps --calls 20
python -m body_gym.evaluate "$BAKES" "$RUN/adapter" "$RUN/timed" --modes delayed --stride 1 --latencies "$RUN/bundle/mac-benchmark.json" --record-mode delayed
python -m body_gym.evaluate "$BAKES" "$RUN/adapter" "$RUN/ablation" --episodes 16 --modes model no_audio no_vision shuffle_pose one_fps miniature mirror fast slow_speech --record
python -m body_gym.counterfactual "$BAKES" "$RUN/adapter" "$RUN/bundle/counterfactual.json"
python -m body_gym.corrections "$BAKES" "$RUN/adapter" "$RUN"
LOOPY_GYM_BAKES="$BAKES" python -m unittest discover -s research/body-gym/tests
```

Gemma’s frozen audio and vision encoders process the waveform and six images. Each image uses the 70-soft-token setting. Rank-8 LoRA trains the language attention query and value projections. A continuous head reads the last language hidden state and numeric inputs. It predicts slot count, active axes, targets and durations in one pass. SFT takes two temporally stratified decisions from each of the 512 training episodes, for 1,024 examples and 256 optimizer steps. Seed 720 fixes the sampler. The full corpus retains all 12,288 training decisions.

Scores track normalized time-integrated reward, visible target fraction, angular centering error, reacquisition intervals, interruption response and speech acknowledgment. The identity-switch field counts changes in which visible car is nearer the image center, a proxy for attention. The writer-limited tick count includes both slew and clearance interventions. `hold` gives a stationary baseline for quiet tasks. Compare by family because a stationary body can earn substantial listening and idle reward. The latency-aware evaluation replays the Mac timings against the simulator clock on the H100. The corrective dataset labels fresh student-visited training states with the expert action and separately records the action the student actually executed.

Training uses supervised demonstrations. The Gymnasium reward and action interface support subsequent RL experiments.

## Sensor dashboard and alternate teachers

`BodyGym(bakes, hud=True)` adds the square live sensor dashboard to the observation.
The renderer uses a retained camera exposure and the pose measured at that exposure.
The gym supplies calibrated image rulers and a body diagram. Sensor fields without
an observation stay empty. The six raw frames, waveform and numeric history are
available in both configurations.

```sh
python -m body_gym.evaluate "$BAKES" "$CHECKPOINT" "$OUT" --episodes 16 --modes model hud --record
python -m body_gym.evaluate_tilts "$CHECKPOINT" "$BAKES" "$OUT/tilts-hud.json" --hud
python -m body_gym.train "$EPISODES" "$NEW_ADAPTER" --hud-bakes "$BAKES"
```

The legacy-teacher tilt pilot uses a single initial JPEG from a training room
and the same scripted request in both arms. The pose-goal arm asks Robotics ER
for timed waypoints. The intent arm asks ER for a gesture instruction, then uses
the Qwen gesture-intent planner, recipe compiler and residual generator. The SDK
mockup records measured movement for both. Given the pilot's saved scene manifest
and JPEG, regenerate traces on the Mac and replay them in the gym environment.

```sh
PYTHONPATH=src:. ~/.local/share/loopy/simulator-venv/bin/python -m tools.diagnostics.pose_goal_trial \
  --arm both --tilts --er-paid-tier --camera-jpeg "$PILOT/home-office-initial.jpg" > "$PILOT/trials.jsonl"
python -m body_gym.distill_tilts "$BAKES" "$PILOT/home-office.json" "$PILOT/trials.jsonl" "$NEW_TEACHERS"
python -m body_gym.train "$EPISODES" "$NEW_ADAPTER" --extra-episodes "$NEW_TEACHERS/pose_goals"
```

Use `$NEW_TEACHERS/intent` for the slower Qwen examples. Each teacher corpus
stores camera frames, silent audio for the scripted text requests, pre-action
pose, admitted waypoints and measured replay. The intent clips are sampled into
successive one-second plans. The importer checks starting view, starting pose,
roll through playback, and the final hold. Its report records any excluded trial.
The extra-corpus sampler includes every newly issued plan alongside a temporal
sample of decisions, so a short gesture followed by a long hold keeps its onset.

The [personality and instruction-timing experiment](../measurements/body-gym-personality-control-2026-11-24.md) includes a supervised four-personality listening head. Within a conversational gym episode, load its exported weights with `ListeningPerformance(path)` from `body_gym.listening_performance`. Call `action(env, tick, style, arousal)` on an explicit attention cue. It returns a rehearsed nine-axis action or an empty action when neither fitted posture is admitted. The dataset records the later System 2 request in a separate decision.

<p align="center">
  <a href="../../docs/illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="../../docs/illustrations/small/still-warm-still.webp">
    <img src="../../docs/illustrations/small/still-warm.webp" width="400" alt="The blue cover lifts to reveal a warm cinnamon roll. Loopy spreads both antennae.">
  </picture></a>
</p>

The [three-part celebration study](../measurements/body-gym-celebration-phrases-2026-11-24.md) includes a trained dip-and-rise motor head and a standalone simulator replay. Load the weights with `CelebrationPerformance(path)` from `body_gym.celebration_performance`. For an active delight request, call `action(env, tick, phase, style, arousal)` at phases 0, 1 and 2 as the previous burst finishes. Cancel pending bursts when a newer request arrives. An empty action at a free boundary means rehearsal declined the burst.
