# Loopy body curriculum v1

The corpus contains 5,760 simulator episodes, 172,800 body decisions and 116,820 distinct stored camera exposures across episodes. Each episode runs for 7.5 simulated seconds. Loopy stays on a perch while its head, body and antennas move. The camera moves with the measured head pose.

| Split | Rooms | Episodes | Decisions | Unique scene seeds |
| --- | --- | ---: | ---: | ---: |
| Train | Home office, community kitchen, music room, coworking lounge | 4,608 | 138,240 | 1,920 |
| Validation | Pottery studio | 576 | 17,280 | 240 |
| Test | Library | 576 | 17,280 | 240 |

## What generates the trajectories

Each family contributes 192 training episodes and 24 episodes to each held-out split. Fifteen families teach explicit body movement. They cover head tilt, turn, looking up or down, torso rotation, paired antennas, a single antenna, height, leveling, nodding, shaking, scanning, redirecting midway through a gesture, double nods, timed greetings and absolute-angle turns with a dwell. Nine reactive families teach pursuit, group framing, occlusion, target switching, interruption, expression, listening, rest and looking toward a person.

The gesture teacher translates instructions into timed absolute waypoints, starting from the current measured pose. Slow tilt and the tilt portion of a slow sequence use normalized roll curves from the earlier ER-to-Qwen controller in an SDK mockup. The earlier direct Gemini Robotics ER teacher provided a one-second reference for the quick tilt. The other gestures use authored goals and timing. Reactive demonstrations use a simulator controller with access to target geometry, the visible instance mask or speech activity as appropriate. The person-facing teacher uses an annotated face center projected into the moving head camera. These teacher observations are private to the rollout generator.

Every proposed trajectory goes through the same bounded writer. At each decision, the dataset retains the original proposal, the admitted target, the simulated command and the resulting measured pose. The supervision uses the admitted plan when motion starts. A zero-waypoint label means to continue the plan or remain still. Training contains 96,724 zero-waypoint decisions, 35,968 with one, 5,292 with two, 128 with three and 128 with four.

The environment varies the initial pose, perch, camera pan, lighting, camera sampling rate, affect, amplitude, tempo and background audio. Direction and tempo alternatives share the initial sensory conditions for the directional gesture tasks. Speech uses split-specific synthetic voices and phrases. The 2,296 unique issued training strings combine hand-authored phrasings with movement parameters. System prompts and ordinary motor vocabulary are shared. The audit checks that rooms, seeds and complete issued instruction strings are disjoint across splits.

## Contents and replay

The private experiment directory contains `dataset/`, `baseline/`, `training/`, `evaluation/` and the review media. The 30 archives under `dataset/shards/` each hold 192 episodes from one split. Each episode contains a JSON manifest, lossless RGB frames indexed by capture tick and a 16 kHz float mono WAV. Each observation has the system prompt, current instruction and affect, the last two seconds of audio, up to six recent RGB images with capture times and exposure poses, measured body state, and the previously admitted plan. Training can render a seventh image from the observed camera and measured pose to match the simulator's sensor HUD. Three camera sampling rates are represented, 1, 2 and 4 Hz. The motor writer runs at 50 Hz and decisions arrive at about 4 Hz.

The six rooms are private Atlas reconstructions of fictional scenes. Each bake includes two calibrated perches. People are static. The rendered tabletop cars move independently. The background approximates parallax from small head translations. Speech and room noise are synthetic. Measured poses are measurements of the simulated plant.

Install this checkout and the research package in Python 3.12 with `pip install -e . -e 'research/body-gym[train]'`. The generator uses `espeak-ng`, replay uses `ffmpeg`, and archive extraction uses GNU tar with `zstd`. On the workstation, the artifact root is `~/loopy-data/experiments/body-gym-diverse-v1`. The persistent H100 copy is under `/lambda/nfs/diwank-reachy-utah/body-gym-diverse-v1`.

```bash
DATASET="$ARTIFACTS/dataset"
BAKES="$DATASET/bakes"
EPISODES="$WORK/episodes"
mkdir -p "$EPISODES"
(cd "$DATASET" && sha256sum -c SHA256SUMS)
cp "$DATASET/design.json" "$EPISODES/"
for shard in "$DATASET"/shards/*.tar.zst; do
    tar --zstd -xf "$shard" -C "$EPISODES"
done
python -m body_gym.audit_curriculum "$EPISODES" "$BAKES" "$WORK/audit.json"
```

To regenerate the demonstrations, use a fresh output directory and the archived teacher traces. The traces identify the two tilt directions and both teacher arms. Replay uses their recorded roll curves and the included room bakes.

```bash
python -m body_gym.build_curriculum "$BAKES" "$ARTIFACTS/provenance/teacher-traces.jsonl" "$WORK/regenerated"
```

## Reproduce the baseline

The model is `google/gemma-4-E2B-it` at revision `4adf15748de9e1a0097b6274cee9c15836c41c37`. Rank-8 LoRA updates the language attention query and value projections. The continuous action head sees the multimodal state. A jointly trained residual head also sees the directive and affect embeddings, measured state and trajectory history. Both heads predict slot count, active axes, absolute targets and transition and hold durations. Empty slots carry no target or duration loss.

The first stage samples six decisions per training episode from the first 21 families. The second samples eight decisions from each of the three added families and two from each earlier episode. This gives 36,864 training presentations covering 31,045 distinct decisions over 3,072 optimizer updates. The sampler includes instruction onsets, interruptions and later steps. The first stage includes 6,092 HUD examples and the second includes 3,159. The second stage samples all 256 three- and four-waypoint training decisions. Both stages run on the reserved H100 with batch size 12. The manifests record the seed, exact sample-index hashes, HUD counts and validation losses.

```bash
hf download google/gemma-4-E2B-it --revision 4adf15748de9e1a0097b6274cee9c15836c41c37
python -m body_gym.train_curriculum "$EPISODES" "$BAKES" "$WORK/stage1" --primary-only --per-episode 6 --batch 12
python -m body_gym.train_curriculum "$EPISODES" "$BAKES" "$WORK/stage2" --initial-checkpoint "$WORK/stage1/baseline" --primary-per-episode 2 --per-episode 8 --lr-scale .55 --seed 825 --batch 12
python -m body_gym.package "$WORK/stage2/baseline" "$DATASET/audit.json"
python -m body_gym.evaluate_curriculum "$EPISODES" "$BAKES" "$WORK/baseline-raw.json" --checkpoint "$WORK/stage2/baseline"
python -m body_gym.evaluate_tilts "$WORK/stage2/baseline" "$BAKES" "$WORK/spoken-tilts.json"
python -m body_gym.evaluate_curriculum "$EPISODES" "$BAKES" "$WORK/baseline-hud.json" --checkpoint "$WORK/stage2/baseline" --hud --repeats 0 --skip-labeled
python -m body_gym.review_curriculum "$EPISODES" "$BAKES" "$WORK/baseline-review.mp4" --predictions "$WORK/baseline-raw.json"
```

The raw closed-loop benchmark uses two repeats × six conditions × 24 families. The model receives its own resulting camera frames and measured pose for all 30 decisions. For gestures the evaluator compares the full trajectory and last three measured poses with the demonstration. Tolerances are 3° for head roll and pitch, 4° for yaw and body, 6° for antennas and 1.8 mm for height. Reactive tasks use mean task reward after the instruction. The separate six-case tilt check uses a conversational request and three starting yaw angles. The HUD comparison pairs its 144 episodes with the same 144 raw-camera episodes. These evaluations assume inference completes within a decision interval.
