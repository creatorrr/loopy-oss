# Conversational body control

`body_gym:LoopyConversation-v0` places Loopy at a fixed perch in a locally baked Atlas room. The policy observes the room and its own speech while a single 50 Hz writer drives the simulated Reachy Mini. A decision every 240 ms can continue the current motion or replace it with up to four sparse absolute waypoints over two seconds. Each waypoint carries an axis mask, a desired pose, a travel time and a hold time. The nine axes cover head rotation and translation, torso yaw and both antennas.

## Dataset

A supplemental corpus retargets 16 recorded Reachy performances into System 2 responses and renders them in the generated rooms at 4 fps. It uses the conversation trainer's `--extra-episodes` input and the gym's trajectory replay. [Generation, provenance and evaluation](recorded-emotions.md)

The corpus has 192 situations with four variants each. The 576 training episodes use four rooms. The 96 validation episodes use the pottery studio. The 96 test episodes use the library. All variants of a situation stay together. Each split has its own phrases and synthetic voices. This run sampled legacy training rows from the original 21-family archive. The frozen 5,760-episode, 24-family motor curriculum supplies the full regression suite, including double nods, greetings and absolute turns.

| Situations | Interaction | What the variants test |
| ---: | --- | --- |
| 96 | Loopy or a person speaks | Own agreement, disagreement, uncertainty, quoting a word, a held head, and small microphone-noise changes |
| 48 | Two room speakers and repeated sounds | Turning toward the active speaker, a brief retreat, a smaller second response, and a sound played by Loopy |
| 24 | A familiar perch and a partly explored room | Heading history, subtle antenna movement and how often two personality prompts initiate a scan |
| 24 | A person asks for a gesture or says “again” | A deliberate gesture starts on a System 2 directive. A hold can interrupt it. Another spoken request can receive a fresh directive. |

One observation contains six timestamped 1 fps images, a matched pose history, current measured pose, pending plan, current directive and its timestamp, personality, valence, arousal, exploration strength, heading recency, and a lateral sound cue. The room microphone and Loopy's outgoing voice are separate 16 kHz mono windows. Own playback may arrive 0, 140 or 300 ms before its audible timestamp. Microphone echo starts after playback. The encoder labels each audio window by role. During feature extraction a quarter of sampled rows receive a reconstructed dashboard. Training sees the current observation and an action label. The script, teacher decisions and future telemetry are stored separately.

The 1 fps sampling above describes the published corpus. Pass `camera_fps=4`
to `gym.make` for faster conversational camera input. The newest four images
then span about 750 ms. Two older exposures retain context over roughly five
seconds, with each image, pose and timestamp selected together. The motor writer
continues stepping at 50 Hz.

The room background follows camera orientation. Two schematic face markers with animated mouths supply controlled active-speaker cues in the environment episodes. Exploration memory uses five yaw bins. Speech-act timing uses a scheduled beat near utterance end. Each of these choices limits what this benchmark measures.

The teacher proposes timed poses. For nods and shakes it also proposes trajectories from the previously trained v8 step-20 and v4 residual-500 pipeline. The source curves and their provenance ship with the corpus. A 50 Hz replay checks the candidate, compressed waypoint path, and writer output for bounds, slew, shell clearance, clearance with delayed torso yaw, finite SDK inverse kinematics, and measured pose tracking. A slow enough version can pass after the original recipe exceeds a slew limit. The winning proposal, rejected attempts, measured trace and generated body summary are retained. Raw Binh trajectories supply no positive action labels.

## Run an episode

Extract the dataset archive into a working directory with `corpus/`, `bakes/`, `voices/` and `candidates/`. Install the gym as described in the [body gym guide](README.md).

```python
import gymnasium as gym
from body_gym.actions import empty_action

env = gym.make("body_gym:LoopyConversation-v0", corpus="corpus",
               bakes="bakes", voices="voices", split="test", camera_fps=4)
obs, _ = env.reset(options={"episode": "007-0"})
while True:
    obs, reward, terminated, truncated, receipt = env.step(empty_action(9))
    if terminated or truncated:
        break
env.close()
```

The supplied static reward compares 50 Hz simulated poses against the frozen demonstration in physical units. An invalid plan receives a penalty and the writer continues its current motion. Task metrics separately measure whether a gesture occurred, speaker role, hold compliance, unwanted movement during quiet intervals, and complete trajectories. This distinction matters for a corpus in which only 3,486 of 106,660 decision rows start a new movement.

## Reproduce the experiment

Use the training environment on the GPU for the Gemma commands. The voice bank can be regenerated with Qwen3-TTS in a separate environment. Source the pinned motion-generator checkout to regenerate its eight prototype curves.

```bash
python -m body_gym.conversation_sources voices voices
python -m body_gym.conversation_sources candidates candidates
python -m body_gym.conversation_corpus bakes voices candidates corpus --workers 12
python -m body_gym.audit_conversation corpus voices audit.json
python -m body_gym.train_conversation corpus "$LEGACY_EPISODES" "$E4B_V3" features sft --bakes bakes --batch 20
python -m body_gym.evaluate_conversation corpus bakes voices candidates visited \
    --split train --groups 0 8 16 24 96 104 144 168 --batch 16 --checkpoint sft --collect corrections.pt
python -m body_gym.train_conversation corpus "$LEGACY_EPISODES" sft features corrected --corrections corrections.pt --bakes bakes
python -m body_gym.evaluate_conversation corpus bakes voices candidates heldout --checkpoint corrected
python -m body_gym.evaluate_conversation corpus bakes voices candidates previous --checkpoint "$E4B_V3"
python -m body_gym.evaluate_conversation corpus bakes voices candidates volume --mode energy
python -m body_gym.evaluate_curriculum "$LEGACY_24_FAMILY_CORPUS" bakes legacy.json --checkpoint corrected --repeats 0 --skip-labeled
python -m body_gym.conversation_report corpus situations.json --run corrected heldout --run previous previous --run volume volume
MUJOCO_GL=egl python -m body_gym.conversation_reel corpus bakes voices comparison.mp4 \
    --run 'Conversational E4B' heldout --run 'Previous E4B' previous --run 'Audio volume' volume
```

The run fits a nine-axis head over the frozen E4B backbone and its existing adapter. Feature extraction uses eight sampled decisions per conversation and four per sampled legacy episode, including movement onsets, nearby decisions and quiet intervals. Use a separate feature directory for each input corpus and backbone. The corrective pass runs the first student in training rooms and labels its actual visited poses, including recovery from missed orientations. Validation selects the lowest supervised loss within each fit. Test episodes supply final metrics.

## Held-out results

After 834 student-state corrections, conversational E4B matched 131 of 435 timed trajectories in 96 held-out library episodes. The prior E4B and the volume follower each matched 0 on this multi-axis criterion. The new policy moved during 276 of 9,132 quiet intervals. The verifier admitted 784 of its 797 proposals, rejecting 12 for slew and one for clearance.

| Event measured independently of exact trajectory | Corrected E4B | Verified teacher |
| --- | ---: | ---: |
| Nodded at its own agreement | 2/8 | 8/8 |
| Shook its head at its own disagreement | 1/8 | 8/8 |
| Leaned back at its own uncertainty | 0/8 | 8/8 |
| Withheld a nod or shake for quoted words | 8/8 | 8/8 |
| Withheld a nod or shake for ambient speech | 48/48 | 48/48 |
| Completed a requested double nod | 5/6 | 6/6 |
| Held its head when interrupted during a double nod | 0/3 | 3/3 |
| Oriented to the designated speaker | 80/194 | 194/194 |
| Reached the exploratory heading | 0/68 | 68/68 |

Four fresh Gemini replies were also replayed in both audio roles. The candidate nodded only to its own rendition of agreement, withheld the quoted nod, and missed the disagreement shake and uncertainty retreat. The synthetic speech windows use approximate utterance timing.

On the 24-family motor regression suite (144 episodes), corrected E4B matched 14/90 gesture trajectories and 20/90 final poses. The previous E4B matched 22/90 and 29/90. On the six tilt trials, the new policy reached 80% of the requested displacement in 0/6 cases and the prior reached it in 6/6. The trained conversational controller is available as an opt-in simulator experiment.

## Local simulator

Point the existing Gemma controller at a conversational checkpoint. Set `LOOPY_BODY_PERSONALITY` to override its default playful, shy prompt. A System 2 `direct_body` request can set `valence` from −1 to 1 and `arousal` and `exploration` from 0 to 1. The named affect gives defaults for omitted strengths. Own PCM reaches the worker from the speech playback scheduler. An interrupt drops the unplayed tail of scheduled speech. A major measured change over a three-second window can enqueue a short silent Gemini context update with a four-second expiry. The same motor writer owns all execution.

```bash
scripts/loopy-sim app --body-controller gemma --body-checkpoint "$CHECKPOINT" \
    --sim-room "$LOCAL_ATLAS_ROOM" --body-hud --sim-audio-dir "$PRIVATE_AUDIO_DIRECTORY"
```

The file-backed speech probe records four fresh scripted replies from Gemini Live without opening audio devices. The transfer evaluator sends the same PCM through each role in matched episodes. Scripts and offline transcripts stay out of the model input.

```bash
python -m body_gym.conversation_transfer private-gemini
python -m body_gym.evaluate_conversation corpus bakes voices candidates transfer \
    --checkpoint corrected --transfer private-gemini/gemini.wav --groups 7
```

## Speech-timed event training

`LoopyConversation-v0` accepts `reward_mode="events"`, `latency_s`, and
`hud=True`. Each step captures one observation, advances the writer during the
specified inference delay, and verifies the proposal against the pose at
delivery. A directive change or a playback cut that invalidates an observed
preview supersedes the pending proposal. The default reward uses the original
trajectory metric.

Event receipts include measured gesture completions and visible onset relative
to the audible word end. The task, timing, style, and rejection components sum
to the scalar reward. A single correct gesture earns full timing credit for
onset within 600 ms, then progressively less through 1.2 s. The style term
compares the successful motion with its matched personality and affect
demonstration. It measures head speed and its variability, height in
millimeters, optical gaze elevation, the timing difference between the two
antennae and the timing of the torso turn relative to the head.

The final receipt records visited headings, dwell time, head height and gaze
variation, and the response to the first and repeated sounds. The speech
scorecard includes measured and reference episode statistics even when a
gesture fails. An interruption trial
requires movement before the hold can earn credit. Two acoustic decoders and
the PCM envelope supply word-end labels offline. Uncertain boundaries support
semantic evaluation only.

The recording commands run with the app environment and project credentials.
Each Gemini session covers a single split and topic. WAVs, provider transcripts,
derived labels and checkpoints belong in the experiment directory. The cutoff
variants retain the queued samples visible before barge-in and replay only the
actually audible prefix into the room echo.

```sh
python -m body_gym.speech_bank recordings
python -m body_gym.review_speech recordings
python -m body_gym.speech_alignment voices --recordings recordings
python -m body_gym.audit_speech voices
python -m body_gym.build_speech bakes voices candidates corpus --source base --original "$ORIGINAL_BASE"
python -m body_gym.build_speech bakes voices candidates personas --source personas --original "$ORIGINAL_PERSONAS"
python -m body_gym.build_speech bakes voices candidates live --source live
```

Extract features for each source with the same pinned backbone and adapter.
Use the full 24-family legacy release. The room, own PCM, measured pose,
prompt and optional HUD enter the policy. The evaluator owns class, source
timing and the reference trajectory.

```sh
for source in corpus personas; do
    python -m body_gym.speech_sft "features-$source" --checkpoint "$PRIOR" extract "$source" bakes --per-episode 4
done
python -m body_gym.speech_sft features-live --checkpoint "$PRIOR" extract live bakes --per-episode 8
python -m body_gym.speech_sft features-legacy --checkpoint "$PRIOR" extract "$LEGACY" bakes --legacy
python -m body_gym.speech_sft features --checkpoint "$PRIOR" fit sft features-corpus features-personas features-live features-legacy
python -m body_gym.mac_speech_probe sft "$MAC_INPUTS" mac.json --hud bakes
for seed in 731 937; do
    python -m body_gym.speech_ppo sft features/train.pt features-legacy/train.pt bakes voices "ppo-$seed" \
        --corpus live live corpus personas --seed "$seed" --latency "$MAC_MEDIAN_SECONDS" \
        --lanes 32 --supervised-baseline sft-joint
done
python -m body_gym.speech_eval live bakes voices validation --mode model --checkpoint "$CANDIDATE" --latency "$MAC_MEDIAN_SECONDS" --hud --traces
python -m body_gym.evaluate_curriculum "$LEGACY" bakes motor.json --checkpoint "$CANDIDATE" --split validation --repeats 0 --skip-labeled
python -m body_gym.speech_scorecard validation/scorecard.json motor.json live scorecard.json
```

Run supervised-only and PPO candidates on validation first. Freeze the selected
checkpoint before using `--split test`. The test thresholds are at least 12 of
16 timely gestures for **each** of agreement, disagreement and uncertainty,
at most 5% false gestures on the negative and role controls, and at least 29
of 32 mid-motion holds. The motor regression thresholds are all six tilts and
at least 22 of 90 gesture trajectories. The two timing estimates in the
combined scorecard assume the controller recognizes a cue as soon as its
complete word reaches the playback preview. The second also includes the
demonstrated travel time to the first visible displacement.

The combined scorecard also reports correct gesture shape at any time,
post-cue deadlines of 600, 800, 1,000 and 1,200 ms, onset during Loopy's own
playback and onset by 300 ms after the clip ends. These accompaniment measures
allow a longer spoken phrase or a slower personality to be inspected alongside
the original 600 ms responsiveness criterion.

The larger native-audio candidate starts
with `--model google/gemma-4-12B-it` and its own feature directory. The
26B-A4B candidate uses a separate frozen Whisper encoder for each audio role
with shared weights and four ordered time pools per role. Its dense BF16 base
requires more memory than the 36 GiB simulator Mac.

For a 26B-A4B Mac trial, run `python -m body_gym.packed_experts packed-26b`
on the training host and copy that directory plus the trained adapter to the
Mac. Set `LOOPY_GYM_PACKED_BASE` to the packed directory. The exporter stores
the routed expert matrices at four bits per weight with a scale per 32 values.
Dense and vision layers retain BF16 weights. Compare the packed checkpoint's
validation scorecard with the original before using its Mac timings.

The [speech-timed controller experiment](../measurements/body-gym-speech-rl-2026-11-23.md)
records corpus counts, measured Mac latency, closed-loop outcomes and the
effect of widening the speech accompaniment window.
