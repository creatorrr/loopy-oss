# E4B and student-state corrections

The E4B pilot keeps the 16 kHz mono speech stream and supplies four additional numbers to the action readout. They represent whether a recent direction reading exists, whether speech was detected, the lateral component (positive toward Loopy's left), and the receipt age divided by 0.4 seconds. A centered voice has valid=1, speech=1 and lateral=0. Fresh silence has valid=1 and speech=0. A missing, future-dated or expired reading yields four zeros. The REST API supplies an angle and a speech bit. It does not timestamp the underlying USB acquisition. Live age therefore starts at receipt. A normal laptop microphone provides no Reachy array reading.

Google specifies a single 16 kHz waveform for each Gemma audio input. The stock Reachy Mini board has four microphones arranged in a line. Its SDK angle ranges from zero on the left to π on the right. π/2 can mean ahead or behind. Loopy encodes the observable lateral component as cos(SDK angle). For example, 30° left of straight ahead and 30° left of straight behind produce the same ideal reading at one head pose. A small measured head turn can distinguish those candidates across time if the source stays put. The table-top simulator calculates the projection of a fixed source onto the moving head's lateral axis and adds angle noise, quantization and dropouts. It synthesizes folded direction metadata and mono audio; it does not simulate four synchronized pressure waveforms. [Google audio preprocessing](https://gemma.ai/get-started/capabilities/audio/#audio-encoding) · [Reachy array and firmware](https://huggingface.co/docs/reachy_mini/en/platforms/reachy_mini/media_advanced_controls) · [SDK angle convention](https://github.com/pollen-robotics/reachy_mini/blob/v1.11.0/src/reachy_mini/media/audio_doa.py)

## Correction dataset

The diverse E2B baseline drove 80 training, 20 validation and 20 test episodes on fresh seeds and the existing room splits. Each group contains six mirrored head shakes at three speeds and four spatial listening trials. The latter share the same scene, speech waveform, instruction and initial head pose. Only the source side and front/back placement vary. The spatial task asks the robot to indicate the speaking side with an antenna and relax both antennas in silence.

The collector stores the student's executed action and resulting measured state separately from the teacher's proposal and its admitted action at that same pre-action state. The shake teacher checks the student's measured yaw, pending waypoint and time remaining before choosing to continue or recover the upcoming leg. The spatial teacher uses the available voice and lateral readings. Hidden source coordinates stay out of the policy observation. Every correction has lossless camera exposures and the mono audio needed to reconstruct the model input. The separate test pass runs the corrected teacher, the original E2B and E4B with and without direction through their own trajectories.

## E4B pilot

The model ID is `google/gemma-4-E4B-it`, pinned at `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`. The fit caches E4B's frozen multimodal and text features, then learns the continuous waypoint head and a residual head conditioned on directive, affect, measured state, pending plan and array cue. About one quarter of the sampled observations include the optional HUD. The two heads use a learning rate of 0.0005 with batch size 64. Model selection uses validation loss over 30 epochs. The earlier E2B baseline used a larger sample and trained attention LoRA as well. A direct comparison measures the two fitted controllers and their training recipes together.

From the H100 research environment with the prior corpus extracted and the E2B baseline at `$OLD`, use a fresh work directory. `$EPISODES` contains the original diverse corpus and its design.json. `$BAKES` contains the six room bakes.

```sh
hf download google/gemma-4-E4B-it --revision 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c
python -m body_gym.spatial_corrections "$EPISODES" "$BAKES" "$OLD" "$WORK/corrections"
python -m body_gym.audit_spatial "$WORK/corrections" "$WORK/correction-audit.json" --replay "$BAKES" "$EPISODES"
python -m body_gym.train_spatial cache general "$EPISODES" "$BAKES" "$WORK/features"
python -m body_gym.train_spatial cache corrections "$WORK/corrections" "$BAKES" "$WORK/features"
python -m body_gym.train_spatial fit "$WORK/features" "$WORK/e4b"
python -m body_gym.spatial_corrections "$EPISODES" "$BAKES" "$WORK/e4b" "$WORK/with-cue" --splits test --metrics-only
python -m body_gym.spatial_corrections "$EPISODES" "$BAKES" "$WORK/e4b" "$WORK/masked" --splits test --metrics-only --mask-direction
python -m body_gym.spatial_corrections "$EPISODES" "$BAKES" "$OLD" "$WORK/teacher" --splits test --metrics-only --teacher
python -m body_gym.assess_spatial "$EPISODES" "$BAKES" "$WORK/behavior.json" "$WORK/corrections" "$WORK/with-cue" "$WORK/masked" "$WORK/teacher"
python -m body_gym.evaluate_curriculum "$EPISODES" "$BAKES" "$WORK/e4b-library.json" --checkpoint "$WORK/e4b" --repeats 0 --skip-labeled --batch 10
```

For the full attention-LoRA curriculum trainer, select `--model google/gemma-4-E4B-it` on a fresh run. The simulator selects the backbone from the checkpoint's pinned identity; older checkpoints load as E2B. On a new Mac, `scripts/loopy-sim setup-body-policy e4b` caches the larger backbone.
