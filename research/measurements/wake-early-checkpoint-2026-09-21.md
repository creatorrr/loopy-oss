# Early wake checkpoint trial — 2026-09-21

User requested downloading and trying an early checkpoint, then explicitly agreed
and participated through the computer microphone. No robot or paid voice session
was started. Audio was processed in memory; only scores/levels were retained.
Other agents' behavior/motion work was left untouched.

## Artifact and offline evidence

Downloaded the immutable 97,000-step training checkpoint, verified SHA256
`a0b12d8109c1374de5f66963a7296b8e65baf9ddba7dbad29070a28b5234afb3`.
Exported its most recent **validated 95,000-step snapshot**, whose stored metrics
belong to those exact weights. Did not attach 95,000-step metrics to 97,000-step
weights. Early ONNX SHA256:
`9adef1e65588aaf05a31b40de564d37775be72121038c0ddb7bcfeb6bc1c2b34`.
Torch/ONNX maximum absolute score difference was 6.985e-8 on the bounded random
feature probe. Production detector versus upstream full-window parity passed.

At fixed threshold0.5, stored synthetic validation recall was0.5791 and
FPPH0.2318. Those are model-selection metrics, not household acceptance.

Downloaded20positive_test and20negative_test originals with source-hash checks.
The raw short clips all lack the2s warmup needed by the actual production adapter;
these were correctly reported as no scored window, not40classification misses.
A separate explicitly generated-silence lead/tail diagnostic yielded20/20 target
clips and5/20 adversarial negatives with any threshold crossing. It is not a
continuous-room FPPH measurement. The false-trigger texts were:

- hey loo cuppy
- hey loo npr's
- hey loo rippy
- hey looney
- hey lubricated pee

Cached synthesis QC hashes matched each replay WAV. All first crossings occurred
0.64–0.80s after clip start, before the utterance ended. Three ceased crossing once
the whole utterance was present. Training uses a single prepared waveform window
per augmentation (positive end-aligned, negative center-padded/cropped), whereas
production scores successive causal windows. Future data/evaluation work should
include confusing partial prefixes and multiple causal windows per negative;
threshold tuning alone cannot separate overlapping target/confuser scores.

## Attended microphone repeat

The first test was **inconclusive**: the user said they missed the test window.
Do not use its one trigger to calculate human recall.

On the repeat the instructed sequence was three Hey Loopy attempts, then Loopy,
Hey Lucy, Hey Ruby, and one final Hey Loopy, with four-second pauses. User replied
“done.” Six triggers occurred at1.04,4.97,9.62,18.32,22.24,26.48seconds. Based on
order/timing, these correspond to all four targets, false triggers on Hey Lucy
and Hey Ruby, and rejection of bare Loopy. This mapping is an inference from the
scripted sequence; there was no transcription or retained audio to independently
label it. Input reached clipping in the earlier unattended capture; no gain or
microphone settings were changed. The repeat used Pulse RDPSource,16kHz mono,
actual LivekitDetector in evaluation mode and threshold0.5. Microphone cleanup
ran when the user finished; no wake model was installed or armed in the app.

## Full run finished during the trial

All120,000training steps, export and evaluation completed. Candidate collection
verified15files (586,268bytes); local output is
`/tmp/reachy-wake-fanout/candidate`. The shared ledger was reconciled terminally
without refunding reserved failed/unused attempts. At0.5 the final model reports
recall0.6181/FPPH0.2318; its upstream selected0.02 point reports
recall0.9614/FPPH64.6059. Neither point meets this project's joint acceptance
criteria. Do not describe training completion as an accepted wake model.

## Completed-model comparison and follow-up

Fresh Modal status readback after the microphone repeat confirms every pipeline
job complete, including all32shards and train/export/evaluate. No new training
or paid inference job was launched. Completed ONNX SHA256:
`9213a9d469e6bb67d65e47e38e2630ffce321a7e0258405465751db789b31be6`.
Production/upstream parity passed on the same synthetic speech fixture. The
completed export again has20/20positive clips crossing0.5 but now6/20negative
clips crossing. Both models' raw short inputs have no scored window before the
real2second warmup, reported separately.

Exploratory thresholds on these same20positive/20negative generated-silence
fixtures (counts of clips with any crossing, not event recall or FPPH):

| Threshold | Early target / confuser hits | Completed target / confuser hits |
| --- | --- | --- |
|0.5|20 /5|20 /6|
|0.6|20 /3|20 /5|
|0.7|13 /3|16 /3|
|0.8|8 /2|9 /2|
|0.85|5 /0|7 /1|
|0.9|3 /0|3 /0|

These examples have now informed diagnosis and must never be relabeled as an
independent final test. This small study suggests threshold adjustment alone
is insufficient. It does not establish which checkpoint is better overall.

Next training experiment should compare the existing prepared-window baseline
against features from exact causal2second windows at80ms hops, including
confusing prefixes from **training-source** negatives. Do not copy the inspected
validation sources into training. Include complete positives and varied endpoint
offsets; audit synthetic pronunciations and negative phrases for accidental true
targets. Mine new negatives from the training split and evaluate on a frozen,
source-disjoint streaming validation set before spending another full training
budget. Keep upstream fixed-window metrics as a separate diagnostic. A future
room test needs saved audio and actual event annotations, followed by fresh
held-out sessions after any threshold/model tuning.

The user explicitly requested retaining future deliberate test recordings.
`tools/diagnostics/loopy_wake_mic_trial.py` now saves a bounded local PCM16/16kHz WAV and
sample-aligned scores under ignored `wake/local/`. SIGINT/SIGTERM finalizes
partial recordings; EOF/stall/scoring failure retains evidence marked failed.
No new microphone capture was started while the user stepped away. Previous
microphone audio cannot be recovered. Synthetic recorder tests cover exact PCM,
partial stops, recorder cleanup, source failure, scoring failure and sample cap.
Validation:45tests passed across `test_wake_mic_trial.py`,
`test_wake_evaluation.py` and `test_wake_dataset.py`; changed Python passed Ruff.

## Reproduction artifacts

Early weights, manifest, export/download provenance, replay and microphone score
logs are under `/tmp/reachy-wake-fanout/early-checkpoint-01/`. That directory also
contains download.py, export.py and mic_test.py; the latter is a bounded local
diagnostic, not the runtime wake service. Replay helper:
`/tmp/reachy-wake-fanout/early-replay.py`. Full candidate downloader is the tracked
`scripts/loopy_wake_fanout_collect.py`. The adjacent JSON records measured results.

A preserved local copy of both artifact directories and replay helper/tests is
now under `wake/local/checkpoints/2026-09-21-first-full-run/` (165files,
17,577,609bytes plus archive inventory). `archive.json` hashes each copied file;
it contains synthetic audio and human score logs, **no human audio**. Original
reports retain their original `/tmp` provenance paths. These ignored local
artifacts are deliberately excluded from git; sanitized evidence and the new
recorder are versioned. Nothing was uploaded or activated.

Normal operation still uses manual wake. Further household calibration and
streaming hard-negative training/evaluation remain necessary.
