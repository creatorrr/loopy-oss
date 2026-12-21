# Attended laptop microphone trials — 2026-09-21

The frozen candidate detects the four planned quiet target attempts, but fails
the similar-phrase check: **Hey Ruby** and **Hey look here** trigger false wakes.
Keep it evaluation-only. This is laptop evidence, not robot acceptance.

Model SHA256: `e7aa731010890cce93b151e5ab4e6a4d2db3b83fdb24c738a204d4446d72fdf4`.
Threshold remained `0.9253780245780945`. No threshold or weights changed.
The temporary training interpreter was gone; recreated exact manifest versions
in ignored `wake/local/.venv-inference/`: LiveKit Wakeword 0.2.1, ONNX Runtime
1.30.0, NumPy 2.5.3. Production detector verified frontend identity before capture.

User confirmed readiness before each bounded Pulse `RDPSource` recording.
All WAVs, score timelines, analyses and production reset/rearm replays are saved
under `wake/local/attended-candidate-trial-20260921-01` through `-04`. No recordings
were uploaded. No robot or cloud conversation session was started.

| Round | Condition and script | Continuous / reset-replay triggers | Interpretation |
|---|---|---|---|
| 01, 60 seconds | Nine-line mixed script; user confirmed order and later reported substantial background noise | 1 / 1 | Phrase timing unannotated; retain as noisy evidence, no final per-phrase recall |
| 02, 60 seconds | Quiet repeat; user repeated/skipped lines and could not recall order | 5 / 4 | Unlabeled; do not infer accuracy from printed script. Trigger at 36.56 s falls inside reset/rearm interval following 33.60 s |
| 03, 30 seconds | Four planned normal-voice Hey Loopy attempts with five-second gaps | 4 / 4 | Four separate activity regions, each with a detection: 8.40, 15.20, 22.72, 29.76 s |
| 04, 40 seconds | Loopy, Hey Lucy, Hey Ruby, Hey look here; user confirmed each once in order | 2 / 2 | False wakes on the third and fourth phrases |

Round 04 alignment uses the confirmed sequence and separated microphone activity
regions, not ASR. Approximate activity intervals use 20 ms RMS windows and merge
gaps up to 500 ms. They are not exact word boundaries or phrase-end latency labels.

| Phrase | Approximate activity seconds | Peak score through 0.8 s afterward | Production trigger |
|---|---|---|---|
| Loopy | 10.08–10.74 | 0.00974 | None |
| Hey Lucy | 16.72–17.52 | 0.02683 | None |
| Hey Ruby | 22.52–23.14 | 0.98933 | 23.20 s |
| Hey look here | 28.40–29.28 | 0.97837 | 29.04 s |

These scores are classifier outputs, not calibrated probabilities. No amplitude
clipping was found. The two false wakes are reproducible with production reset
behavior. Four deliberately difficult negatives cannot establish household FPPH;
four planned positives cannot establish general recall. A noise-only explanation
is insufficient because these confusions also occurred during the quiet trial.

Next: retain these real recordings for local evaluation; strengthen synthetic
hard-negative coverage for Ruby/look variants without uploading or cloning the
user's voice. Any use of these results for model or threshold tuning opens this
session for development; use a fresh attended session for subsequent acceptance.
Do not silently tighten the threshold and report this same session as heldout.

Testing procedure lesson: show the script, obtain explicit readiness, start the
recorder, then announce Recording now after its startup event. Separate target
and confuser rounds; use at least 40 seconds for four attempts to allow time to
read instructions. Confirm deviations before assigning labels. Save every WAV,
including incomplete or ambiguous trials. Never start another capture without
the user's requested confirmation.
