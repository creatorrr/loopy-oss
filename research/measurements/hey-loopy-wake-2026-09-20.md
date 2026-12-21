# Hey Loopy: offline implementation and local training

Implementation lives on `codex/hey-loopy-wake`, based on integrated main
`b427d6085e51ebd33db3c9dc93fe9bc7a536ebba`. Worktree:
`/tmp/reachy-wake-20260920`. No robot connection, microphone recording, cloud
provider session, torque change or deployment was made during this work.

Final source validation: **571 passed, 1 skipped**, 14 existing deprecation
warnings, 17.05 seconds. The skip is an optional untracked prompt-lab fixture.
Changed Python files pass Ruff and whitespace checks; the skill validator,
actual-model helper and synthetic runtime rehearsal pass. Exact source hashes,
stage timings and original/fixed parity results are preserved in the
[measurement JSON](hey-loopy-wake-2026-09-20.json). These are offline checks.

## Runtime and evaluation findings

The SDK microphone now fans out native audio to a canonical 16 kHz, mono PCM16
stream, with immutable 20 ms frames and receipt-derived timing. The legacy
24 kHz GPT path remains separate. One producer feeds the host/wake service;
the change adds no reader or motor writer.

A real-class synthetic replay exposed an integration bug: a 200 ms SDK packet
produces ten synchronous frames, overflowing the old eight-frame wake queue.
Repeated packets continually reset the detector before it can warm up. The
default is now 32 frames with a separate 640 ms audio budget. Regression tests
process four seconds in 200 ms packets without overruns and establish detector
readiness at two seconds; genuine overload still invalidates its context.

Upstream LiveKit 0.2.1's `threshold/recall/fpph` refer to fixed 0.5, whereas
`optimal_threshold/optimal_recall/optimal_fpph` form the selected triple. Mixing
them gives a false quality claim. Candidate preparation binds the entire triple,
classifier/frontend hashes, inference versions, provider and thread settings.

The event evaluator consumes real contiguous PCM, never padding cold startup to
hide it. Negative exposure excludes actual warmup/debounce intervals. Original
source audits, disjoint source intervals/sessions/content, per-speaker/condition
reports and frozen calibration prevent repeated clips or synthetic validation
from becoming an apparent household acceptance test. Promotion still leaves
physical acceptance false.

The previous cached short-window mel implementation was not equivalent to
upstream inference. The bundled ONNX frontend clips its dynamic range relative
to the maximum over the **whole input window**. An eight-second noise fixture
hid this (75 matching scores), whereas augmented speech produced a maximum
score error of 0.0003248453 across 125 comparisons. At the worst hop, mel values
differed by 3.96 normalized units and embedding values by 5.17.

Production now scores the full causal 32,000-sample window every 1,280 samples
through the pinned model, with one ORT thread. Calibration identity includes
`full_window_predict_v1`, window and hop sizes. There is no future-context
alignment trick or reused context-dependent embedding. Corrected actual-model
parity is exact: **76 noise and 126 speech windows, maximum error zero**.
Concurrent laptop checks measured p95 scoring around 17.1/16.9 ms, below the
80 ms hop budget. These replace the old cache's faster but invalid measurements;
CM4 timing remains unknown. The skill and runnable example were corrected too.

Final room acceptance uses robot-microphone positive recall and latency only;
many synthetic successes cannot dilute missed human events. Calibration and
test must use the same complete inference identity, and promotion verifies both.

## Local environment and reproducibility

The application environment was not changed. Training uses
`/tmp/reachy-wake-training/.venv`: Python 3.12.3, LiveKit 0.2.1,
torch/torchaudio 2.11.0+rocm7.13.0, ORT 1.30.0, NumPy 2.5.3.
The exact package snapshot is training-amd-gfx1151.lock.txt (retired; in git history at 139f75a).
AMD wheels came from the [official gfx1151 index](https://repo.amd.com/rocm/whl/gfx1151/).
The existing WSL driver bridge was reused read-only; espeak packages were unpacked
locally, without system installation. The setup-only `env.sh` contains no
credentials. The credential `.env` was not inspected.

Public setup assets total roughly 18 GB: Piper LibriTTS checkpoint plus 904-speaker
configuration, ACAV training features, validation features, 774 MUSAN WAVs and
270 room responses. Their exact hashes are in the local run's setup report.
The ACAV array is `(5625000, 16, 96)` float16; the validation array is
`(481345, 96)` float32, with its non-divisible remainder explicitly recorded.

An initial upstream setup hung on its unbounded checkpoint-configuration fetch.
Only that owned child was stopped. The wrapper now applies bootstrap network
deadlines and verifies every required asset because upstream catches download
failures. The failed `pilot-01` is preserved; no successful stage was invented.

The training script freezes configuration, seed, code digest and environment
reports. It hashes assets/outputs at each stage, refuses count-based reuse and
keeps failed-stage evidence. Synthetic validation uses a different Piper speaker
pair index range, but individual component speakers overlap: it is development
data, not a speaker-disjoint or human test. Exact and phonetic occurrences of
the target are excluded from negative labels after Piper normalization too.

## Measured local performance

| Probe | Result | Limit |
|---|---:|---|
| Piper, 20 clips, CPU | 8.32 s | Separate preflight; pronunciation not listened to |
| Piper, 20 clips, warmed GPU | 74.77 s | Kernel setup dominates this small synthesis workload |
| Piper, 20 clips, cold GPU | 145.78 s | Not steady-state training throughput |
| Classifier, GPU, 1,000 steps | 10.07 s | Fixed synthetic feature batch; no dataset loading/validation |
| Classifier GPU step p95 | 11.96 ms | Full batch 1,174, 18,721-parameter small conv-attention model |
| Piper CPU, full batch 50, 150 positives | 41.14 s | Includes model loading/phonemization |
| Piper CPU, full batch 50, 150 negatives | 48.92 s | Uses the pilot's filtered negative catalog |

CPU is selected for Piper. The GPU classifier-only extrapolation is about
20.1 minutes for the actual three-phase 120,000 steps; this is not an end-to-end
training estimate. The standalone benchmark and JSON remain at
`/tmp/reachy-wake-training/classifier-benchmark/`. Training feature extraction
uses one ORT thread per session, matching inference's resource policy.

The 300-clip full-batch generation probe passed count, format and non-silence
checks. Maximum positive/negative durations were 1.625/1.685 seconds. It sampled
all three length scales but only the first 150 speaker-pair positions and first
interpolation weight. Its 60,000-speech-clip extrapolation is about five hours;
a +/-30% sensitivity band is 3.5–6.5 hours, not a statistical confidence interval.
Adding augmentation, extraction, classifier training and verification gives a
planning estimate of roughly six to eight hours. Later voices/phrases, thermal
behavior and I/O can change it. No paid compute or TTS is used.

## Pilot result

`/tmp/reachy-wake-training/runs/pilot-02` completed all seven stages on CPU:

| Stage | Seconds |
|---|---:|
| Verify/setup cached assets | 13.93 |
| Pronunciation, 20 clips | 19.93 |
| Generate 320 speech + 40 background clips | 409.26 |
| Augmentation and feature extraction | 21.61 |
| Train, 200 + 20 + 20 steps | 25.83 |
| ONNX export | 14.19 |
| Synthetic evaluation | 22.51 |

Classifier SHA256:
`c7bfcc7d56a6b238b218b18df918c038e031d9b5ad51b5cbdd53a14104433569`.
At fixed 0.5 it detects no validation positives. Upstream's selected threshold
0.07 obtains recall 1.0 with feature-based FPPH 1795.52. **The pilot fails quality
minimums and is blocked from runtime use.** It proves the pipeline executes,
not that the wake word is ready. Its 32 synthetic positive validation clips
and upstream feature-derived hours are not household event evidence.

Final source validation and full-run status are recorded in the accompanying
JSON and handoff. Parity fixtures contain public/synthetic data; concatenating
them is acceptable for a numerical diagnostic, not independent negative hours.

## Outstanding acceptance

No one has listened to the pronunciation samples. Human calibration/test WAVs
and audited independent negative recordings do not exist yet. The script-generated
collection plan requests 60 calibration and 120 fresh test utterances; final
acceptance also needs at least 12 scored negative hours, real robot recall at
least 90%, p95 successful steady-state latency at most 500 ms, empirical false
wakes at most 0.1/h and a one-sided 95% upper bound at most 0.5/h.

Own-speaker suppression, natural wake-plus-command delivery, attended app
wake/sleep and CM4 performance remain separate physical checks. Manual wake
remains available. All generated assets are local and ignored; `/tmp` is
temporary storage and must be preserved deliberately before cleanup/reboot.
