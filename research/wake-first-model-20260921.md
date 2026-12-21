# First usable wake model — 2026-09-21

> The training scripts named below were retired on 2026-10-11; they are in git history at 139f75a.

User objective: get a good first Hey Loopy model trained and ready; be aggressive.
The user raised the **aggregate ceiling to $800**, not $800 per phase. No robot
or microphone session is authorized while the user is away. Never upload human
recordings. Stock synthetic OpenRouter requests and Modal training are authorized.

## Evidence driving this iteration

- Audit (retired; in git history at 139f75a): original25k negative originals spread
  over7,462 phrases; the2k ablation contained no bare Loopy and only one Lucy and
  one Ruby. Add an explicit hard-negative sampling class.
- [Calibration](wake-calibration-20260921.md): causal recipe C has useful
  discrimination despite shifted scores. Frozen development threshold
  `0.3019542396068573` gives37/42 target clips and1/70 confusers on the old112
  stock clips. Independent B at`0.5839304029941559` gives32/42 and0/70.
  These are development results, not heldout or room accuracy.
- Upstream checkpoint averaging can fall back to highest recall regardless of
  false positives. The new fitter selects a single checkpoint and threshold on
  complete streaming development windows, with at most2% confuser clip crossings.
  Its criterion does not imply household FPPH acceptance.
- Max-normalized room impulse responses can overload the waveform. The new
  stock feature recipe applies global postmix headroom and level variation before
  PCM16 conversion, records the prior overload, and preserves whole positives.

## Immutable data and split

`wake/local/stock-corpus-20260921-v1/manifest.json`:7,808 successful synthetic
stock requests, no HTTP retries.35 fresh MiniMax voices train,4 MiniMax voices
development,22 Kokoro voices blind; no training on the old14 diagnostic voices.
The frozen request plan predates synthesis and model scoring. Originals, MP3s,
requests, hashes and generation IDs persist under ignored`wake/local/`.

The first new feature corpus selects3,830 train originals.560 target+command
clips require alignment and90 whole positives exceed1.8s; both are excluded,
never truncated into incorrect targets. Eight augmentations produce30,640
classifier windows, separated into positives, confusers and broad negatives.
ASR QC runs locally against pinned Whisper weights and preserves uncertain
pronunciations for review. ASR consistency is not phonetic ground truth.

Kokoro blind scores must remain unopened until final weights/threshold freeze.
Development includes only already-seen diagnostic data and newly withheld
MiniMax voices. Public speech negatives are a separate evaluation domain.

## Training and recovery

`scripts/loopy_wake_fit.py`: medium convolution/attention head, hard focal labels,
no cross-class mixup or label smoothing. Individual improvement weights persist;
every1000steps checkpoints include model, optimizer, sampling positions, RNG,
selection history and bound source/input identity. A real Torch interruption
test confirmed bit-exact resumed selected weights; real ONNX export smoke passed.

First matrix uses existing causal/independent feature arrays to isolate the loss
and classifier change while new data is prepared: causal negative weights10,
100,300, plus independent100. Four RTX-PRO-6000 workers,30k steps each,
90min hard child deadline, conservative total reservation$30.56. The800-example
batch has128 positives,128 explicit hard negatives,512 ACAV speech and32 noise.
This old small subset remains weak on the named confusers; the next fit adds
the new dedicated stock pool and fresh development voices.

Frozen spec:
`wake/local/classifier-scale-matrix-20260921-v2/spec.json`, canonical SHA
`718185501e61e54b2d80e035b4206fd256da246a8fe43854a10cc749ccdbbad0`.
`launch.json` in the same folder is authoritative for paid call handles.
Source/original/baseline Volumes are read-only; output is
`loopy-wake-scale-20260921`. No automatic rerun of an uncertain call.

The aggregate ledger preserves all earlier reservations and completed/failure
history. New reservations include retry envelopes up front; completion never
implies a refund or a billing measurement. Monitor actual Modal/OpenRouter
billing separately. Do not reset the ledger.

## Readiness boundary

A useful offline candidate needs strong target/confuser separation on frozen
unseen voices, usable sensitivity under room/noise augmentation, and false-alarm
evidence on continuous real public speech. Export/hash/frontend parity must pass.
Synthetic rates, public-speech rates and actual household FPPH remain separate.
The production manifest's acceptance gate is unchanged; attended real-mic and
on-bot validation are still required before claiming physical acceptance.


## Verified so far

- Main-environment wake suite:542 passed,3 optional real-fixture/dependency tests
  skipped. Real training environment additionally ran the fitter's4 tests,
  including exact interrupted/resumed weights. Focused feature-filter tests4 pass.
- Completed30,640 fresh augmentation windows:8,240positive,13,440confuser,
  8,960broad negative.3,688 windows would have exceeded valid PCM range before
  the new headroom step; maximum final peak0.948622. No originals were changed.
- Standalone ASR screen finished:829/1,120 train target originals are strictly
  eligible; spelling uncertainty, confidence and whole-window geometry exclusions
  overlap. Unknowns are preserved, not relabeled as negatives.
- First completed capacity/loss arms on the OLD112development set:
  causal100 gets36/42 targets and1/70confusers at0.980704665184021;
  independent100 gets34/42 and1/70 at0.9714552760124207. This has not improved
  over small causal37/42+1/70 and does not settle new-data training.
- Actual cloud app:`ap-X7GN5GC2cOARaUNEKdQGKw`, job
  `e4cb38635abf496e88693bbcf0237c99`; other arms still running at this note.
- A malformed read of the uncommitted progress marker was an observation failure,
  not a stopped job. Committed`checkpoints/latest.json` confirmed real progress.
  Next fitter snapshot writes progress before its checkpoint commit.
- The sandbox stalled executor-based offline tests. Stopped only that owned
  pytest PID and reran on the normal host; no training/QC job was interrupted.


## Screened-data run

The first four-arm matrix completed with verified artifacts. On combined
old+fresh development (234targets/390negatives), causal100 selected204targets
and6negatives; independent100 also204targets with7negatives. These motivated
new data, not a claim that model size alone solved the problem.

The screened feature view is frozen at
`wake/local/stock-features-screened-20260921-v1/complete.json`, identity
`d8391b66808a82f25f71fadd72b61472ad12c163a6e702e86fcf6d1d4e901514`:
829positive originals/6632windows,1501confusers/12008windows and1120broad
synthetic negatives/8960windows. Unknown pronunciations are excluded and saved;
no aliases were expanded after seeing scores. All35training voices survive.

Next three-arm spec:
`wake/local/classifier-stock-matrix-20260921-v1/spec.json`, canonical SHA
`f386f18835e7b145cc20347be88329d69225a58860b7a8d41d0d6193a252c91e`.
Causal10,causal100,independent100,30ksteps, RTX-PRO-6000, $22.92reserved.
App`ap-0KR2VEXmf657yB3DGaNBcC`, job`fa4e9b6a542d42f1929f1b31743c3205`.
Positive batches combine old Piper with new MiniMax; dedicated confusers do not
compete with broad negatives for the same sampling slot. Combined rows receive
one deterministic shuffle before sampling.

Early development checkpoints reached230–233/234target clips with3–7/390
negative clips. Final weights and operating point are not yet selected. Before
opening blind results, final calibration will consider development confuser
budgets0/0.5/1/2%, prefer the lowest false-trigger count retaining at least95%
target recall, and then prefer higher recall. This final sensitivity choice is
separate from the2% checkpoint search, and must be frozen with exact model SHA.

Reviewer findings after the frozen run: normalize temporary runtime paths out
of resume identity; bind dataset insertion order and cache metadata; save valid
training progress even when a checkpoint has no admissible threshold. The next
fitter version includes these repairs. Five real-Torch fitter tests pass,
including exact recovery under changed temporary paths and rejection of changed
class order. Running experiments keep their frozen source snapshots.


## Final frozen first candidate

All three screened-data runs completed30ksteps, exported and were hash-verified.
The selected model is independent100, SHA
`e7aa731010890cce93b151e5ab4e6a4d2db3b83fdb24c738a204d4446d72fdf4`.
The final development threshold0.9253780245780945 retains231/234targets and
0/390negatives. The selection file and all three test manifests were frozen
before test scores were opened; no threshold was subsequently changed.

Heldout22Kokoro voices:1006/1056targets (95.265%) and12/1760negative clips
(0.682%). All2816planned clips remained in the denominator. Misses concentrate
in six voices;12negative errors include Lucy/Ruby, look/looping and spooky.
The error list is saved for diagnosis; any tuning against it opens this test set.

Public evaluation:zero events in2620disjoint LibriSpeech test-clean utterances,
5.40347hours gross original audio plus2583seconds declared join silence.
Eligible original-audio exposure is5.38331hours; its one-sided95% Poisson upper
bound is0.5565events/hour. Including spacers,6.10078eligible hours gives0.4910/hour.
These are public read-speech proxies, never household FPPH certification.

The packaged production detector matched cached scores bit-for-bit over2806
windows from64frozen blind clips. The older development cache used ORT1.27/
NumPy2.2; strict parity correctly refused it against the packaged ORT1.30/
NumPy2.5 environment. Final parity used the matching blind-cache environment;
no identity check was bypassed. Its helper now performs comparison only and
never recalibrates thresholds. The bundle records the exact interpreter and
frontend identities needed to reproduce inference.

Bundle:`wake/local/hey-loopy-first-candidate-20260921/`.
Seehandoff (retired; in git history at 139f75a) and
[committed metrics](measurements/wake-first-candidate-2026-09-21.json).
All paid training calls are terminal; retained budget reservations total$307.43
under the$800aggregate ceiling. Actual invoice reconciliation remains separate.
No microphone, robot, torque or cloud conversation was started.
