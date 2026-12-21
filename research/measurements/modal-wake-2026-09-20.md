# Modal wake-word migration — 2026-09-20

Authorization: $30 experiments/evaluation, then up to $500 full training.
Workspace `creatorrr`; Volume `loopy-wake-20260920`. Robot remains stood down.
All uploaded audio is audited synthetic Piper output. No human recordings,
credential files, or complete checkout directory were uploaded.

## Salvage and memory

Local failed run: `/tmp/reachy-wake-training/runs/full-01`. Preserve it unchanged.
25,000 exact positive IDs exist; 24,732 pass technical WAV screening. Of 268
rejections, 267 last 1.805–2.705 s and one (`clip_018096.wav`) lasts 76.745 s.
Positive limit is 1.8 s; never cut the spoken phrase to fit it.

Audited tar: `/tmp/reachy-wake-modal/import-positive-full-01.tar`, 811,694,080
bytes, SHA256 `31be3bc1d72846b8cb79e0b29c3bccd788d75c5c21048204e9730cbeec808646`.
Manifest and summary are adjacent. This proves file identity/technical QC, not
pronunciation or generator authenticity beyond the preserved run declaration.

The guarded generator checks predicted durations before constructing expanded
alignment/latent/decoder tensors. It rejects nonfinite/long outputs and makes
bounded recorded retries with the same text. Boundary silence may be removed;
interior pauses and phrase audio are not cut. Rejection-driven speaker/settings
resampling is a recorded distribution bias.

Real local CPU smoke: 8/8 clips, 4.398 s, no retry, about 1.19 GiB peak RSS.
Saved at `/tmp/reachy-wake-training/guarded-cpu-probe-02/`. This small smoke did
not itself prove large-batch memory behavior; the duration guard is structural.

## GPU measurements

CUDA 12.8, matching torch/torchaudio 2.8.0, LiveKit 0.2.1. Eight capped CPUs and
32 GiB per worker. Same 260 varied clip IDs per positive/negative benchmark,
including later IDs, seed 20260920, batch 16. Each GPU retried two long positives
successfully; no negative retries. GPU reserved memory remained under 2 GiB.

| Complete benchmark | RTX PRO 6000 | L40S |
|---|---:|---:|
| 260 positives, including model setup | 6.28 s | 9.47 s |
| 260 negatives, including model setup | 4.35 s | 7.91 s |
| Classifier batch | 1,174 | 1,174 |
| Mean step over 100 timed steps | 15.48 ms | 12.72 ms |
| ONNX smoke parity | passed | passed |

These are small operational benchmarks, not controlled statistical GPU rankings.
Classifier timing includes random host embeddings, forward/backward and optimizer
steps; it excludes real dataset loading and full validation. Select RTX for
generation and cheaper L40S for training. Step-only projection is roughly 25–31
minutes for 120,000 steps, not a promised end-to-end ETA.

Run links: [RTX](https://modal.com/apps/creatorrr/main/ap-o8rCusMnCfHiQ0xNgPympv).
Local ledger records all app IDs and reports: `/tmp/reachy-wake-modal/ledger.json`.
It retains failed-attempt reservations. After three benchmark attempts it
reserved $6.57 compute plus $1 storage against the $30 ceiling. Workspace billing
then reported approximately $0.11 metered usage, covered by credits. This is a
timestamped reading and may lag; credits do not expand the user's budget.

## Integration failures caught and fixed

1. First L40S synthesis succeeded (7.63 s positive, 5.26 s negative), then
   classifier metadata initialization rejected `/data`, a symlink used by Modal
   Volume v2. The explicit `LOOPY_WAKE_TRUSTED_DATA_MOUNT=/data` exception accepts
   only that mount boundary; descendant/other symlinks are still rejected.
2. Modal v2 rejected Linux `renameat2(RENAME_NOREPLACE)` with EINVAL. Explicit
   portable import publication now claims a fresh destination directory and
   publishes the verified manifest last. Partial destinations cannot be reused;
   local strict atomic-directory publication remains the default.
3. Timeout review found that killing a direct child could leave stage descendants
   running. The runner now owns a process group and kills/reaps it before terminal
   accounting. An offline descendant-write regression covers this.
4. Full-02 finished phrase screening and public downloads, then asset inventory
   mixed a resolved Piper path with lexical `/data/assets`. Verification now
   normalizes only a temporary config copy. Full-03 explicitly inherits full-02's
   screened inputs and downloads; no failed report was overwritten. The expensive
   phrase screen is cached per verified policy during ingestion, while every
   source/clip identity check remains.

## Actual end-to-end rehearsal

`/tmp/reachy-wake-modal/rehearsal-01/rehearsal-result.json`: all stages completed
in **139.71 seconds**, CPU only, existing public assets, Hugging Face offline.
Four training and four validation clips per label, two background clips per
split, one augmentation round, and 10+1+1 training steps. This exercised real
synthesis, intake/provenance, backgrounds, augmentation, 16×96 feature extraction,
three-phase training, ONNX export and upstream evaluation. It establishes pipeline
wiring; the tiny model is not a quality candidate.

The frozen cloud stage worker used by this run is SHA256
`89a8ebcaf81cfee0fcbd0ae5849498223dbb0bfb325a0efd6889ef8082c5c275`.

## Full run

Current run name `full-03`. Preparation, shard generation and six training stages use
immutable attempts with source/config/model hashes. The local driver
`scripts/loopy_wake_modal_run.py` uses the shared budget ledger and a frozen
allowlisted source snapshot; it stops after failed or ambiguous work instead of
replaying it. Full model completion, synthetic accuracy and actual household
acceptance must be recorded separately. No model is accepted or activated here.

Driver launch/state/log: `/tmp/reachy-wake-modal/full-03-driver-launch.json`,
`full-03-driver.json`, `full-03-driver.log`. Candidate collection is configured
for `/tmp/reachy-wake-modal/full-03-candidate`. Source snapshot:
`/tmp/reachy-wake-modal/sources/49df4dc1c4f240a4bbf16c739aefa416`.
Prepared job ID: `e41de54e342343478aa854a656e88885`.
Latest worker SHA: `2f311699a8946d46557bcf763072d2b50c334cb8b69f44af0daeb3a4812ba1a6`.

Status verified at 22:39 SGT: full-03 preparation completed successfully in
333.57 seconds. The 268 replacement positives completed on RTX PRO 6000
(7.80 seconds synthesis, two bounded duration retries). The detached local
driver is alive and has started the 5,000-clip positive validation batch.
Full training and evaluation have not completed. Offline validation is
752 tests passed, with Ruff clean. Implementation commit: `c1873c0`.

## Parallel continuation

All eight full-03 synthesis batches completed successfully in 31.81 minutes
elapsed. Ingest subsequently ended with a Modal runner SIGTERM at approximately
23:28 SGT; the infrastructure rerun was refused by the existing attempt claim.
Cause of the termination is unknown. The application was verified stopped with
zero tasks; no result report or ingest completion marker existed. The local
ledger was explicitly reconciled as failed, retaining its reservation. Evidence:
`/tmp/reachy-wake-modal/full-03-ingest-reconciliation.json` and the original driver
logs. No generated clips or failed-attempt files were overwritten.

The authorized continuation will use a fresh `full-04` source/config manifest,
with the exact eight completed parent job IDs and parent hashes. It excludes
regeneration from its plan. Intake uses bounded parallel phonetic/hash/copy checks;
augmentation and frozen feature extraction use spawned per-clip workers. The
classifier remains on one L40S. Worker-count invariance and feature parity are
separate from comparison to the earlier serial stochastic augmentation policy.

Local real-backend validation used 960 synthetic originals expanded to 2,880
augmented examples. One worker took 49.10 s compute; four took 17.75 s (**2.77×**).
All six feature arrays and per-clip augmentation provenance had identical hashes.
An independent saved-WAV upstream comparison covered all six splits/18 augmented
examples, with identical WAV hashes and maximum feature error 0.0. This is a
local throughput observation, not a Modal ETA or wake-quality result. The local
probe used NumPy 2.5.3; the cloud image retains its recorded NumPy 2.3.3 pin.
Source SHA256: `283b3975de3c12daf3cc27d7ab1668cafbb0f6c16e3d3c191eeb27add0c87cc7`.
Detailed evidence is `wake-parallel-probe-2026-09-20.json`; the reusable probe is
`scripts/loopy_wake_parallel_probe.py` (requires deliberate synthetic fixtures).

Offline repository validation: **812 passed**, 14 existing deprecation warnings,
29.83 s; Ruff clean. A restricted-sandbox full-suite attempt stalled in the
unrelated tracker tests and was interrupted; the bounded unsandboxed rerun
completed. No robot/Live session was used.

Full-04 preparation job: `d859fdae81db4ab3a81580b56e2bc1ec`,
[Modal app](https://modal.com/apps/creatorrr/main/ap-6juA9e4QkQdHgTz8IwN6ml).
Frozen source: `/tmp/reachy-wake-modal/sources/cb4e7f4128744ce9b5a87829428237db`.
Driver PID 1000831; state/log/launch record are `full-04-driver.*` under the shared
local work directory. It waits for that exact preparation, then runs only six
remaining stages, and collects verified artifacts into `full-04-candidate/`.
The six stages reserve at most $18.84 additional compute under current conservative
ledger assumptions; earlier attempts and storage reserves remain charged against
the same $500 authorization. No automatic retries or activation follow.

At 23:44 SGT, full-04 preparation was confirmed complete (131.28 s), the
new driver was alive, and intake job `7f13792959ec43af8778e4672a4b25b0`
was running. Full training/evaluation remained pending.

## Confirmed preemption and non-preemptible CPU recovery

Full-04 ingestion was active when last checked at 23:46 SGT, then stopped at
23:48:53 SGT. Its log explicitly says Modal preempted the container and would
restart the same input. The duplicate claim refused that replay. This is a real
failed attempt, not a transient successful-run warning. The app was verified
stopped with zero tasks and no result/report/ingest-complete marker. Reconciliation:
`/tmp/reachy-wake-modal/full-04-ingest-reconciliation.json`.

CPU jobs now use `nonpreemptible=True`; GPU jobs keep it false. Admission includes
Modal's 3x CPU/RAM charge before dispatch. Focused validation: 69 tests passed;
Ruff clean. The unchanged computational stages retain the previous 812-test
repository result; this resource-policy patch was validated with focused tests.
Remaining stages reserve $36.03; fresh preparation $2.78. Including retained old
reservations and storage, conservative training allowance is $90.45 of $500.
These are admission envelopes, not actual billed usage or a provider invoice cap.

New run `full-05` still inherits the eight original full-03 synthesis jobs.
Preparation `6119821464b2440c8a96664fe3f18162` launched using non-preemptible CPU;
Modal accepted the placement and displayed its 3x billing notice. App:
https://modal.com/apps/creatorrr/main/ap-XmLICioqK6ixUpZkmvUkf7 .
Frozen source: `/tmp/reachy-wake-modal/sources/48a4f80a383c42de92b87c3b444fb414`.
Driver PID 1026214, `full-05-driver.json`/`.log`, awaits that exact preparation,
then runs the remaining six stages and collects `full-05-candidate/`.
No robot action, model activation or repeated synthesis.
