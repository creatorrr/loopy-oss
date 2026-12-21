# V2 augmentation run, 2026-11-16

User approved starting the experiment after reviewing implementation and live API
smokes. Training, held-out evaluation, model reload and provenance audits are
complete. No additional credential/setup input or human labeling was needed.

## Result

Augmented SFT was the strongest held-out task-success baseline. RL improved raw
safety while sacrificing gesture recognition and the stricter task specification.
The checkpoint at 30 RL updates was selected on development data before test;
it remains the release candidate for reproducing that selection, with the SFT
comparison preserved separately. No checkpoint was reselected using test results.

| Held-out metric | Previous v1 RL | Augmented SFT | Selected v2 RL adapter | Merged v2 RL |
|---|---:|---:|---:|---:|
| Full v2 task and safety success | 17.5% | **52.5%** | 40% | 40% |
| Original useful/safe predicate | 25% | 72.5% | 71.25% | 70% |
| Raw path safe | 26.25% | 77.5% | 90% | 88.75% |
| Played gesture predicate | 98.75% | 95% | 81.25% | 81.25% |

These are 40 prompts in ten held-out groups, with two poses, two paraphrases and
two paired generator draws per group. All models were evaluated on this same
new benchmark; the v1 column is not copied from its earlier published test set.
Group bootstrap intervals are exploratory, retaining the paired observations:

- Selected RL minus previous v1 full success: +22.5 percentage points,
  95% interval [2.5, 47.5].
- Selected RL minus augmented SFT: -12.5 points, interval [-23.75, -2.5].
- Correct minus swapped starting pose, selected RL: -5 points,
  interval [-17.5, 5]. Correct poses scored 40%; swapped poses scored 45%.
- The merged model's corresponding pose effect was -6.25 points,
  interval [-18.75, 3.75].

Useful state reasoning is **not demonstrated**. The selected adapter changed
recipe text on 16/40 swapped-pose prompts, but correct poses improved full success
on only one prompt and worsened it on four. Gesture-family full success remained
zero for left look, right look and sleepy after RL; SFT was nonzero in all ten
families. Detailed per-family results are in `analysis.json`.

The merged BF16 text model reloads through `AutoModelForCausalLM`, returns valid
recipe JSON and terminates with the configured EOS. Its smoke recipe differed
from the adapter, so both merged test variants were evaluated independently.
Source hashes, 160/40/40 task split, train-only SFT/1,600 RL completions, fresh
training seeds, evaluation seeds and selection-before-test timing all passed audit.
No physical robot was used and this does not measure actual jam rates.

The judge failed screening: 6 usable comparisons, only 14/23 order-consistent.
It stayed out of training. The next useful investigation is stronger paired-state
examples and the task/safety reward balance, rather than extending this RL run.
The current numerical results favor retaining augmented SFT as the next baseline.

## Frozen source and environment

- Worktree: `reachy-worktree`, branch `worktree/new`.
- Source archive SHA256:
  `ef2484d4073a46919add561a7b69ca105d9822ebb85162db8d52f11c9bb44cc4`.
- All 234 packaged files verified after transfer.
- Host: `ubuntu@130.61.109.117`, eight A100-SXM4 40 GB GPUs.
- Source: `/lambda/nfs/reach/motion-augmentation-v2-source-20261116/reachy-training`.
- Run: `/lambda/nfs/reach/motion-augmentation-v2-20261116`.
- Controller/logs: `/lambda/nfs/reach/motion-augmentation-v2-control-20261116`.
- Reused pinned weights/upstream and existing venv from
  `/lambda/nfs/reach/motion-tuning-20261116`.
- Only four packages added: openai 3.51.0, Pillow 13.0.0, jiter 0.19.0,
  sniffio 1.3.1. No existing training package changed; before/after freezes saved.

All eight GPUs passed BF16 backward and NCCL all-reduce. The 23 data/API/replay
checks passed on the host. The two CPU tiny-model tests initially selected the
installed CUDA-only convolution kernels; both pass when explicitly invoking the
upstream CPU reference functions. This is separate from GPU training acceptance.
The 25-test suite had already passed unchanged on the CPU workstation.

## Execution

The detached controller runs task construction, augmentation, then numerical
export. Default limits: 40 teacher-authored training groups, two starting states
and two paraphrases per group, at most 120 teacher calls including repairs.
Dev/test each contain 40 tasks, with no teacher labels or repair feedback.
The run keeps the original published experiment intact.

Augmentation uses GPU 0. A separate original-model development evaluation uses
GPUs 1-7 and the frozen `evaluation-tasks.jsonl` in the control directory. Only
the development split is evaluated; test stays reserved for final model selection.
Numerical coverage and state-contrast counts are reviewed before training.

The API judge is initially offline. At most 160 Luna calls are configured, with
both presentation orders checked. Its preferences cannot affect training until
human calibration passes. Source/runtime logs and final receipts will be copied
under `~/loopy-data/experiments/motion-augmentation-run-20261116/`.

## Data pilot and supervised baseline

Augmentation completed in about 15 minutes, using 115 teacher calls
(321,725 input / 29,325 output tokens). All 310 candidates parsed successfully.
Only 5/80 starting-state cases passed the initial proposals; numerical feedback
and one repair call per failed state rescued another 35. Final export has 80
SFT examples from 40 accepted state cases, each with two paraphrases. All ten
families are represented, although right tilt and left look each have only one
accepted state. Three selected paired groups show mutual cross-state failure:
one each for left tilt, upward look and downward look.

All reported development percentages below average two generator draws per
40 tasks. These tasks contain paired states and paraphrases, so they are not 40
independent motion conditions.

| Development metric | Original planner | Previous GRPO | New SFT (20 steps) |
|---|---:|---:|---:|
| Full v2 success | 2.5% | 25% | 30% |
| Original useful/safe predicate | 2.5% | 25% | 52.5% |
| Raw path safe | 2.5% | 30% | 81.25% |
| Played gesture predicate | 93.75% | 90% | 67.5% |

The development SFT result was mixed: safety improved but gesture recognition fell.
The planned 50-update numerical GRPO pass used the new fidelity reward.
The detached `training.py` controller evaluated the retained checkpoints
on dev, selected among them and the SFT adapter using v2 success first, and only
then evaluated selected and previous-GRPO adapters on actual/permuted test poses.
Its current state is in `training-status.json`; per-stage logs and events are in
the control directory. Controller PID was 24231 at launch; do not assume this
PID is current without checking. Dataset generation controller PID was 21821.

There are only 23 eligible qualitative comparison pairs, below the proposed
25-covered-pair calibration minimum. Early judging also shows substantial
order disagreement and abstention. Judge scores remain excluded from training;
no human labeling is required to continue the numerical arm. The independent
judge controller (launch PID 24232) also prepares a blind animated HTML review
packet for optional inspection. Human presentation order is deterministically
randomized, and downloaded labels map back to the canonical comparison order.

Local evidence directory:
`/home/diwank/loopy-data/experiments/motion-augmentation-run-20261116`.
V2 artifacts are published separately. The prior public v1 artifacts are unchanged.

The completed judge pilot used 46 calls (278,058 input / 47,059 output tokens).
Of 23 pairs, 17 became unscorable, three tied, two favored B and one favored A.
Only 14/23 were order-consistent. Its six usable comparisons cannot meet the
25-covered-pair gate, and overall consistency is 60.9% versus the proposed 90%
threshold. The blind animated packet is available locally as `motion-review.html`
in the evidence directory, but user labeling is not needed for this run.

After dev selection and the paired adapter test, a separate bounded completion
controller (`finalize.py`, launch PID 25875) evaluates the SFT baseline on test
if RL was selected, exports and reloads the selected adapter, and evaluates the
merged model on actual/swapped test poses. It then audits source, splits, seeds,
rollout counts and selection timing, and stages distinct v2 public artifacts.
It does not upload. State and logs are in `release-status.json` and
`release-events.jsonl` under the control directory.

The reproducible analysis entrypoint is `analyze_augmented_run.py`. Its paired
bootstrap resamples the ten test groups, retaining both poses, both paraphrases
and both generator draws within each group. These are exploratory intervals;
there is no within-family group replication or second training seed.
`publish_augmentation.py` stages only explicit files, checks for credentials and
private paths, and uses separate v2 repository names. The original publisher
remains the v1-specific release path.

## Numerical training and development selection completed

SFT completed 20 updates. GRPO completed all 50 updates with 1,600 completions
(200 per rank), finite logged metrics, maximum gradient norm 0.1182 and no
truncated completions. Rank-0 peak allocated training memory was 10,168,752,640
bytes. The final KL metric was 0.02537.

| Candidate | Full v2 success | Raw safe | Played gesture | Original useful/safe |
|---|---:|---:|---:|---:|
| SFT, 20 updates | 30% | 81.25% | 67.5% | 52.5% |
| GRPO, 30 updates | 36.25% | 90% | 67.5% | 55% |
| GRPO, 40 updates | 30% | 87.5% | 53.75% | 41.25% |
| GRPO, 50 updates | 26.25% | 90% | 56.25% | 45% |

The retained checkpoint at **30 GRPO updates** won development selection.
Selection completed at 2026-11-16T00:44:11 UTC, before test evaluation started.
The later updates regressed; they are not the release candidate. This is selection
among SFT and retained steps 30/40/50, not a claim that every training step was
evaluated or that 30 is universally optimal. Held-out results are reported above.

## Local calibration hardening after source freeze

Reviewing the failed judge pilot exposed an edge case in the future calibration
gate: it counted all labeled families, including those with no jointly scorable
human/judge pairs. Local `curate.calibrate` now requires five **covered** families.
Two regression cases cover human-only and judge-only abstentions; all three
targeted calibration tests and Ruff checks pass. This change was not copied into
the frozen GPU source and has no effect on this numerical-only run. A future
judge experiment must use a fresh source archive and manifest.

## Public artifacts

- [Dataset](https://huggingface.co/datasets/diwank/reachy-mini-motion-augmentation-v2-20261116),
  commit `7802bdb6a5ebf4a3fba2ed564ed06e87dc1681d5`.
- [Adapters](https://huggingface.co/diwank/reachy-mini-motion-planner-4b-gesture-lora-v2-20261116),
  commit `702fa4d5fac836dae66438148f35201975b3284f`.
  Root is the development-selected RL adapter;
  [sft-baseline](https://huggingface.co/diwank/reachy-mini-motion-planner-4b-gesture-lora-v2-20261116/tree/main/sft-baseline)
  retains the stronger held-out supervised comparison.
- [Merged RL text model](https://huggingface.co/diwank/reachy-mini-motion-planner-4b-gesture-v2-20261116),
  commit `a7a1a2a1d9423060334ea043c4d584dea8139c44`.

The dataset has six configurations: tasks (160 train / 40 validation / 40 test),
SFT (80), candidate screening (310), RL rollouts (1,600), evaluations
(240 validation / 280 test) and judge diagnostics (23). Failed candidates and
uncalibrated judge verdicts are explicitly labeled and are not accepted SFT data.
Publication used a file whitelist with private-path/credential scans and frozen
file hashes. Public repository file lists were verified without authentication.
`publication-receipt.json` records the commits and verification results.
Unauthenticated acceptance also verified the three weight-file SHA256 values
against Hub metadata, downloaded and hash-checked nine card/result/contract files,
and loaded the published task splits (160/40/40) and all 80 SFT examples with
`datasets.load_dataset`. Details are in `public-acceptance.json`.

Local evidence, both adapter binaries with verified hashes, the frozen source
archive and the blind review HTML are retained under
`/home/diwank/loopy-data/experiments/motion-augmentation-run-20261116/`.
The training/evaluation/export jobs have finished; no further training is scheduled.
The Lambda instance has not been terminated.
