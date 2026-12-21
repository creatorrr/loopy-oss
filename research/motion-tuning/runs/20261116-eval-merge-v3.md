# Independent evaluation and merge experiment — 2026-11-16

The stronger evaluation found no demonstrated held-out improvement from the
selected RL policy over augmented SFT. No blend beat the RL endpoint on dev.
Useful state conditioning remains unproven. These results support improving
task coverage and diagnosing generator limitations before another training run.

![Development sweep and paired held-out confidence intervals](20261116-eval-merge-v3.png)

## Design and implementation

The frozen suite contains 400 prompts in 100 independent groups: 200 prompts /
50 groups each for dev and test, ten families, two settled poses and separate
natural/explicit tracks. Each prompt has four fixed generator draws. Explicit
directional state pairs have disjoint acceptable offset intervals, separated by
at least 1.25 degrees beyond their endpoint tolerances. Exact cycle counts,
returns, amplitude, direction, endpoints and duration are scored independently
of the training reward. Natural and explicit tracks have different requirements;
their wording is limited and does not establish broad language generalization.

Constructive witness paths establish numerical feasibility, not realization by
the frozen flow generator. Joint success requires nominal safety and task
success on both raw and played trajectories. Robust success additionally
requires the fixed 250ms body-lag clearance check. Invalid outputs retain the
four-draw denominator. Correction measures are trajectory proxies, not literal
controller intervention counts.

The sweep used linear RL fractions 0, .1, .25, .5, .75 and 1. All endpoints and
blends were formed from effective LoRA weights in FP32 and cast once to BF16.
Each standalone export was reloaded and evaluated. All 248 adapted tensors had
cosine above the standard SLERP fallback threshold: minimum 0.999999404 versus
0.9995. The three planned SLERP points were therefore exact linear-method
duplicates and skipped with receipts. This is an independent implementation of
the inspected [MergeKit formula](https://github.com/arcee-ai/mergekit/blob/main/mergekit/merge_methods/slerp.py),
not execution of the MergeKit package.

Dev selection required joint success and raw safety at least SFT, allowing at
most ten percentage points of joint-success regression in any family. Ranking
used joint success, robust success, raw safety, then smaller RL fraction. The
selection was sealed at **02:13:48.221407 UTC**; the first test stage started at
**02:13:48.353404 UTC**. Selected and RL are the same policy, not independent
replications. Only the selected policy and endpoints received held-out evaluation.

## Results

| RL fraction | Dev joint success | Dev raw safety | Dev robust success |
|---:|---:|---:|---:|
| 0 (SFT) | 12.625% | 45.625% | 12.125% |
| .1 | 13.500% | 45.875% | 13.250% |
| .25 | 14.500% | 47.000% | 13.875% |
| .5 | 14.875% | 49.750% | 14.625% |
| .75 | 14.625% | 52.375% | 14.375% |
| 1 (RL, selected) | 15.375% | 54.875% | 15.250% |

| Held-out metric | SFT | RL |
|---|---:|---:|
| Joint task + safety success | 14.625% | 14.625% |
| Raw nominal safety | 43.750% | 46.625% |
| Played nominal safety | 100% | 100% |
| Lag-robust joint success | 14.000% | 14.375% |
| All four draws jointly successful | 2.000% | 2.500% |
| Minimum raw modeled gap (required ≥3mm) | −2.708mm | −2.391mm |

Paired 50-group bootstrap, 20,000 resamples: RL minus SFT joint success is
**0 percentage points, 95% CI [−3.25, +3.00]**. Raw safety is **+2.875pp,
CI [−1.125, +6.875]**; robust success is **+0.375pp, CI [−2.75, +3.25]**.
The apparent safety gain is uncertain. Played safety reflects the numerical
runtime guard and must not be presented as raw-model safety.

| Test track | SFT joint | RL joint | SFT raw safety | RL raw safety |
|---|---:|---:|---:|---:|
| Natural instructions | 9.00% | 10.00% | 35.00% | 32.00% |
| Explicit specifications | 20.25% | 19.25% | 52.50% | 61.25% |

The 70 matched explicit directional tasks span 35 groups. RL joint success is
9.643% with the correct pose versus 8.929% with its paired wrong pose:
**+0.714pp, CI [−3.214, +5.357]**. SFT scores 7.857% versus 11.786%:
**−3.929pp, CI [−9.286, +1.786]**. RL changes recipes in 46/70 cases and SFT
in 56/70; response to state does not establish useful conditioning. An additional
diagnostic is unfavorable: RL raw safety is 51.429% with correct poses versus
58.929% with swapped poses (−7.5pp, CI [−15.714, −0.357]). This is a restricted
probe, not a universal claim that incorrect state is preferable.

On the historical v2 test, these same exports score 75.0% / 91.25% raw safety
and 52.5% / 38.75% v2 eligibility for SFT / RL. Historical tasks and the v2
rubric are regression diagnostics, excluded from v3 selection and confidence
intervals. The marked raw-safety gap across suites exposes distribution coverage
limitations; the differing joint-success rubrics are not directly comparable.

## Validation and artifacts

The full local suite passed 109 tests. A subsequent nine-test publisher check
covered separate track tables, dirty upstream prompt rejection, and preservation
of every original field across the real 400-task Parquet roundtrip. Real generator
replay matched legacy, sequential and spawned-worker paths. Tiny endpoint exports
matched FP32 PEFT merging followed by one BF16 cast. Browser checks covered blind
review rendering, rating download and draft restoration using synthetic fixtures.

Independent audits verified all six export-to-fingerprint bindings, source and
adapter identities, exact task/rank assignments, declared draws, selection rules,
chronology, summaries and recomputed grouped confidence intervals. The base's
consolidated weight file retains an old index containing 15 omitted MTP tensors;
the merger records that specific base-only exception while requiring complete
text weights and strict adapter coverage. No source changes occurred during
policy evaluation. Five CPU exports were prefetched concurrently using the same
frozen code and exact stage commands.

- [Public v3 dataset](https://huggingface.co/datasets/diwank/reachy-mini-motion-eval-v3-20261116), commit `5babfeb66a36354a534e225781d2ae437bb19d0e`: 400 tasks and 1,740 evaluation rows.
- [Evaluated RL export](https://huggingface.co/diwank/reachy-mini-motion-planner-4b-merge-v3-20261116), commit `5d9683212e606a8663a2b73b6f4efa0f2fb7a631`: the selected endpoint, not a winning blend or a new training run.
- [Design and commands](../EVAL_V3.md), [configuration](../configs/eval-merge-v3.json), [local validation receipt](../validation-eval-v3.json).

Public critical files were anonymously downloaded and hash-verified; model
weights were checked against public LFS SHA256 values. The inference contract
reproduces the evaluated system/user messages, including the actual newline
before `current_pose=`. Anonymous `load_dataset` checks passed for both
configurations and both splits, and the public model configuration/tokenizer
loaded with the expected text architecture and EOS ID. Earlier v1/v2
repositories remain intact. All eight GPUs were idle after completion; the
Lambda instance remains running.

Frozen evaluation source archive SHA256:
`ac54674825255ec8ea2ef9060861a04204f786eb4a43ab4ba933ed0724c8dd9b`.
Selected policy identity:
`ea20647c97751be125bdff19dc2e1424d50da62c1197d1e11a74eb5c4cc14e50`.
Analysis SHA256:
`aed5fd55a5ad993ca372685ee8ba9a7a28891e8702eebac635cc84be409dfa4d`.

Local evidence is under `~/loopy-data/experiments/motion-eval-v3-20261116/completed/`.
Open `run/blind-review/review.html` for ten blinded natural dev comparisons with
all four draws. Keep its private mapping separate; no real human ratings have
been supplied. Public artifacts are now reproduction benchmarks, not unseen
tests for future tuning.

No new training, teacher calls or judge calls were performed. No physical robot
was exercised. Before more training, useful next diagnostics are a generator
ceiling check with known-correct recipes and training-only state-required examples
whose solutions cannot overlap. Human review can separately assess perceptual
quality; neither replay safety nor these intervals establish hardware acceptance.
