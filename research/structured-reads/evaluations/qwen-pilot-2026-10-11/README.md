# Qwen decider ablations — 2026-10-11

**Result: retain the current inference path. None of the three candidates showed
a reliable improvement in these small runs and the targeted follow-up.** No
endpoint, model default, robot behavior, or calibration profile was changed.

## Results

| Experiment | Result | Decision |
|---|---|---|
| Exact candidate normalization vs top-64 | 482 scored answers; 0 missing-label questions; maximum probability difference 0.0 | No observed quality benefit. A missing-label retry remains a robustness idea, not a demonstrated gain. |
| Independent vs chained Loopy questions | Both 38/40 correct on 20 pilot cases; independent NLL 0.212 vs 0.175, Brier 0.085 vs 0.069 | Keep chaining. |
| Independent latency | Median complete two-question read 1.609 s vs 1.054 s (53% slower) | No latency case for the simple independent implementation. |
| Loopy scalar temperature | T=0.634291; initial pilot NLL 0.175 → 0.108, but remaining cases and no-evidence both worsened | Do not promote the fitted temperature. |
| General-task scalar temperature | T=0.845523; 23/28 correct unchanged; NLL 0.554 → 0.564; Brier 0.268 → 0.271 | No clear improvement; ECE alone suggested a misleading win (0.169 → 0.141). |

Loopy temperature was fitted once on the 24 development cases (48 answers),
then frozen. Lower NLL/Brier/ECE is better. Confident means winning probability
at least 0.9, **not** the endpoint's entropy-concentration field or an action.

| Evaluation cohort | Answers | Correct before/after | NLL before → after | Brier before → after | Confident errors before → after |
|---|---:|---:|---:|---:|---:|
| Initial 20-case pilot | 40 | 38 | 0.175 → 0.108 | 0.069 → 0.051 | 0 → 0 |
| Remaining 95 Loopy cases | 190 | 169 | 0.344 → 0.416 | 0.165 → 0.175 | 8 → 10 |
| 30 no-evidence cases | 60 | 45 | 0.619 → 0.768 | 0.352 → 0.378 | 2 → 6 |

Independent questions fixed the chained error on h086, but introduced an error
on h051; both missed h098. On development data, chained got 46/48 versus
independent 43/48. There was no reason to expand the independent-read trial.

The earlier saved-response screen also failed: a temperature fit to the easy
historical dev capture hit the lower bound T=0.05. On historical no-evidence
answers, NLL went 0.512 → 6.449 and confident errors 2 → 11. Those are rounded
saved probabilities (zeros clipped at 1e-6), **separate from fresh inference**.

## Method and scope

- Used the user's newly downloaded empero-ai Qwen3.8-35B-A3B Distill Q6_K,
  snapshot `b1f9d1dcc3de8aa867669b0ab919384aeeb9b8d5`.
  Verified all 29,208,731,296 bytes against SHA256
  `0bb743311ee5d58eeeeff67d42d0e62a52347539e825ceb320d1a2178003f47b`.
- Same installed ROCm llama-server for every arm; localhost :8095, 4 slots,
  16,384 total context, flash attention on, context checkpoints off. Text only;
  no projector, generated reasoning, model download, or paid inference.
- Requested top-1024 pre-sampling log probabilities. Every candidate appeared.
  Simulated top-64 filtering on the **same forward-pass output**, then compared
  normalized candidate probabilities. No rerun noise is attributed to exact
  scoring. This is an accuracy audit, not a candidate-only projection/kernel
  optimization or a top-64 vs top-1024 transport-latency benchmark.
- Chained uses the existing schema and feeds earlier argmax labels into later
  slots. Independent calls the same reader with each question separately. This
  changes prompt composition as well as removing earlier answers. No branch
  batching optimization. Arm order alternates by case; idle priming disabled.
  Latencies include all direct-reader calls for a case, not the production API.
  FIBO remained resident on :8092; this was not an exclusive-GPU benchmark.
- Selected two heldout cases per act by SHA256(id), before inference. Remaining
  95 cases were reserved until the pilot showed apparent calibration benefit.
  Frozen case IDs, input hashes and exact schema are in the manifests.
- The general calibration check used 28 fit + 28 evaluation decisions: four
  each from seven clean transfer-v9 sources. Groups sorted by SHA256(group_id),
  first four fit, next four evaluation. Disjoint groups; no duplicated sibling
  variants. Label and source metadata were stripped before prompting.
- Followed `build-your-own-jev` commit
  `c34b7464ff8aac1c6083de7108f66d3c806c1f63`'s
  `scripts/calibrate-lm-head.py` pattern: collect candidate logits once, minimize
  NLL over positive scalar temperature. Used a bounded scalar search [0.05,20]
  instead of loading a Transformers model/LBFGS; evaluated on separate cases.
- These are small development studies on historically used fixtures, not fresh
  benchmark generalization, live app acceptance, or robot action validation.
  Calibration is schema/distribution-specific; the general and Loopy fits are
  distinct. No post-hoc refit on either evaluation cohort was performed.

## Recommendation

Keep the baseline. Of the three directions, calibration is still the cheapest
research follow-up, but it needs a more representative fit cohort containing
ambiguous and negative cases and a separate evaluation split. These fits do
not justify shipping a temperature. Exact-logit fallback can be added later as
an explicit missing-label safeguard; it had no measured quality upside here.

## Artifacts and reproduction

- `pilot-reads.json`, `temperature-reads.json`, `validation-reads.json`: raw
  candidate log probabilities, labels, targets, top-64/exact diagnostics and times.
- Matching `*-manifest.json` / `*-report.json`: frozen selections and results.
- `saved-screen.json`: historical rounded-response screening only.
- `runtime.json`, `followup-runtime.json`, server logs: model identity, actual
  launch arguments and successful teardown. Both benchmark servers exited 0.
- `run-qwen-pilot.py` / `run-qwen-followup.py`: exact local launch wrappers used.
  Run from the repo with the downloaded model present. The follow-up reuses the
  prior model verification and runs general calibration then fixed-T validation.
- `../../pilot_decider.py`, `../../pilot_temperature.py`,
  `../../pilot_validate_temperature.py`: experiment implementations. Source
  digests are in `sources.json`.

Checks: Ruff passed on the three experiment modules; git diff whitespace check
passed. A synthetic 80%-correct/.9-confidence case recovered analytic
T=ln(9)/ln(4), preserved argmax, improved NLL, and matched expected Brier/ECE.
Manifest split disjointness, answer counts, zero missing labels and completed
server cleanup were checked. No CI or physical acceptance was run.
