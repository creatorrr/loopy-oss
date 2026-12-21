# E06 · Run report

Status: COMPLETED replay; verdict pending operator (simulated screen, level 3)

Run: `20260927-065539-E06-replay`

## Decision and frozen hypothesis

- Architecture role being tested: playback-grounded accent scheduling (B) vs chunk-arrival triggering (A)
- What observation would disqualify it:
- Gate values frozen before confirmation: accent_abs_error_p95_ms <= 150; anchor_match_rate >= 0.90; added_median_audible_onset_delay_ms <= 50 (B vs A); stale_pending_accents 0; cancelled_generation_accents 0; restarted_old_gestures 0; true_interrupt_tail_p95_ms <= 300 (attended; missed stops reported separately); timestamp_uncertainty_ms <= 50 else BLOCKED
- Source/protocol version:
- Prior evidence reused, with limits:

## Run and comparison

- Run manifest path/hash: manifest.json; sweep.json parameters
- Exact baseline/candidate configuration: reserve/queue/cap 1600/3000/2500 ms; horizons [100.0, 250.0, 500.0] ms
- Independent scene count; repetitions separately: 40 simulated scenarios (seed 20260927)
- Input modalities and evidence availability:
- Randomization/counterbalance:
- Training/development/confirmation separation:
- Preparation time and execution time:

## Harness summary (computed)

Harness-computed from the deterministic simulator (evidence level 3: tests the schedulers against modelled jitter, delays, queues, drift and cancellations; not physical synchrony).

| Arm | Accent abs error p95 ms | Anchor match | Emitted/shortened/omitted | Onset delay vs A ms | Stale pending | Cancelled-gen accents | Restarted | Braked |
|---|---|---|---|---|---|---|---|---|
| A | 3393.7 | 15% | 20/0/0 | 0.0 | 0 | 0 | 0 | 4 |
| B@100 | 39.1 | 100% | 20/4/0 | 0.0 | 0 | 0 | 0 | 4 |
| B@250 | 39.1 | 100% | 20/3/0 | 0.0 | 0 | 0 | 0 | 4 |
| B@500 | 39.1 | 100% | 20/3/0 | 0.0 | 0 | 0 | 0 | 4 |
| B@250/no-progress | 149.6 | 100% | 20/3/0 | 0.0 | 0 | 0 | 0 | 4 |

Reserve/queue/cap fixed at 1600/3000/2500 ms. Physical accent timing, stop tails and semantic appropriateness are attended (`e06 accents`, `e06 stop-tail`, ratings).

## Results

No results yet. Replace this sentence only with observed measurements.

| Metric | Baseline | Candidate | Sample/uncertainty | Evidence path |
|---|---|---|---|---|
| Useful-by-deadline | — | — | — | — |
| Appropriate/natural/coherent response | — | — | — | — |
| Physical timing where relevant | — | — | — | — |
| Terminal failures/abstention | — | — | — | — |
| Known-stale effects admitted | — | — | — | — |

## Failure attribution

- Perception / representation / retrieval / reasoning / scheduling / playback / motion:
- Confounds and disputed annotations:
- Missed events and unavailable evidence:
- One permitted repair, if needed:
- Fresh rerun identifier:

## Architecture consequence

- Verdict: NOT RUN / QUALIFIED FOR PROTOTYPE / DISQUALIFIED FOR ROLE / INCONCLUSIVE / BLOCKED
- Selected role and operating conditions:
- Rejected role and concrete reason:
- Remaining uncertainty:
- Update to decision register:
- Next smallest action:
