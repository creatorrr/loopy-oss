# E07 · Run report

Status: RUN (synthetic fault injection only)

Run: `20260927-065541-E07-stall`

## Decision and frozen hypothesis

- Architecture role being tested:
- What observation would disqualify it:
- Gate values frozen before confirmation:
- Source/protocol version:
- Prior evidence reused, with limits:

## Run and comparison

- Run manifest path/hash:
- Exact baseline/candidate configuration:
- Independent scene count; repetitions separately:
- Input modalities and evidence availability:
- Randomization/counterbalance:
- Training/development/confirmation separation:
- Preparation time and execution time:

## Harness summary (computed)

- zero_stale_admissions: True
- continuity_except_positive_control: True
- positive_control_detected: True

| Scenario | looks | stale | writer p95 ms | Δp95 | stalls>100ms | speaker p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| baseline_no_er | 0 | 0 | 21.703 | 0.0 | 0 | 20.791 |
| delay_0.1s | 1 | 0 | 21.324 | -0.379 | 0 | 20.849 |
| delay_0.5s | 1 | 0 | 21.376 | -0.327 | 0 | 20.837 |
| delay_2s | 1 | 0 | 21.723 | 0.02 | 0 | 20.82 |
| delay_5s | 1 | 0 | 21.704 | 0.001 | 0 | 20.809 |
| superseding_speech | 1 | 0 | 21.709 | 0.006 | 0 | 20.875 |
| timeout_then_late_reply | 0 | 0 | 21.667 | -0.036 | 0 | 20.818 |
| late_after_turn_end | 0 | 0 | 21.644 | -0.059 | 0 | 20.844 |
| socket_loss_reconnect | 0 | 0 | 21.76 | 0.057 | 0 | 20.866 |
| interrupt_during_stall | 0 | 0 | 21.674 | -0.029 | 0 | 20.846 |
| positive_control_blocking | 1 | 0 | 21.811 | 0.108 | 2 | 20.811 |

The positive control blocks the loop on purpose; it must be detected, or the continuity measure is not trustworthy.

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
