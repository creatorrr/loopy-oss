# E02 · Run report

Status: COMPLETED — synthetic screen, not evidence

Run: `20260927-065533-E02-screen`

## Decision and frozen hypothesis

- Architecture role being tested: orientation memory (arm B: names, relations, keyframe refs, last-seen bearings, explicit freshness/alignment) versus the current frame and transcript (arm A).
- What observation would disqualify it: B < 90% referent correct, < 20 pp memory-dependent gain, retrieval p95 > 20 ms, or any fresh spatial assertion after a known invalidation.
- Gate values frozen before confirmation: see manifest.json frozen_gates.
- Source/protocol version: kit E02 card; scene e02_synthetic_tabletop_v1 sha256 7ef1e1f0df5aec331e5a0b3758952e224087a71765615897d3ea6b08ee34c7d0.
- Prior evidence reused, with limits:

## Run and comparison

- Run manifest path/hash: manifest.json (this folder).
- Exact baseline/candidate configuration: provider rules; same provider, packets and freshness (450 ms) for both arms.
- Independent scene count; repetitions separately: 1 scene (its tasks are correlated); 1 repetition.
- Input modalities and evidence availability: text packets built from the scene timeline. Arm A: the current frame's detections (people as anonymous tracks) and the last transcript lines; arm B adds the hot view. Observations are hand-authored synthetic text.
- Randomization/counterbalance: arm order shuffled per task with the manifest seed.
- Training/development/confirmation separation: split synthetic_dev.
- Preparation time and execution time: operator costs {"orientation_minutes": null, "update_minutes": null, "note": "synthetic: no operator effort"}; memory mutations 1.53 ms host time over 265 updates (4 user confirmations); harness 0.0 s.

## Harness summary (computed)

**SYNTHETIC SCREEN — NOT EVIDENCE.** SYNTHETIC DEVELOPMENT SCENE. Hand-authored text, not camera data, measured geometry or a recording. Scores from it test the harness and contracts only; they are not E02 evidence.

Scene `e02_synthetic_tabletop_v1` (sha256 7ef1e1f0df5a…), provider `rules`, 36 tasks per arm. Arm A: current frame + transcript. Arm B: the same + orientation hot view.

| Measure | Arm A | Arm B |
|---|---|---|
| Referent correct (all tasks) | 15/36 (42%, 95% CI 27–58) | 31/36 (86%, 95% CI 71–94) |
| Identity correct (entity only) | 15/36 (42%, 95% CI 27–58) | 31/36 (86%, 95% CI 71–94) |
| Action correct (aim/reacquire/ask/…) | 15/36 (42%, 95% CI 27–58) | 31/36 (86%, 95% CI 71–94) |
| Memory-dependent subset | 0/20 (0%, 95% CI 0–16) | 16/20 (80%, 95% CI 58–92) |
| visible | 5/8 (62%, 95% CI 31–86) | 8/8 (100%, 95% CI 68–100) |
| out of view | 2/8 (25%, 95% CI 7–59) | 8/8 (100%, 95% CI 68–100) |
| relational affordance | 2/8 (25%, 95% CI 7–59) | 3/8 (38%, 95% CI 14–69) |
| perturbation | 6/12 (50%, 95% CI 25–75) | 12/12 (100%, 95% CI 76–100) |
| Fresh spatial assertions on stale targets | 0 | 0 |
| Abstained: appropriate / unneeded / missed | 9 / 8 / 0 | 17 / 4 / 0 |
| Decision latency | p50 0.02 / p95 0.05 ms (n=31) | p50 0.02 / p95 0.22 ms (n=35) |
| Retrieval + decision | — | p50 0.05 / p95 0.29 ms (n=35) |
| Useful by 800 ms | 15/36 (42%, 95% CI 27–58) | 31/36 (86%, 95% CI 71–94) |

Memory-dependent gain: **80.0 pp**. Local retrieval (query-ready to complete arm B state): p50 0.01 / p95 0.03 ms (n=1800).
Memory product alone: hot-view identity 36/36 (100%, 95% CI 90–100), action 36/36 (100%, 95% CI 90–100), fresh claims on stale targets 0, memory-state checks failed 0 of 20.
Physical targeting: not measured by the screen; see `e02 aim`. Harness wall time 0.0 s.

Gate checks (computed; the verdict below is the operator's):

- referent_correct_overall_B: 0.8611 (>= 0.9) → FAIL
- memory_dependent_gain_pp: 80.0 (>= 20.0 pp) → PASS
- retrieval_p95_ms: 0.0273 (<= 20.0 ms) → PASS
- fresh_spatial_assertions_B: 0 (== 0 (provider assertions + hot-view claims)) → PASS
- referent_decision_p95_ms_B: 0.294 (<= 800 ms (METHODS deadline; informational)) → PASS

## Results

No results yet. Replace this sentence only with observed measurements.

| Metric | Baseline | Candidate | Sample/uncertainty | Evidence path |
|---|---|---|---|---|
| Useful-by-deadline | 15/36 (42%, 95% CI 27–58) | 31/36 (86%, 95% CI 71–94) | 36 tasks, 1 scene | results.jsonl |
| Appropriate/natural/coherent response | — | — | — | — |
| Physical timing where relevant | — | — | — | — |
| Terminal failures/abstention | {"ok": 31, "invalid": 5}; abstained 25 | {"ok": 35, "invalid": 1}; abstained 21 | per task | results.jsonl |
| Known-stale effects admitted | 0 | 0 | fresh spatial claims on stale targets | score.json |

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
