# E03 · Run report

Status: RUN — verdict pending operator review

Run: `20260927-065534-E03-screen`

## Decision and frozen hypothesis

- Architecture role being tested:
- What observation would disqualify it:
- Gate values frozen before confirmation:
- Source/protocol version:
- Prior evidence reused, with limits:

## Run and comparison

- Run manifest path/hash:
- Exact baseline/candidate configuration: rules; T vs F on the same model
- Independent scene count; repetitions separately:
- Input modalities and evidence availability: T, F, F-acoustic, F-direction, F-visual
- Randomization/counterbalance:
- Training/development/confirmation separation:
- Preparation time and execution time:

## Harness summary (computed)

- provider `rules` resolved `rules-e7b33be41abd` (AVAILABLE)
- F_minus_T_hard_pp: 0.0
- F_minus_T_easy_pp: 0.0
- F_preserve_richer_path: False
- ablation (hard subset useful rate): {'F-acoustic': '4/15', 'F-direction': '4/15', 'F-visual': '4/15', 'F': '4/15'}
- acquisition latency by kind (median ms): {'transcript': 500, 'acoustic': 80, 'visual': 150, 'direction': 100}
- Inference latency is in score.json per representation; acquisition/extraction come from the episode timelines (available_ms − t_ms).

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
