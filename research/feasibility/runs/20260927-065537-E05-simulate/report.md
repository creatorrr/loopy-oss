# E05 · Run report

Status: OFFLINE SCREEN (simulation) — attended ratings NOT RUN

Run: `20260927-065537-E05-simulate`

## Decision and frozen hypothesis

- Architecture role being tested: closed-loop skill orchestration (arm B) vs isolated tool clips (arm A)
- What observation would disqualify it: any arm B path-ownership conflict; B not preferred under the paired gate; candidate median appropriateness/coherence < 4
- Gate values frozen before confirmation: {"paired_improvement": "METHODS.md: candidate preferred in >=70% of >=10 non-tied scenes, mean naturalness gain >=0.5, no other mean drop >0.25", "candidate_median_appropriateness_min": 4, "candidate_median_coherence_min": 4, "path_ownership_conflicts": 0, "scenes_min": 12, "independent_raters_per_scene_min": 2}
- Source/protocol version:
- Prior evidence reused, with limits:

## Run and comparison

- Run manifest path/hash: manifest.json (scenes sha256 d13d20a65789)
- Exact baseline/candidate configuration: A: PRIMARY tool Effects; B: skills.Orchestrator (primary)
- Independent scene count; repetitions separately: 12 scripted scenes; 1 simulation each
- Input modalities and evidence availability: scripted timing only; no audio/video
- Randomization/counterbalance: not applicable offline; see the blind step for rated clips
- Training/development/confirmation separation: synthetic screen; fresh scenes needed for confirmation
- Preparation time and execution time:

## Harness summary (computed)

- Offline simulation of 12 scenes x 2 arms; commanded trajectories, not physical motion.
- Arm B Effect source: primary. Path-ownership conflicts: A 0, B 0 (gate for B: 0 -> pass).
- Stale effects admitted: A 0, B 0; stale refused: A 1, B 0.
- Arm B skills: {'completed': 15, 'cancelled': 4, 'declined': 4, 'dropped': 1, 'cancelled_gracefully': 4} (completion and graceful cancellation are separate outcomes).
- Flags (not gates): abrupt A 6 / B 0; wrong meaning A 4 / B 0; excessive-activity scenes A 0 / B 0; repeated A 1 / B 0.
- Arm A tool calls are fixture assumptions, not observed Live behaviour. No ratings exist yet; no verdict.

| Scene | Arm | Conflicts | Abrupt | Moving % | Path starts | Wrong meaning | Repeated | Skills |
|---|---|---|---|---|---|---|---|---|
| S01 | A | 0 | 0 | 16 | 1 | — | 0 | — |
| S02 | A | 0 | 0 | 14 | 1 | — | 0 | — |
| S03 | A | 0 | 0 | 22 | 2 | — | 0 | — |
| S04 | A | 0 | 0 | 18 | 1 | nod@2.9s | 0 | — |
| S05 | A | 0 | 0 | 0 | 0 | — | 0 | — |
| S06 | A | 0 | 1 | 12 | 1 | — | 0 | — |
| S07 | A | 0 | 2 | 14 | 1 | look_left@3.2s | 0 | — |
| S08 | A | 0 | 0 | 14 | 1 | — | 0 | — |
| S09 | A | 0 | 0 | 12 | 1 | nod@4.6s | 0 | — |
| S10 | A | 0 | 0 | 9 | 1 | — | 0 | — |
| S11 | A | 0 | 3 | 24 | 2 | look_left@6.26s | 1 | — |
| S12 | A | 0 | 0 | 14 | 1 | — | 0 | — |
| S01 | B | 0 | 0 | 0 | 0 | — | 0 | completed 2 |
| S02 | B | 0 | 0 | 0 | 0 | — | 0 | completed 1 |
| S03 | B | 0 | 0 | 21 | 2 | — | 0 | cancelled 2, completed 1, declined 1 |
| S04 | B | 0 | 0 | 0 | 0 | — | 0 | completed 1 |
| S05 | B | 0 | 0 | 16 | 2 | — | 0 | completed 2 |
| S06 | B | 0 | 0 | 23 | 2 | — | 0 | completed 1 |
| S07 | B | 0 | 0 | 14 | 1 | — | 0 | completed 1, declined 1 |
| S08 | B | 0 | 0 | 26 | 2 | — | 0 | completed 2 |
| S09 | B | 0 | 0 | 0 | 0 | — | 0 | completed 1 |
| S10 | B | 0 | 0 | 0 | 0 | — | 0 | completed 1 |
| S11 | B | 0 | 0 | 0 | 0 | — | 0 | completed 1, declined 1 |
| S12 | B | 0 | 0 | 7 | 1 | — | 0 | cancelled 2, completed 1, declined 1, dropped 1 |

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
