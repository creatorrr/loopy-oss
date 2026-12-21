# E04 · Run report

Status: COMPLETED run; verdict pending operator (synthetic dev screen, level 3)

Run: `20260927-065536-E04-screen`

## Decision and frozen hypothesis

- Architecture role being tested: who owns yield/backchannel timing: native Live (A), local timing (B), B + fast semantic reader (C)
- What observation would disqualify it:
- Gate values frozen before confirmation: true_interrupt_recall >= 0.95; true_interrupt_precision >= 0.95; false_cutoffs <= 1 in 30 non-interruptions; own_voice_triggers 0 of >= 10 echo cases; backchannel_precision >= 0.90; backchannel_opportunity_recall >= 0.70; wrong_agreement reported as a distinct error; acoustic_stop_tail_p95_ms <= 300 (attended); paired_ratings general paired-rating gate (kit/tools/score_ratings.py)
- Source/protocol version:
- Prior evidence reused, with limits:

## Run and comparison

- Run manifest path/hash: manifest.json (case_set_hash and gold_hash inside)
- Exact baseline/candidate configuration: config.json: {"listen_threshold": 0.02, "listen_onset_s": 0.12, "listen_hangover_s": 0.7, "barge_threshold": 0.05, "barge_onset_s": 0.12, "barge_hangover_s": 0.3, "echo_tail_s": 0.5, "interrupt_min_s": 0.3, "bc_pause_s": 0.4, "bc_min_speech_s": 1.0, "bc_refractory_s": 2.0}; reader rules deadline 350 ms
- Independent scene count; repetitions separately: 24 episodes, 1 replay each
- Input modalities and evidence availability: mic PCM 16 kHz, playback intervals; C also transcript fragments/cues at their availability times; BLOCKED: package 'maai' not importable; the timing baseline stands in (nothing installed)
- Randomization/counterbalance:
- Training/development/confirmation separation:
- Preparation time and execution time:

## Harness summary (computed)

Harness-computed. Synthetic dev fixture (evidence level 3): exercises the contract, not the detector's real-room quality.

| Metric | A (Gemini Live, logged) | B (local timing) | C (B + rules reader) |
|---|---|---|---|
| True-interrupt recall | BLOCKED | 86% (6/7) | 71% (5/7) |
| True-interrupt precision | — | 67% (6/9) | 100% (5/5) |
| Onset→detection p50 / p95 ms (misses = ∞) | — | 440.0 / miss | 700.1 / miss |
| False cutoffs / non-interruptions | — | 3/11 | 0/11 |
| Own-voice triggers / echo cases | — | 0/3 | 0/3 |
| Backchannel precision | — | 50% | 50% |
| Opportunity recall | — | 100% | 100% |
| Wrong agreement (distinct error) | — | 0 | 0 |
| Disputed opportunities (reported separately) | — | 1 in 1 window(s) | 1 in 1 window(s) |

Acoustic stop tail and detection-to-stop: attended only (`e04 stop-tail`). Paired ratings: `kit/tools/score_ratings.py`. Gate checks per arm are in score.json; the verdict is the operator's.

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
