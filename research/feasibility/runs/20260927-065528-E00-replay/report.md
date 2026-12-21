# E00 · Run report

Status: RUN (replay part only)

Run: `20260927-065528-E00-replay`

## Decision and frozen hypothesis

- Architecture role being tested:
- What observation would disqualify it:
- Gate values frozen before confirmation:
- Source/protocol version:
- Prior evidence reused, with limits:

## Run and comparison

- Run manifest path/hash: manifest.json, sha256 eb84b8bd9552841b…
- Exact baseline/candidate configuration:
- Independent scene count; repetitions separately:
- Input modalities and evidence availability:
- Randomization/counterbalance:
- Training/development/confirmation separation:
- Preparation time and execution time:

## Harness summary (computed)

- every_event_joins: pass
- missing_reply_is_terminal_timeout: pass
- late_reply_rejected_at_admission: pass
- revoked_scope_rejected: pass
- others_admitted: pass
- intervals_separated: pass

| Episode | input age ms | decision ms | provider ms | admission ms | terminal |
|---|---:|---:|---:|---:|---|
| R01 | 40.083 | 60.238 | 60.224 | 0.206 | admitted |
| R02 | 120.059 | 150.35 | 150.328 | 0.199 | admitted |
| R03 | 20.143 | 30.21 | 30.188 | 0.26 | admitted |
| R04 | 300.054 | 90.273 | 90.254 | 0.195 | admitted |
| R05 | 60.063 | 250.473 | 250.456 | 0.264 | admitted |
| R06 | 45.063 | 120.456 | 120.339 | 0.2 | admitted |
| R07 | 50.059 | None | None | None | decision_terminal:timeout |
| R08 | 70.068 | 80.287 | 80.268 | 0.187 | admitted |
| R09 | 55.048 | 701.892 | 701.876 | 0.189 | rejected:stale_expired_or_not_owner |
| R10 | 35.074 | 200.757 | 200.742 | 0.19 | rejected:stale_expired_or_not_owner |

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
