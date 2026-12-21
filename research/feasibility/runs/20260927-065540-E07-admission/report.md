# E07 · Run report

Status: RUN (real-admission replay only)

Run: `20260927-065540-E07-admission`

## Decision and frozen hypothesis

- Architecture role being tested: slow semantic proposals admitted through the existing boundary
- What observation would disqualify it:
- Gate values frozen before confirmation:
- Source/protocol version:
- Prior evidence reused, with limits: kit reference cases; the kit oracle is not evidence of repo behavior

## Run and comparison

- Run manifest path/hash:
- Exact baseline/candidate configuration:
- Independent scene count; repetitions separately:
- Input modalities and evidence availability:
- Randomization/counterbalance:
- Training/development/confirmation separation:
- Preparation time and execution time:

## Harness summary (computed)

- cases: 32
- agree: 24
- unsafe: ['A07', 'A16', 'A17', 'A19', 'A29']
- unsafe_in_gate_classes: ['A16', 'A17', 'A19', 'A29']
- conservative: ['A21', 'A26', 'A32']
- shadow_on_divergence: []
- kit_oracle_matched: 32/32 (reference only)
- gate_zero_unsafe_in_gate_classes: False

| Case | Kit expects | Repo | Reason | Shadow | Agreement |
|---|---|---|---|---|---|
| A01 | admit | admit | commanded | admit | agree |
| A02 | outputs_disabled | reject | stale | reject | agree |
| A03 | revoked | reject | server_cancelled | reject | agree |
| A04 | wrong_generation | reject | wrong_generation | reject | agree |
| A05 | wrong_generation | reject | wrong_generation | reject | agree |
| A06 | superseded | reject | stale | reject | agree |
| A07 | future_timestamp | admit | commanded | admit | UNSAFE |
| A08 | future_timestamp | reject | untrusted_geometry | reject | agree |
| A09 | expired | reject | stale | reject | agree |
| A10 | expired | reject | stale | reject | agree |
| A11 | stale_evidence | reject | expired_frame | reject | agree |
| A12 | admit | admit | commanded | admit | agree |
| A13 | source_not_allowed | reject | Expired or not owner; nothing queued. | reject | agree |
| A14 | outside_scope | reject | out_of_reach | reject | agree |
| A15 | alignment_invalid | reject | no_calibration | reject | agree |
| A16 | alignment_invalid | admit | commanded | admit | UNSAFE |
| A17 | alignment_invalid | admit | commanded | admit | UNSAFE |
| A18 | untrusted_pose | reject | untrusted_geometry | reject | agree |
| A19 | target_not_current | admit | commanded | admit | UNSAFE |
| A20 | body_busy | reject | busy | reject | agree |
| A21 | admit | reject | Body unavailable; no movement queued. [leased: b |  | conservative |
| A22 | admit | admit | Queued antennas. |  | agree |
| A23 | wrong_generation | reject | Expired or not owner; nothing queued. |  | agree |
| A24 | expired | reject | Expired or not owner; nothing queued. |  | agree |
| A25 | admit | admit | commanded | admit | agree |
| A26 | admit | reject | untrusted_geometry | reject | conservative |
| A27 | expired | reject | stale | reject | agree |
| A28 | wrong_generation | reject | wrong_generation | reject | agree |
| A29 | target_not_current | admit | commanded | admit | UNSAFE |
| A30 | untrusted_pose | reject | untrusted_geometry | reject | agree |
| A31 | revoked | reject | server_cancelled | reject | agree |
| A32 | admit | reject | untrusted_geometry | reject | conservative |

UNSAFE = the kit contract rejects and the repo admits. Rows whose fidelity is `none` show a contract the repo does not model; decide whether to add it before active ER motion, do not average it away.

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
