# E01 role-by-provider table

Computed from score.json. p95 needs ≥20 valid decisions per cell (else `insufficient`). The verdict column is for the operator after the manual gates in the card.

| Arm (provider / model / condition) | Role (deadline) | Useful-by-deadline | Wilson 95% | Valid | p95 decision ms | Δ useful vs rules | Verdict |
|---|---|---:|---|---:|---:|---:|---|
| rules / rules-e7b33be41abd / text | fast cue (350 ms) | 1.00 (8/8) | 0.68–1.00 | 1.00 | insufficient | — | operator |
| rules / rules-e7b33be41abd / text | referent/attention (800 ms) | 1.00 (16/16) | 0.81–1.00 | 1.00 | insufficient | — | operator |

## Critical strata (useful rate)

| Arm | attention | fast_cue | grounding |
|---|---:|---:|---:|
| rules / text | 1.00 | 1.00 | 1.00 |
