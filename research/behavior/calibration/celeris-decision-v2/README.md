# Celeris decision text calibration v2 — 2026-10-18

**Status: live-trial candidate, active use attended only.** Supersedes
[celeris-decision-v1](../celeris-decision-v1/README.md), whose gate
(addressed p>=0.85, act >=0.7) admitted nothing in the attended shadow trial.
Per the user's decision — prefer some behaviour, then dial down from live
evidence — v2 loosens to **addressed probability >=0.80, act concentration
>=0.65**. `--behavior-gate celeris` now selects these floors.

Offline replay over all 179 labelled captures (24 dev + 115 heldout + 40
fresh; all are selection data for v2, none validates it):

| Gate | Fired | Precision | Coverage | Admitted wrong |
|---|---:|---:|---:|---:|
| legacy | 54 | 1.0 | 0.50 | 0 |
| v1 (p>=0.85, act>=0.70) | 80 | 0.988 | 0.73 | 1 |
| p>=0.85, act>=0.65 | 85 | 0.988 | 0.78 | 1 |
| **v2 (p>=0.80, act>=0.65)** | 86 | 0.977 | 0.78 | 2 |
| p>=0.80, act>=0.60 | 91 | 0.956 | 0.81 | 4 |

Under v2, 0 of 30 `no_evidence` cases fire. The v1 trial's near-miss
correction (addressed 0.81, act 0.67) would be admitted by v2. The two
admitted-wrong captures include the assistant-echo case `f024`; watch for
self-reactions in the live trial.

## Dial-down procedure

Run active only while attended. If false cues appear, tighten in this order
(revert in the runtime gate mapping, restart, re-trial): first addressed
back to 0.85, then act back to 0.70. Record each live trial and the user's
verdict here. A new labelled set is required before any validation claim
for v2; routine (unattended) promotion remains a separate user decision.
