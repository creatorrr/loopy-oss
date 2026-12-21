# Celeris conversational behavior v3 — 2026-10-18

This is an attended live-trial candidate. The user requested recent conversation
context and social reactions after the preceding live run produced 14 completed
reads and no gesture proposals. It keeps the v2 gates: addressed probability
at least 0.80 and act concentration at least 0.65.

The reader now receives an immutable snapshot of up to six confirmed prior
turns, at most 45 seconds old and 768 characters per turn. The current utterance
is separate. Context clears on interruption, sleep and scope change. The
`appreciation` act maps compliments, thanks and warm acknowledgment to the
existing small check-in motion. Confirmed assistant output is described as
such; the model still determines the addressee. Provisional/holding output
cannot authorize an action. Local/OpenAI schemas are unchanged.

On the same 16 development cases plus 30 existing no-evidence cases:

| Measure | Previous reader | Conversation v3 |
|---|---:|---:|
| Appropriate reactions / 9 eligible cases | 2 | 8 |
| Inappropriate gesture proposals | 0 | 0 |
| Gestures / 30 no-evidence cases | 0 | 0 |
| Median request time | 0.303 s | 0.306 s |
| 95th percentile | 0.316 s | 0.313 s |

One confirmed assistant question still abstained. A dance invitation remained
below the unchanged act floor. No additional gate or motion was enabled to
force either case through.

Replaying the first 14 turns of the recorded conversation produced five
isolated gesture proposals, including its question and compliments; the
original live run proposed zero. This does **not** establish five real gestures:
independent opportunities do not reproduce conversation-wide cooldown,
listening, actual playback timing or mechanical movement.

`cases.jsonl` contains synthetic development fixtures. `report.json` records
the comparison and capture hashes; raw API responses and recorded conversation
stay outside Git under `~/loopy-data/calibration/celeris-context-20261018/`.
These correlated examples are development evidence, not independent validation
or a general false-positive estimate. The profile binds the new schema and
excludes used fixture IDs from future held-out validation. Historical Celeris
v1/v2 calibration is rejected for this new schema; those artifacts are preserved.

205 focused offline checks passed across behavior, provider normalization,
host lifecycle, manager, and wake ingress, including the real composer (without
hardware), history isolation, correction/expiry, and an overall read deadline.
Ruff and diff checks passed. Loading and physical acceptance are tracked in
`agents.local.md`.
