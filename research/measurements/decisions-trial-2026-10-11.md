# Local read lifetime repair and Decisions trial — 2026-10-11

The user requested a local saturation fix and a comparison with OpenAI Decisions
before choosing which work to offload. Existing enrollment images and recorded
turns were explicitly authorized for this trial.

The local HTTP endpoint continued computing after callers timed out. Requests
now carry a lane and deadline. Behavior and identity each admit at most one
active read; the global four-read limit remains. Expired/disconnected requests
retain admission and their model slot until the current forward returns, then
stop before another inference step. This is cooperative cancellation, not GPU
preemption. Waiting for a slot also observes cancellation.

Four async/thread lifetime tests passed. Combined provider, behavior, identity
and manager checks passed (152 tests including the final two routing cases).
Ruff and diff checks passed. The unrelated synthetic-video fixture now supplies
valid JPEG bytes instead of a placeholder rejected by current video encoding.

Restart `d5d1c848-e82a-4088-ae90-1d355c157067` loaded the repair at revision 21,
session `20261011T131558Z-managed`. A real local cancellation probe saw a
replacement rejected with 429, maximum active=1, then active=0, expired=1,
busy=1. Loopy stayed asleep without a host fault.

## Matched trial

Checked the [official guide](https://developers.openai.com/api/docs/guides/decisions)
and [schema](https://developers.openai.com/api/reference/python/resources/decisions/methods/create).
The adapter uses `/v1/decisions`, `gpt-6-luna`, typed predicates/choices, no
automatic retries, and the existing project key. Provider confidence remains
separate from entropy concentration calculated from the returned distribution.
This does not establish calibrated behavioral safety.

Cases were frozen before calls: one completed example per available
act/role/addressed group in `research/behavior/heldout.jsonl` (10 cases), and four
completed user turns from `20261011T130255Z-managed`. Provider order alternated.
The 15-second observation timeout is separate from the production 1.5-second
behavior deadline reported below.

| Workload | Local Qwen | OpenAI Decisions |
|---|---|---|
| 10 labeled behavior cases | 10/10 labels; median 0.768 s; 9/10 within 1.5 s | 8/10 labels; median 0.403 s; 10/10 within 1.5 s |
| 4 recorded turns, unlabeled | 4/4 answered; median 0.375 s | 4/4 answered; median 0.230 s |
| 3 rotated enrollment queries | 3/3 matches; median 1.943 s | 3/3 matches; median 0.301 s |

OpenAI classified the labeled joke and play invitation as questions. Recorded
act labels agreed on 3/4: agreement, not accuracy. Each enrollment image was
removed from the references while serving as the query. These are correlated
images of one person, not independent face accuracy or stranger/false-accept
tests.

Single overlapping-call smokes, behavior/face seconds respectively:
- Local/local: 1.616 / 2.182.
- Local/OpenAI: 1.516 / 0.194.
- OpenAI/local: 0.381 / 1.210.

These mixed samples do not establish tail latency. One earlier synthetic API
request took 4.976 seconds. Provisional recommendation: local behavior plus
OpenAI faces, followed by an attended trial. No live provider migration was
made during comparison. Independent provider settings are implemented for the
user's choice; OpenAI behavior remains Shadow-only.

Reports without raw images or transcript text:
`~/loopy-data/trials/20261011-decisions/comparison.json`,
`~/loopy-data/trials/20261011-decisions/recorded-comparison.json`, and
`/tmp/loopy-local-cancellation-probe.json`. Gallery pixels and recorded
conversations remain outside Git.
