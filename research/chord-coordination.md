# Chord/Pi coordination — approved implementation, 2026-09-28

Frontend update: the user approved the [regular Pi UI extension](pi-operator-ui.md).
It replaces the bespoke console, which was retired on 2026-10-11 along with the
legacy and shadow modes (`--coordination` is now `off|chord`). This does not change backend ownership,
capability promotion or the research worker's tools. Model-proposed operator
mutations become explicit requests only after the user confirms in Pi.

The user approved the reviewed plan. This note supersedes the historical rule
that sleep cancels all cloud work: sleep closes live audio/video and invalidates
physical proposals, while explicitly requested research and bounded saved-context
cognition may continue. Full application stop closes both. No physical acceptance
or deployment is authorized by implementation.

Python remains the lifetime owner, media owner and sole motor writer. It launches
one headless Node coordinator; a detachable terminal console observes it. Chord
composes static services and Pi performs research/consolidation only. No worker
has shell, SDK, motor, speaker or wake tools. Existing geometry, persona, body
limits, audio budgets and local safety admission remain authoritative.

Versioned local policy grants bind one policy owner per utterance, without an
RPC on the immediate tool path. Reconnect cannot reinterpret an old utterance.
At 500 ms without heartbeat no new coordinator proposal is accepted; after 2 s
(or immediately on disconnect) ownership is withdrawn. Recovery requires a fresh
snapshot, new generation and 3 s healthy communication. Finite admitted effects
may finish; interruption, sleep and hardware faults retain stronger revocation.
Withdrawal downgrades an existing utterance to local primary-only admission for
its remainder. Recovery can grant Chord ownership only to a new utterance.

CoordinationProtocol v1 uses private same-user Unix sockets and 4-byte big-endian
length-prefixed strict JSON (64 KiB message limit). Python monotonic time is the
physical deadline authority. Reliable ordered control events and latest-value
telemetry have separate bounded queues; control gaps force resynchronization.
There is one shared JSON schema and cross-language fixtures. Chord does not own
transport authentication, persistence, budgets, or physical authority.

Durable cognition scopes (task id, revision, cancellation generation) are separate
from conversation epochs. Four tasks, at most one autonomous; 120 s and six model
steps by default. Simple research is one Responses search, complex work uses Pi.
Results are evidence with citations, never commands; delivery requires current
conversation relevance. Sleep does not auto-announce results on the next wake.

Automatic memory records provenance and distinguishes observations, facts and
inferences. Corrections supersede; forgetting invalidates complete local lineage,
queued results and consolidation inputs. Provider context needs a safe-idle fresh
session; local forgetting does not erase separately retained recordings/provider
retention. Persona canon is not editable by cognition.

Autonomous work begins after 60 s quiet or during explicit sleep, uses a deduped
evidence-driven agenda with backoff, and has a $20 Asia/Singapore daily ceiling.
Before each paid call reserve its maximum permitted model/tool cost, including
hosted search. Unknown prices/unbounded call shapes disable that route. Crash
reservations remain charged. Explicit tasks/live conversation are separate;
model-generated followups cannot exempt themselves. Pause cancels autonomous jobs.

SQLite WAL runs on a dedicated worker. Diagnostics retain 30 days or 1 GiB;
active tasks, memory, budget and deletion metadata have independent lifetimes.
Python retains a bounded degraded-event spool with explicit gaps. Media remains
in the existing private recording store, never in this repository.

Rollout: legacy (default), shadow (decisions only, no autonomous paid calls), chord
with per-capability promotion. Validate schema, real process recovery, stale work,
control overflow, budget races, memory forgetting, terminal cleanup and existing
regressions. Offline validation does not promote physical capabilities. Attended
validation must retain one writer/speaker, <=5 ms p95 loop-period increase and no
new >100 ms stalls. On-bot deployment and hot plugins are deferred.

## Verified research billing envelope

An optional dated card is checked in at
`coordinator/config/research-pricing-2026-09-28.json`. It expires October 5 and
applies only to the configured `gpt-5.6-luna` route. The model page publishes
$0.20/M input and $1.20/M output, with long-context multipliers 2x/1.5x and
cache-write multiplier 1.25x. The card deliberately uses upper rates $0.50/M
input and $1.80/M output. Web search costs $0.01/call plus model-rate content.
The worker bounds built-in calls to two, output to 1500 tokens, input bytes,
retries to zero, and nested paid calls to six. Its reservation includes repeated
model input and the documented 128k search context bound. Reservations are
conservative admission charges, not invoices. Unknown/expired cards fail closed.

Sources checked 2026-09-28: [model and multipliers](https://developers.openai.com/api/docs/models/gpt-5.6-luna),
[tool pricing](https://developers.openai.com/api/docs/pricing),
[search context limit](https://developers.openai.com/api/docs/guides/tools-web-search).
The installed official Responses SDK documents `max_tool_calls` as the total
built-in tool-call bound, not a per-tool limit.

Task origin is authored by the host, not accepted from model arguments. Operator
console/control tasks are explicit; Live-generated background tasks conservatively
use the autonomous budget. Thus a model-generated followup cannot mark itself
exempt. Recognizing a narrower class of spoken explicit requests would require a
separate trusted intent boundary; this version does not guess that exemption.
