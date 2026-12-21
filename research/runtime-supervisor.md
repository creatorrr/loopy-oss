# Local session supervisor

Robust host update, 2026-09-20: [robust-runtime.md](robust-runtime.md) now wires
this core through a real Gemini adapter, with offline end-to-end validation.
2026-10-11: the in-process job API (`start_job`, `TaskScope`, task revision and
`take_results`) was removed with the legacy coordination path. Background research
runs in the chord coordinator. Job sections below are historical.
The operator host supplies a random initial epoch to distinguish process boots.
The earlier staged implementation plan below is historical; live/physical
acceptance remains separate.

2026-09-20: user approved the next offline slice of
[the runtime roadmap](loopy-runtime-roadmap.md). The robot remains occupied by a
separate experiment. No live-provider integration or hardware activation here.

Consumer/body update, 2026-09-20: `reachy_outputs.RuntimeOutputs` now binds this
core to `AudioBridge` and `Motion`, exercised with fake providers/devices. Local
wake/wind-down routines and SDK-derived baselines are in
[body-lifecycle.md](body-lifecycle.md). Production provider selection/wiring and
physical acceptance remain pending. The original implementation plan below
records the earlier supervisor-only slice.

## Implementation plan

- Add a standard-library-only `reachy_runtime.py`; import must have no I/O.
- Keep all state changes on one asyncio event loop. Publish frozen snapshots,
  scope tokens, effect requests and job outcomes. No SDK handle in this module.
- Implement ASLEEP / OPENING / ENGAGED / CLOSING / FAULT, deduplicated wake,
  explicit sleep, fresh session epochs and request revisions on interruption.
- Allocate a provider handle before async open, retain it through cleanup, and
  require idempotent close. Keep late opens/jobs tracked after a timeout. A fault
  cannot become ASLEEP or start another session while closure is unconfirmed.
- One primary may propose speech/motion effects. Background jobs can return
  results but cannot acquire those output channels. Bound queues and job slots;
  reject expired, repeated and stale effects at admission and consumption.
- Simulate provider startup, shutdown, faults and cancellation with asyncio
  events. Exercise sleep-during-open, ignored cancellation, stale results,
  interrupt races and resource cleanup; then run existing offline regressions.
- Add a runnable offline demonstration and document the adapter contract. Keep
  the production app, media scheduler and expression composition untouched.

Wake phrase, idle timeout, provider choice, detector wiring, sidechannel transport
and a full background-work engine remain outer layers. This slice establishes
their lifecycle/ownership boundary without choosing those policies.

## Implemented interface

`reachy_runtime.Supervisor` accepts a synchronous, I/O-free provider factory.
Importing the module or reading `snapshot` never wakes the robot or opens a
connection. Call commands on the same asyncio loop; a sidechannel/SDK callback
from another thread must marshal onto that loop. No new dependencies were added.

| Method / value | Meaning |
| --- | --- |
| `wake()` | Start one fresh session or acknowledge an already opening/engaged one; refuse during cleanup |
| `sleep()` | Revoke current work and begin closing; an explicit call after failed cleanup retries the retained handle |
| `interrupt()` | Revoke conversation speech/gestures and return to listening; preserve jobs/results. Adapters must also quarantine late remote generation packets. |
| `snapshot` / `wait_for(predicate)` | Frozen current state / cancellable observation without cancelling the supervisor |
| `offer(Effect)` / `next_effect()` | Bounded semantic output queue; current primary only, deadline and ID checked |
| `permits(effect)` / `is_current(scope)` | Recheck immediately before consuming a result or dispatching an output, including after any await |
| `note_speaking(scope, source, speaking)` | Report actual output activity; a queued request alone is not speaking |
| `start_job(id, work, timeout=..., task_id=..., task_scope=...)` | Start bounded text work; callbacks receive independent `TaskScope` |
| `revise_task(id)` / `cancel_task(id)` / `is_task_current(token)` | Invalidate one task and its late results/effects independently of conversation interruption |
| `claim_effect(effect)` / `revoke_effect(id, scope=...)` | Exactly-once direct admission and selective cancellation through the consumers |
| `cancel_job(id)` / `take_results()` | Request cancellation / collect completed, failed, cancelled or expired outcomes |
| `fail(scope, reason)` | Current session adapter reports failure; older epochs cannot affect a new session |
| `bind_output_revoker(callback)` | One synchronous nonblocking revocation barrier, called before a scope change returns to its caller |
| `aclose()` | Dispose, prevent future wakes and await bounded cleanup; inspect the returned snapshot for confirmed closure |

`Scope(epoch, revision)` separates session lifetime from user-request lifetime.
An interruption changes the revision; a new wake changes the epoch. A transport
fault belongs to its epoch even after a user correction. Effects belong to both
numbers. Results use `TaskScope(epoch, task_id, revision)`, whose revision changes
only on task correction/cancellation. Effect IDs deduplicate within a conversation
revision; task history survives barge-in, including after consumption.
Dedup history is bounded and refuses new work when full; it does
not evict IDs and risk replay. Active jobs plus unread outcomes share the job
capacity, so unread results are never silently discarded to make room.

`Source.PRIMARY` owns the prototype's speech and semantic motion channels.
`Source.BACKGROUND` cannot acquire either. This is an internal app contract;
the future sidechannel must authenticate/map callers to capabilities itself.
An accepted effect means queued, not dispatched or physically completed.

## Provider and worker contract

The factory must not acquire resources. Its returned handle implements:

```python
async def open(self) -> None:
    ...  # Acquire transport(s); return only once the provider is ready.

async def run(self) -> None:
    ...  # Supervise I/O until cancellation; unexpected return/raise is a fault.

async def close(self) -> None:
    ...  # Idempotent; close all resources even after a partial/failed open.
```

Close may race open/run. The supervisor cancels those operations, attempts close,
waits for them to settle and closes again if an operation was still pending when
the first close began. This catches an open that allocates a transport after
cancellation. A close error retains the handle for an explicit cleanup retry.

A timeout publishes FAULT, removes output rights and refuses another wake. The
cleanup task remains owned while awaiting late work; it is never detached or
automatically replayed. Cleanup completing later confirms resource closure but
does not silently resume the conversation. Use a fresh wake or explicit sleep.
Python cannot forcibly stop a cancellation-resistant coroutine; FAULT honestly
reports that limitation instead of claiming ASLEEP. `aclose()` and context exit
can return while such cleanup remains tracked: inspect `resources_closed` before
the hosting process exits. Local idle/motion loops must be owned outside this
provider lifecycle so a provider fault does not kill them.

Workers own their awaited cloud calls and must clean those up before returning
from cancellation. Jobs that suppress cancellation continue consuming a slot;
late values are discarded. Failed jobs return only the exception type in their
outcome. Internal exception handling copies only exception types into snapshots;
callers of `fail(scope, reason)` must supply a non-sensitive reason code rather
than exception text. No transcript/audio logging is added by the module.

## Output integration boundary (implemented offline)

`RuntimeOutputs(runtime, audio, motion)` installs one revocation barrier and
channel-specific permission checks. It does not open any device or provider.
The existing consumers now carry immutable leases: `PCMFrame` retains an
`Effect` and local generation; `Intent` retains its motion `Effect`. Unbound
legacy use still works. Once bound, unscoped/cloud-background output is rejected.

The supervisor revokes synchronously on interruption, sleep and faults, before
a caller can enqueue a fresh reply. The player cancels its current capacity wait
and every blocked queue put, joins those operations, then clears PCM, HQ state,
future speech envelopes and SDK playback. New producers wait behind that flush.
Cancelling a caller waiting for the flush does not cancel the owned cleanup.
Failure keeps output unavailable; the host must join `audio.finish_flush()`
before disposing media. The final GStreamer admission checks the lease again
after every capacity retry. Queue horizons/reserves were not changed.

The motion tick checks queued and active leases and clears old recorded moves,
held poses, gaze/antenna overrides and expression cues on revocation. Local mood
and familiarity remain. Only the existing `Motion.run()` writes SDK targets.
`watch()` observes snapshots without consuming semantic effects or job results;
it requests local wake/wind-down transitions and holds position on a fault.

Ordinary valid motion admission is not revocation: a nod can coexist with a held
pose/gaze and current speech prosody. Leases replace conflicting semantic
channels only. Expiry releases the channel only if the original behavior still
owns it, preserving a newer local speech beat or pose. Completed/preempted takes
transfer their base lease to the held endpoint. Full per-axis speech/gesture
blending and physical smoothness tuning belong to the attention/expression work.

Provider adapter contract:

- Retain the original effect/scope across all awaits; never relabel a late result
  with the current scope. Feed a whole audio generation with one SPEECH effect,
  using `await outputs.speech(effect, pcm)`. A different lease requires explicit
  revocation; receiving a new packet/ID never implicitly cuts off prior speech.
- For semantic motion, `offer()`/`next_effect()` provide the single queue and ID
  deduplication; pass a consumed MOTION effect to `outputs.motion(effect)`.
  Its value names an existing action/expression; optional value/intensity stay
  subject to the existing validation. Body routines have separate local methods.
- Run `outputs.watch()`, `audio.playback()` and the existing sole `Motion.run()`
  as supervised local siblings. Keep them outside the cloud provider lifecycle.
  Any sibling failure must close the provider; do not detach tasks. On teardown,
  close the supervisor, join `audio.finish_flush()`, then dispose local media.
- `resources_closed` describes cloud resources/jobs. Body snapshot ASLEEP
  describes a commanded pose. Neither is a motor-mode or physical-arrival claim.
  Bind to freshly initialized, quiescent consumers before opening a provider;
  attaching holds its supplied initial pose until an explicit wake. Thus even
  the first wake follows the lift/unfurl routine from a head initially in shell.

The shared interruption code replaces the comparison script's private player.
The main app and comparison shutdown also join its flush. Their provider event
mapping is otherwise separate from this new runtime binding. A local flush
cannot establish that previously sent RTP is silent: the SDK asks the daemon to
clear its queue but swallows HTTP errors. Acoustic latency/remote acknowledgment
need later live validation; offline tests do not claim hardware cancellation.

Keep the existing single microphone consumer and sole motor writer. Do not create
another player/motor loop in a provider adapter. The real adapter still needs
its own protocol state machine, provider acknowledgment and live acceptance.
An idle/absence policy must call `sleep()` explicitly; this core does not guess a
sleep timeout or treat every quiet interval as disengagement.

The concurrent [comparison checks](measurements/live-voice-motion-2026-09-20/results.md)
reported a GPT cutoff and identified transcript-triggered playback clearing as
a suspect adapter behavior. Do not use transcript arrival alone to flush PCM;
it may be delayed relative to newly queued speech. The supervisor's explicit
`interrupt()` contract is not evidence that any particular provider event is a
valid interruption signal. That mapping still needs provider-specific testing.

## Run offline

```bash
.venv/bin/python tools/evaluation/simulate_robust_runtime.py
.venv/bin/python -m pytest -q test_runtime.py
.venv/bin/python -m pytest -q test_body.py test_outputs.py
.venv/bin/python -m pytest -q
```

The simulation prints snapshots for wake, duplicate wake, correction with a late
job, sleep and a fresh wake. Assertions verify that old motion/results cannot
replay and every fake provider is closed. It has no network, SDK, microphone,
model or credential imports. Default pytest discovery now includes both runtime
and comparison tests alongside the existing application suite.

## Validation recorded 2026-09-20

Consumer/body slice: **226 passed**, 14 existing GI/pkgutil warnings, including
24 new regressions for body paths, revocation and expired-queue capacity. Both
offline demos and changed-file Ruff pass. No model/hardware session or physical
pose acceptance in this slice. Prior supervisor-only evidence follows.

- 34 supervisor tests passed, including late startup after sleep, sleep and ready
  in the same loop tick, duplicate wakes, cooperative and resistant cancellation,
  expired/stale results, output ownership, bounded queues, close failures and
  cancelled observers/callers.
- Full default suite: **202 passed**, with 14 existing GI/pkgutil deprecation
  warnings. The full suite ran outside the restricted sandbox because of the
  previously reproduced thread-executor shutdown hang there; the new standalone
  supervisor tests also pass inside the sandbox.
- Offline simulation, changed-file Ruff and documentation link checks passed.
- No hardware/model session, provider integration, new dependency, staging,
  commit or push was performed for this slice.
