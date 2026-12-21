# Robust runtime implementation — 2026-09-20

User authorized end-to-end implementation in an isolated source checkout while
persona-integrate continues attention/composer work. Base: ece5c36. Branch:
codex/robust-runtime. No hardware/model sessions while the user is away.
Wake phrase: **Hey Loopy**. Sleep policy: **explicit only**.

2026-09-20 wake implementation overlay, based on integrated `b427d60`: the
approved microphone seam is native input -> mono 16 kHz PCM once -> shared
host/wake/Gemini observations. Legacy GPT input retains its separate 24 kHz
conversion when that consumer is selected. One SDK reader remains. Frame
sequence gaps are preserved across the observation hub; timestamps estimate
local receipt, not hardware exposure. This supersedes the historical 24 kHz
capture sketch in dual-live-architecture.md. Detection is phrase-based regardless
of external speaker or broadcast source, with Loopy's speaker suppressed. Human
recordings are for independent calibration and held-out testing; synthetic
validation alone never establishes room or physical acceptance.

The same overlay fixes packetization loss at the wake worker boundary. An ordinary
200 ms SDK packet produces ten canonical 20 ms frames synchronously; the prior
eight-frame queue reset the detector before it could warm up. `WakeService` now
defaults to 32 queued frames and independently limits queued samples to 10,240
(640 ms). Overload resets the detector/readiness and cannot silently stitch a
window across discarded audio. Status reports queued milliseconds and the bound.
The real-class ingress/service regression uses 20 synthetic SDK-sized bursts:
64,000 samples preserved, readiness after 2 seconds, zero overruns/discontinuities.
A four-packet 200 ms overload test reaches the sample bound far below the frame
count limit. This proves offline packet handling, not robot-microphone accuracy.

Wake training remains isolated from the runtime environment. The observed AMD
training dependency snapshot is `wake/training-amd-gfx1151.lock.txt` (retired; in git history at 139f75a),
with ROCm torch/torchaudio 2.11.0+rocm7.13.0. Commands use the dedicated training
interpreter and `/tmp/reachy-wake-training/env.sh`, which sets local driver/bin/cache
paths and is unrelated to credential `.env` files. The local 20-clip Piper pilot
measured CPU 8.32 s, warm GPU 74.77 s, cold GPU 145.78 s; use CPU for pronunciation
and generation, with classifier training measured separately. No auditory review
of those generated samples has occurred, and none of these timings establishes
corpus quality, held-out detection performance or on-bot acceptance.

Actual-speech parity overturned the cached wake frontend optimization: 75 noise
hops matched, while 125 synthesized-speech hops had maximum score error 0.0003248453, mel
error about 3.96 and embedding error about 5.17. Bundled mel ONNX normalizes using
whole-input `ReduceMax` / top-dB clipping; a 785 ms frontend window is not the
same computation as the complete 2-second context. Production therefore uses
upstream `predict()` on the full latest 32,000 samples every 1,280 samples (80 ms),
with one ORT intra/inter-op thread. Identity now records `full_window_predict_v1`
plus window/hop. Parity compares the same past samples, without a future
240-sample alignment or startup padding. Old cached speedup/CM4 estimates are
withdrawn. Corrected laptop probes matched 76 noise / 126 synthesized-speech hops
exactly; p95 step times were about 17.1/16.9 ms during concurrent checks, below
the 80 ms hop interval. This does not establish CM4 load or phrase acceptance.

## Contracts and ownership

- Keep the existing local Supervisor, RuntimeOutputs, AudioBridge and sole
  Motion.run writer. Separate speech generation from task lifetime. Barge-in
  revokes speech/gestures, while explicit task revision/cancellation invalidates
  that task. Sleep/fault revokes everything and confirms provider/job closure.
- A motor-transport connection failure latches application motion off, clears
  queued motion and holds the body state without changing torque. Keep healthy
  microphone/wake/voice and the status socket alive; normal microphone and
  identity/ownership health checks still decide whether the whole host must stop.
  Never replay a failed target. Since 2026-09-27 a link loss may be lifted only by
  the verified `MotionRecovery` (fresh SDK state, same hardware id, motors still
  enabled, still and agreeing measured pose), which re-seeds the one writer from
  the measured pose under a bounded budget; any other withdrawal still needs a
  restart. `--robot-outage wait` replaces the long-outage exit with a
  robot-unavailable state (cloud closed, wake paused, polling). See
  [network-blip-recovery](measurements/network-blip-recovery-2026-09-27.md).
  Expose a separate motion fault and bounded transport diagnostics, not raw
  exception messages/URLs.
- Gemini is the single live audio/vision provider. A new provider adapter owns
  transport startup/close and dispatch, not hardware. Receive control events
  without waiting for speaker admission; bounded audio overload faults/revokes
  a generation rather than silently evicting speech or starving cancellation.
- Immutable observations have local sequence, capture/receipt timestamps,
  freshness and pose provenance. One capture owner fans out to local attention,
  Gemini and selected worker context. Stale camera input withdraws vision
  capability without killing healthy voice. No camera-driven wake.
- Local host owns lifecycle, readiness, typed commands, configuration, output
  effects and media ingress. Camera ingress exposes an attention adapter seam;
  the concurrently developed tracker is not copied into this branch.
  The host exposes a Unix sidechannel;
  observing status cannot wake. Private socket, bounded packets/timeouts,
  command IDs/revisions, explicit accepted and completed facts.
- Jobs are bounded and independently scoped. Results return to the live owner
  through its adapter only when fresh. External effects require explicit task
  capabilities and idempotency; a worker cannot speak or write motors.
- Local wake detector uses the existing microphone stream, bounded off-loop
  inference and a model for the selected phrase. Missing/unevaluated custom
  weights must be reported, never replaced by another wake phrase. Manual wake
  remains a complete fallback. No arbitrary inactivity timer.
- Entry point defaults to an offline configuration preview. A separate script
  runs the complete synthetic rehearsal. Real devices/provider calls
  require explicit run configuration. The user-approved 2026-09-27 baseline
  uses an 800ms reserve and 500ms Live VAD silence; 1600ms remains configurable.
  Retain the 2500ms cap and 3000ms SDK queues. No gain/torque changes.

## Parallel implementation

Core worker: reachy_runtime.py, reachy_outputs.py and their tests.
Provider worker: loopy_gemini_runtime.py, loopy_observations.py and tests.
Platform worker: loopy_sidechannel.py, loopy_wake.py, wake/sidechannel scripts/tests.
Main: loopy_host.py, loopy_app.py, audio/motion adapter hooks, integration tests,
documentation and packaging. Coordinate interface changes before edits outside
the owned files. Do not edit persona/face-controller behavior.

## Layers implemented

| Layer | Code and contract |
| --- | --- |
| Local ownership | `reachy_runtime.py`, `reachy_outputs.py`: immutable scopes, bounded jobs/effects, final admission checks, retained cleanup ownership |
| Body and media | Existing `Motion.run`, `AudioBridge`, `reachy_media`; one writer, one mic producer, unchanged playback budgets |
| Sensor observations | `loopy_observations.py`, `loopy_devices.py`: latest-only video, sequenced PCM, explicit receipt estimates and separately sampled commanded pose |
| Live attention and tools | `loopy_gemini_runtime.py`: Gemini extended-thinking / Laomedeia, native search, split receive/admission, truthful changing capabilities; attended LOW default, MEDIUM/HIGH as explicit comparison options |
| Background work | Chord coordinator (`coordinator/`, `loopy_coordination.py`); the in-process `loopy_jobs.py` worker was retired on 2026-10-11 |
| Host control | `loopy_host.py`, `loopy_sidechannel.py`: explicit sleep, typed private control, bounded startup retention and safe result delivery |
| Local wake and deployment | `loopy_wake.py`, `wake/`, `loopy_app.py`, `deploy/`: configurable evaluated Hey Loopy model, manual fallback, network/local source adapters |

```mermaid
flowchart LR
    Mic[Single microphone ingress] --> Wake[Local wake detector]
    Mic --> Host[Host and Supervisor]
    Camera[Single camera ingress] --> Facts[Fresh immutable observations]
    Facts --> Gemini[Gemini Live]
    Facts -. selected snapshot .-> Jobs[Independent research tasks]
    Control[Private Unix sidechannel] --> Host
    Host --> Gemini
    Host --> Jobs
    Jobs --> Results[Versioned evidence at safe idle]
    Results --> Gemini
    Gemini --> Effects[Scoped output admission]
    Effects --> Audio[One AudioBridge player]
    Effects --> Motion[One Motion.run writer]
```

The Gemini side owns realtime perception and proposed responses. Background
work consolidates selected evidence and performs parallel research; it gets no
actuator or speaker handle. This avoids assigning ambiguous System 1/System 2
labels to control authority. Persistent memory, a behavior director, extra
gestures and recorded sounds remain deferred product layers.

## Cancellation and bounded failure

Conversation `Scope(epoch, revision)` changes on interruption; task
`TaskScope(epoch, task_id, revision)` survives it. Explicit revision/cancellation
rejects obsolete results even after a worker ignores cancellation. Sleep and
fault cancel every job and close the provider. A logical task correction that
supersedes evidence already sent to Gemini conservatively interrupts the live
generation: the API cannot identify which generated words depend on that task.
Unrelated jobs survive. Evidence already sent cannot be erased from model
context; a safe-idle notice marks it obsolete.

The receiver never awaits speaker admission. Native interruption clears the
local queue and revokes already scheduled speech. A local sidechannel interrupt
also quarantines subsequent remote PCM/tools until an explicit native boundary;
otherwise old speech could acquire the new local scope. Operator interruption
also sends priority `clientContent` with `turnComplete=false`: stop remote
generation without requesting a replacement reply. Repeated interrupts share
one deadline; an unsent stop is discarded when a native boundary arrives.
`turnComplete + IN_PROGRESS` is not such a boundary. A 10 s quarantine deadline
abandons a generation that never ends. HTTP speaker clear must return
success; local GStreamer branches must acknowledge flushing. These are transport
facts, not an acoustic latency verdict.

September27 capability correction: setup declares supported tools and stable
capability rules, never a transient waking-body/camera snapshot. Current notices
and tool results are authoritative; missing/pruned notices do not prove that a
declared tool is disabled. Refresh the latest capability facts at startup, after
completed IDLE interactions, on state changes and after a prompt-token decrease.
A token drop is a refresh hint, not proof of compression. Notices remain
latest-only, wait for IDLE and drained playback, and never request speech.
Runtime tool admission still checks the actual current capability independently
of the model's memory. This does not delay cloud opening until physical wake.

All mutation commands carry an expected epoch, including wake. Host epochs start
from a random 52-bit boot seed, so stale prior-process commands do not match a
new process. Request IDs are bounded and never evicted to make a replay valid.
At 4096 operator mutations a host refuses new IDs until an operator restarts it;
status still works. Provider call IDs, payloads, PCM, context, jobs, results,
wake buffers and worker concurrency have independent bounds. Overload is visible;
accepted scoped motion requests are not silently evicted by newer gestures.

Startup retains at most 8 s including the wake detector's 0.8 s preroll. The
host feeds it in order against provider capacity before current microphone
frames. Incomplete retention is discarded and the model is asked to request a
repeat. No startup audio is replayed across a disconnect. A Gemini goAway closes
the old owner before a fresh session, at most three automatic rollovers/minute.
This bounds a restart storm while permitting ordinary session-limit rollovers
through a long conversation.
Resumption handles are intentionally refused until call deduplication can be
transferred; the fresh session is told not to invent prior conversation context.
September27 E00 exposed an unavailable wake detector after that abandonment.
Known active-session Gemini transport loss, server protocol errors and interruption expiry now
have a narrow recovery policy: revoke, confirm all cloud/jobs closed, then enter
local sleep and re-arm wake. Request the ordinary tuck only if application motion
is still enabled. Do not reopen cloud automatically, replay revoked sleep tools,
clear a motion fault or change torque. Keep the last cloud fault visible in status.
This is a failure fallback, not an inactivity timeout; normal sleep remains explicit.
Unknown/core/output faults, failed cleanup and local identity/ownership/microphone
faults still require explicit recovery. A closing or failed owner never overlaps
a replacement. This change is offline-tested, not physically accepted.

Camera timeout retains one in-flight read, withdrawing vision until it returns.
It cannot accumulate competing readers. Capture time is a receipt-derived
estimate, not sensor exposure time; a contemporaneous commanded pose is not an
exposure-synchronized measured pose. Attention integration must preserve that
distinction. Motor tracking faults withdraw motion while allowing voice;
identity/ownership/microphone/core faults stop local service and preserve the
lock until owned resources close. App stop preserves torque/power, whereas the
explicit sleep command also requests a body trajectory when motion is available.

## Review-driven body corrections

The independent runtime/output review in the primary checkout confirmed two
commanded-path gaps at a76b0e4. This branch corrects them before live acceptance:
when reversing a wake from the shell, wind-down first centers/lifts with the
current antenna angles held, then performs the existing hold/tuck sequence.
Intermediate samples must preserve that ordering, not merely the endpoints.
After a provider fault has closed, an explicit sleep command may request
wind-down from HELD. Only the confirmed-closed cloud failures listed above also
request that transition automatically. All other faults hold. Local hardware/core
faults disable this application's motion capability and cannot be cleared by a
cloud sleep/wake command. These changes do not enable torque, alter gains, or
claim physical arrival or clearance.

## Reproduction and acceptance

Final isolated suite: **394 passed, 1 skipped**, with 14 existing deprecation
warnings. The skipped prompt-lab test depends on uncommitted `v11.md`, which is
not in this base. Changed Python files pass Ruff; 83 repository-wide findings
remain in untouched research scripts. Preview, complete rehearsal and whitespace
checks pass. The [offline evidence manifest](measurements/robust-runtime-offline-2026-09-20.json)
records the tested source hashes. No cloud or physical acceptance is claimed.

From the isolated checkout, with dependencies prepared:

```sh
.venv/bin/python loopy_app.py
.venv/bin/python tools/evaluation/simulate_robust_runtime.py
.venv/bin/python -m pytest -q
```

The preview and simulation read no credentials and contact no cloud or robot.
The simulation uses real host/provider protocol/audio/motion code, synthetic
PCM/video, a fake transport/device and a private temporary Unix socket. It checks
both cloud owners never overlap and only `Motion.run` writes fake targets.
The test suite adds delayed/failed closure, blocked speaker admission, timestamp
freshness, cancellation races and bounded overload scenarios. On this WSL host,
asyncio executor tests require the normal host process rather than the restricted
tool sandbox; do not mistake a sandbox thread hang for a robot regression.

[Operator and deployment instructions](../deploy/README.md) contain attended
run commands, sidechannel usage and the uninstalled local systemd template.
[Wake preparation](../wake/README.md) contains training/evaluation commands and
manifest checks. No accepted Hey Loopy weights exist in this checkout; pilot
weights are candidates only. The inference path is tested with synthetic
detectors and pilot-model parity; actual phrase
recall, false-wake rate and startup speech retention still need room testing.

Offline end-to-end: wake, ready, media, nod, interruption during blocked audio,
late tool cancellation, surviving/revised jobs, stale camera, failed/repeated
close, sleep during open, repeated wakes and authenticated sidechannel replay.
Observe fresh session epochs, zero obsolete writes, no worker actuator access,
bounded memory/queues, and confirmed cloud closure. Include runnable simulation
and operator commands. Run full suite and independent adversarial review.

Live camera/listening, physical tucked wake/sleep, acoustic interruption latency,
custom wake-word accuracy and combined on-robot load remain separate physical
acceptance items. Source portability and launch artifacts can be completed now;
do not claim those hardware verdicts from offline tests.

## Media failure and operator controls

Microphone/speaker service failures leave the control socket, coordinator and
single motion writer alive. Voice is latched unavailable until an explicit
restart; Sleep remains usable. Other fatal local-service failures retain their
existing shutdown behavior. Speaker-clear transport errors retry once on a
fresh HTTP connection, and never count as an acknowledged flush unless a
successful response arrives. See
[the timeout investigation](measurements/speaker-timeout-controls-2026-10-11.md).
