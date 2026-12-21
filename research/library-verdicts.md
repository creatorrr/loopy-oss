# Library verdicts

Surveyed 2026-09-19 for dual live-model Reachy control. Python in this repo is 3.12.3 (Ubuntu `/usr/bin/python3.12`). See dual-live-architecture.md (retired; in git history at 139f75a) for the adopted backbone.

Do not adopt a rejected library as the control or stream backbone without updating this file.

## On-Pi face detection — MediaPipe 0.10.18, accepted 2026-09-20

User locked in **MediaPipe 0.10.18 on Python 3.12**, using the short-range
BlazeFace model. Preserve the model hash and measured dependency versions in
the [Pi benchmark](measurements/face-perf-2026-09-20/README.md). Initial input is
320×240, processing new frames only; the observed camera feed was about 10 Hz.
The benchmark demonstrated capacity for 15 detector calls/s under synthetic load,
not 15 distinct camera frames/s or tracking-quality acceptance.

0.10.35 has no official Linux ARM64 wheel; 1.0.1's available ARM64 binary failed
detector initialization on this CM4 because it required AES support. Custom
builds and additional detector comparisons are deferred. YuNet 320 remains a
measured alternative, not a second runtime detector or automatic fallback.

This settles the dependency choice for integration; no application dependencies
or production detector code were changed by this decision. Integration design:
[visual-attention-live-actions.md](visual-attention-live-actions.md).

Integration evidence, 2026-09-20: the full resolver rejects a single environment:
`reachy-mini==1.10.0` declares `numpy>=2.2.5`, while `mediapipe==0.10.18` declares
`numpy<2`. The benchmark had an isolated NumPy 1.26.4 environment and did not
resolve the SDK alongside it. Keep the accepted detector in one local child
process with its own Python 3.12 environment (`tools/dev/face-requirements.txt`).
The parent retains the SDK/NumPy 2 stack and sole motion writer. A fixed-size
frame plus timestamp goes over private pipes; only boxes/confidence return.
One inference is in flight, with timeout and owned cleanup. No new service,
cloud request, camera reader, or model authority. Combined worker overhead on
the Pi remains to be measured; prior benchmark figures do not include it.

## pystreamapi — reject

Package: `streams.py` (`from pystreamapi import Stream`). Java/Kotlin-style collection pipeline (`filter` / `map` / `for_each`), sequential or `ThreadPool` parallel, internally list-backed.

It is not an event stream, not an audio stream, and not a cancellation or backpressure primitive. Parallel mode would put a thread pool on the hot path, which Reachy’s one-`set_target()` rule forbids.

Use `asyncio.Queue` and async generators instead.

## Python subinterpreters — reject (on 3.12)

Observed on this machine:

```
import _xxsubinterpreters   # present: create, destroy, run_string, is_shareable
import _interpreters        # missing
import _interpqueues        # missing
import interpreters         # missing
```

PEP 734’s public API is `concurrent.interpreters` in **3.14**. Per-interpreter GIL exists since 3.12, but shareable types are scalars, `None`, and tuples of those. numpy, PyGObject, GStreamer, and `reachy_mini` stay in the main interpreter.

The bottleneck is WebSocket and Wi-Fi latency, not the GIL. If DSP ever needs isolation, use a process plus shared memory — not `_xxsubinterpreters`.

## py_trees — defer

Behaviour trees for medium-scale, not-realtime robotics decision making (~50–200 ms ticks). Authors: no parallel tree execution, no sharing between tree instances, mutable blackboard, low-latency safety lives *below* the tree.

Correct later as a ~100 ms policy tick that **emits** `Intent` values (layer 6). Wrong as the 50 Hz fusion loop. Never call `set_target()` from a tree node.

Revisit only when there are many competing behaviors (look-at vs nod vs idle vs lease). Until then a small state machine is enough.

## Also considered, not adopted

- **pystream-pipeline** — staged thread pipeline for CV throughput. Wrong latency profile; would multiply writers.
- **msgspec** — fine later for snapshot recording/replay. Frozen dataclasses are enough for layers 1–2.
- **Free-threaded CPython / PEP 805** — not this venv; do not plan around it.

## Chord/Pi — accepted coordination layer, 2026-09-28

User approved [Chord/Pi coordination](chord-coordination.md). This adds a laptop
Node child for static service composition, durable cognition and a separate Pi
terminal console. Python retains SDK/media, geometry, lifecycle, immediate local
admission and the sole motor writer. Chord is not an audio/motion stream backbone;
Pi has research/memory tools only. No hot plugins or on-robot migration in this
slice. `legacy` remains the default until attended capability promotion.

Operator UI update, 2026-09-28: [the regular Pi coding-agent extension](pi-operator-ui.md)
is now preferred over the bespoke console. Research-worker restrictions above
remain; the separate operator assistant can propose typed requests with user
confirmation. This is a UI extension, not hot replacement of robot services.
