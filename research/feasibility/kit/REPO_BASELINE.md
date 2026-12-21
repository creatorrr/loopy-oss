# Existing Reachy work to reuse

Inspected 27 September 2026. Reference commit: [`9182908516300002c72c7a46a074bbb444e2fe1d`](https://github.com/creatorrr/reachy/commit/9182908516300002c72c7a46a074bbb444e2fe1d). Repository material is private/account-dependent. This is a read-only planning snapshot, not a claim about the current physical robot, running processes or uncommitted local work.

## Reuse points

| Existing component | Use in these experiments |
|---|---|
| `loopy_app.py` default preview | E00 offline configuration check; no device/cloud session |
| `scripts/simulate_robust_runtime.py` | E00/E07 synthetic host, provider, audio and writer rehearsal |
| `research/structured-reads/` | E01 local Qwen typed decision service and existing evaluation machinery |
| `loopy_fusion.py`, `loopy_er.py` | E02/E07 grounded bundles, geometry/freshness checks, shadow proposals and generation fencing |
| `scripts/er_experiment.py` and ER measurement notes | E03/E07 synthetic cloud/reconnect comparisons; inherited evidence only |
| Existing motion diagnostic and acoustic-loop skills | E00/E05/E06 physical timing and known-good motion, when attended execution is authorized |
| `research/expressive-motion.md` | E05 current motion intent and accepted constraints |

## Frozen baseline for comparisons

The primary app uses Gemini Live for speech and local face tracking. One camera reader, one speaker consumer and one `set_target()` writer remain the output owners. The app is Python/asyncio, with SDK `reachy-mini==1.10.0`; the MediaPipe worker has a separate environment from the NumPy 2 parent. Preserve that separation rather than installing a competing vision stack into the main environment. [R01](sources/SOURCES.md#r01)

Keep the accepted **1600 ms playback reserve, 3 s SDK queues and 2.5 s admitted-audio cap** fixed. Do not silently discard speech to make a latency graph look better. Head/body paths are exclusive. Requested gestures retain their path; replacements brake first; cancellation holds the resulting pose instead of snapping back. Continuous breathing and speech bobbing are disabled in the current primary runtime. Do not revive the old additive-motion sketch. [R01](sources/SOURCES.md#r01)

The historical `research/dual-live-architecture.md` is explicitly superseded in important respects. It is not evidence to restore simultaneous model ownership by actuator partition or older queue settings. Likewise, the README still describes an optional local behavior controller while later ER notes drop that controller for the ER baseline. This kit reopens Qwen as a **candidate proposal service**, not as a second active authority. Current `agents.local.md` and the later fusion/handoff notes govern a future test checkout. [R01/R02/R04](sources/SOURCES.md)

Current baseline motion examples in the repo include 18°/s following and 60°/s² acceleration; a later attended note accepted 24°/s in a particular trial. Record actual configuration and keep it constant within each comparison. No gain, torque, current or firmware adjustment is part of this kit.

## Inherited evidence, with its limits

- ER rings 0–2 are implemented, with a synthetic ring-1 cloud experiment. The final synthetic measurement reported 18/18 transcript-arm and 16/18 audio-arm timeline steps, with zero wrong admitted looks. These are **previous repo results**, not results from this kit or real-room acceptance. [R02/R05](sources/SOURCES.md)
- The same record reported final median speech-end-to-look times of 3.1 s for transcript and 2.4 s for audio in its synthetic setup. These motivate measuring end-to-end delay and keeping ER out of immediate reflexes; they are not provider-independent latency guarantees. [R05](sources/SOURCES.md#r05)
- The first attended ER handoff is shadow-only. It explicitly requires physical measurements of pose-at-exposure/lag, near-field aiming, direction sign and partial-utterance behavior before active ER motion. This kit does not waive that gate. [R04](sources/SOURCES.md#r04)
- Local Qwen structured-read benchmarks already exist. Their prompts, cache state and synthetic test set differ from the confirmation set proposed here. Reuse the infrastructure; do not carry their accuracy/latency forward as a current robot result. [R03](sources/SOURCES.md#r03)

## Commands and execution boundary

From a prepared checkout, these documented commands are offline:

```sh
.venv/bin/python loopy_app.py
.venv/bin/python scripts/simulate_robust_runtime.py
```

Do not run the whole repository test suite merely to create this document bundle. During later code changes, use the repository's required gates and targeted checks for the modified paths.

Attended robot/cloud startup is intentionally left to the current repo handoff. `--no-motion` still permits media/cloud activity. `--no-camera` disables cloud video but does not disable local face tracking; avoiding camera capture requires the corresponding local-tracking flag too. The app starts asleep and uses explicit sleep/manual wake in this baseline. A graceful process stop closes resources while preserving torque/power; it is not a command to tuck the head. [R01](sources/SOURCES.md#r01)

Existing Google media consent in the repo has a specific scope. It does not automatically extend to every newly benchmarked provider. Begin new-provider screens with this kit's synthetic text. No private addresses, credentials or household recordings are included in this bundle.
