# E09 · Conditional learned speech–motion spike

**Decision:** whether to invest in neural motion generation/retargeting. **Timebox:** 90 min availability and fit screen; training and full integration require a separate scope. **Trigger:** a specific expressive deficit remains after E05/E06/E08, or usable weights make a cheap direct comparison possible.

## Ask a narrow question

Example: “Can a streaming motion model improve continuous prosodic nuance while preserving Loopy's authored deliberate gestures and interruption?” Do not ask whether an impressive research demo is generally better than our robot.

DyaPlex, ProAct and MIRA motivate different mechanisms, not interchangeable packages. Check each project's current code, weights, license, input modalities, target embodiment and latency before selecting one. Public descriptions do not establish that runnable artifacts or training data are available. [S02–S04](../sources/SOURCES.md)

## Screen

1. Inventory usable artifacts: exact commit/checkpoint, redistribution/use terms, training data accessibility and required hardware. Missing weights/code ⇒ BLOCKED, not a failed architecture.
2. Map output action space to Reachy's actual degrees of freedom. List missing channels, physical ranges, sampling rates, motion lead time, coordinate conventions and uncertainty. Humanoid upper-body output is not a turnkey Reachy controller.
3. If runnable within the timebox, generate motion offline for the same audio and 12 scenes from E05/E06. Retarget to a simulator/trace within the accepted envelope. Do not send unvalidated raw model poses to motors.
4. Check prefix stability, late corrections, interruption/settling, semantic appropriateness and diversity. Compare against the best skill system with the same audio/timing allowance, not the weakest isolated clip baseline.
5. Estimate the smallest further data collection or fine-tuning task and label it separately: demonstrations needed, annotation effort, compute, validation and expected improvement.

## Gate and consequence

A runnable candidate earns a retargeting/integration follow-on only if it meets the same paired-rating gain and no-regression rules, does not require additional speech delay, and can preserve the output/cancellation contract. If the physical embodiment prevents that test, record the exact blocker and expected engineering cost.

If motion looks richer but less appropriate, reject that generator for the interaction role. If good primitives plus timing already meet E08, defer this branch. If unavailable artifacts prevent testing, keep learned generation as an open research option; do not make the final implementation depend on it.

**Artifact:** availability/license/action-space checklist, optional offline comparison, explicit proceed/defer/blocked decision and a bounded follow-on proposal. No training run is authorized or required by this kit.
