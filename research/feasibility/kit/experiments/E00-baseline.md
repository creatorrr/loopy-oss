# E00 · Establish a baseline we can measure

**Decision:** whether the available instrumentation can support any architecture conclusion. **Timebox:** 45 min screen +20 min attended calibration. **Prerequisite:** current repo access; attended portion separately scheduled with the operator present.

## Minimum setup

Pin the repo commit and record any working-tree changes, SDK version, host hardware, camera rate, local model build and network conditions. The inspected reference is `9182908516300002c72c7a46a074bbb444e2fe1d`; see [repo baseline](../REPO_BASELINE.md). Read current repo instructions before execution. Historical addresses, process states and approvals are not current observations.

Reuse the default offline preview and `scripts/simulate_robust_runtime.py`. Reuse existing audio diagnostics and motion traces. Add only missing timestamp hooks; do not build a second robot runtime. Record one camera owner, one speaker consumer and one motor writer. Use the current accepted playback and motion settings.

## Procedure

1. Run the repo's offline preview and synthetic runtime simulation. Save outputs and the command/commit in a run manifest.
2. Replay ten scripted evidence-to-proposal events with a no-op decision adapter. Distinguish input age, provider time and admission delay. Include one missing response and one intentionally late response.
3. During an attended session, record five audible starts, five interruptions and five known-good deliberate motions. Use loopback/external audio and video to compare logged events with physical events.
4. Check clock alignment at session start/end. Record a timestamp uncertainty budget; do not silently treat camera receipt time as exposure time.
5. Resolve model availability using synthetic text only. Record exact model IDs and versions; missing access is BLOCKED for that provider. Do not infer availability from a product name.

## Gate and artifact

Proceed when every event can be joined by IDs; terminal failures remain visible; repeated host timing differs from calibrated physical timing by a measured, reported offset; and residual alignment uncertainty is ≤50 ms for E06. This 50 ms is our proposed measurement requirement, not a robot specification. If only coarse timestamps exist, do decision-service screens but block physical synchrony conclusions.

Output: `run_manifest.json`, short baseline report, event traces and calibration offsets. No human-performance claim is made by the offline simulation. If instrumentation exceeds the setup allowance, record the exact missing hook and stop that branch.

**Evidence:** [R01](../sources/SOURCES.md#r01), [R04](../sources/SOURCES.md#r04), [R05](../sources/SOURCES.md#r05).
