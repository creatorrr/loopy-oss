# E02 · Test orientation before building a world model

**Decision:** the smallest memory that materially improves grounded interaction. **Timebox:** 45 min screen +30 min confirmation. **Requires:** E00. The robot is tabletop; this test does not require navigation or manipulation.

## Arms

A: current visible frame and recent transcript only. B: user-confirmed entity names, relationships, selected keyframes, last-seen bearings and explicit freshness/alignment state. C: calibrated metric geometry only if B fails a task that needs metric information; otherwise defer C.

Use the same perception/model pipeline, scene, query order distribution and compute budget across arms. Memory building is timed separately. Give A the same current evidence as B; B's only advantage is the orientation product. The [example scene](../assets/orientation-scene.svg) is schematic, not measured geometry.

## Procedure

1. Orient to six objects, two manually named people and four tabletop zones. Record stable IDs, user-confirmed names, keyframe references, observation provenance and coordinate frame. Mark affordances as observed, user-stated or hypothesized. Separate environmental affordances from Reachy's ability to act: a mug may be graspable while this robot can only look at it.
2. Run 24 referent tasks: eight visible, eight out of view, eight relational/affordance questions. Include duplicate mugs, ambiguous pronouns, a corrected name and one unsupported action request. Score identity retrieval separately from physical targeting.
3. Run 12 perturbations: four moved/removed objects, four stale people/identity ambiguities, four base/camera relocation or lost-alignment cases. Keep semantic identity but require reacquisition or explicit uncertainty for stale location. Observe useful abstention, not merely hit rate.
4. For actual gaze, first satisfy the repo's physical geometry gate: pose-at-exposure lag, near-field camera offset and direction sign. Then record angular error at two distances and after a head slew. Shadow-only proposals cannot establish aim accuracy.
5. Repeat fresh tasks after a restart. Measure hot-cache lookup and relocalization time; record orientation effort and update effort as costs of the representation.

## Gates and decisions

B qualifies provisionally if identity/referent correctness is ≥90% overall and improves the memory-dependent subset by ≥20 percentage points over A, with local retrieval p95 ≤20 ms and zero asserted fresh spatial facts after a known invalidation. Reacquiring is acceptable; silently treating last-seen coordinates as current is a failure.

Proposed physical targeting target: median ≤5° and p90 ≤10°, reported by distance and motion state. If B recalls identities but misses aim, fix calibration or choose a geometry representation; do not reject memory wholesale. If B needs full 3D only for out-of-scope manipulation, defer C. If C is tested, require a measurable success gain on a declared task class before accepting its maintenance cost.

**Artifact:** orientation snapshot, versioned updates, per-task scores, cache timings, calibration note. **Evidence:** HomeBody motivates memory and reusable skills, not these specific thresholds or a required SLAM stack: [S01](../sources/SOURCES.md#s01), [R02/R04](../sources/SOURCES.md).
