# E08 · Does it feel like one robot?

**Decision:** which qualified combination deserves final implementation. **Timebox:** 45 min screen +45 min fresh confirmation. **Requires:** selected roles from E02–E07; blocked optional components can be omitted explicitly.

## Compare at most two systems

A: frozen current baseline. B: the best coherent combination from earlier cards. If there are two credible new combinations, choose one in a matched replay before attended sessions. Avoid a combinatorial tournament.

Use the same character instructions, voice, scene and speech content for paired clips; use a common scenario script for live sessions. Do not make a candidate appear better by giving it a more charming persona or richer manual annotations.

## Session

Run two matched ten-minute sessions in randomized AB/BA order, then repeat on a fresh scenario set with the order reversed. Include: greeting after manual wake, a technical question, quiet thinking, a person addressing someone else, showing an object, an ambiguous “that,” moving the object, correcting a name, leaving/re-entering view, interrupting speech and resuming, and a planned slow-provider stall. Test base relocation only in a separate supervised segment so it cannot silently poison the rest of the comparison.

Capture enough annotated segments for 12 paired scene-level ratings. Use the rubric in [METHODS.md](../METHODS.md). Record every intervention, repeated phrase, missing reaction, false social signal, incoherent target switch and claim of an action never completed. Score silence/stillness as appropriate where intended.

## Gate

Qualify B for implementation if it meets the paired-rating improvement gate and median ≥4/5 on all four dimensions, preserves E04/E06 interruption and timing gates, and admits no stale/conflicting effects. Record actual sustained success counts, not only highlights. If an architecture wins subjective ratings but fails ownership/cancellation, it is not ready for integrated implementation.

Use [the decision register](../templates/decision_register.json) to mark each component independently. A combined-system failure should trigger a replay/ablation to identify the failing coupling, not automatically reject all its components. Permit one concrete repair; otherwise record INCONCLUSIVE or DISQUALIFIED FOR ROLE and stop.

## Handoff

Fill [FINAL_DESIGN_HANDOFF.md](../templates/FINAL_DESIGN_HANDOFF.md) with selected layer responsibilities, exact models/versions, hot-memory contract, admitted skill repertoire, measured deadlines, physical limits, cancellation semantics and unresolved risks. Attach evidence paths and rejected alternatives. That document becomes the input to final implementation design.

The expected result is one buildable configuration with known limits. This card does not certify unattended deployment or broad human preference from two familiar evaluators.
