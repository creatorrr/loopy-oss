# E01 · Qualify fast reasoning by role

**Decision:** local rules, Qwen, Luna, Jev or a specific Cerebras-hosted model for short interaction decisions. **Timebox:** 45 min screen +45 min confirmation; adapter preparation is separate. **Requires:** E00.

## Arms

R: simple explicit rules/lookup. Q: current local Qwen checkpoint. O: OpenAI Luna with explicit version and reasoning setting. J: pinned Jev model. C: pinned model served on Cerebras. Keep Gemini Live as the unchanged speech owner; none of these arms speaks or moves motors.

Start with identical text evidence packets, answer options and memory facts. For Luna, screen `gpt-6-luna` with `none` and `low` if accessible; if the intended comparison is the repo's older `gpt-5.6-luna`, label it separately. For all providers record the resolved ID. See [provider contracts](../PROVIDERS.md). Native images/audio belong in E03.

## Procedure

1. Use the 24 bundled cases to validate adapters and scoring. Send only `input`; keep `fixtures/gold/` out of prompts. Store complete normalized answers and terminal rows, including errors.
2. Measure cold start once, then interleave warm candidates at concurrency one. Freeze prompt and output policy after this screen. Do not choose the winner on these published fixtures.
3. Create 60 fresh episodes: 20 short cues/floor decisions, 20 referent/attention decisions, 20 ambiguity/staleness/correction decisions. Use representative local language and household context. Annotate acceptable answers before running. Include at least ten cases where abstention or reacquisition is correct.
4. Confirm the best two candidates and rules baseline. Group cue/attention deadlines at 350/800 ms; separate prompt-cache, image and reasoning settings. Repeat only the finalists under realistic camera/audio/local-GPU load.

## Gates

Use [the methods contract](../METHODS.md): ≥90% useful-by-deadline, ≥98% valid outputs, ≥80% useful in each critical stratum and no stale-effect admission. Report intervals, abstention coverage and conditional accuracy. The provider proposes; the output boundary independently checks freshness. High self-reported confidence cannot bypass it.

A reader earns a role only if it improves appropriate decisions over rules/native behavior without missing that role's deadline. Failure at 350 ms disqualifies the fast-cue role, not all use of that model. If no model beats rules, retain rules for the fast path and test semantic readers only in E07. If quality improves but speed does not, preserve the quality result and assign a slower role.

**Artifact:** one manifest per setting; complete results JSONL; scorer JSON; role-by-provider decision table. **Evidence:** [R03](../sources/SOURCES.md#r03), [S10–S12](../sources/SOURCES.md).
