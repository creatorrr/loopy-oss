# The architecture we will try to falsify

**Three layers operating concurrently over shared, grounded state, with one output admission boundary.** Layers describe different responsibilities and deadlines; they do not require three models, three processes, or a serial chain of inference.

![Proposed three-layer architecture](assets/three-layers.svg)

| Layer | Proposed responsibility | Evidence that earns it a place |
|---|---|---|
| 1 · Sensorimotor | Capture, local tracking, acoustic playback, motion execution, immediate interruption and fault handling | E00/E06: measured physical timing; E07: independent continuity under cognition stalls |
| 2 · Interaction core | Addressedness, floor ownership, social attention, expression selection, voice/body coherence and short commitments | E01/E03/E04/E05: grounded decisions and appropriate behavior at useful deadlines |
| 3 · Cognition and memory | Orientation, entity memory, slow semantic interpretation, goals, corrections and longer tasks | E02/E07: useful memory and semantic improvements without stale effects |

Sensors can feed every layer that needs their fidelity. A transcript may serve a fast classification task while raw audio still reaches the live speech model. A hot memory view can serve a local lookup while selected keyframes reach a vision model. Do not force all perception through text or make an immediate reflex wait for cognition.

The key research motivations are complementary: HomeBody motivates memory plus feedback-driven skills; streaming social-robot work motivates separate timescales and coherent motion; expressive non-humanoid work motivates intentional motion. None establishes this complete design on Reachy Mini. [S01–S08](sources/SOURCES.md)

## Shared state hypothesis

Use an inspectable snapshot with entity IDs, evidence IDs, capture/receipt times, world-frame version, conversation generation, uncertainty and an execution ledger. Distinguish **observed**, **remembered**, **inferred**, **queued**, **executing** and **completed**. A proposal cites the evidence and generation it used. Admission rechecks its relevance immediately before a physical effect.

The included [orientation example](fixtures/orientation_example.json) and [admission cases](fixtures/admission_cases.jsonl) are proposed contracts. They are not a replacement schema for the existing fusion code.

Orientation has two products:

- A durable semantic inventory: identity, user-confirmed names, relationships, observed or hypothesized affordances, selected keyframes and provenance.
- A fast runtime view: currently grounded targets, recent observations, current coordinate alignment, freshness and a bounded retrieval result.

Losing sight of a mug should preserve its identity. It should not preserve an unqualified assertion that the mug is still at an old coordinate. Relocating the robot invalidates spatial alignment until relocalization; it need not erase semantic memory. People require user-confirmed identity; the first test can use manually assigned IDs rather than face recognition.

## Decisions we intend to make

| Hypothesis | Experiments | If supported | If not supported |
|---|---|---|---|
| H1 · Concurrent timescales work | E06/E07/E08 | Keep three responsibilities with one effect boundary | Diagnose shared scheduling/resource coupling; simplify before adding models |
| H2 · A fast learned reader improves interaction | E01/E04 | Use best qualifying service for explicit decision classes | Keep immediate rules/native live behavior; move readers to slower/shadow roles |
| H3 · Orientation helps enough to justify state | E02 | Choose smallest adequate cache; measure lookup, freshness and relocalization | Retain current perception plus keyframes; defer richer mapping |
| H4 · Rich cues matter beyond text | E03 | Preserve raw cues or extracted timing features where gains survive deadlines | Use lighter packets for that task only |
| H5 · Intelligent expressive skills are sufficient | E05/E08 | Build a small feedback-driven repertoire and continuous orchestration | Identify whether missing vocabulary, timing or motion generation caused the gap |
| H6 · A playback clock and short commitments produce coherence | E06 | Schedule against actual playback; cancel obsolete future accents | Fix timing/queue observability before investing in new motion models |
| H7 · Slow semantics improve the character | E07/E08 | Keep slow proposals with evidence, expiry and cancellation | Narrow/defer that role; do not let it become a blocking dependency |
| H8 · Learned motion materially improves fidelity | E09 | Scope a separate retargeting/data spike with a measured gain | Defer learned generation; absence of weights is BLOCKED, not falsification |

## Expression hypothesis

Compare feedback-driven skills against isolated tools/clips before choosing a jointly trained model. A skill has a purpose, target, entry conditions, progress feedback, exit/cancel behavior and an observed outcome. Possible skills: acknowledge without agreement, yield the floor, establish shared attention, investigate a referent, deliberate nod and settle after interruption.

Preserve the existing exclusive head/body path. Coherence does not require summing concurrent head trajectories. Independent antenna cues can accompany the path if admitted. A single interaction intention can coordinate speech, head and antenna behavior through the existing writer.

No provider wins by claiming a high confidence number. No visual controller wins by producing an angle without current geometry. No motion generator wins by looking expressive in isolation but becoming impossible to interrupt.
