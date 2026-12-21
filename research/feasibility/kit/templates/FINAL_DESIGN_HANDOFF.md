# Final implementation design input

Status: NOT READY — complete after E08, or explicitly record which branches were blocked.

## Desired experience

State the concrete behaviors that met acceptance: listening, shared attention, expressive response, interruption and grounded memory. Include both appropriate action and appropriate stillness.

## Selected components

| Responsibility | Selected implementation/model/version | Evidence/gate | Rejected alternative and why |
|---|---|---|---|
| Sensorimotor loop | — | — | — |
| Live speech owner | — | — | — |
| Fast cue and attention decisions | — | — | — |
| Turn-taking and interruption | — | — | — |
| Expressive skill selection/execution | — | — | — |
| Playback/gesture coordination | — | — | — |
| Orientation and hot memory | — | — | — |
| Slow semantic refinement | — | — | — |
| Optional learned motion | — | — | — |

## Interfaces that the evidence requires

- Observable input fidelity by task; clocks, timestamps and uncertainty:
- Entity/evidence identity; world alignment and freshness semantics:
- Conversation generation, proposal validity and effect admission:
- One camera/speaker/motor authority and queue ownership:
- Speech/motion playback anchors and actual completion ledger:
- Cancellation, interruption, restart and unavailable-service behavior:
- Frozen physical envelope and validated targeting geometry:

## Implementation sequence

List the smallest vertical slice first, then the additions supported by experiments. Each item should name the existing repo integration point, acceptance evidence to replay and a concrete rollback behavior.

## Deferred questions

Separate unavailable artifacts from disproven ideas. List limitations of the dataset and local raters. Name additional deployment evidence required beyond this feasibility phase.

No component should be selected merely to fill a layer in the diagram. Three responsibilities can share a process/model if the measurements support it.
