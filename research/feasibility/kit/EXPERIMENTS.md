# A short sequence, with explicit stopping points

The experiment is the smallest comparison that can change a design decision. Each timebox includes executing and reviewing a prepared test; a separate setup allowance covers missing instrumentation. Do not turn a feasibility spike into a new framework.

| ID | Question | Initial screen | Confirmation for survivors | Dependency |
|---|---|---:|---:|---|
| [E00](experiments/E00-baseline.md) | Can we trust timing and inherited evidence? | 45 min | 20 min attended calibration | None |
| [E01](experiments/E01-fast-decisions.md) | Which decision service belongs in the fast path? | 45 min | 45 min | E00 |
| [E02](experiments/E02-orientation.md) | What does orientation memory actually buy? | 45 min | 30 min | E00 |
| [E03](experiments/E03-input-fidelity.md) | Which raw cues must reach which layer? | 30 min | 30 min | E01, E02 |
| [E04](experiments/E04-turn-taking.md) | Can listening and interruption feel natural? | 40 min | 30 min | E00; E01 winner if used |
| [E05](experiments/E05-expressive-skills.md) | Are intelligent expressive skills sufficient? | 45 min | 30 min | E00 |
| [E06](experiments/E06-playback-timing.md) | Can speech and motion stay coherent under interruption? | 45 min | 30 min | E00, E05 |
| [E07](experiments/E07-slow-cognition.md) | Can slow cognition help without taking over? | 40 min | 30 min | E01–E03, E06 |
| [E08](experiments/E08-integrated-session.md) | Does the combination feel like one character? | 45 min | 45 min | E02–E07 qualified for selected roles |
| [E09](experiments/E09-learned-motion.md) | Does learned speech–motion generation earn its complexity? | 90 min | Separate follow-on only if justified | Conditional on E05/E08 gap |

E00–E08 screens total about six hours; their confirmations add about five hours. Allow **2–4 additional engineering hours** for adapters and timestamp hooks if the repo's existing harnesses do not suffice. E09 is optional. These are working estimates, not promises that physical setup or missing model assets can be solved in an afternoon.

## Three spirals

**Spiral 1 — grounding and reaction.** Run E00, E01 and E02. Screen all available providers on identical text packets. Test a deliberately small scene memory. End with one plausible fast service and one minimal orientation representation, or specific reasons to reject those roles. Keep a simple rules baseline even if a model wins.

**Spiral 2 — social and physical coherence.** Run E03–E07. Use the same small set of scenes across these cards, changing one factor at a time. Start offline or in shadow; then reuse one attended session for timing and skills. End with evidence about input fidelity, turn-taking, expression and the boundary between slow thought and immediate action.

**Spiral 3 — whole-character test.** Run E08 with at most two assembled candidates. Run E09 only if a specific expressive deficit survives better skill choice and timing, or if a ready learned model makes comparison unusually cheap. End with a component decision table and a final implementation brief, not a new list of unbounded research tasks.

## Selection rules

- The first screen eliminates clear mismatches. It cannot establish general household reliability.
- A confirmed result qualifies a component **for a prototype role in this environment**. Small samples and two familiar evaluators do not support population claims.
- A failed provider at 350 ms may still qualify for a slower semantic role. A failed geometry calibration does not disprove spatial memory.
- If a threshold is narrowly missed, permit one targeted repair and one fresh confirmation batch. More tuning returns the idea to a separately scoped research backlog.
- If both finalists are similar within uncertainty, choose the one with fewer failure modes and less hidden state. Cost breaks a tie only after fidelity and responsiveness.
- E08 is the gate to final design. Fill [the design handoff](templates/FINAL_DESIGN_HANDOFF.md) only with selected components and measured assumptions.

## Work that does not belong in these spikes

Training a foundation model; room-scale reconstruction without a demonstrated need; replacing the working motor or audio stack; adding multiple speech owners; speculative agent frameworks; changing controller gains, torque or firmware. E09 can estimate training/data needs; it cannot hide a training project inside a quick experiment.
