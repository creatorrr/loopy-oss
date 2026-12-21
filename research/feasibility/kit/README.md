# Loopy: qualify the architecture before building it

Prepared 27 September 2026 · Reachy Mini · fidelity first

**Start with ten bounded experiments. Keep the three-layer design as a hypothesis; select its components only after they earn a place.** This kit contains protocols, original synthetic fixtures, offline scoring tools, source notes and decision records. No new robot sessions, provider benchmarks or human studies have been run for this kit. Every architecture verdict starts as **NOT RUN**.

Open [START_HERE.html](START_HERE.html) for the overview, or read [the experiment sequence](EXPERIMENTS.md). The [architecture hypotheses](ARCHITECTURE_HYPOTHESES.md) describe the questions, not a final implementation specification.

## What we are trying to learn

1. Can fast decisions grounded in current evidence improve interaction within a useful deadline?
2. How much orientation memory is necessary: names and keyframes, bearings, or a metric 3D map?
3. Can feedback-driven expressive skills, synchronized with actual speech playback, feel natural enough?
4. Can slower reasoning improve behavior without stalling listening, tracking or interruption?
5. If an expressive gap remains, is a learned speech–motion model feasible and worth the investment?

We will judge coherence, social appropriateness, grounded correctness and physical timing before cost. Responsiveness is part of fidelity. A cheaper or faster system that feels worse does not win.

## First session

- Run E00 to establish trustworthy timing and freeze the current baseline.
- Screen the decision candidates in E01 using the included synthetic cases; replace these with fresh, locally representative cases for confirmation.
- Run E02 with one tabletop scene and an orientation cache. Measure what persists correctly when objects disappear, move, or the robot is relocated.
- Stop after each card's timebox. Record **QUALIFIED FOR PROTOTYPE**, **DISQUALIFIED FOR ROLE**, **INCONCLUSIVE**, or **BLOCKED**. Missing weights or account access are blockers, not evidence against an architecture.

See [METHODS.md](METHODS.md) for the measurement contract and [REPO_BASELINE.md](REPO_BASELINE.md) for the existing runtime and its constraints.

## Offline quick start

Python 3.10+; standard library only. Run these commands from this extracted folder:

```sh
python3 tools/validate.py
python3 tools/self_check.py
python3 tools/score.py fixtures/decision_cases.jsonl examples/synthetic_results.jsonl --out examples/synthetic_score.json
python3 tools/check_contracts.py fixtures/admission_cases.jsonl
python3 tools/score_ratings.py examples/synthetic_ratings.jsonl
```

These commands have no network, credential, microphone or robot access. The example results are deliberately fabricated to exercise failure handling; they are **not benchmark evidence**. Provider adapters, robot instrumentation and real recordings must be connected in the existing repo following the experiment cards. This kit does not implement a replacement robot runtime.

For adapter preparation, `python3 tools/export_inputs.py fixtures/decision_cases.jsonl` emits a reproducibly shuffled list of case IDs and observable inputs. Send only each row's `input` to the provider. Use [RESULT_FORMAT.md](templates/RESULT_FORMAT.md) to normalize outputs. The case IDs remain local join keys; the exporter never reads gold labels.

## Contents

| File or folder | Purpose |
|---|---|
| `EXPERIMENTS.md` | Order, timeboxes, dependencies and first-day stopping points |
| `experiments/E00…E09` | One protocol per architecture question |
| `ARCHITECTURE_HYPOTHESES.md` | Three-layer hypothesis and decisions each result changes |
| `METHODS.md` | Deadlines, ground truth, clocks, scoring and uncertainty |
| `REPO_BASELINE.md` | Pinned repo evidence and reuse points |
| `PROVIDERS.md` | Qwen, Luna, Jev and Cerebras comparison contract |
| `fixtures/` | Synthetic decision cases, gold labels, fault cases, orientation example, session scripts |
| `tools/` | Local validators, decision scorer, admission reference check, paired-rating scorer |
| `templates/` | Run manifest, result format, experiment report, decisions and final-design handoff |
| `sources/` | Primary references, source limitations, machine-readable register |
| `assets/` | Original three-layer diagram and synthetic orientation scene |

Thresholds in this kit are **proposed engineering acceptance criteria**, not established human-perception constants. Freeze or revise them before opening confirmation results. No research asset, third-party weight or household recording is redistributed.
