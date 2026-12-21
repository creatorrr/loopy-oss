# Reachy

This repo is a Reachy Mini hackpad. Upstream SDK, docs, and agent skills are vendored as a git submodule at `vendor/pollen-robotics/reachy_mini`.

## Keep the submodule present

`vendor/pollen-robotics/reachy_mini` is the [pollen-robotics/reachy_mini](https://github.com/pollen-robotics/reachy_mini) checkout, pinned at v1.11.0 to match the client SDK in `pyproject.toml`. Have it present before following any Reachy Mini skill or writing robot code:

```bash
git submodule update --init --recursive
```

Bump the pin only together with an SDK upgrade and its checks (`git submodule update --init --remote --recursive`, then commit the new SHA). Do not edit files under `vendor/` unless contributing a patch back upstream.

## Follow upstream agent instructions

Read and follow the vendored guide (this is the same file as upstream `AGENTS.md`):

- Local: [`vendor/pollen-robotics/reachy_mini/AGENTS.md`](vendor/pollen-robotics/reachy_mini/AGENTS.md)
- Upstream: https://github.com/pollen-robotics/reachy_mini/blob/main/AGENTS.md

Paths in that file (`skills/`, `docs/`, `examples/`, `ts/`, `src/`) are relative to the submodule root: `vendor/pollen-robotics/reachy_mini/`. Each vendored skill is loaded through a wrapper at `.agents/skills/<name>/SKILL.md`.

## Ship the personal companion

Use [the v1 decision register](plan.md). The target is the owner's existing
Mac and Reachy. Start with `loopy play`, pause with spoken sleep, and put it
away with `loopy end`. Keep the strongest working option in that path.
The owner selected GPT-Live 1.2 with Marin for Play, with Gemma v62, Chord
and Robotics ER. Keep Gemini 3.8 available for rollback and Duplex in the
simulator. The next expressive model trains independently of release work.

## Source navigation

Python lives in `src/loopy/`; tests in `tests/`; utilities in `tools/`.
Start with `docs/architecture.md` and `docs/development.md`.
Do not restore old root-level Python imports when changing source.

## Local research (this repo)

Notes in [`research/`](research/) constrain concurrency, streaming, immutability, and multi-model control for *this* hackpad. Read them before choosing libraries or control topology. They overlay Pollen skills; they do not replace them.

- Index: [`research/README.md`](research/README.md)
- Library verdicts (pystreamapi rejected, 3.12 subinterpreters rejected, py_trees deferred): [`research/library-verdicts.md`](research/library-verdicts.md)
- Loopy character (Snoopy base, WALL-E overlay): start at [`research/personality/README.md`](research/personality/README.md); canon is [`research/personality/hexaco/loopy-profile.md`](research/personality/hexaco/loopy-profile.md). No product surface (prompt, log line, string) may name either source character.
- WSL microphone (no ALSA card; Pulse `RDPSource` or Windows relay): [`research/wsl-microphone.md`](research/wsl-microphone.md)
- Architecture feasibility experiments E00–E09 (kit vendored verbatim, harnesses, runbooks, decision register): [`research/feasibility/README.md`](research/feasibility/README.md). Verdicts are the operator's; harnesses only compute gates.
- Local decision service (typed yes/no, choice, score answers in about 0.5 s from a local Qwen; consumed over HTTP, never hosted on the robot): [`research/structured-reads/README.md`](research/structured-reads/README.md). To build against it use the [structured-reads](.agents/skills/structured-reads/SKILL.md) skill.

Do not re-litigate those verdicts in a session unless new evidence is written into `research/`. Live-model work is a laptop Python client with one `set_target()` fusion loop and partitioned actuator ownership — not a JS Hugging Face Space, and not two threads calling the SDK.

## Live conversation protocols

For GPT-Live start with the [client delegation RFC](research/gpt-live-1.2-rfc.md)
and [Play evidence](research/measurements/gpt-live-1.2-play-2026-12-20.md).
Local code owns requests. Keep body receipts silent and tied to the single
writer. Include measured observations when available and explain interrupted,
failed or timed-out movements. Keep ordinary sway and continuous tracking local.
Use [Gemini Live Duplex](.agents/skills/gemini-live-duplex/SKILL.md) for Live Interactions v1beta and [Gemini 3.8 Live](.agents/skills/gemini-3-8-live/SKILL.md) for BidiGenerateContent.

## Physical testing and lessons

- Optimize ordinary Play for fun and readability. The owner accepts normal
  mechanical wear. Give a nod a clear dip and rebound, let a shake travel,
  and leave room for stillness. Avoid shrinking or slowing gestures just to
  spare the toy. Honor requests for subtlety, holds, interruptions and stops.
  Keep people clear and use the actual motion and fault limits below.
- Standing authorization covers independent bounded voice and motion checks
  whenever Reachy is available during development. Use `loopy check` and its
  [Mac partner modes](docs/operation.md#mac-test-partner). A fresh prompt or
  an observer is unnecessary for routine checks. Honor newer stand-downs,
  other owners, clearance, actual faults and recording consent. Never claim
  subjective acceptance from telemetry.
- Prefer one useful integrated interaction and focused regression tests.
  The historical research checklist is diagnostic material. Avoid repeated
  tiny probes. Keep the single writer, motor fault checks, measured tuck,
  torque verification and hardware limits. Normal Play does not authorize
  recovery experiments, gain, current or firmware changes.

- Current robot state, stand-down and user restrictions live in `agents.local.md`.
  Keep one concise current snapshot there; chronology lives in git history and
  dated notes under `research/measurements/`.
- For limp-head reports, weak motion or controller regressions, use
  [reachy-motion-diagnostics](.agents/skills/reachy-motion-diagnostics/SKILL.md).
  Compare the known-good movement early, matching posture and waveform before
  escalating repeated tiny probes or changing gains. The user prefers ordinary
  bounded robot use over excessive caution; preserve real fault/ownership checks.
- Separate command acceptance, actual motor targets, measured movement and the
  user's observation. A steady hold is not proof of tracking; passing tests are
  not physical acceptance. Do not blame parallel work without a causal timeline.
- Keep motion-only diagnostics independent of media startup. Then use the Mac partner to
  check the actual voice and motion app. Preserve one motor writer throughout.
- For audible cutoffs, use
  [reachy-acoustic-loop](.agents/skills/reachy-acoustic-loop/SKILL.md). Zero dropped
  frames does not rule out an application guard terminating a conversation.
- Application stand-down does not mean torque off or power-off. Report those
  states explicitly; an upright head can still require enabled motors to hold.
