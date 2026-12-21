# Loopy feasibility experiments (E00–E09)

The kit from 27 September 2026 asks one question per card: which part of the three-layer hypothesis
(sensorimotor · interaction core · cognition and memory) earns a place on this robot, and in which role. This folder
turns the ten cards into things you can run at the desk against the real Loopy code.

- [`kit/`](kit/README.md) is the kit **verbatim** (protocols, fixtures, stock scorers, templates, sources).
  `kit/SHA256SUMS` still verifies (`python3 kit/tools/validate.py`); never edit it. Start with
  [kit/EXPERIMENTS.md](kit/EXPERIMENTS.md) and [kit/METHODS.md](kit/METHODS.md).
- [`experiments/`](experiments/) holds one runbook per card: the commands, what you do physically, what gets written,
  which gates are computed and which stay manual.
- [`loopy_feasibility/`](loopy_feasibility/) is the harness code. It imports the app's modules; nothing in the app
  imports it.
- `runs/` receives every run (manifest, JSONL, scores, a seeded report). Raw audio, video and images are ignored by git.
- `decision_register.json` is the working copy of the kit's decision register (`run.py register show|set`).

No verdict is recorded yet. E00 had its first attended runs on 2026-09-27 (verdict pending, see
[experiments/E00.md](experiments/E00.md)); E07's ER shadow and ER-on robot sessions are written up in
[experiments/E07.md](experiments/E07.md). Every other experiment is **NOT RUN**.

## Run it

Everything goes through one entry point from the repo root:

```sh
.venv/bin/python research/feasibility/run.py --help
.venv/bin/python research/feasibility/run.py e01 run --help
```

### Offline, any time (no robot, microphone, camera or network)

```sh
R=".venv/bin/python research/feasibility/run.py"
$R e00 offline && $R e00 replay           # baseline rehearsal; ten events through real admission
$R e01 run --provider rules               # scorer and trace plumbing (rules on smoke cases is not evidence)
$R e02 screen                             # orientation memory arms A/B on the synthetic tabletop scene
$R e03 screen --provider rules --reps T,F --ablate
$R e04 screen                             # turn-taking arms on synthetic dev episodes
$R e05 simulate                           # skills through the real Motion writer, no robot
$R e06 replay                             # playback-clock accent scheduling, horizon sweep
$R e07 admission && $R e07 stall          # kit admission cases through the real boundary; fault injection
$R e09 action-space
```

### At the desk

Follow the kit's three spirals. ⚠ marks steps that need the robot, a microphone, a camera or a paid API; each runbook
lists the exact commands, and robot-facing commands print their plan unless given an explicit flag.

1. **Spiral 1 — grounding and reaction.** [E00](experiments/E00.md) (⚠ `e00 models`, ⚠ `e00 app-trace` + `e00 record`
   + `e00 calibrate`), [E01](experiments/E01.md) (⚠ paid/local providers, fresh 60-episode set),
   [E02](experiments/E02.md) (⚠ tabletop scene, perturbations, aim trials after the ER geometry gates).
2. **Spiral 2 — social and physical coherence.** [E03](experiments/E03.md), [E04](experiments/E04.md),
   [E05](experiments/E05.md), [E06](experiments/E06.md), [E07](experiments/E07.md): replay or shadow first, then one
   attended session reused for timing and skills.
3. **Spiral 3 — whole character.** [E08](experiments/E08.md) with at most two systems; [E09](experiments/E09.md) only
   if a specific expressive gap survives.

Record each verdict with `run.py register set EXX --status ... --evidence runs/...`, then `run.py register handoff`
drafts the final design input from the QUALIFIED entries only.

## What the harnesses add to the repo, and what they do not change

- **Timestamp hooks without app edits.** The app records no playback schedule, stop request or motor-writer tick
  timing. `e00 app-trace` runs the unchanged `loopy_app` with class-level wrappers that log after each original call
  (`loopy_feasibility/app_trace.py`), and refuses to start if a hook point has moved.
- **Provider adapters** for rules, local Qwen (structured reads), OpenAI Luna, hosted Jev and one exact Cerebras
  model, with one timing contract: evidence-ready before serialization, request-sent from an httpx request hook,
  terminal after local validation or at the wait limit, no retries.
- **Session recording** (`session_recorder.py`, `session_pollers.py`, `record_session.sh`): every stream of an
  attended run is kept under `~/loopy-data/sessions/` for debugging and training (user policy, 2026-09-27);
  media and transcripts never enter git.
- **Host-clocked recording** (`capture.py`) and waveform analysis (`audio_analysis.py`) so acoustic events share the
  host monotonic clock, with an explicit uncertainty budget.
- Held fixed within every comparison: the playback reserve (the app's `--playback-reserve-ms`, default 800 ms since
  2026-09-27; the kit froze 1600), 3 s SDK queues and the 2.5 s admitted-audio cap (the manifest reads all three from
  the source), exactly one `set_target()` writer, no gain/torque/firmware change, no vendor edits.

## Findings from offline development runs

These come from real repo code but synthetic inputs. They are contract findings, not architecture verdicts.

- **E07 admission port** (the kit's 32 cases through `Embodied.on_calls`, `RuntimeOutputs` and the Supervisor):
  24 agree. Five are UNSAFE because the repo has no counterpart for the contract: a future-stamped proposal is not
  checked (A07); there is no world-frame version, so base relocation never invalidates a look (A16, A17); admission is
  bundle-bound and never rechecks that the target is still present (A19, A29). Three are conservative: an antenna cue
  cannot start while a PRIMARY nod holds the beat channel (A21), and the quiet-head gate needs 100 ms of pose
  coverage after exposure (A26, A32). Shadow and `on` agree on every spatial case.
- **E07 fault injection**: zero stale looks across delays up to 5 s, superseding speech, late and out-of-turn replies,
  socket loss and an interrupt mid-stall; writer p95 within 0.2 ms of the no-ER baseline; the deliberately blocking
  positive control is detected.
- **E00 replay**: every scripted event joins by ids; the missing reply ends as a terminal timeout row; the late and the
  revoked proposals are rejected by the real `Supervisor.claim_effect`.
- **Instrumentation gaps the tracer and recorder now cover**: no audible-offset or stop-tail measurement existed, and
  the 50 Hz writer's tick timing was not recorded. The acoustic-loop skill's WebRTC path does not await
  `bridge.output(...)` (`.agents/skills/reachy-acoustic-loop/scripts/acoustic_loop.py:275`); it is not used here.

## What is still manual or blocked, and app changes that would unblock it (not made)

- **E02** has no object detector feeding the memory: what the camera sees is annotated by hand, and relocalization is
  declared by the operator. Using the daemon IMU (`/api/state/imu`) to invalidate alignment when the base moves would
  make A16/A17-style invalidation automatic.
- **E04** arms B and C run offline only: yielding live needs a controller that proposes to `Supervisor.interrupt()`, and
  confirmation episodes use the laptop mic until the app offers an opt-in WAV tap of the robot's 16 kHz stream.
  MaAI/VAP is not installed, so that component reports BLOCKED.
- **E05** can only run arm A live. Arm B inside the app needs a way to hand a purpose to `skills.Orchestrator` (for
  example a sidechannel `perform` command) and a scripted speech source that keeps the configured playback reserve. The skill cards
  avoid `stop`/`behavior_still`, which drive the head to the zero pose rather than holding it.
- **E06** attended arm B needs `Motion.express`/`submit` to accept a start time and accent proposals to be logged;
  until then it runs in replay and in shadow over `app-trace` events.
- **E07** contract gaps listed above (future timestamps, world-frame version, target presence) are design choices for
  the ER layer, not harness work.
- The E04/E06 stop tails from `e00 calibrate` include the recorder's own capture delay until E00 stores a measured
  acoustic offset with `capture.with_calibration`.

## Tests

`test_feasibility_*.py` at the repo root run offline with the normal suite (149 tests;
`.venv/bin/python -m pytest -q test_feasibility_*.py`).
