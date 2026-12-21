---
name: reachy-motion-diagnostics
description: Diagnose Reachy Mini limp-head reports and weak or regressed motion, compare a known-good controller with current expressions, and validate motion with the user. Use for motor tracking and motion integration; use reachy-acoustic-loop for speaker continuity.
---

# Reachy motion diagnostics

## Routine development on the configured Mac

Use the [Mac partner](../../../docs/operation.md#mac-test-partner) under the
standing authorization in `agents.local.md`. Use `loopy check audio` to
verify the built-in devices, `loopy check voice` for a motion-disabled
conversation and `loopy check` for integrated play. Check the current
owner, clearance, actual faults and any newer stand-down. Keep the Mac mic
local. Compare audible output to the recorded app stream and commanded
movement to measured telemetry. Reserve owner feedback for how the play
feels or an actual change needed in the room.


Use this repository's measured baselines to distinguish command delivery,
motor response, test artifacts, and media startup failures. Read `AGENTS.md`
and `agents.local.md` in the repository first; the latter holds current robot
state and user authorization. Historical handoffs are evidence, not permission.

## Start with a useful comparison

The user prefers normal bounded use over keeping a repairable robot unused out
of fear of damage. Respect existing authorization for routine motion. Do not
turn every small following error into another approval gate or torque cycle.
Keep identity, ownership, physical clearance and actual fault checks. A change
in motor gains/current limits, torque recovery, or manual repositioning needs
authorization covering that action; a normal gesture approval is not that.

When told “it worked hours ago,” inspect that baseline before inventing ever
smaller/slower probes. Match pose, waveform, speed, controller and measurement
source. A tiny slow request at a sagged pose can undertrack while a normal nod
works. The original 12-degree capped nod measured a 13.15-degree range; its
later replay measured 11.08 degrees and the user saw it work. These are dated
observations, not guaranteed tolerances for every pose.

Distinguish daemon mode, raw torque-on registers, physical holding, and target
following. None substitutes for the next. Correct goal registers narrow a
delivery question; they do not certify mechanics or every historical command.
Use [diagnostic lessons](references/diagnostic-lessons.md) for the measurement
hierarchy, register interpretation, recovery confounds and comparison method.

## Existing tools (run from the repository root)

```bash
.venv/bin/python tools/diagnostics/reachy_session_status.py
.venv/bin/python tools/diagnostics/reachy_motor_readings.py
.venv/bin/python tools/diagnostics/reachy_known_good_nod.py                 # offline preview
.venv/bin/python tools/diagnostics/reachy_known_good_nod.py --expressions   # offline preview
```

The first two are read-only. The register helper checks model identity and
sends allowlisted READ packets through an endpoint whose name contains
`raw/write`; it does not write motor settings. Do not casually extend it with
writes. The replay helper loads the old controller from a pinned local commit,
or the current controller with `--expressions`, without changing the checkout.
It creates no media or model session and owns the sole motion writer.

For a bounded run under the current authorization, add `--apply-approved-test --output
/tmp/<unique-run>.jsonl`. The output file must not exist. Baseline replay
centers, checks comparability, nods once, then parks; expression mode runs
perk/notice/sulk/startle. These are real motions. The helper refuses disabled
motors and mismatched gains; it never enables torque, changes gains, or
repairs a failed preflight automatically. A stand-down overrides earlier run
approval. No physical test is appropriate while wrapping up a stopped session.

The helper's JSONL records requested and measured pose, per-motor goals,
positions, PWM/current and read timestamps. Sequential reads do not capture
simultaneous instantaneous peaks. On a guard failure it stops sending targets;
the robot retains its last target and torque. Verify the resulting state.

## Integrate without confusing subsystems

Test motion with `no_media` if speaker negotiation blocks an expression test.
Then test the actual app with speech; a motion-only pass says nothing about
voice startup. Preserve exactly one target writer and the normal clamps/slew
and watchdog. Check startup transitions: the app starts Live before attaching
its controller; capabilities must be supplied explicitly at that stage.
Expression demos must wait until startup settling stops overriding their output.

Use [live integration lessons](references/live-integration.md) for idle HTTP
connections, audio horizons, honest acceptance and stand-down. The user should
observe movement and hear speech before E2E acceptance is claimed. A brief
successful conversation does not prove long-run reliability.

## Evidence and handoff

Keep current state short in `agents.local.md`, reusable decisions here, and
dated findings in `research/handoffs/`. Store numerical telemetry when useful;
do not save room audio or credentials. Record failed runs as well as successes,
including whether failure happened before movement, during it, or after cleanup.
Do not attribute causality to another agent, a motor pair, or a torque cycle
without evidence. Optional peer review generates hypotheses, not robot data.

The session evidence is linked from
the September 19 wrap-up (retired; in git history at 139f75a).
