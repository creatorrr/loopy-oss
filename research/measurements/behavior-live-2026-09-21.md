# Calibrated behavior trial — 2026-09-21

User requested an attended trial and confirmed upright posture, free head and
clear hands. Initial read-only check verified hardware configure-your-reachy, ready
backend/no errors, no managed app, free owner lock, enabled motor mode, volume100.
Source at launch: main98608bc (contains experimental mergeec9c13f).

Started local Distill Q6_K/n64 on8080/8090; loading took about six minutes.
Gemini LOW/Laomedeia was opened while loading finished; user was told local
reactions were not yet available. The first run reached engaged/awake with
camera, motion and tracking available and no reported local/health fault.

User reports: repeatedly saying "no speech" before the user spoke; tracking
was very slow. Interrupted speech, then stopped the app cleanly to apply fixes;
no torque/gain changes. Read-only recheck: correct identity, ready, free lock,
no managed app, motor mode enabled. Model service retained for quick restart.

Likely speech trigger found in code: capability and behavior-state notifications
were sent as realtimeInput.text, which counts as conversational activity. They
now use idle-only clientContent with turnComplete:false and an explicit internal
context label. Initial empty behavior state is not forwarded, nor is identical
state resent solely because an interruption changed the revision. Explicit
background task results and greetings retain their existing response behavior.

Protocol evidence: https://ai.google.dev/api/live#BidiGenerateContentClientContent
says clientContent interrupts any current generation, hence the existing idle
and playback guards remain required. turnComplete:false does not request a new
generation. This is a likely causal fix, awaiting the user's new listening verdict.

Tracking experiment: --tracking-speed24, default still18, allowed1–30deg/s.
Acceleration remains60deg/s²; 4Hz correction, 15Hz detection, freshness, comfort
zone, ownership and single writer are unchanged. New synthetic replay exercises
24deg/s tracking through the real composer without losing ownership.

Validation:180 focused provider/behavior/host/app/attention tests passed; changed
source Ruff passed. Physical timing/quiet-speech verdict pending on the retry.

Private runtime files (not recordings):
/tmp/loopy-live-20260921-calibrated/{app.log,app-retry1.log,behavior.jsonl,behavior-retry1.jsonl}
Private control socket: /tmp/loopy-live-20260921-calibrated/control.sock
Model loader/API owner: exec session39124, llama PID1170330 at launch.
First app session99521 ended0. Retry uses a ten-minute app limit and holds torque
on exit; it does not request tucked sleep or power-off.

## Retry verdict and queue repair

User confirmed quiet behavior and faster tracking: "yes and yes". Retain the
24 deg/s attended setting; default remains 18. User saw no new reaction to the
next conversational prompts. The success prompt was a poor acceptance script:
there is no celebration act in the current local catalog.

Retry trace: 18 finalized user observations, zero finalized user interpretations,
19 finalized assistant interpretations, zero proposed performances. All finalized
assistant interpretations failed the addressed gate. Confirmed user observations
were being overwritten in the single pending slot when assistant text followed
in the same provider receive batch. Protect pending user finals from assistant
observations and same-utterance provisional revisions; a new user utterance may
still supersede them. Preserve one active read, one pending item, expiry and
interruption invalidation. Regression replays provider events into the real broker
and verifies a completed user interpretation can produce a queued curiosity cue.

App retry1 was stopped via SIGINT to flush bounded metadata; no motor mode or gain
change. Distill retained. Next live check uses a direct question, not an absent
celebration affordance.

## Retry2: completed reads, subtle cue, static reported

User still saw no tilt and reported random static in retry1 and retry2. Retry2
was paused via owned SIGINT; motor mode/power unchanged. Its trace now contains
six completed user interpretations: three questions (addressed probabilities
0.7616, 0.2391, 0.8804); the last cleared both gates and generated a curiosity
performance with proposed/started/accepted/SDK-emitted/release events. This is
command-path evidence, not measured or user-accepted movement. The reused deadpan
pose rolls5 degrees at ease and2 while shy.

Synthetic exact prompt "Loopy, why does rain fall?" cleared the existing gate
with addressed probability0.9763 on the running local service. Keep the gate
unchanged for now. The success prompt classified agreement with insufficient act
concentration; it was not a useful visible-cue acceptance script.

Replace the curiosity mapping with a relative 12-degree roll gesture (4.8 while
shy),0.5s entry/1.2s hold/0.7s return. Tests run through the real composer at both
familiarity endpoints, verify roll amplitude and return, and preserve yaw/pitch.
Status now exposes existing audio counters, commanded pose and the last12
completed decisions/performance receipts, without transcripts or PCM. This allows
inspection during a run without a restart. Static remains unexplained; neither
a successful PCM admission nor these counters proves clean acoustic output.

Retry3 source validation:163 focused tests passed; Ruff and diff checks passed.

## Accepted cue and final stand-down

User: "tilt happened!!", then confirmed no static on that reply. This accepts
the visible curiosity cue and clean audio on that reply only. Later conversation
verdict requested separately. Retry3 trace has 12 completed user reads,
1 passing the gate, and one authored curiosity performance emitted.
The addressed-to-Loopy gate still suppresses most later reactions. It has not
been loosened silently.

At wrap-up the app had already exited1 with a sanitized RuntimeError. The
underlying service/error and final audio counters were not retained; do not
label this as timer expiry or a clean endurance pass. No restart performed.
Read-only stand-down at 2026-09-21T02:02:46+08:00: expected identity, daemon ready, no managed
app, free app lock, motor mode enabled. No torque/gain/power changes. Stopped
only trial-owned API1170320 and llama1170330. Independent wake training untouched.

Next work: retain structured local service failure codes and final audio stats
before cleanup, diagnose the unexplained exit/static, and tune conversational
addressing beyond an explicit-name prompt. Successful cue acceptance does not
close those issues. Summary JSON is adjacent; private metadata traces remain
in /tmp/loopy-live-20260921-calibrated/.

Final user verdict: "Reactions were missing or odd; no static." The later
conversation therefore did not pass reaction-quality acceptance. Earlier static
was not reproduced in these last turns; its cause remains unproven. User asked
for a sound-library test script; it is in comparisons/sound-emoji/. Sounds were
disabled throughout this trial, so they cannot explain the reported static.
