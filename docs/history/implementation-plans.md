# Plan

## Live context compaction — 2026-11-01

Planned: [implementation plan](../../research/live-compaction-2026-11-01/plan.md).
The user agreed to transcript-plus-selected-image reconstruction, a protected
recent tail, explicit delivery/unfinished-work records, and sequential handoff
as the first integration. The [completed smoke tests](../../research/live-compaction-2026-11-01/smoke/README.md)
establish small-scale historical-image uptake and promising frame selection;
they do not establish production cutover or audible continuity.

Implement in reviewable slices: source/cursor contracts; acknowledged storage
and immutable interaction blocks; deterministic shadow reconstruction; bounded
correction-aware frame selection; controlled provider replacement with buffered
input; integrated and attended acceptance. Preserve Python's sole motor writer,
the coordinator's state ownership, existing recording retention and guarded
resumption. No new Live history-search tool. Keep warm overlap, raw-audio replay
and older-history summarization as evidence-driven follow-ups. This entry records
the requested plan only; no application implementation or deployment has started.

## Complete cognition integration — 2026-10-26

Implement the user's request to finish plans 1–4 and push main. Preserve unrelated
room-map research and the existing single physical writer. Fix sent-context
invalidation, forgotten activity tombstones, and rejected task admission first.
Complete hybrid multimodal recall with a versioned Gemini Embedding 2 adapter,
source-linked selected media, off-loop indexing, correction/forgetting, and
truthful capability/coverage reports. Connect recall to both Gemini and the
associative worker. Finish activity outcome/recovery and notebook expression
delivery through existing admission. Add adversarial regressions and a bounded
multimodal trial; verify current provider configuration without inventing rates.
Run the coordinator and relevant Python integration suites, document evidence
and remaining attended acceptance, then commit only this work and push main.
The existing designs and explicit implementation request resolve scope choices;
room mapping and the optional peripheral HUD remain separate plans.

Implemented and verified: 379 Python tests, 198 coordinator tests, and synthetic
multimodal, notebook-continuation and exact Gemini Live hydration probes. The
Live experiment exposed an initial-context race, fixed with the API history
barrier. Results and operating limits are recorded in
`research/measurements/cognition-integration-2026-10-26.md`. Physical timing and
personality acceptance remain for attended use; no robot session was started.

## Cognition review fixes — 2026-10-26

Fix retained-reply lineage on forgetting, late cancelled results, terminal activity
recovery, growing association dependencies, skipped event cursors and missing
failure outcomes. Add deterministic regressions, verify the Python/Node replay,
then commit and merge onto current main while preserving its newer design notes.

## Shared cognition runtime — 2026-10-25

Implement the committed cognition, memory capability and associative designs.
Keep Python responsible for immediate interaction and existing effect admission;
keep durable records, bounded workers and SQLite in the coordinator.

- Add revision-checked activities and answer obligations, with explicit composition.
- Freeze a common situation and render quiet orientation separately from requested replies.
- Bind selective recall/save/correct/forget to actual coordinator outcomes and refresh.
- Persist compact interests and run short, interruptible associative bursts through existing accounting.
- Hydrate current capabilities, conversation, activities and notebook on reconnect/pruning.
- Update prompt canon and matching prompt-lab fixture; validate deterministic runtime paths offline.

The committed designs and implementation request resolve the implementation choices.
Implemented the runtime slice and deterministic continuity/replay checks.
Live model timing and physical expression acceptance require an attended trial.
Implementation scope and operating limits: research/cognition-runtime-2026-10-25.md.

## Faster deliberate transitions — 2026-10-18

Increase deliberate view/queued-motion pace to 1.25x (20% less time), retaining
hard per-axis slew caps, the chronological clearance rehearsal and independent
braking. Check the recorded nod replay and motion regressions, then load asleep.

Implemented: the exact recorded nod completes all four legs in 3.32 s planned
time (previously 4.16 s). Motion/output checks pass after replacing the old
fixed-time cancellation endpoint assertion with a braking-distance check.
Loaded asleep at revision 28 by start `6d533241-8cfa-4d11-876e-b440242a3e1b`
after one microphone-startup failure/retry. Physical verification is pending.

## Queued nod correction — 2026-10-18

Reproduce the user's four-step nod from the recorded starting pose and refined
servo model. Validate candidates with chronological servo history through every
reversal, preserving final writer checks and cancellation. Suppress obsolete
local head reactions while a deliberate view owns the head, and avoid duplicate
body receipts in Pi. Add regressions for the reproduced path, ownership and
receipt rendering. Validate offline; load only once the runtime is asleep.

Complete: the recorded third-leg stop reproduces offline, and the corrected
four-step path returns to origin. 172 focused, 304 broader, 26 final path and
12 Pi feed checks passed (overlapping runs). Restart
`531e341e-dd34-4822-ba78-eb9aca8a4382` loaded revision 28 asleep with no faults.
The correction has not yet had a physical trial.

## Queued camera movements — 2026-10-18

Add `queue_moves({moves: [{vertical, horizontal}, ...]})`, a bounded array of
1–8 degree deltas in the HUD's right/up-positive convention. Accumulate waypoints
in the starting camera frame; plan the entire sequence before admission, scale
all offsets together for reach/clearance, and retain zero-sum return paths.
Use the existing one-writer trajectory and braking path, cancel the whole tail
on interruption/replacement/clearance changes, hold the last view, and report
accepted deltas and corrections to Gemini/Pi. Keep speech nonblocking and
emotion independent. Validate schema, geometry, ordering, limits and cancellation
offline, then load asleep if the managed runtime is idle/asleep. No live motion
trial is requested by this implementation task.

Implemented: 371 integration and 161 safety/recovery/HUD tests passed. Restart
`1727a62f-d08c-4770-87cc-51eba3cf3c45` loaded the queue extension asleep at
revision 28 with no reported faults. Live cloud/physical acceptance remains
pending; the exact array schema was checked through a synthetic transport.

Added the requested compact active-emotion badge (`JOY +0.7`) to the video
HUD and native Pi sensor header. Empty when unset; shows signed valence.
All eight labels were checked for fit, the rendered longest label inspected,
29 existing Python HUD checks and five Pi HUD checks passed, and TypeScript
build plus Ruff/whitespace checks passed.

## Camera rulers and optional sound direction — 2026-10-18

Implement the reviewed camera-relative degree rulers: right/up positive,
five horizontal labels (-40, -20, 0, +20, +40) in a dedicated row below the
768x432 camera, and five vertical labels (+30, +15, 0, -15, -30) close to its
left edge. No ticks, crosshair or explanatory headings. Compute label locations
from native camera intrinsics once; retain unknown geometry as unknown. Compact
the existing panels within the 768x768 canvas. Display signed head/body angles
in the same right/up convention while retaining native SDK telemetry internally.
Add an off-by-default HUD sound-direction flag through saved config, Python and
Pi; leave speech/voice activity visible. Validate geometry, flag propagation,
native-frame immutability, Pi rendering and actual encoded preview before loading.

Complete:113 Python and154 coordinator/Pi checks pass; actual recorded-frame
render reviewed. Manager restart loaded dashboard-v3 asleep at revision23,
with sound direction off and the five-label arrays verified in live metadata.

## Persistent voice recognition — 2026-10-11

User approved implementing persistent named voice profiles, then enrolling Diwank.
Keep Nemotron anonymous diarization; add a CPU speaker-embedding worker using
the existing microphone stream and only isolated speech. Pin the official
WeSpeaker ResNet34-LM ONNX model (26.5 MB), store reviewed enrollment audio and
embeddings outside Git, and keep similarity distinct from identity confidence.
Bound buffering/inference, abstain during overlap/echo and low-quality audio,
reset associations on discontinuities, require repeated consistent matches,
and feed named observations through existing HUD/Pi/text paths. Add setup,
enrollment and check commands. Validate extraction, lifecycle, unknown handling,
model latency and persistence before attended enrollment and managed activation.

Built the optional worker, gallery/enrollment tools and HUD/Pi label integration.
160 integration checks passed, followed by 37 focused checks including the final
in-flight echo regression. Capture retries a clean continuous segment after
gaps within a bounded deadline. Diwank's expanded four-clip gallery matched three
of four fresh held-out windows after the original profile failed on a changed
position/style. Threshold unchanged. Managed revision22 loaded asleep with no faults; live
HUD/Pi delivery and unfamiliar-speaker rejection remain untested. See
`research/voice-recognition.md` and the linked enrollment measurements.

## Live Pi sensor modules — 2026-10-11

Expose frame-matched HUD state through the existing read-only preview API.
Add a native Pi widget and /loopy hud expanded view with pose, view/sound cone,
motion bars, visual tracks, voice timelines, frame and awake time. Support the
annotated image in capable terminals; keep a native fallback. Poll at1Hz with
bounded reads, stale-state handling, detach cleanup and no chat/model history
injection. Validate Python transport, native extension lifecycle and layout,
then load the backend asleep and reload the existing idle Pi when available.

Implemented and built.69 Python and151 coordinator/Pi checks passed; actual
Pi1.1.0 rendered live synthetic indicators and stale real-backend state. The
user's existing settings draft was preserved. Managed revision16 finished its
pending startup and loaded the new endpoint asleep without a competing restart.
Real preview metadata is available; use /reload after finishing the Pi settings
draft. See `research/measurements/pi-sensor-modules-2026-10-11.md`.

## Frame label and awake timer — 2026-10-11

Expand the dashboard frame tag to FRAME N and add elapsed awake minutes, timed
from the first engaged camera observation and reset on sleep. Retain the timer
across scope/interrupt changes. Rebuild the replay using recorded awake-state
transitions; check lifecycle behavior and load through the existing manager.

Done: viewer refreshed,38 focused tests passed, and update loaded asleep with
saved revision15 preserved. Preview exposes the new awake-time field.

## HUD readability and motion room — 2026-10-11

Use larger uppercase labels, bottom-aligned person badges, quiet empty speech
panels, explicit camera/direction naming, measured degree readouts and three
horizontal command-range estimates (head yaw, pitch, torso yaw). Derive ranges
from existing controller clamps and shell model without motor writes. Explain
uncalibrated direction when speech exists. Suppress weak diarization intervals
after merging, retain raw evidence, rebuild the same replay, test and load asleep.

Done: dashboard-v2 loaded asleep at saved revision14, viewer rebuilt with20
frames.227 focused regression tests plus20 overlapping final checks passed.
Weak-voice filtering is an initial one-example tuning; acoustic acceptance and
directional calibration remain pending. See the visual-dashboard measurement note.

## Visual sensor dashboard — approved 2026-10-11

Implement a 768x768 Live image: 768x432 camera, 320x256 measured Loopy
pose, 448x256 top-down view/sound, and 768x80 recent-voice strip. Friendly
anonymous aliases replace internal IDs; numerical/provenance data stays in
recordings. Render once off-loop, preserve native camera-coordinate consumers,
and expose the exact Live payload in preview. JPEG95/PNG6 and 1/0.5 FPS remain.
Sound projections require attended calibration; defer floor mesh and camera
tuning. Validate immutable pixels, geometry, lifecycle/alias boundaries and
actual Gemini delivery; export previews, then load asleep for attended checks.

Implemented and loaded asleep at saved revision14. 216 focused tests pass;
final synthetic API smoke is 10/10 with qualitative context (not a held-out
accuracy comparison). The requested local viewer contains 20 reconstructed
768x768 frames. Calibration and attended live acceptance remain pending.
See `research/measurements/visual-dashboard-2026-10-11.md`.

Working plan for the task in progress. Finished plans and their outcomes live in
git history; the log through 2026-10-11 is at 139f75a.

## Repo cleanup — 2026-10-11 (done)

Cut settled experiments and converge on one path per feature:

- Retired the GPT-Live runner (`main.py`, `reachy_gemini`, `reachy_live`,
  `reachy_persona`), the in-process background worker and the legacy/shadow
  coordination modes (`--coordination off|chord`), and the standalone console.
- Kept only the wake runtime and acceptance tools; training tooling retired.
- Kept Qwen as the decision model (Distill default, dense Q6 fallback); the
  other model evaluations and the personality reference images were removed.
- Removed research consults and finished handoffs; two runbooks remain.
- Merged duplicated helpers; refreshed the README, AGENTS.md, agents.local.md
  and the research index.

Kept by decision: ER and pointer, the behavior controller, feasibility E01–E09,
the refined reach model, recorded moves and the motion library, robot-outage
`wait`, trace runs.

## Live activity in Pi — approved 2026-10-11

Expose medium media resolution, returned thinking summaries, and PNG format in
Setup; encode PNG directly off the event loop. Stream separate user/assistant/
thinking updates and operational events over a bounded read-only subscription.
Pi starts in chat, shows partial text in a widget, and saves final display-only
entries without adding model context. Preserve drafts, control ownership and
recording. Test offline, then refresh manager/Pi and restart managed backend
through its normal tuck path, leaving asleep.

Live Pi activity implemented and validated: coordinator suite 138 passing,
Python runtime/image/lifecycle regression sets passing, native Pi chat PTY
verified without provider calls. Applied to the managed session at revision 8;
Loopy remains asleep. See research/measurements/live-feed-2026-10-11.md.

## Wake-time speaker timeout — 2026-10-11

Restore requested tucked sleep, then keep Python/Chord status and sleep controls
alive if microphone/speaker services fail. Latch voice unavailable until restart,
retain the single motion writer, and do not weaken acknowledged speaker flush.
Retry an idempotent speaker-clear transport timeout once on a fresh HTTP
connection; reject actual daemon errors. Verify offline and reload asleep.

Speaker-timeout fix loaded; requested sleep restored and measured tucked.
193 focused tests passed, including real-socket sleep after media failure.
See research/measurements/speaker-timeout-controls-2026-10-11.md.

## Actionable cloud-failure logging — 2026-10-11

Preserve the primary session fault beside cleanup failures, capture bounded
redacted WebSocket close diagnostics at the transport boundary, and show the
reason in Pi's operational feed. Log metadata, not credentials or payload text.
Verify redaction and close-timeout regressions, then load via managed restart
leaving Loopy asleep.

Cloud diagnostic logging loaded and verified offline: 196 Python tests, 143
Pi/coordinator tests, plus six targeted redaction checks. Primary fault remains
visible beside cleanup timeout. Managed restart completed asleep and tucked.

## Compact Live PNG frames — 2026-10-11

Send 768x432 PNGs at compression level 6, retaining 1 FPS normally and one
frame per two seconds while speech is audible. Resize only the outgoing PNG
path; preserve native local capture, tracking, recording and HUD export.
Validate encoding, HUD wire output and pacing; reload the managed runtime asleep.

Compact Live PNG policy loaded: 768x432, compression 6, existing 1/0.5 FPS
pacing. 121 focused checks passed. Managed runtime restarted asleep; live
upload stability remains for the next wake.

User requested more PNG compression. Selected level 8 after a bounded sample
comparison: nearly level-9 size, lower encode latency; keep 768x432 and 1/0.5 FPS.

User correction: restore PNG compression 6; the small saving at 8 does not
justify its additional latency. Keep 768x432 and 1/0.5 FPS.

## Urgent controls blocked by stale receipts — 2026-10-11

An old full_stop receipt blocked explicit /loopy sleep. Reconciled its completed
server receipt without replay; verified asleep and physically tucked. Route
Sleep/Interrupt directly to Python when configured, permit them alongside other
in-flight requests and retain unresolved receipts for actions that need them.
Do not change image/audio settings while investigating remaining send stalls.

Urgent Sleep/Interrupt guard fix and audio-first sending loaded. Historical
receipt reconciled, idle Pi reloaded, and robot confirmed asleep/tucked.

## JPEG upload trial — 2026-10-11

Switch managed Live uploads to JPEG quality 90 at 768x432. Preserve PNG
compression 6 as an option, native local capture/export, and 1/0.5 FPS pacing.
Prepare the compact JPEG directly from source/HUD pixels off-loop and verify
the selected format after a managed restart that leaves Loopy asleep.

JPEG trial loaded at revision 9; 130 focused tests passed. Loopy is asleep.

User selected JPEG quality 95. Preserve 768x432, 1/0.5 FPS and audio-first
scheduling; verify and load the selected quality without changing other settings.

## Contextual Celeris behavior — 2026-10-18

The attended live run produced 14 interpretations and no gesture proposals:
isolated utterances lost their addressee and compliments had no reaction.
Add a frozen, bounded history of confirmed turns to Celeris behavior reads,
with explicit role/origin context and no automatic addressed override. Add a
small appreciation reaction using the existing composer. Preserve local-model
schemas, Celeris gate floors, deadlines, revocation, and the sole motor writer.
Check recorded conversation plus fresh positive/negative fixtures, label the
new schema separately from historical calibration, and reload through the
managed sleep/restart path. User approved this implementation and live reload.

Implemented and checked: 205 offline tests; matched development reactions
2/9 -> 8/9, no gestures on 30 no-evidence cases, ~0.31 s median requests.
Conversation-v3 profile records the changed schema and excludes these fixtures
from future validation. Reload `e3117d72-2521-4501-a34e-2b835a6a533a` completed
asleep without faults. Physical behavior still needs the user's fresh trial.

## Expressive incoming/outgoing reactions — 2026-10-18

User rejected v3's physical behavior and explicitly requested looser guards
and triggers on both speech directions. The v3 trace showed accepted gestures
flattened at the upward shell boundary (curiosity roll spans 0.32 and 0 degrees).
V4 lowers semantic gates to act .45 / incoming addressed .65, uses known
provider origin for confirmed outgoing speech, adds surprise and clearer
acknowledgment, and reserves headroom during face-following. The mechanical
clearance model, gains, sole writer and cancellation remain in force.
Model checks retain the extra truncated-fragment reactions from loosening.
321 broad checks passed; the one test assertion comparing different yaw targets
was corrected, then all 134 focused checks passed. Physical acceptance is still
required after reload; do not substitute replay or command admission for it.
Reload `5a644158-3093-4aed-80d6-35b683e40ca7` loaded conversation-v4 asleep with
wake Ready and no fault. Existing timing remains: coalesced provisional reads
are measured, but actual gestures wait for finalized transcript/turnComplete.

User then requested every transcript delta. Conversation-v5 submits each
incoming/outgoing text update (four concurrent reads, bounded outstanding
budget), admits meaningful partial reactions, rejects out-of-order old reads,
and retains correction/interrupt revocation. Six-of-six live API delta delivery
verified; 220 focused tests plus real-composer streaming regression passed.
Reload `31ec6bcd-1716-4757-9a77-aea12814aae4` loaded v5 asleep and ready.
# Grounded Gemini body tools (approved 2026-10-18)

Replace the Gemini gesture menu with camera-relative `move_view(vertical, horizontal)`
and persistent `set_emotion(emotion, valence)`. Keep sleep and non-body tools.
Use head and torso, signed right/up degrees, bounded schema plus joint shell/path
clamping, and publish explicit clamp receipts to Gemini and Pi. Hold each view until
replaced or sleep; automatic head motion yields but antennas remain expressive.
Emotion uses the eight Plutchik labels with independent -1..1 valence and moderate
internal strength, persists through conversation, and clears on sleep or fault/recovery.
Validate geometry, ownership, lifecycle, provider schema and transcript delivery
offline before loading asleep. Physical acceptance remains an attended test.

Implemented and loaded asleep at revision 28, restart
`fb457a73-b473-4460-85e8-d55f41131cda`. Validation and remaining physical
acceptance are documented in `research/grounded-body-tools.md`.
