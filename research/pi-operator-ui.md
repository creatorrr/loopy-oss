# Pi operator UI — accepted and implemented, 2026-09-28

The user asked to replace the bespoke operator frontend with an extension in
Pi's regular coding-agent UI. This supersedes the standalone-console preference,
not the Chord/Python authority contract. Pi is pinned (1.1.0 since 2026-10-10) alongside the existing
Pi/Chord packages; the global Pi installation is not upgraded.

```mermaid
flowchart LR
  UI[Pi coding-agent UI + Loopy extension] --> Socket[Private operator socket]
  Socket --> Chord[Persistent Chord coordination and cognition]
  Chord --> Python[Python admission, lifecycle, audio and single motor writer]
  UI -. explicit urgent fallback .-> Control[Python control socket]
  Control --> Python
```

Pi supplies chat, model/provider selection, session history/branching, compaction,
tool rendering and terminal ownership. Our extension supplies status, task and
memory views, commands, typed read/request tools and receipts. Chord composes
the existing static services; robot work continues after the terminal closes.
The spoken Loopy agent remains independent of the Pi operator assistant.

Implementation:

- `operator-client.ts`: shared strict transport, fresh-epoch direct fallback and
  explicit uncertain outcomes. The standalone console was retired on 2026-10-11.
- `pi-extension.ts`: one `/loopy` command, two tools, native status/widget/history,
  lifecycle polling and confirmation for model-proposed mutations. User-entered
  commands need no redundant confirmation. No app launch or paid call on attach.
- `pi-dashboard.ts`: a component inside Pi's existing TUI, with no terminal owner.
- `pi-controller.ts` / `pi-receipts.ts`: serialize per-client submissions, journal
  before send, deduplicate tool calls, persist uncertainty outside chat history,
  reconcile receipts without replay. Pending approvals are session-bound. Reads
  cannot create tasks, consume cognition budget or poison mutation uncertainty.
- `scripts/loopy_pi.sh`: version-pinned launcher preserving ordinary Pi settings.

September 29 operator choice: the launcher defaults to OpenAI `gpt-6-astra`,
reasoning low. Its Python entrypoint reuses only the existing project OpenAI key
in the child environment when not already configured there. No credential is
copied into Pi settings or exposed in argv. Gemini Live and the cognition worker
model are unchanged. This configuration matches the
[official Astra model reference](https://developers.openai.com/api/docs/models/gpt-6-astra).

The UI assistant has normal Pi permissions, including coding tools unless the
operator selects `--no-builtin-tools`. Its request confirmation is not an OS
sandbox. Chord research workers still have no shell or actuator tools. The
existing private sockets and Python admission remain the robot authority.

Official references checked against the pinned release:
[extensions](https://github.com/earendil-works/pi/blob/v0.87.1/packages/coding-agent/docs/extensions.md),
[TUI components](https://github.com/earendil-works/pi/blob/v0.87.1/packages/coding-agent/docs/tui.md),
[packages](https://github.com/earendil-works/pi/blob/v0.87.1/packages/coding-agent/docs/packages.md).

## Evidence and limits

Final checks: **127 coordinator tests passed**, including 13 tests using Pi's
real extension loader/runner, plus **44 Python coordination/E2E tests passed**.
TypeScript build, Prettier, shell syntax and `git diff --check` passed. Commands:

```sh
cd coordinator
pnpm build
pnpm format:check
node --import tsx --test test/*.test.ts
cd ..
.venv/bin/python -m pytest -q test_coordination.py test_coordination_e2e.py
bash -n scripts/loopy_pi.sh
```

The real Pi 0.87.1 CLI was opened in a PTY against the running SDK1.11 app's
operator endpoint. `/loopy` rendered ASLEEP with null fault fields; Tab switched
to Tasks; q returned to normal Pi, and Ctrl+D exited cleanly. No wake, motion,
model call or task was submitted. A private empty Pi config was used for this
read-only smoke check; normal user provider login was not exercised.

Offline tests load the extension with Pi's actual loader and ExtensionRunner,
using private mock endpoints. They cover confirmation, denial, cancellation,
reload/branch behavior, pagination, durable unknown results and terminal detach.
Controller/journal tests cover crash-before-ack, duplicate calls, explicit
reconciliation, fresh direct-status inspection, atomic private publication and
symlink rejection. The existing synthetic Python-to-Chord E2E uses real Node,
SQLite and Pi workers against local provider transports.

These checks establish operator wiring, not physical gesture acceptance or paid
provider quality. The SDK restart is documented separately in
[SDK1.11 validation](measurements/sdk-1.11.0-2026-09-28.md).

## Live chat feed — 2026-10-11

The default managed UI now opens Pi chat. `/loopy` opens the existing control
panel. A separate read-only `watch` subscription carries revisioned user,
assistant and thinking text plus operational events; the subscriber never
submits work. Partial snapshots are coalesced separately by role/utterance and
rendered in a bounded widget. Final entries use Pi custom entries, excluded
from model context. Reconnect uses a cursor, deduplicates replay, and displays
gaps. Native thinking is a returned summary, not inferred from pauses.

`/loopy feed on|off|status` controls display in this window. Frames, PCM and
heartbeats stay out of chat. Existing command receipts and safeguards remain
independent of the watch connection.

## What the controls mean

### Live sensor modules

The sensor view follows the image HUD's right/up-positive degree convention;
native SDK telemetry is converted only for display. Camera-relative rulers
use the same five horizontal and five vertical labels as the image. Directional
sound text/sectors are hidden unless the advanced `hud_sound_direction` setting
is true; voice activity timelines remain independent. Old preview endpoints
without that flag default to hidden sound direction.

The Loopy extension now includes a read-only sensor widget above the editor.
`/loopy hud` opens an expanded, scrolling native view: URDF-derived pose
wireframe, camera cone and calibrated sound sector, visual tracking boxes,
measured angles, command-room bars, recent voice timelines, frame number and
minutes awake. `I` toggles the selected-format annotated camera image on
terminals with supported image protocols; native diagrams remain available
when graphics/conversion is unsupported. `Q` or Esc returns to chat.

`/loopy hud on|off|status` controls this window's widget. The `--loopy-hud` flag
defaults on; no module enables capture, wakes the robot or changes motor targets.
The existing Python control socket is required. Existing Pi windows load the
extension with `/reload`; finish any open settings draft before reloading.

The widget polls the existing `hud_preview` endpoint once per UI refresh
(normally1Hz). Its bounded `dashboard` metadata comes from the same immutable
snapshot used to draw the Live image. Native diagrams need no image download;
image bytes are requested only while the image view is selected. Chunked image
reads pin the frame number and discard mismatches. Total read time is bounded,
detach cancels reads, and unavailable/stale data is marked rather than shown as
live. No sensor updates become transcript entries or model context. The normal
chat activity feed, command receipts and settings drafts remain separate.

As in the image HUD, motion-room percentages estimate command range rather
than physical clearance. Sound projection requires calibration. Voice labels
identify delayed anonymous activity and do not identify visible people.

Implementation: `pi-hud.ts` (read-only client and validation), `pi-hud-view.ts`
(native diagrams/bars and optional image), integrated into `pi-extension.ts`.
See [validation](measurements/pi-sensor-modules-2026-10-11.md).

Features and Setup show a plain-language description for the selected row.
Press `i` for the full description when the panel is small. Overview's Autonomy
buttons pause or resume self-directed work immediately; the Autonomous work
feature decides whether that capability is enabled for the session.

| Control | Meaning |
|---|---|
| Cloud camera | Send frames to the live conversation model while awake. Local face tracking is separate. |
| Coordinated interaction | Let Chord coordinate turn-scoped action requests between the conversational, embodied and local behavior sources. Python still admits and executes motion. |
| Memory | Store final user transcripts as observations and keep sourced operator notes locally across sessions. Review/correct/forget through Memory. |
| Background research | Enable the separate web-search and summarization worker. Jobs may continue during sleep. |
| Autonomous work | Allow self-directed research and note consolidation during quiet time or sleep, with a daily budget. This does not enable autonomous motion. |
| Robot identity | Expected physical robot identifier; protects against connecting to the wrong robot. |
| Known faces file / Face-match log | Optional enrolled-face matching and its diagnostics. Empty gallery means anonymous face IDs. Recognition remains experimental and observational. |
| Local behavior | Local speech interpretation and gesture policy. Off disables it, shadow only records proposals, on admits permitted gestures. |
| Local interpretation thresholds | Select the older confidence gates or gates calibrated for the Distill decision model. |
| Local behavior log | Diagnostic output path; does not activate the feature. |
| Local mood cues | Temporary curiosity, warmth and playfulness used by local behavior, reset between awake sessions. |
| Local attention bids | Permit one quiet antenna bid following friendly interaction and a long pause. Separate from autonomous research. |
| Local scene input | Include a camera frame in local interpretation. Experimental shared-model load. |
| Allow competing vision tasks | Permit experimental local visual tasks to share a decision service despite possible latency. Does not itself enable capture or cloud upload. |
| Robotics ER speech input | Transcript sends recognized words to Robotics ER; audio sends microphone speech. Both can carry camera frames. |
| Robotics ER paid billing confirmed | Acknowledges that the Google project already has paid billing; does not activate billing. |
| Robotics ER camera calibration | Select supplied camera geometry, locally measured geometry, or measured vertical geometry only, for image-to-gaze conversion. |
| Visual pointing mode | Shadow compares/logs pointer results; on can refine permitted ER gaze targets. Requires Visual pointing and Robotics ER. |

Memory is currently an explicit local evidence store, not comprehensive automatic
recall in every Gemini turn. Completed user transcripts are saved as observations;
operator entries can be facts, observations or inferences. With research and
autonomy enabled, consolidation reads saved entries and writes sourced inferences.
The local worker can use these entries; the entire store is not automatically
inserted into every live conversation. Forgetting invalidates local dependent
results but does not delete the independently recorded session media/transcripts.

Local behavior model values name different models, not quantization levels of
one model. The UI displays `35B Q6_K` for the internal value `distill`
(`Qwen3.8-35B-A3B-Q6_K.gguf`) and `27B Q6_K` for `q6`
(`Qwen3.8-27B-UD-Q6_K.gguf`). The separate interpretation-gate value `distill`
remains a threshold preset and is not renamed as a model.
