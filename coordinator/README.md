# Loopy coordination and Pi operator UI

This is the laptop-side Chord/Pi coordinator. Python owns the application lifetime,
SDK/media, physical admission and the sole motor writer. The Pi operator UI is a
separate client: attaching, reconnecting, resizing and quitting it cannot wake the
robot, start a cloud session, create a task or stop the app.

The reviewed contract is [research/chord-coordination.md](../research/chord-coordination.md).
The managed `loopy` command runs `chord`; a direct `loopy-app` run defaults to
`off` (no coordinator, no background research). Passing offline checks does not promote motion policy
or establish acoustic/physical acceptance. Current stand-down restrictions remain
in [agents.local.md](start.md).

## Build and offline checks

Requires Node 24 and pnpm. The Chord/Pi versions are pinned in `package.json`.
From this directory:

```sh
pnpm install --frozen-lockfile
pnpm build
pnpm test
```

These tests use synthetic state, temporary databases and private Unix sockets;
they do not require a robot or API credentials. In restricted environments,
Unix-socket tests require local socket permission. Avoid working around that by
pointing tests at a running application.

The Python entrypoint accepts `--coordination off|chord` (default `chord`), repeatable `--coordination-promote interaction|cognition|memory|autonomy`,
`--coordination-socket PATH`, and `--coordination-database PATH`. Research uses
`--worker-model` (default `gpt-6.1-sol`). Promoting a capability is a separate
operator decision after its acceptance checks, not a consequence of installing
this package.

Run the complete synthetic rehearsal from the repository root:

```sh
uv run python tools/evaluation/coordination_rehearsal.py
```

It does not start the robot or call a model.

For the promoted cognition path, run:

```sh
uv run python tools/evaluation/coordination_e2e.py
```

This runs the real Python host, Gemini adapter, Node entry point, SQLite store,
Pi Agent and OpenAI SDK against synthetic devices and local provider transports.
The Node fixture blocks internet sockets. It checks task admission and revision
receipts, idle delivery, cancellation, forgetting, sleep persistence and crash
recovery. The same harness is collected by `test_coordination_e2e.py` when Node
and the coordinator build are present. This is offline integration evidence,
not physical or paid-provider acceptance.

## Selected multimodal memory and notebook continuity

The [2026-10-26 integration report](../research/measurements/cognition-integration-2026-10-26.md)
records the completed cognition path and its evidence. Memory recall combines
semantic ranks, keywords, explicit links, entities and optional time bounds.
The configured shared space is Gemini Embedding 2, 768 dimensions. Its adapter
uses the existing `GEMINI_API_KEY` (or `GOOGLE_API_KEY` fallback). With no key,
provider failure, or `LOOPY_EMBEDDINGS=off`, lexical/link recall remains available
and reports the missing semantic route. No new vector service is required.

In conversation, `remember(content, include_view=true)` selects the current raw
camera frame; `recall_memory(query, include_view=true)` uses it as a visual cue.
Frame copying is asynchronous. Capture time and frame ID accompany the selected
bytes. A save receipt confirms persistence; it does not claim indexing finished.
The runtime's memory projection reports modality support, coverage and failures.

For explicit file selections, from the repository root:

```sh
uv run python tools/diagnostics/loopy_memory.py save 'A selected view of the shelf' --media shelf.jpg
uv run python tools/diagnostics/loopy_memory.py search 'the shelf with a red box'
uv run python tools/diagnostics/loopy_memory.py search 'similar object' --media query.png
uv run python tools/diagnostics/loopy_memory.py save 'Selected sound' --media sound.wav --duration-ms 3000
uv run python tools/diagnostics/loopy_memory.py save 'Selected motion' --media clip.mp4 --duration-ms 5000
uv run python tools/diagnostics/loopy_memory.py correct MEMORY_ID 'The corrected report'
uv run python tools/diagnostics/loopy_memory.py forget MEMORY_ID
```

`--socket` and `--database` override the running configuration; they must point
to the same coordinator. Import original clips already trimmed to the indicated
duration; `--clip-start-ms` records their source offset, not an editing command.
Selection is limited to four parts/8 MiB per record and 512 MiB of saved media.
Audio is bounded to 180 seconds; video to 120 seconds. Video embeddings exclude
sound, so select its audio separately when needed. Recordings are not imported
automatically. Failed staging files are cleaned after 24 hours on subsequent
media ingestion. Forgetting deletes owned selected bytes and all derived
vectors through the same lineage transaction; original files, external logs,
backups and provider retention are outside this local deletion scope.

Index jobs check source hashes at commit, retry with backoff, and never revive
forgotten sources. Model/space/preprocessing changes require a new space ID and
reindexing. Exact retrieval scans the newest 10,000 selected records; coverage
and truncation are explicit. Similarity is relevance, never confidence in truth.
The worker shares the same recall route and can use saved media IDs as cues.

Notebook steps use a strict output schema. Optional expressions wait for the
matching occupation revision to be sent to Gemini, then use existing behavior
admission and cooldowns. View holds, speech, user work and source withdrawal
retain precedence. This requires behavior `on` and autonomy enabled; the change
does not enable those settings on a running robot.

The bundled research rate card was reverified on October 26 and expires November 9.
The embedding ceiling expires November 26. Reservations share the existing
daily ledger and remain charged conservatively when actual cost is unknown.
The former bundled default card migrates to the verified replacement; custom
cards keep their own validity checks.

Opt-in paid probes use only synthetic inputs and no physical devices:

```sh
node --env-file=../.env probes/cognition.mjs --live --embeddings --output /tmp/loopy-embeddings.json
node --env-file=../.env probes/cognition.mjs --live --worker --output /tmp/loopy-notebook.json
# From the repository root:
uv run python tools/diagnostics/loopy_cognition_live_probe.py --live --output /tmp/loopy-live.json
```

## Regular Pi UI (recommended)

The Loopy extension uses Pi's standard coding-agent editor, model selection,
tools, themes, history, branching and compaction. Chord and Python continue to
own durable robot work. Build as above, then run from the repository root:

```sh
./scripts/loopy_pi.sh --loopy-control-socket /tmp/loopy-1000/control.sock
```

This uses project-pinned **Pi 1.1.0**, leaving your global Pi installation alone.
It preserves your working directory and normal Pi settings/authentication, and
never launches Loopy. The operator default is OpenAI `gpt-6-astra` with low
reasoning effort. If `OPENAI_API_KEY` is absent from the environment, the launcher
loads only that value from the project's already-authorized `.env` into the
child environment; it never prints, passes in arguments or copies the key to Pi
settings. The project `.venv` supplies the same dotenv loader as the robot app.
Explicit CLI provider/model/thinking options override these defaults.
Slash commands work without model login;
for conversation, use Pi's normal `/login` and `/model`. Its chat/provider usage
is separate from Loopy's Live session and the coordinator's research budget.

If the dashboard reports `ENOENT`, the app's socket is absent. Pi attaches to an
existing app and cannot keep it alive through a WSL shutdown/reboot. Once the
recorded backend is restored, the open Pi UI reconnects automatically.

Upstream Reachy skills have local metadata wrappers under `.agents/skills/`.
These keep Pi discovery valid while linking to the unchanged vendored guides.

The console endpoint defaults to `/tmp/loopy-<uid>/coordination.sock.console`.
Override it with `--loopy-socket PATH` or `LOOPY_CONSOLE_SOCKET`. The optional
`--loopy-control-socket PATH` / `LOOPY_CONTROL_SOCKET` enables direct fallback;
use the exact app endpoint, especially with `$XDG_RUNTIME_DIR`. `--loopy-no-poll`
disables the one-second non-overlapping UI refresh. `pnpm pi` from this directory
is equivalent. A local Pi package manifest is also supplied for Pi 1.1.0; the
wrapper does not install anything into user/global settings.

| In Pi | Effect |
|---|---|
| `/loopy` | Overview/Timeline/Tasks/Memory dashboard; Tab switches, arrows select, Enter inspects, PgUp/PgDn scroll, Esc returns to chat |
| `/loopy status` | Fresh runtime state with stale/unavailable status explicit |
| `/loopy tasks [offset]`, `/loopy memory [offset]` | Saved work/evidence pages; response includes the next offset |
| `/loopy timeline [sequence]` | Events after that sequence |
| `/loopy inspect ID` | Current snapshot matches, causal references and local receipt |
| `/loopy task QUESTION`, `/loopy task-complex QUESTION` | Explicit durable research |
| `/loopy wake`, `/loopy sleep`, `/loopy interrupt` | Explicit requests through existing admission gates |
| `/loopy receipts`, `/loopy reconcile ID` | Inspect uncertain outcomes without replay |
| `/loopy detach`, `/loopy attach` | Disconnect/reconnect only this UI |
| `/loopy full-stop` | Stop the app and cognition workers |
| `/loopy help` | All controls, including revision, cancellation, memory correction and direct fallback |

Natural-language use has two typed tools: `loopy_read` and `loopy_request`.
The latter shows the exact proposed command for operator confirmation before
submission; explicit slash commands already carry operator intent. Model
mutations require a dialog-capable UI. Command results appear in Pi history
without triggering a model turn. Task completion produces a UI notice; task
contents reach the chat model only through an explicit read.

Pi retains its normal shell/file permissions. The Loopy confirmation is an
extension contract, not a sandbox over those built-in tools. Pass
`--no-builtin-tools` for an operator-only session. The extension itself has no
SDK, media writer or process launcher; Chord's research workers keep their
existing narrower tools.

Closing Pi, branching, resuming and reloading never replay robot commands.
State is read fresh; pending approvals are invalidated by navigation. Sleep
closes Live A/V while saved-context work can continue. Full-stop closes both.
An admitted command is not measured movement or audible speech.

Each mutation gets an argument-free durable receipt before dispatch, under
`<console socket>.pi-receipts/` (0700 directory, 0600 files). IDs, command kind,
task ID and bounded metadata persist outside Pi history; no prompts, memory text
or credentials are stored there. Crashed pending commands become unknown.
Unknown physical outcomes block further mutations until reconciliation;
uncertain research alone still permits urgent sleep/interrupt/full-stop.
Mutations never retry or automatically fall back to a second endpoint.

Use `/loopy direct-status`, then `/loopy direct-resolve ID` within 30 seconds to
acknowledge a direct command's uncertainty. This preserves its unknown outcome
and never claims completion. Keep unresolved journals; deleting Pi history
doesn't settle requests. Journals currently require deliberate archival, rather
than automatic expiry. Ordinary
Pi history may contain values you explicitly viewed.

Architecture and validation: [Pi operator UI](../research/pi-operator-ui.md).

## Operator commands

In Pi, prefix each command with `/loopy`. `inspect ID` shows matching items and
causal references; `help` displays commands.

| Command | Effect |
|---|---|
| `status` | Refresh coordinator snapshot |
| `wake`, `sleep`, `interrupt` | Ask Python through current admission gates |
| `task QUESTION` | Explicit research, with a new task identity |
| `task-complex QUESTION` | Explicit multi-step research through Pi |
| `revise TASK_ID REVISION QUESTION` | Replace the specified current task revision |
| `cancel TASK_ID` | Cancel task and invalidate pending results |
| `autonomy pause`, `autonomy resume` | Pause/cancel autonomous work, or allow it again |
| `forget MEMORY_ID` | Invalidate local memory lineage |
| `correct MEMORY_ID TEXT` | Supersede a local memory with a correction |
| `reconcile REQUEST_ID` | Look up a command outcome without executing it again |
| `full-stop` | Stop the entire application and cognition workers |
| `direct-status` | Read Python status using the optional control socket |
| `direct-resolve REQUEST_ID` | Acknowledge a direct command's uncertain outcome after inspecting fresh Python status; does not replay it |
| `direct-sleep`, `direct-interrupt` | Explicit urgent fallback using a fresh Python epoch |

Full application stop is different from sleep: live audio/video closes during
sleep, while saved-context cognition can continue. Overview therefore separates
runtime state, coordination ownership, task state and cognition spending. Command
admission is not measured movement or an audible result.

Unknown mutation outcomes are retained and shown by ID. The operator UI never retries
a mutation automatically, never falls back to a second mutation endpoint after a
write, and never creates a replacement ID to conceal an uncertain result. Use
`reconcile ID` to query the coordinator's receipt. If the receipt is still unknown,
inspect current state and logs before a separate operator decision. A direct
Python command has no coordinator receipt. Run `direct-status` (always available),
inspect the current state and any physical observation, then explicitly enter
`direct-resolve ID` within 30 seconds if ready to issue a new command. This only
acknowledges uncertainty: the original outcome remains unknown, nothing is replayed,
and its history remains visible and available through `inspect ID`. The status must have been requested after that unknown outcome; automatic
refreshes do not count. Later direct mutations independently fetch a fresh Python
epoch. `direct-resolve` cannot clear coordinator unknowns, and `reconcile` cannot
clear direct unknowns. While any physical command remains unresolved, direct physical
fallback commands are blocked. Detaching does not settle an unknown outcome;
copy its ID first.

Forgetting applies to local retrieval, descendants, queued result/context inputs,
and consolidation. It does not erase separately retained recordings or provider
retention. Provider context marked stale requires the runtime's safe-idle session
refresh. Those are distinct from deleting an entry in the operator UI.

## Diagnosis, replay and rollback

1. Inspect Overview for generation, connection freshness, capabilities and faults.
   A connected operator UI is not proof of healthy motors or physical tracking.
2. Inspect Timeline by utterance, task or effect ID. Keep proposal, admission,
   execution receipt and measured/user evidence distinct. Sequence gaps and stale
   frames are facts, not permission to replay a physical command.
3. If the coordinator disconnects, Python continues the minimal conversation
   policy. Read-only status can fall back automatically; urgent actions require
   `direct-sleep` or `direct-interrupt`. Do not launch another owner as a workaround.
4. Preserve diagnostic journal/spool files in the configured private data
   directory. Replay deterministic fixtures and recorded control facts offline;
   never feed recorded motor commands into a live owner. Raw media remains in its
   private recording store and must not be committed to this repository.
5. Run `pnpm test` for protocol, cancellation/recovery, budget, forgetting and
   operator regression fixtures. Retest any affected Python fixtures as well.
6. Roll back by restarting an explicitly authorized application session with
   `--coordination off`, or with `chord` and no promoted capabilities. Changing modes is not authorization to start the robot while stood down.

Coordinator failure never grants Pi direct SDK, speaker, wake or motor tools.
Recovery uses a fresh snapshot and generation; old utterances/effects are not
reinterpreted or replayed. SQLite and diagnostic retention are independent of the
operator UI's process lifetime.

Live background tools acknowledge pending consideration immediately, then deliver
the durable task ID/revision/status at provider idle. Receipts are scoped to the
current conversation and contain no task prompt or provider error text. Task
revision requires the last acknowledged positive integer revision. A database
RPC that stalls for five seconds faults and terminates its worker, preserving
unknown transactions for reconciliation; it never automatically replays them.

After coordinator loss, the current utterance falls back to local primary-only
admission. Reconnection cannot reclaim that utterance. The Python coordination
socket can recover after an unclean owner exit: startup holds a private lifetime
lock, probes an existing socket, and removes it only after confirmed refusal and
unchanged ownership/inode checks. Live or uncertain endpoints are refused. Its
adjacent `.lock` file deliberately remains after exit; do not delete it to bypass
an active owner. This recovery applies to the coordination endpoint, not the
separate pre-existing Python control socket's manual stale-path policy.

## Research pricing and autonomous work

Research credentials reuse the application's existing `OPENAI_API_KEY` loader;
Python passes that value privately to its child. The operator UI never reads it.
Promoted cognition can accept operator tasks without changing the autonomous cap.
Live-generated tasks are conservatively metered as autonomous, so a model cannot
classify its own work as exempt. Only console/control requests carry trusted
operator origin. Complex tasks use Pi; ordinary questions use one Responses search.

This first worker supports text and saved context. Frame-reference metadata is
available for observation, but worker requests with `include_vision=true` are
explicitly rejected; image research is not implemented. Neither worker route has
shell, file-editing, speaker or actuator tools.

Autonomous routes require a dated price card with `ratesAreCeilings: true` covering
all applicable token tiers, cache writes and hosted search. A verified conservative
Luna card is in `config/research-pricing-2026-10-10.json`; it expires on October 17.
Pass it with `--coordination-research-pricing coordinator/config/research-pricing-2026-10-10.json`
on the Python entrypoint (the managed `loopy` command does this). Missing, mismatched or expired cards leave autonomous
work queued with `pricing_unavailable`; they never authorize a zero-cost call.
`budget.usedMicros` reports conservative reservations, not an invoice. Unknown
outcomes retain the reservation, and nested calls share the six-call task limit.

Five new final user observations seed one saved-context consolidation agenda.
That work requires cognition, memory and autonomy promotion, 60 seconds of quiet
(or explicit sleep), a valid price card, and remaining budget. Consolidation gets
memory-read only, stores an inference with provenance, and cannot rewrite persona
canon. Derived memories do not recursively seed more work. An empty agenda costs
nothing. `autonomy pause` cancels autonomous work while keeping explicit work.

When the link closes or the process ends, for whatever reason, Python starts the
coordinator again and sends its last events once more. A process that stays on
without a link is told to go after 2 seconds and killed after 4. After three
starts in one minute it waits until the first of them is a minute old. The
existing Python control channel accepts `coordinator_retry` with normal request
ID and expected epoch to try at once; no hardware or cloud restart is implied.
The app's log says once why the link was lost and when it is back.
`coordinator.log`, beside the database, says why the process closed.
Memory forgetting is logical erasure from retrieval, descendants, consolidation
inputs and queued results. It does not promise forensic SQLite-page erasure or
remove the user's separately retained session recordings. Sent Live context is
marked stale and refreshed at safe idle.

## Shared cognition and continuity

The host now composes capabilities, current activities, selected memories, recent
exchanges and a persistent notebook together. Memory promotion declares voice
recall/save/correct/forget; completion receipts distinguish accepted requests from
committed changes. Cognition plus autonomy promotion permits bounded associative
bursts over two initial interests, subject to the existing verified pricing gate.
See [the integration and validation notes](../research/cognition-runtime-2026-10-25.md).
