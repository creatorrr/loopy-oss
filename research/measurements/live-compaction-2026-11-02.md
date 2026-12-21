# Live context reconstruction implementation

2026-11-02. Implements the [reviewed plan](../live-compaction-2026-11-01/plan.md)
with five sub-agents covering recorder/renderer, storage/protocol, selection,
settings/integration tests, and provider lifecycle. Python remains the sole
physical authority; capture, local tracking and the motor task are not replaced.
No robot session, managed restart, saved configuration change or new live API
experiment was performed for this implementation.

## Behavior and boundaries

- `live_history_mode=native` remains the default. `shadow` persists and prepares
  history without replacing the foreground provider. `reconstruct` also performs
  sequential replacement at the existing early context watermark.
- The host captures original user/model transcript deltas before the runtime's
  8,192-character display accumulators. Tool outcomes, Activities, estimated
  playback and interruptions remain explicitly labeled evidence. Transcript
  completion is not proof of complete audible delivery.
- A logical conversation survives provider replacement and guarded reconnects.
  Explicit sleep/shutdown ends it; the next wake starts another. Process restart
  never automatically rehydrates an earlier conversation. Saved memory and
  retained debug recordings remain separate.
- The existing coordinator SQLite worker durably acknowledges contiguous source
  cursors. Private sidecar media is written, synced and hash-verified off-loop.
  Prepared blocks/manifests carry source dependencies and immutable hashes;
  media bytes do not cross the bounded coordination channel.
- The renderer preserves chronological user/model roles, exact available text,
  selected historical images, delivery evidence and current orientation. It
  bypasses generic projection truncation, protects three recent interactions,
  and budgets system/tools as well as history. The initial total target is
  40,000 estimated tokens; reported usage remains a separate observation.
- The background Decisions selector permits STOP/zero images, checks additional
  evidence for validity, rejects stale/undelivered/superseded selections, and
  allows at most two requests globally with bounded outstanding work. The app
  uses its existing credential getter and `gpt-6-luna` adapter. Without a selector,
  richer candidates remain available; failure never means a zero-image success.
  Candidate projection retains correction/reference-adjacent frames within eight
  slots, not just the first frames of a long exchange.
- Replacement requires provider IDLE, drained playback, no queued/in-flight
  microphone input, no pending control/tool response, and quiet local capture.
  A final source/persistence check precedes atomic input holding. The separate
  10-second microphone buffer preserves ordered samples while the shared
  8-second close/open/hydration deadline runs. Old output is epoch-fenced; B's
  workers wait for explicit activation after final invalidation checks.
- Ordinary post-cut Activity results queue for once-only transfer; they do not
  invalidate an unchanged historical prefix. Corrections/forgetting invalidate
  dependent spans and artifacts. Fresh setup can rebuild clean history before
  activation. Guarded resumes avoid historical replay; fresh GoAway or rejected
  resume recovery uses available verified local history.
- Missing media, source gaps, selection/budget failures, lost buffer coverage and
  failed closure are exposed rather than certified complete. Native compression
  stays available when preparation cannot proceed. A deadline does not release
  unconfirmed transport ownership or authorize another provider.

## Validation

The new actual-app harness uses the real LoopyHost, Supervisor, GeminiProvider,
production prompt/tools and input/output queues with synthetic sockets and a
durable-storage seam. Thirteen integration cases cover three consecutive forced
cutovers, exact historical image bytes, corrected references, final replies,
interrupted explanations, partial playback, buffered input, delayed Activities,
source/persistence races, forgotten history, fresh recovery after ten exchanges,
current-camera freshness, sleep, cancellation after readiness and long transcript capture. These are transport
and lifecycle checks, not model semantic or physical acceptance.

Recorder/renderer tests include a real Python-to-Node-to-SQLite round trip for
source/media/block/manifest persistence, forgetting and conversation closure.
Selector cases test correction/STOP, uncertainty, stale results, deadlines,
coalescing and global concurrency through the real Decisions adapter with a
mock transport. Supervisor tests cover cancellation, sleep during close/open,
one bounded retry, late/uncooperative opens and retained closure ownership.

The coordinator suite passes all 204 tests, including generated schema validation
and TypeScript build. The final focused Python set passes 302 tests, including
cancellation after provider readiness and explicit negative/uncertain artifact
acknowledgments. A returned timeout result never certifies or caches persistence.
Ruff, Prettier for touched coordinator files and whitespace
checks pass. The offline CLI preview reports the selected mode without opening
robot/cloud resources.

The unrestricted Python run initially hit unavailable `Gst` introspection paths.
The existing native prefix resolves those with `GI_TYPELIB_PATH` and
`LD_LIBRARY_PATH` set to `/workspace/.local/loopy-native/usr/lib/x86_64-linux-gnu`
(the former with `/girepository-1.0` appended), plus its GStreamer plugin path.
The broader run was stopped after 6m29s with 1,423 passing tests, two skipped and
one failure: an existing RTP speaker test needs the missing `audiotestsrc` plugin.
`reachy_media.py` and its test file were unchanged. This is not a green full-suite
result and is separate from the passing synthetic capture/playback and handoff
integration checks.

The coordinator suite must run with `umask 0022`: this workspace starts with `0077`, which turns
an existing test fixture's intentionally public directory into a private one.
No application permission behavior was changed to accommodate that fixture.

## Operation and rollback

The managed Setup picker saves the mode and applies it with the existing
restart lifecycle. Start with Shadow for an attended trial. Inspect
`status.live_history` for source/acknowledged/prepared cursors, gaps, budget,
readiness reason, buffer coverage and the last handoff's epochs/timings.
Provider setup/hydration-send timing, first received audio and estimated playback
are distinguished; none is a measurement of what a person heard.

For Reconstruct acceptance, carry a correction referring to an old image,
an unfinished explanation and a delayed Activity across handoff. Confirm with
the user that no words, replies or actions repeat or disappear, that remembered
imagery stays distinct from the current view, and that the pause is acceptable.
Also exercise ordinary sleep/wake. Keep the session's normal recordings.

Rollback selects Native and applies through the managed lifecycle. Sources,
saved memories and debug recordings remain intact, but an ended conversation
is not automatically replayed. No deployment or activation was performed here.

## Remaining acceptance and limits

The earlier real-provider synthetic probes remain the semantic evidence for
historical-image uptake; the implemented adapter still needs a new provider run
with production history at the budget size. Real-camera selector quality,
microphone/VAD continuity, actual audible delay and attended physical acceptance
remain unverified. No cache-hit or indefinite-continuity claim is made. Exact
compact dialogue eventually fills the budget; older-history consolidation,
warm overlap, raw-audio replay and executable historical function parts remain
outside this first implementation as planned.
