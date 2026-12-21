# First play feedback, December 21 UTC

The owner played with [the December 20 build](gpt-live-1.2-play-2026-12-20.md).
Conversation felt fun. Face pursuit felt insistent, body requests were
inconsistent and small text on a laptop was hard to read. The session
identifiers below refer to private Mac recordings under `~/loopy-data/sessions`.

## What changed after the session

* In `20261221T031302Z-managed`, replay of 58 user utterances selected ten
  direct body requests with the revised grammar, including six nod requests.
  A look toward a screen also gave two short follow-ups a reading target.
  These counts measure recognition. They cannot establish how many motions
  the robot performed or whether every selection matched the speaker's intent.
* Conversational tracking waits 240 ms to acquire a face and gives it a
  5.5° horizontal comfort zone. In the replay in `tests/test_attention.py`,
  ±4° shifts left the aim unchanged. A persistent 8° shift moved the target
  to 5.75° and a 20° shift moved it to 17.75°. The learned follower still
  decides whether to pursue. It shares the filtered target on both axes.
  Ordinary movement requests have a slightly quicker pace and speech can
  use a larger roll and antenna accent. The same writer fits each path.
* The current wireless source delivers 1280 × 720. The Mac reader produced
  nonempty results on 8 of 81 earlier frames in the screen segment. These
  were text detections, with no ground truth for spelling or attribution.
  The new high setting preserves native detail up to 1920 pixels, samples
  up to twice per second while engaged and reads requested text locally
  before WebRTC compression. The source still limits small type at a distance.

## Service checks

* Chord's existing background worker ran a real search using GPT-6.2 Astra,
  high reasoning effort and Ultrafast speed. The answer had a NASA source.
  Missing usage and interrupted calls can retain their full reservation.
  The daily ceiling is unchanged. The offline integration test simulates
  several interrupted calls in one day, so it uses small synthetic prices
  with external requests blocked.
* MemStore MCP accepted the dedicated personal and service credentials.
  Both returned check-in overviews. Personal recall also returned. The
  personal `rollups` list was empty. The service account offered no
  `rollups` tool. Only its check-in is exposed to Play.

## GPT-Live on the Mac with synthetic input

These sessions used generated speech, a rendered sign and a private test
database. They did not open Reachy media or command motors.

* `20261221T053419Z-play-tools-synthetic` read the synthetic sign
  “VIOLET HARBOR 72” correctly, answered a personal store lookup and waited
  for a sourced web answer. The run recorded 123 video frames, zero
  microphone sequence gaps and zero audio clock resets.
* `20261221T054031Z-play-tools-synthetic` exposed a test double that could
  block on its own check-in lock and a missed spoken time with a comma
  after a.m. One audio clock reset occurred. There was no pending rollup
  to confirm.
* `20261221T054401Z-play-tools-synthetic` returned the real empty list and
  kept fictional personal and workspace briefings separate. GPT read back
  the proposed topic, daily hour, store time zone and no-email setting.
  The next explicit confirmation caused a fresh list read and exactly one
  simulated create with schedule `0 8 * * *` and delivery `none`. The run
  recorded 192 frames, zero microphone sequence gaps and zero clock resets.
  No real subscription changed and no email was sent. Issue reading and the
  other changes were exercised with fixtures in `tests/test_memstore_rollups.py`.

## Activation

The Mac saved revision 2 after the current session was asleep and tucked.
The manager restarted the host in `20261221T054818Z-managed`. Status showed
both store connections configured, the reader available, Chord healthy and
wake listening. All nine `loopy doctor` checks passed. The daemon reported
motors enabled, a tucked pose and no competing app or move. Power stayed on.

After the final wording changes the sleeping host reloaded the same revision
in `20261221T055621Z-managed`. Wake listening and Chord became ready again.
The body controller reported the playful speech setting. No wake or motion
command was part of the reload. The Python suite passed 2,341 tests with
one skip. A later run of 367 focused tests passed with the final phrasing
and speech changes. The coordinator passed 207 tests.

## Second desk session

The owner saw Loopy looking low, missing a second head tilt, returning
immediately after turning left, failing to find the laptop and missing a
web request. These had several different causes.

* In `20261221T062715Z-managed`, the filter that keeps references to private
  context out of web searches also rejected a favorite-topic request. There
  was no task to finish. An explicit request to choose a topic now uses a
  public interest, origami hinges. The synthetic session
  `20261221T063635Z-play-tools-synthetic` separately returned a sourced
  Foldscope answer through Chord.
* The owner tried torso assist in `20261221T064905Z-managed`. It stays on
  in Mac profile revision 3. It brings the torso under a sustained look.
  For a commanded turn the movement planner allocates neck and torso travel.
  A single turn used to plan a return to the starting pose. It now holds for
  up to 20 seconds from issue unless superseded. A requested return or
  repeated beat still comes back.
* A short utterance could hand the speaker to the object tracker. That
  displaced the face and tilt controller. Settled GPT speech now needs a
  gaze request to start object pursuit. Asking for the speaker releases a
  search. If only the lower face is visible, the aim comes up. A recent face
  or consistent voice direction can guide the first few seconds of a search.
  A face competing with two nods and a held turn is covered offline in
  `tests/test_body_policy.py`.
* A first tilt reached about 9.5° of measured roll. A later lean in the
  opposite direction went unanswered after a 1.62 s gap in usable eye
  measurements. In `20261221T065817Z-face-replay`, replay of 3,872 frames
  with the updated policy retained the upright reference through the crop
  and produced responses in both directions, including +10.5° and −10.5°.
  Two smaller later responses may have been incidental. This is replay of
  the owner's session. The owner was away for the subsequent motor checks.

## Physical checks with the Mac partner

The Mac spoke through its speaker. Reachy supplied the microphone input
and 1280 × 720 camera. A separate Mac microphone recorded the replies.
These recordings are under `check-*/recordings/`. The partner used an
isolated Play database with MemStore off, plus the normal Play and End
paths. The signs were generated on the laptop separately from the prompts.

| UTC recording | Observation |
| --- | --- |
| `20261221T062415Z-managed` | Two quick nods produced pitch peaks at 0.87 and 1.63 s from plan start. Three slow nods peaked at 1.81, 3.56 and 5.07 s. |
| `20261221T070358Z-managed` | From a held right turn, Loopy found the laptop across the desk in 6.6 s. The camera showed the laptop. Small text was blurry. The tracker incorrectly reported a failed application after 30 s of tracking. It now reports lease expiry. |
| `20261221T071252Z-managed` | A delayed second point on the red ball was accepted after its original frame was evicted. Replay against the actual pixels rejected the point. The tracker now retains 24 originals and rejects a missing or mismatched frame. This run also exposed an incomplete turn from the opposite extreme. |
| `20261221T071829Z-managed` | Loopy acquired the red target on the display, followed it, lost it when hidden and found it after it moved. The target reached the edge of the available yaw. A requested turn away moved measured yaw from +41.8° to −40.9°. A spoken request recovered the target in 6.6 s. Loopy reported it missing when hidden again and made one measured nod on request. |
| `20261221T072330Z-managed` | Measured yaw moved from +8.8° to +29.2° and stayed left through a 9.1 s interval. A follow-up took it to +42.6°. Voice sleep, first-attempt wake and recall of the test boat's name worked. The reading matched the large sign. A filler word prevented a deliberate search, so the reading alone did not demonstrate acquisition. |
| `20261221T073129Z-managed` | The microphone transcript changed a hesitation into “on” and inserted a dash before the laptop request. Neither the search nor the sweep ran. Loopy did save one local feedback note and read the displayed code. Both caption variants now have regression cases. |
| `20261221T073538Z-managed` | A fresh web lookup completed with two sources. The Mac heard the result and a source before the next prompt. Exactly one feedback note was readable after End. Loopy then held a right turn, swept 87.8° in measured yaw, acquired the laptop in about 5.3 s and maintained the track for 20.4 s until shutdown. Reachy's camera showed the screen centered. Its answer matched the separately logged sign, **TULIP / HARBOR 94**. Local Whisper misheard the second word. |

In the 07:23 run the Mac spoke over the sourced answer and the following
feedback request was lost. The partner now waits for new research and
speech after the result arrives. The final request at 07:35 took about
28 seconds from the settled prompt to the end of the spoken answer.
The note stayed in that check's database. The owner's Play database
contained no diagnostic notes.

The 07:23 double nod paired with speech had two measured peaks and a 15.9°
pitch span. The first body change preceded acoustic onset by 671 ms.
Pitch samples bracketed the first dip between −244 ms and +7 ms relative
to onset. Motion of the torso alone can give a misleading lead. Keep the
earlier 694 ms late scripted nod as a separate regression case.

The final run had zero microphone sequence gaps and zero dropped app frames.
The decoder concealed 60 ms across three gaps. The app reported seven
microphone discontinuities at startup and the sender reset its clock three
times. These counters measure different parts of the path. A matched
utterance cannot establish uninterrupted audio for a session.

The daemon lists 1080p as a camera mode and 720p at 30 fps as the default.
Its camera route exposes specifications only. A media-only check in
`20261221T074901Z-camera-caps` read 1280 × 720 on the incoming video queue,
before the Mac's scaler, and at the SDK output. The SDK's WebRTC resolution
setting only resizes the received image and updates camera intrinsics.
Changing it here would add no source detail. The connection closed with
motors still disabled. The Mac keeps the original pixels for tracking,
text reading and the higher quality GPT-Live video input.

Each of these checks ended with a disabled torque receipt. End verifies
the tuck and reads all nine motor flags. After the last check the daemon
was powered, tucked and disabled with no app or queued move. The idle Mac
manager reloaded without changing revision 3.

Still open are live owner judgment of gaze and repeated mirroring, ordinary
small text, a real toy among similar objects and an actual rollup issue when
one exists. See [spoken examples](../../docs/operation.md#memstore-and-rollups).

## Final local checks

After the physical session, offline tests covered follow-up turn phrasing,
explicitly stopping object pursuit and requiring a committed feedback
receipt. The cross-language test used the real coordinator and SQLite with
provider transports stubbed. It verified that the acknowledgement contained
no note text.

One sweep test measured a simulated 15° fault during a turn. The watchdog
compares telemetry to a window of recent commands and could report 10.4°
at that instant. The test still exercises transition lag, then measures
the known offset during a steady hold. The robot's stop thresholds and
timing are unchanged.

The full Python run passed 2,454 tests with one skip for the optional
massive motion library dataset. The coordinator passed 209 tests. Ruff,
Prettier, the generated protocol check and the dependency lock check passed.
All nine Mac doctor checks reported ready or idle.
