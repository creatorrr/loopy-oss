# GPT-Live 1.2 on the Mac and Reachy, 20 December 2026

The owner selected GPT-Live 1.2 with Marin and high speech eagerness for
[Play](../../docs/operation.md#play-on-the-configured-mac). The paid WebRTC
peer handles speech, transcripts, vision and delegation hints. The local
app decides which actions to admit. Gemma v62, Robotics ER, Chord and the
single Python motor writer stay in the loop. Gemini 3.8 remains selectable.
The switch was an owner decision. A blind provider comparison is still open.

## Evidence

The following IDs identify private `~/loopy-data/sessions/check-…` directories
by prefix on the Mac. The Mac spoke to Reachy through the room, listened on
its built-in microphone and recorded an independent side view during movement.
The Mac route to the wireless daemon used Wi-Fi. The test database, gaze
target display, side camera and transcripts stayed separate from ordinary Play.
The physical robot saw the target through its own camera.

### Sound and movement

| Check | Observed |
| --- | --- |
| `4886dace` | First GPT run had a long input queue, 13 forward source gaps, seven backwards timestamps, three stream flags and a missed wake. |
| `d9f44015` | After trimming queued quiet time, two quick and three slow peaks. The saved test name survived sleep and wake. Recorded speech measured −25.5 LUFS and peaked at −6.7 dBFS. |
| `9ebd1a75` | The GPT playback boost with a soft knee brought the recorded speech to −19 LUFS and a −1.3 dBFS peak. The corresponding room recording for the memory reply rose from −23.8 to −19.4 dB RMS. The exact wording varied. Wake took a retry. |
| `2860b0a8` | Two fast nods over 1.62 s with 16.4° measured pitch span. The follow-up requesting a slower repeat gave two over 3.38 s with 15.1° span. Seven start and terminal pairs. Four incidental plans stayed local. |
| `c171ca58` | The story changed on interruption. A held left turn measured +28°, the right correction −20.8° from that pose, then release. Two requests failed clearance. An unattended 100 s quiet interval produced no spoken initiative. |
| `ff8d7984` | A fitted expressive reaction moved one antenna by 30.5°. A goodbye wave was withheld on a split speaker estimate. A research request missed Chord readiness. A diagnostic memory was saved and recalled after waking. |

The user noticed jerky antennas. Comparing the same named sway and roll
dance in `c171ca58` and `ff8d7984` gave the following results. These runs
had different starting orientations. Use each frame's elapsed time to
compute speed, then take the absolute change between adjacent speeds. Include
intervals of 12–100 ms from 100 ms before the performance to 500 ms after.

| Antenna measure | Before | With acceleration and braking |
| --- | ---: | ---: |
| Duration | 1.86 s | 1.84 s |
| Peak frame-to-frame change in commanded speed | 501°/s | 56°/s |
| Frames exceeding a 60°/s change | 10 | 0 |
| Measured spans, right and left | 83° and 82.4° | 86° and 86.4° |

These are writer speeds and independently measured angle ranges. The nine
daemon samples in each window are too sparse to estimate physical acceleration.
The controller interpolates the learned plan and brakes before reversal.
Idle and speech accents ease out. No motor gains or firmware changed.

### Coordinating the models

The body gets brief conversational cues and the actual playback envelope.
GPT receives silent, numbered movement updates through
[`session.thinking.append`](https://developers.openai.com/api/docs/guides/live-delegation?delegation-mode=client).
An intentional plan starts on its first successful write. A large incidental
gesture also needs an observed excursion. Idle sway, face tracking and syllable
accents never send movement events. A terminal update distinguishes the end of
writer output, interruption, timeout and error. It includes a measured span
when available. A successful write alone cannot establish physical arrival.

In the [independent simulator fixture](gpt-live-1.2-simulator.md) the original
1° motion onset trailed “yes” by 694 ms. After pairing only the requested
reply with its planned gesture, a scripted run measured +262 ms with two pitch
peaks. On hardware the partner matches the actual speaker waveform in the room
and compares it with the first detected change in cached joint feedback.
`3d1a110c`, `52d0ae3d` and `5fd1e779` measured −299, −205 and −322 ms,
each with two peaks. The Mac mic picked up the word 409, 406 and 431 ms
after the SDK playback estimate. The network path now schedules the
first planned degree 180 ms after that estimate, a 280 ms change.
Simulator timing and speaker buffering are unchanged.
The sign means movement began early. Setup movement, the observer cadence
and the playback route affect this measure. It does not establish perfect
synchronization or the timing of unrequested gestures.

### Object play

The Mac hid and moved a red ball with a white star. `73cef44a` found the
hidden-then-moved target, but after a wide look an ambiguous utterance left a
spoken claim without a fresh detection. `d2c98476` withheld the claim and
found the target on a repeated request. `1bcdc493` tracked twice, turned
85° away and admitted a new search. Another energy onset cancelled that
search before the first look. The later blank screen stayed unconfirmed.
An explicit, settled GPT search now yields on the first new caption instead
of treating a sound in the room as another instruction. Look leases, new
primary actions, expiry and the requirement for a fresh match still apply.

In `4e09ace4` the tracker acquired the ball, found it after the Mac hid
and moved it, then reacquired it on the first request after an 83.47° right
turn and a second move. The counter rose from one to two to three. When
the display went blank again GPT acknowledged losing sight of the ball.
The following request to stop looking and nod once ended the search
without a nod. The transcript separated the clauses with a semicolon.
The parser now accepts that punctuation in the existing cancellation form.
The Mac displayed a flat target. A hand-held toy remains a separate check.

### Memory and research

On a local copy of 183 records, 29 distinct two-word cues were tested both
alone and within a longer recall question. The original sparse lookup found
8/29 first and 22/29 in the top eight for short cues, and 0/29 in the top
eight for long questions. With word-frequency weighting and question-word
filtering all 29 placed first in both forms with source evidence. These were
lexical probes derived from the records. They do not measure novel paraphrases,
identity recognition or the accuracy of the stored reports.

In `3d1a110c` Chord completed the astronomy request without citations. In
`52d0ae3d` GPT misheard the spoken question. The worker returned a clarification
marked unverified. Separately, one bounded call with the December rate card
and the real credential returned the expected moon and a science.nasa.gov
citation. The [search route](https://developers.openai.com/api/docs/guides/tools-web-search?api-mode=responses)
now requires the hosted search tool. Association and consolidation do not
gain web access.

Both sessions committed a corrected personal report. The earlier End sent
the epoch from before tucking. Release completed but the private host stayed
asleep until stopped using its actual epoch. All nine torque readings were
off and the device lock was released. End now rechecks ownership and the
release operation after parking. The next check exposed a late history event
with withdrawn lineage. SQLite had acknowledged 165 of 173 events and the
new peer could not reconstruct the exchange. The store now keeps a content-free
cursor for that event and the host excludes its exchange. A real SQLite
regression covers a late fragment, a duplicate, a conflicting retry and the
corrected answer.

Two attempted launches during development failed before Play. One used
the wrong clock setup on macOS. Another read an incomplete Python import
during an edit. The clock branch was fixed and the next full launch loaded
the worker. In `5fd1e779` the Mac saved an invented boat name and corrected
it. Chord committed both operations, the provider reconnected and a lookup
after sleep and wake returned the replacement. During 100.78 seconds of
quiet the notebook advanced one revision and Loopy spoke unprompted.
The Mac mic matched that audio at 0.753 correlation. The terminal connection
closed before the JSON report returned. The private manager closed, the
recordings survived and a separate read found all nine motors off. Checks
now save the End receipt ahead of offline transcription.

That run showed two quick and three slow pitch peaks, but Gemma produced
no goodbye wave within four seconds. GPT received a timeout. A spoken
wave now uses the same fitted request path as a nod. The follow-up
`4e09ace4` returned a start and end with 42.6° measured right antenna span.
Independent daemon samples showed 41.31° right and 12.48° left.
Visual greetings remain with Gemma.

The first astronomy answer in `5fd1e779` came about five seconds before
the cited result. With instructions to wait, `4e09ace4` gave a short
acknowledgment and then attributed the answer to NASA Science. The
worker returned a matching citation. The second waveform matched the Mac
microphone 11.0 seconds after the prompt at 0.671 correlation. The activity
store still marked delivery unknown. Its receipt and the physical audio
evidence describe different things.

### Eye contact

In a 50 Hz offline replay with the installed v62 face pursuit weights, a
stationary face at 14° above level moved from the upper frame to the center.
The median upward command in the settled interval fell to 7.81°. Disabling
only the full tilt reserve gave 10.52° in that interval and 8.96° later.
Even with the same measured bearing the learned pitch prediction drifted
toward level. Play now keeps the associated face pitch when one fresh,
unambiguous face is visible. Pursuit still controls admission and yaw.
The calibrated tracker aims at a plausible eye midpoint, falling back to
40% down the box when landmarks are missing. It previously used 65%.

The same replay settled at 14.0°. A mirrored tilt first clipped at the
edge and failed to return in one direction. Fitting the apex once before
the tilt kept 6° of roll on the centered replay with a minimum modeled
gap of 3.12 mm. The opposite tilt with idle movement retained 4.5° and
3.10 mm. A regression checks centering, tilt, release and lost tracking
through the writer. Perceived eye contact still needs a person's judgment.

### Audio and compute limits

The Opus decoder reported 20 gaps and 395 ms of concealment in `5fd1e779`
and 13 gaps and 255 ms in `4e09ace4`. Both runs recorded zero application
mic and speaker frame drops. Keep those diagnostic signals separate.
The first run also logged three body inference timeouts. Matrix warnings
recurred during live audio processing. The [previous finite-value
replay](play-2026-12-20.md) does not rule out a live problem.

### Last integrated check

In `5dca91d9` the Mac prompted a paired double nod while an earlier
clarification was still closing. On the ordered caption channel, “nod twice”
arrived after that earlier reply's media ended but before its final event.
The reservation took the previous reply ID. Audio for “yes” matched the room
microphone at 0.779 correlation. The body waited for the wrong ID, then took
the bounded fallback. The first measured movement came 1.84 s late.
The corrected provider skips a still-open reply whose media ends before
the command begins. An offline regression replays those event boundaries.
The new 180 ms offset was not exercised by this fallback. Physical timing
for the corrected path is open.

The following combined cancellation and nod measured one peak. The spoken
wave completed again, with 37.88° of right antenna movement in the independent
telemetry. After spoken sleep and wake, GPT's answer contained the saved
test name. The local Whisper transcript misheard it. There was no human
eye-contact evaluation. End recorded a successful release. A separate
read found all nine torque registers off, zero present current and a tucked
head. The power switch remained on. The idle manager was refreshed, the
Mac doctor passed and the installed launcher on both Mac and OrbStack
reported the same stopped state.

### Verification

The application suite collected 2,246 cases. The first run passed 2,242,
failed three and skipped the optional massive motion library dataset.
Two camera assertions still expected the previous 65% framing. The test
runner's temporary 077 umask also made a deliberately public test directory
private. With the corrected framing expectations and the ordinary 022
umask all three passed on rerun. The production permissions stayed intact.
The coordinator build and all 206 tests passed, as did the schema, Prettier,
Ruff, shell syntax and local documentation link checks. Both the saved
GPT profile and the Gemini rollback settings validated on the Mac.
