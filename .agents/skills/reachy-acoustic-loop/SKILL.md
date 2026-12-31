---
name: reachy-acoustic-loop
description: Test Reachy speaker continuity with bounded synthetic tones or known locally synthesized speech through WebRTC and daemon-local WAV playback while the laptop microphone listens. Use for audible cutoffs, dropouts, or acoustic regression checks; distinguishes inconclusive capture from actual speaker evidence.
---

# Reachy acoustic loop

## Routine development on the configured Mac

Use the [Mac partner](../../../docs/operation.md#mac-test-partner) under the
standing authorization in `agents.local.md`. Use `loopy check audio` to
verify the built-in devices, `loopy check voice` for a motion-disabled
conversation and `loopy check` for integrated play. Check the current
owner, clearance, actual faults and any newer stand-down. Keep the Mac mic
local. Compare audible output to the recorded app stream and commanded
movement to measured telemetry. Reserve owner feedback for how the play
feels or an actual change needed in the room.

## Standalone diagnostic for the earlier WSL setup


Compare known robot speaker output with independently captured laptop microphone input. This is a local diagnostic: no model/API credentials are needed, no captured PCM is written to disk or sent to a model, and no motor commands are issued. A synthetic daemon WAV is temporarily uploaded to the verified robot and deleted by its unique filename.

## Establish a usable loop

1. Read the project's `AGENTS.md`, `agents.local.md`, and `research/wsl-microphone.md`. Follow the repo requirement to keep the vendored SDK present/current before robot work. Use the Reachy operating skill for connection recovery if needed. Recheck hardware ID and current address; do not trust the sample address below forever.
2. Coordinate with any running app or agent. Stop only an app you own or have authorization to stop, using its normal cleanup. Check other workspaces/processes as well as `/api/apps/current-app-status`: the daemon may not list laptop SDK clients. The helper also takes this project's `.reachy-app.lock` and the robot's own lock, as the app does; it cannot detect every external audio owner. Do not restart services, cycle torque, move the robot, or evict another client's session for this test.
3. Verify `pactl info` and the `RDPSource` mute/volume state, then the actual Windows default capture device. WSL has no ALSA hardware card; use Pulse `RDPSource`, not `hw:0`. Place the laptop microphone where it hears Reachy. Pulse producing bytes proves neither correct input selection nor acoustic sensitivity.
4. Preserve speaker volume, laptop input gain, placement, and microphone processing across A/B tests. Coordinate any requested changes; do not silently increase gain/volume, disable noise suppression, restart WSL, or install another audio server. A tone may be removed by noise suppression even when speech is audible.

Current-session authorization carries forward. Skill invocation does not require asking again for already authorized speaker tests and laptop microphone capture. Conversely, acquiring permissions or coordinating physical mic placement cannot be inferred from a successful API call.

If input is uncertain, a short built-in sound (`POST /api/volume/test-sound`, after identity and ownership checks) plus user audibility feedback can help establish routing. It is not the same waveform as the continuity test and cannot establish uninterrupted playback. Do not retain a room recording merely to inspect levels; use in-memory capture.

## Run paired tests

Run from the repo root with its existing `.venv`. The helper does not load or print `.env`; do not copy keys into a command. For WebRTC, preserve the environment used by the working app, including `GST_PLUGIN_PATH=/opt/gst-plugins-rs/lib/x86_64-linux-gnu` prepended to an existing value when needed. Pulse/robot network access may require a narrowly scoped sandbox escalation; name the user-authorized loop test rather than seeking permission again.

First inspect the current helper and help text. **Prefer a known synthetic speech reference when available:** this setup captured local speech reliably while pure tones were inconclusive. Generate speech locally (for example, Windows `System.Speech`), convert it to uncompressed **24 kHz mono PCM16 WAV**, and keep duration 3–20 seconds and normalized digital peak at most 0.3. The helper validates these limits before any hardware access; it does not automatically resample or normalize an invalid input. Supply synthetic audio only, never room/customer recordings. Saving the generated reference is fine; saving microphone capture is not part of this workflow.

Use the **same reference file** in each sequential run. Both paths consume its exact PCM samples; the JSON `stimulus` event reports their SHA-256 so paired tests can be checked. WebRTC pads only its final partial 20 ms frame with silence. These concrete robot values were verified on 2026-09-19 and must match current `agents.local.md` and robot identity:

```bash
.venv/bin/python .agents/skills/reachy-acoustic-loop/scripts/acoustic_loop.py \
  --transport daemon --host reachy-mini.local --expected-id configure-your-reachy \
  --reference-wav /tmp/reachy-synthetic-speech.wav --exclusive-audio --mic-confirmed
.venv/bin/python .agents/skills/reachy-acoustic-loop/scripts/acoustic_loop.py \
  --transport webrtc --host reachy-mini.local --expected-id configure-your-reachy \
  --reference-wav /tmp/reachy-synthetic-speech.wav --exclusive-audio --mic-confirmed
```

The reference filename above is an example; create/verify it for this run. No external TTS/model destination or API key is needed. `--reference-wav` cannot be combined with tone parameters. For a simple tone instead:

```bash
.venv/bin/python .agents/skills/reachy-acoustic-loop/scripts/acoustic_loop.py --help
.venv/bin/python .agents/skills/reachy-acoustic-loop/scripts/acoustic_loop.py \
  --transport daemon --host reachy-mini.local --expected-id configure-your-reachy \
  --exclusive-audio --mic-confirmed
.venv/bin/python .agents/skills/reachy-acoustic-loop/scripts/acoustic_loop.py \
  --transport webrtc --host reachy-mini.local --expected-id configure-your-reachy \
  --exclusive-audio --mic-confirmed
```

The flags record operator checks; do those checks before setting them. Runs are sequential, never concurrent. Default stimulus is a 10-second, 660 Hz, 0.06 peak-amplitude tone with 250 ms fades. Bounds are 3–20 seconds, 200–2000 Hz, and amplitude at most 0.1. Keep identical parameters for both paths. Low digital amplitude can be inaudible in a given physical setup; that is an inconclusive test, not permission to raise volume repeatedly.

The daemon path uploads a synthetic mono 24 kHz WAV. The WebRTC path reuses this checkout's `main.wait_media()` and `AudioBridge` timing/resampling/queue code, feeding 24 kHz PCM in 100 ms packets without starting voice or motion. Its media-only SDK subclass suppresses the constructor's automatic-body-yaw policy command. Review these interfaces after app/SDK changes. The SDK may receive robot A/V locally while negotiating readiness; it is neither stored nor sent to a model.

The helper waits for sender readiness, then **two seconds of actual laptop PCM**, then emits `playback_requested` with the capture position. Capture continues on a separate reader thread during playback and keeps a post-playback margin. All PCM stays in memory. A spawned capture process alone is not readiness. If splitting sender and listener across agents in future, preserve this ready → baseline → unique gate → playback ordering; use unique run-scoped gates with timeouts, not stale global `/tmp` markers. Delegate analysis/preparation freely; keep one agent in charge of live audio.

Ctrl-C/SIGTERM triggers owned-process cleanup and attempts deletion of only this run's uploaded WAV. Deleting a file does not stop an already open daemon player: on interruption, its bounded tone may continue for the remainder of the requested duration (at most 20 seconds). The helper does not issue a global stop that could affect another owner. A hard kill or network outage may prevent deletion: use the logged exact `owned_upload` filename and reverify robot identity before cleanup. Never clear the entire sounds directory or stop unrelated capture processes. No volume or input settings are changed by the helper.

## Interpret evidence conservatively

The tone analyzer uses 20 ms Hann-windowed amplitude at the known frequency, a pre-trigger baseline, minimum sustained signal, and expected-duration coverage. Only post-trigger tone counts. It rejects near silence, isolated/pre-trigger transients, wrong-frequency input, or insufficient coverage as `inconclusive` (exit code 2). An empty interior must never become a zero-gap pass.

The speech analyzer filters 250–4000 Hz, computes 20 ms RMS envelopes, and aligns their square roots using normalized correlation. Search is restricted to **0–2 seconds after the playback request**, with the full reference and 200 ms post-roll inside the capture. It requires correlation at least 0.65, active signal at least 10 dB above the pre-trigger baseline, median active RMS at least 0.0005, and at least one second of source-active frames. These conservative screening thresholds are heuristics, not a calibrated audio-quality metric. Inconclusive data receives no weak-window verdict.

Speech weak intervals count only where the reference expects speech (RMS above 15% of its peak), after a robust gain fit; expected pauses are excluded. The JSON reports `source_active_windows/seconds`, alignment coverage, correlation, baseline ratio, weak intervals, and possible clipping (`abs(sample) >= 0.999`, including sample fraction). Clipping qualifies the interpretation even if no weak windows appear: envelope continuity cannot certify clean sound, intelligibility, or full fidelity. Preserve the clipping warning rather than treating zero weak windows as a passing speech-quality verdict.

`tone_observed` or `speech_envelope_observed` means no qualifying weak interval in the evaluated portions of that sample. `weak_intervals_observed` reports measured intervals at least 12 dB below the fitted reference (tone also applies a noise-floor threshold). All exit zero to indicate analyzable evidence, **not** proof the app is fixed. Microphone noise suppression, automatic gain control, movement, and ambient sound can imitate gaps; note clipping or unstable capture when reviewing results.

Report transport, waveform, preserved physical settings, user audibility, captured coverage, and observed intervals. Keep these evidence levels separate:

- Local queue/packet counters and mixer probes show software activity; zero drops does not prove sound reached the room.
- A reliable acoustic capture establishes what this microphone received; it does not alone locate the fault.
- If identical daemon and WebRTC tones are both inaudible or absent from the mic, the comparison is inconclusive. Do not blame WebRTC based on that result.
- A usable daemon baseline and repeatable WebRTC-only gaps under the same setup narrow the path to investigate; subsequent spoken replies still need listening confirmation.

Session example (2026-09-19): the user heard the built-in sound, but not a streamed 660 Hz/0.06 tone; the identical daemon-local tone was also absent from the weak C920/RDPSource recording. Those tone observations did not establish a WebRTC fault or clean playback. Locally synthesized speech subsequently gave strong daemon-path correlation (0.964), while the same WebRTC reference was not identifiable (0.202) despite healthy local mixer counters. The daemon capture reached full scale, so its zero weak-window count was only envelope evidence with a clipping caveat. These dated observations motivate the paired speech test; repeat it for current conclusions. One early analyzer mistook a 40 ms pre-trigger transient for tone: minimum duration and post-trigger coverage are essential.

## Optional actual-conversation loop

When the user wants the computer to emulate a person talking to Reachy, run a bounded test through the **existing voice app**. Unlike the synthetic playback tests above, this uses the app's configured external model. Reuse existing session authorization only when it covers robot audio, that model destination, and any transcript events being examined. This skill does not authorize a new model/transcription service or sending laptop microphone capture elsewhere. Keep the app's credentials in its usual ignored configuration; do not print them.

Use one owner and the app's ordinary lock, connection, voice startup, and shutdown path. Disable motion and face tracking for this audio test, and preserve motion configuration when establishing a media-only SDK connection. Avoid a second SDK client or changing playback timing just for the probe: standalone sender startup can differ from actual app startup; preserve the same readiness checks and timing.

1. Start in-memory laptop capture before the app's greeting and retain a quiet pre-greeting baseline (about two seconds). Confirm baseline PCM arrived and that it is free of the computer prompt and robot greeting.
2. Allow the normal greeting to finish and output to settle. Play one **locally synthesized** computer-speaker prompt, such as “Reachy, please count from one to twenty, slowly and clearly, without skipping any numbers.” Windows `System.Speech` can speak directly; no external TTS is needed. Log prompt start/end, exit status, and capture positions.
3. Tap the app's outgoing model PCM **in memory**, immediately before it enters the unchanged audio bridge. This becomes the expected reply reference. Keep laptop microphone PCM in memory too. Continuous Live PCM can include long stretches of silence; stream start/end is not a spoken-turn boundary. Select the reply to this prompt using response/turn boundaries where available; a large inter-packet gap alone is only a heuristic and must not silently truncate a long answer or join unrelated turns. Separate greeting, computer prompt, and extra turns. If needed, trim **only outer leading/trailing reference silence**, retaining the exact sample/packet-to-capture-time mapping and every internal pause or gap. A long silence-padded reference can make correlation inconclusive even when transcript events list the full answer.
4. Analyze a clean baseline plus an **unchanged contiguous reply window**. Exclude the computer prompt from the baseline estimate; do not remove silences, splice out gaps, or resample time within the reply. If baseline and reply are joined for analysis, retain their offsets and map reported intervals back to the original capture timeline. Require sufficient post-roll and the same correlation, coverage, signal, and clipping checks as the speech-reference test. Capture errors, failed prompts, missing reply PCM, or ambiguous response selection make the run inconclusive.
5. Report two separate findings: whether existing model transcript events contain the expected count through twenty, and whether the microphone contains the corresponding reply without candidate acoustic gaps. Transcript completeness and zero local queue drops cannot establish audible completeness. Use existing transcript events only when already authorized; do not send the microphone recording to transcription as an implicit fallback.

Keep a finite app duration (for example, 60–90 seconds) and use its normal cleanup for the voice session, playback, capture, and owned tasks. Do not leave the conversation running after the test or save reply/room PCM to disk. A wrapper was exercised during this session, but it is not bundled here: review any wrapper against the current app interfaces before running it. The reusable helper's `--reference-wav` mode remains for locally synthesized references, not captured model replies.

## Check application exits as well as acoustic gaps

A reply cutting off can be the application stopping, even with zero dropped
frames, rebuffers and SDK overruns. Read the exit reason and whether Live was
finalized before concluding that audio vanished in the speaker transport.
On 2026-09-19 the user accepted speech and movement, then the session stopped
at about137 seconds when scheduled audio exceeded the2.5-second budget. Maximum
admitted lead was2476.1ms; the rejected chunk was not counted in that maximum.
A successful short listening test and a later reliability failure can both be true.

Preserve the selected1600ms reserve,3second queues and2.5second admission cap
while diagnosing that failure. The longer backlog is an open issue, not a reason
to shrink queues, raise the cap blindly or discard speech. Future backpressure
must account for the500ms Python handoff and HQ resampler chunking while letting
GStreamer own sample timing. No live retry is authorized after stand-down.

If audio startup blocks an unrelated motor comparison, use the
[reachy-motion-diagnostics skill](../reachy-motion-diagnostics/SKILL.md) to test
motion without media, then validate the combined app separately. A health GET
failing after media warmup can be an expired keep-alive connection: fresh
identity-checked reads distinguished that from a robot outage. Refresh at the
known startup boundary; preserve runtime ownership/fault checks.

## Offline validation

No robot or microphone is opened by these checks:

```bash
.venv/bin/python -m unittest discover -s .agents/skills/reachy-acoustic-loop/scripts -p 'test_*.py'
.venv/bin/python /home/diwank/.codex/skills/.system/skill-creator/scripts/quick_validate.py .agents/skills/reachy-acoustic-loop
```

Fixtures cover tone continuity/dropouts, silence, wrong frequency, short/pre-trigger transients, incomplete capture, aligned speech and expected pauses, intentional speech dropout, weak/uncorrelated speech, clipping qualification, WAV format/amplitude bounds, wrong robot identity, active-app refusal, and unique-upload cleanup after capture failure. Hardware routing and user-perceived speech quality require a separate authorized live run.
