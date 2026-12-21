# Gemini Live plus local attention — 2026-09-20

User requested a combined voice, video and face-tracking trial after accepting
the local tracking baseline. Four-minute session 74157; no code changes.

## Configuration

- Gemini 3.8 Live extended thinking MEDIUM / Laomedeia, prompt sheet 2.0.0.
- Camera JPEG feed through the shared latest-frame getter, at most 1 FPS and
  reduced while speaking; local MediaPipe tracking at 15 Hz.
- Accepted attention settings unchanged: 18°/s, 60°/s², 4 Hz corrections,
  aim 65% face height; single 14° search, 1.2 / 0.9 / 1.2 s trajectory.
- Procedural gestures only; one Motion.run motor writer; no lifecycle routines.
- Audio reserve 1600 ms, SDK queues 3 s, admission cap 2.5 s.
- No saved room audio/images or printed credentials; conversation transcripts off.
- Same attention/startup source hashes as the accepted local trial. Gemini module
  SHA256: `4e7d0a2982d8e95fd332c82cbd908e73b02235828e03982bc4b227cf88861ea7`.
  Prior combined validation: 288 tests and Ruff passed.

```bash
GST_PLUGIN_PATH="/opt/gst-plugins-rs/lib/x86_64-linux-gnu${GST_PLUGIN_PATH:+:$GST_PLUGIN_PATH}" \
MPLCONFIGDIR=/tmp/loopy-attention-mpl \
.venv/bin/python main.py --provider gemini --voice Laomedeia --seconds 240 \
  --no-moves --no-cue-llm --playback-buffer-ms 1600
```

## Start and observations

Preflight 16:28:29 SGT: expected hardware ID configure-your-reachy, daemon ready/no
error, local app lock free, no managed app, volume 100, motors already enabled.
Gemini setup acknowledged 16:28:52: Laomedeia / 2.0.0 / MEDIUM.
First attempt exited 1 at 16:29:01: speaker RTP never became steady (0 packets/s).
Gemini closed normally with 0/0 holding utterances. Failure preceded Motion.run
and conversation startup. No hardware cause inferred.

Retry preflight 16:29:56: expected identity, ready/no error, free lock, no managed
app, volume 100, motors still enabled. One reconnect started as session 8573
with the same command. Gemini ready 16:30:11, media ready 16:30:16 at 95 speaker
RTP packets/s. Listening began 16:30:16; four-minute automatic stop around
16:34:16 (then normal cleanup).

First report 16:30:26: 138 camera frames / 123 detections, motion 46.6 Hz,
9.8 s mic / 3.5 s output, no counted mic/speaker drops, overruns or rebuffers.
Max admitted lead 2257.4 ms, no capacity waits. Human verdict follows below.

## Outcome and stand-down

User: “yes to all but interruptions and gemini felt a bit slow and randomly
started talking in spanish. there's something wrong”. This accepts the shown
object identification and facing behavior, not interruption or general fluency.
Further feedback: “the nod sort of happened but it was not v natural and gemini
said out loud \"i am starting the movement\" which needs a prompt correction”.

Gracefully interrupted our exact app process after that report. Gemini closed
16:33:08 with 2 holding phrases / 13 utterances; app exited 0 at 16:33:11.
Final: 172.8 s mic, 32.8 s received/speaker audio, 2662 frames / 2633 detections,
motion last reported 47.5 Hz. Zero counted mic/speaker drops, speech rebuffers,
capacity waits and SDK overruns. Playback rebuffers 7, silence refills 2,
maximum admitted lead 2391.8 ms, minimum 506.2 ms. Largest packet gap 46799.7 ms
and maximum late timestamp 42771.0 ms span conversational quiet intervals;
these are not measured user-to-response latency. No per-turn timing or
interruption count was printed, and transcripts were disabled, so these logs
cannot locate the Spanish switch or prove an interruption's cause.

User requested stand-down, then offline investigation. Final read-only check
16:33:31: expected identity, daemon ready/no error, free local lock, no managed
app, volume 100, motors enabled holding head. No torque-off or power-off. No new
physical/model session or prompt/runtime implementation is part of this stop.

## Offline investigation after stand-down

The user authorized checking the causes while away. No production code, prompt,
motor settings or model configuration changed. The following are reproduced
software weaknesses, not proof of the exact sequence in the live run.

### 1. Audio admission can delay reading an interruption

`reachy_gemini.py:301` awaits `AudioBridge.output()` inside its sole receive loop.
That bridge intentionally backpressures at 25 outgoing 20 ms frames. A synthetic
680 ms packet (the live run's largest packet size), followed immediately by a
provider interruption, reproduced this ordering with the real session and bridge:

| Held playback consumer | After playback resumes |
| --- | --- |
| 1 provider event read | 2 events read |
| 25 PCM frames queued | interruption processed |
| interruption remains unread | 1 speaker clear |

The consumer was deliberately held for the replay. Live scheduling-capacity
waits were zero; this run did not log receive-loop admission stalls. Do not
claim the replay establishes the observed interruption delay's sole cause.
`AudioBridge.capture()` keeps sending microphone samples during speech; its
expression echo gate does not mute the cloud microphone. Cancellation currently
depends on Gemini's explicit `interrupted` event. Input transcripts alone
update body listening; they intentionally do not flush audio.

Fix boundary: the robustness agent's independent receiver/PCM-drain adapter is
the owner. Keep bounded PCM and prompt control-event handling; do not enlarge
the audio cap, add an unbounded queue, or flush on delayed transcript fragments.

### 2. An automatic accent can replace an unfinished requested nod

`BeatSlot.trigger()` (`reachy_expression.py:486`) protects an existing beat from
an automatic beat only while more than 70% of its duration remains, regardless
of the existing source. A requested nod lasts 1.6 s, so after 0.48 s it can be
replaced by the automatic speech `beat_nod` fired by `Expression.compose()`.

A synthetic audible speech-onset event at 0.5 s changed the real composer's
active beat from tool `nod` to automatic `beat_nod`. Unclamped expression pitch
changed from 5.816° to -2.295° across those samples. The final motion writer
still clamps/slews this output; this is not an 8° instantaneous physical jump.
The replay injects a prosody event, not recorded PCM from this conversation.
This is a plausible explanation for a truncated-looking nod, not measured
proof that this particular live nod was preempted.

Small fix: automatic accents should leave an active explicit gesture alone
until it completes; real interruption/sleep/fault must retain revocation.
No need for another gesture scheduler or higher amplitude.

### 3. Response timing changed from the earlier preferred comparison

`scripts/compare_live_voice.py:160` uses LOW; this session used the user-selected
MEDIUM (`loopy_prompt/texts.py`). The new character sheet also replaced the older
comparison prompt. The prior explicit early-yield policy for a new user phrase
is no longer present in that form. These are comparison differences, not causal
latency measurements. Both runs retained the 1600 ms playback reserve; it adds
intentional onset delay but was not a new regression in this run. Do not change
that reserve or the user's selected thinking level silently.

The run logged two holding phrases out of thirteen utterances. Google's
[thinking guide](https://ai.google.dev/gemini-api/docs/live-api/thinking)
describes intermediate speech while background reasoning/tools continue. The
main client's counters do not locate time spent in endpoint detection, model
reasoning, receive admission, scheduled playback or flush. Add a few monotonic
event timestamps before attributing all delay to MEDIUM or to tracking load.

### 4. Spanish and movement narration are prompt-adherence failures

The sent character sheet already includes “Speak English” and bans describing
gestures; `loopy_prompt/body.py` repeats the latter. This is not a missing-sheet
or missing-English-instruction finding. There is also no application string
that directly speaks the reported movement announcement. Tool results are
technical queue acknowledgements; they are sent to Gemini, not directly to TTS.

Google's [voice and language documentation](https://ai.google.dev/gemini-api/docs/live-api/capabilities#change-voice-and-language)
says native audio selects language automatically and does not support an explicit
language-code setting. Adding `languageCode` is therefore not a supported fix.
No transcripts or room audio were retained, so the exact trigger for switching
to Spanish is unknown. Do not blame the voice, an accent, background speech or
video text without evidence.

Proposed narrow prompt correction, in the body/tool layer while preserving the
character sheet verbatim: remain in English unless explicitly asked to switch;
perform a successfully queued movement silently; queue acknowledgement is
internal and needs no spoken status, progress preface or completion claim;
explain failure briefly when needed. Preserve actual tool calls and truthfulness.
This is an untested proposal, not a guaranteed language or interruption fix.

### Reproduction and next verification

Saved synthetic replay (retired; in git history at 139f75a):

```bash
timeout -k 3 20 .venv/bin/python research/measurements/gemini-attention-replay-2026-09-20.py
```

Both probes passed outside the sandbox; its thread executor caused the initial
15 s attempt to time out without a result. No model, robot, camera or microphone
is used. The successful replay is diagnostic evidence; it does not change the
earlier 288-test implementation result into a claim that these bugs are fixed.
For the next authorized live run, retain accepted tracking and record event
timings for input speech/transcripts, server interruption, flush completion,
first scheduled audio, tool admission and gesture start/end. Human judgement
still owns language, naturalness and audible interruption acceptance.
