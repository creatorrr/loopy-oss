# Gemini Live mishearing after the 500 ms end-of-speech change

Offline analysis of the 2026-09-27 recorded sessions, prompted by "it mishears things a lot
now, more so than before". No robot, running app or control socket was touched. Recordings,
transcripts and per-utterance artefacts stay private under
`~/loopy-data/analysis/mishearing-2026-09-27/`; this note carries aggregate numbers only.

## Answer in brief

- **The 500 ms setting is a minor cause.** On identical audio it adds about 9 % more Live
  activities and about 40 % more non-speech ("ghost") activities. It does not change word
  accuracy (25.7 % vs 24.8 % WER, within the 8 % run-to-run noise), and it saves 0.36 s per turn.
- **Most of the rise is in the audio of the later sessions.** Live's WER on the morning audio
  is 13 % under either VAD setting; on the afternoon audio it is 29 % under either. Two
  independent ASRs also struggle more with that audio. The speaker sat about 1.15× farther
  away, and the speech was show-and-tell with character and object names.
- **The robot makes noise right after every turn.** When Live's transcript arrives, which
  happens at `activityEnd`, the robot snaps its antennas into the listening pose. About
  0.5 s later that motor noise reaches the mic stream, and Live sometimes opens a new
  activity on it. When a ghost gets any text, it is a word or two, often not English. Ghosts
  become user turns and cut off replies. One led to a Spanish reply.
- **The language flips are a transcription-side problem, and a hint fixes them.**
  `inputAudioTranscription.languageCodes=["en-US"]` cut non-English transcripts from 19 to 2
  and WER from 25.7 % to 18.8 % on the same audio. It had no effect on segmentation or latency.
- **The wake phrase is never transcribed as the name** (0/9, before and after the change).
  With `customVocabulary`, Live got it 2 times out of 9.
- **Not causes:** robot self-echo (the mic is quieter while Loopy talks than in silence), mic
  level, and the ER audio arm.
- **The transcript understates what Live understood.** Live answers from the audio. In several
  turns with badly wrong transcripts, the reply still fit what the reference ASR heard. The one
  clearly wrong reply in the data, the Spanish one, followed ghost turns. Of the reported
  examples, one comes from a morning session with the default VAD, and one is what all three
  ASRs heard.

## Data and method

The 3 sessions before the change used the server-default VAD with a 1600 ms reserve.
The 5 sessions after it (6 Live connections) used `silenceDurationMs=500` with an 800 ms
reserve. Nothing else in the Live setup changed except system-prompt edits about tool
status and capabilities. That comes to 18.5 min of audio sent to Live, 98 Live activities
and 83 replies.

Steps in `scripts/live_mishearing.py`:

1. **Segmentation.** Each `voiceActivity` ACTIVITY_START/END pair is one activity.
   `audioOffset` is seconds into the outbound stream: the replay reproduces it exactly, and
   it matches the send offsets to within 0.1 s. Every `inputTranscription` chunk goes to the
   latest activity. A clip runs from 0.3 s before START to END, cut out of `ws/NN-live.out.wav`.
2. **Capture time.** Each out.wav frame was matched byte-for-byte to `mic_16k.wav`: the
   offset was constant at 5 anchors per connection, with no dropped frames. That gives capture
   time, so each activity could be lined up with speaker playback (`speaker.jsonl` push time
   plus lead) and with antenna and head targets (`targets.jsonl`).
3. **Labels.** The first activity of a connection is the wake phrase. An activity is a ghost
   if its clip RMS is below −38 dBFS. The ghosts sit at −40 to −55 dBFS, against −11 to −37
   dBFS for speech and wake phrases, and both reference ASRs hallucinate on them. One soft sound under robot
   speech is labelled ambiguous. Everything else counts as user speech.
4. **References.** The primary reference is **faster-whisper large-v3-turbo**: local, CPU
   int8, beam 5, forced English, installed in a separate venv, no cost. Language ID was run
   without forcing English. The second reference is OpenAI **gpt-4o-transcribe** with
   `language=en`, 458 s of audio for about $0.05. On this audio gpt-4o-transcribe often
   answers in another script, so it is used only to find the turns where both references
   agree to within 25 % WER ("high-confidence"). WER uses light normalisation: case,
   punctuation, contractions, digits, and spellings of the robot's name.
5. **Fragmentation vs acoustics.** WER is scored per user turn: consecutive activities less
   than 2 s apart with no completed reply between them. Split turns are counted separately,
   so the WER is independent of where Live cut the turn.
6. **Controlled replay** (`scripts/live_replay.py`). Every connection's outbound audio was
   streamed at 1× into fresh `gemini-3.8-live-extended-thinking` sessions (LOW thinking,
   same voice and transcription settings). The system instruction was the language rules only.
   Tools, camera frames and the robot were not involved. On the same audio, the 500 ms replay
   reproduced the recorded segmentation exactly (75 activities, 12 ghosts). Its transcripts
   differ from the recorded ones by 7.7 % of words, which is the run-to-run noise floor.
   Replay WER is scored per connection: all non-ghost Live text against the reference for
   every wake and user activity. That makes it independent of segmentation.

## Results: recorded sessions

| | default VAD, reserve 1600 | 500 ms, reserve 800 |
|---|---|---|
| Live audio | 5.6 min, 3 connections | 12.9 min, 6 connections |
| activityEnd per reply | 23/22 = 1.05 | 75/61 = 1.23 (objects-800ms 24/16 = 1.50) |
| user / wake / ghost activities | 18 / 3 / 2 | 56 / 6 / 12 (+1 ambiguous) |
| ghosts per 100 user activities | 11 | 21 |
| ghosts right after the user's own speech, same turn | 1 | 10 |
| user turns split into more than one activity | 1/18 (6 %) | 16/47 (34 %) |
| ... of which speech split from speech | 0 | 9 |
| true mid-sentence audio cuts | 0 | 1 |
| end of speech → activityEnd, median | 1.02 s | 0.68 s |
| **WER vs faster-whisper**, per user turn | **7.4 %** (94 words) | **27.4 %** (303 words) |
| WER, turns where both references agree | 4.2 % (13 turns) | 12.6 % (24 turns) |
| WER vs gpt-4o-transcribe | 25 % | 49 % |
| Live transcript non-English on English speech | 0/18 | 6/56 (whisper LID: 55/56 English) |
| Live transcript non-English on ghosts | 2/2 | 3/12 |
| model replies in Spanish | 0/22 | 1/61 (after two ghosts) |
| wake phrase transcribed as the name: Live / whisper | 0/3 / 2/3 | 0/6 / 5/6 |

In the 500 ms sessions, fragmentation added no word errors beyond the acoustic ones:
segment-level and turn-level WER are both 27.4 %. Two second fragments came back with no
text (3 % of reference words), but in the replay both were transcribed under every variant,
so that was a sporadic drop.

## Results: same audio, different settings (replay)

This covers all 9 connections (18.5 min, 420 reference words, 74 user activities). "Missed"
means a recorded user utterance with no Live activity. "END delay" is the median shift of
activityEnd relative to 500 ms on matched activities.

| variant | activities | ghosts (with text) | non-English transcripts | replies interrupted | WER | missed user | END delay |
|---|---|---|---|---|---|---|---|
| 500 ms (as deployed) | 99 | 14 (14) | 19 | 24 | 25.7 % | 0 | 0 |
| server default (~860 ms) | 91 | 10 (10) | 15 | 16 | 24.8 % | 1 | +0.36 s |
| 700 ms | 89 | 8 (8) | 13 | 13 | 25.5 % | 1 | +0.20 s |
| 500 ms + START_SENSITIVITY_LOW | 80 | 2 (2) | 3 | 9 | 25.0 % | 6 | 0 |
| 500 ms + `languageCodes` en-US + `customVocabulary` | 99 | 14 (5) | 2 | 21 | **18.8 %** | 0 | 0 |
| 700 ms + LOW + en-US + vocabulary | 78 | 2 (1) | 0 | 6 | 22.6 % | 6 | +0.20 s |

By audio group, Live's WER was 13.3 % on the morning audio under 500 ms, 700 ms and
default alike, and 29.8 %, 29.5 % and 28.6 % on the afternoon audio. The en-US hint brought those to 8.6 % and
22.2 %. Wake-phrase hits: 0/9 without vocabulary, 2/9 with it. "Interrupted" counts are
comparable across variants but not with the recordings, because replay replies are forced
to be short. The replay slightly favours longer silences on ghosts. The recorded robot noise
is timed to the 500 ms activityEnd, so a longer window can swallow it. Live, the antenna
would move at the later END and the noise would land after it.

## Findings

1. **Fragmentation.** On identical audio, 500 ms instead of the server default produces 8
   more activities, 4 more ghosts and 8 more interrupted replies, at the same WER. The 0.34
   to 0.36 s it saves is real. Most split turns break at a sentence boundary. Only one
   recorded split cut a sentence in half.
2. **Robot self-noise after activityEnd.** In both configurations, 84 of 89
   `inputTranscription` messages were followed within about 10 ms (median) by a fast antenna
   move. The chain is `loopy_app.py` `on_text` → `Expression.note_user_text` →
   `env.note_input_transcript` → listening pose. Antenna moves at least 1.5 s from any speech
   raise the mic by +6 to +9 dB 0.4 to 0.6 s after the command, peaking at about +12 dB near
   0.55 s. That fits the receipt latency of robot audio. 11 of the 14 ghosts had a fast
   antenna move in the second before they started, and none had a head move alone. 8 of the
   10 ghosts that follow user speech start 0.4 to 0.7 s after its activityEnd. Transients more
   than 12 dB above the floor within 1.2 s of END follow 21/21 (default) and 52/62 (500 ms)
   user and wake activities, and only 1 and 7 of them open a Live activity. The evidence is circumstantial: timing, level, and
   ghost audio that contains no speech. It has not been confirmed with the antennas held still.
3. **Acoustic difficulty of the afternoon audio.** The difficulty is not caused by the VAD
   (see the replay). Independent indicators show it: whisper confidence dropped (median
   avg-logprob −0.44 → −0.52), and the references agree on 54 % (30/56) of user activities
   instead of 72 % (13/18). The median face box shrank from 196 to 170 px, so the speaker was about 1.15×
   farther away. The content was show-and-tell with character and object names and casual
   interjections. SNR was unchanged (median 37.9 vs 37.4 dB).
4. **Language drift is in Live's transcription.** Every flipped segment is English according
   to whisper's language ID. None of the flips was reproduced once `languageCodes` was set.
   Only one model reply switched language, and it followed two ghost turns.
5. **Wake phrase.** The pre-roll puts "Hey Loopy" at the very start of the stream. It is often
   loud (median RMS −19 dBFS vs −24 to −25 dBFS for speech) and clips in 4/9 connections, up
   to 71 samples. Live renders it as letters or drops it. This behaviour is the same before and
   after the change.

## Confounders checked

- **Robot self-echo: none.** While Loopy speaks (speaker about −21 dBFS), the mic sits at
  −54 to −67 dBFS median, at or below the room floor (0 to 9 dB below). The on-robot AEC
  ducks it. Only 4 Live starts overlapped robot speech: 3 user barge-ins and the one
  ambiguous soft sound. No ghost started during robot speech. The 800 ms reserve plays no
  part.
- **Mic level and clipping.** Median user-speech level is −25.4 vs −23.9 dBFS. The two
  mic_raw channels are identical (processed mono). Clipping was found in 2/56 user
  activities, 0/18 before the change, and 4/9 wake phrases. The retest-fixes session had a
  noisier room (quiet median −47 dBFS against −52 to −60 elsewhere).
- **ER audio arm (er-audio-direction only): no effect found.** ER received 3.2 s of audio on
  its own socket. Live's stream stayed continuous (largest send gap 59 ms, exact PCM match to
  the mic), and the 2 user turns in that session were transcribed correctly. The sample is
  small.
- **Head motion (ER on/shadow, face tracking).** No ghost lined up with a head move alone.
  In the second before each ghost there was an antenna move only (9), antenna and head (2),
  or neither (3).
- **Distance and position.** The median face box was 196 vs 170 px wide (1280 px frame),
  and the face was visible in 89 % and 88 % of user activities.

## Recommendations (ranked; not applied)

1. **Stop the antenna snap on transcript arrival.** Keep the mic-energy listening cue, but
   drop the `note_input_transcript` trigger, or make that move slow and small. Low risk,
   because it is cosmetic. Expected to remove most post-END ghosts (10 of 12 in the 500 ms
   sessions), the replies they interrupt, the one-word foreign "user turns", and the Spanish
   reply they caused. Check first: one short session with the antennas held still should
   leave the ghosts after activityEnd close to zero.
2. **Set `inputAudioTranscription: {languageCodes: ["en-US"], customVocabulary: ["Loopy",
   "Hey Loopy", "Diwank"]}`.** This is documented in the Live API reference under
   AudioTranscriptionConfig (https://ai.google.dev/api/live), and `gemini-3.8-live-extended-thinking`
   accepted it at setup. On replay it cut non-English transcripts from 19 to 2 and WER from
   25.7 % to 18.8 %, and wake hits went from 0 to 2 of 9, with no latency or segmentation
   cost. It fixes the transcript that the app, ER's transcript arm and the logs see. The model
   still hears raw audio. The Live guide says native-audio models pick the output language
   themselves and do not take a language code
   (https://ai.google.dev/gemini-api/docs/live-guide), so keep the English-only rule in the
   system prompt.
3. **`silenceDurationMs`: raise to 700 only if split turns still bother after 1 and 2.**
   On the same audio, 700 ms gave 89 activities, 8 ghosts and 13 interrupted replies,
   against 99, 14 and 24 at 500 ms, with the same WER. Google's guide recommends 500 to 800 ms and puts the server's internal
   default at about 800 ms. It warns that shorter values fragment utterances "losing
   cross-fragment context". 700 ms costs 0.20 s per turn and the default costs 0.36 s.
   Neither changes WER on this audio.
4. **Do not use START_SENSITIVITY_LOW as the ghost fix.** It removed 12 of 14 ghosts but
   missed 6 of 74 real user utterances, including short ones at normal level (−26 to −29
   dBFS). A robot that ignores a short reply is worse than one that hears a ghost. Revisit
   only if ghosts persist after recommendation 1.
5. **Wake phrase.** Trim the pre-roll so Live's stream starts after the wake phrase, and tell
   the model it was called by name in a silent text note. Otherwise rely on `customVocabulary`
   from recommendation 2. Clipping on the first loud word after a long quiet may mean the
   robot's on-board AGC is at high gain. That is not verified.
6. **No client-side gain or AGC.** Speech is already about −24 dBFS with about 37 dB SNR.
   Extra gain would raise the antenna and motor noise behind the ghosts and the clipping on
   wake and command words.
7. **`prefixPaddingMs`: leave unset.** Only the wake phrase showed onset loss, and that comes
   from the pre-roll, not from padding. Leave `endOfSpeechSensitivity` unset too: the default
   is HIGH (per the API reference), and `silenceDurationMs` already covers early ends.
8. **Keep the 800 ms playback reserve.** Echo is not a factor.

## Cost and reproduction

- faster-whisper: local, free. gpt-4o-transcribe: 458 s of audio, about $0.05.
- Live replays: 2.25 M tokens (1.57 M text-in, 0.52 M audio-in, 29 k audio-out, 52 k
  thinking) across 54 connection-runs (6 variants × 9 connections), plus setup-only probes.
  That is about $2.8 at Gemini 2.5 native-audio list prices; 3.8 pricing was not checked.

```sh
A=~/loopy-data/analysis/mishearing-2026-09-27; S=research/measurements/scripts
uv venv $A/venv && VIRTUAL_ENV=$A/venv uv pip install faster-whisper jiwer soundfile numpy websockets
$A/venv/bin/python $S/live_mishearing.py extract
$A/venv/bin/python $S/live_mishearing.py asr --model large-v3-turbo --detect --threads 8
$A/venv/bin/python $S/live_mishearing.py openai            # needs OPENAI_API_KEY
$A/venv/bin/python $S/live_mishearing.py levels
$A/venv/bin/python $S/live_mishearing.py score
$A/venv/bin/python $S/live_mishearing.py confounders       # echo, antenna chain, post-END transients, hangover
.venv-face/bin/python $S/live_mishearing_faces.py          # face-box width per activity
$S/live_replay_all.sh vad500 default vad700 vad500_startlow vad500_en vad700_startlow_en   # needs GEMINI_API_KEY
$A/venv/bin/python $S/live_mishearing.py replay-score
$A/venv/bin/python $S/live_mishearing.py replay-extras     # missed utterances, END shift, noise floor, tokens
$A/venv/bin/python $S/live_mishearing.py summary           # aggregate JSON beside this note
```
