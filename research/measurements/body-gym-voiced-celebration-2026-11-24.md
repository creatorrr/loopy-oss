# Loopy celebrating while it speaks

The Mac E4B simulator can play the learned three-part celebration in response to Loopy’s own speech. In twenty file-fed utterances, it began all fifteen intended celebrations during playback, completed all three bursts on each, and made zero speech-gesture claims on five quotations. The previous checkpoint also recognized all fifteen. Its shorter gesture had previously lost a silent preference comparison. Once the judges had the voice or the time-aligned words, neither consistently preferred the longer performance. The new checkpoint is available as an opt-in. [Watch and hear both controllers, with their head cameras](/home/diwank/loopy-data/experiments/loopy-voiced-celebration-v24/speaking-comparison.mp4) · [Earlier silent comparison](body-gym-celebration-phrases-2026-11-24.md)

## From speech to movement

The new checkpoint inherits the v22 weights and adds the three supervised numeric motor heads trained in the preceding experiment. A signed, admitted delight decision on the audible playback opens the first burst. The application tracks its turn, phrase and next burst. Further proposals use the current measured pose after the preceding burst finishes. Each passes the app’s normal path rehearsal before reaching the sole motor writer. A playback cut or new System 2 directive can cancel a burst already in progress. The trial changes motion execution. Its speech classifier and E4B backbone weights are inherited.

The matched runs on the Mac used the normal worker subprocess, its actual inference delay, marked 20 ms audio chunks, a 50 Hz writer and a head-mounted 1 fps room camera. Both checkpoints listened to the same recordings at the same perch and starting pose for each case. The nine earlier delighted lines and three quotations were a regression suite. Two fresh Gemini 3.8 Live conversations contributed six more delighted lines and two quotations. A text judge independently confirmed their stances. All eight new waveforms had distinct hashes across 440 earlier unique utterance files checked. The audio in every comparison video correlated above 0.99 with its source PCM after the 640 ms lead-in. [Waveform checks](/home/diwank/loopy-data/experiments/loopy-voiced-celebration-v24/waveform-audit.json)

| Held speech outcome | Single phrase | Three-part celebration |
| --- | ---: | ---: |
| Correct measured onset during delighted speech | 15/15 | 15/15 |
| Quiet quotations by signed speech-gesture claims | 5/5 | 5/5 |
| Measured onset in the word-cue window, earlier recordings | 2/9 | 2/9 |
| Measured onset in the word-cue window, new recordings with an agreed cue | 2/5 | 3/5 |

The timing window ran from 300 ms before to one second after the first audible transcript prefix that Gemini and GPT independently labeled delighted. For one fresh recording they never agreed on a prefix, although the complete utterance was judged delighted. Prosody can communicate affect earlier. The 50 Hz trace determines when movement crossed 2° or 0.7 mm after the speech claim. No plan admitted on either speech panel failed the independent writer replay. Some ambient proposals from a turned posture were rejected on both checkpoints. [Trial outcomes and cue offsets](/home/diwank/loopy-data/experiments/loopy-voiced-celebration-v24/results.json)

## What the voice changed

The judges saw the paired performances in both left/right orders. Gemini received the silent mesh movements muxed with Loopy’s original speech, sampled at 12.5 fps. GPT received twenty timestamped frames and the aligned spoken words. The question asked separately which movement conveyed the speaker’s expression more clearly and which moved more naturally with the speech. A win required the same selection in both orders.

| Six new delighted utterances | Three-part wins | Single-phrase wins | Order-dependent |
| --- | ---: | ---: | ---: |
| Gemini, expression | 1 | 2 | 3 |
| GPT, expression | 0 | 1 | 5 |
| Gemini, timing | 1 | 1 | 4 |
| GPT, timing | 2 | 1 | 3 |

On four comparisons between the exact full performance and a copy delayed 1.44 seconds, **both judges favored the original timing on three** and changed sides on one. Both judged two identical quotation controls equal on both questions. A separate counterfactual held the last reached posture if another burst would have started at least 240 ms after the audio ended. This changed three of the six delighted clips. Both judges preferred the shorter ending for the same one clip on both questions. The other two showed disagreement or order effects. Gemini also gave an apparent expression advantage twice among three byte-identical motion controls in that follow-up. These outcomes support individual human review before choosing a general speech-length rule. [Blind audiovisual ratings](/home/diwank/loopy-data/experiments/loopy-voiced-celebration-v24/visual.json) · [Ending-length ratings](/home/diwank/loopy-data/experiments/loopy-voiced-celebration-v24/bounded-visual.json) · [Gemini video input](https://aistudio.google.com/docs/video-understanding)

## Controllability in conversation

Streaming arousal 0.18 or 0.86 before the same recording produced a complete celebration in all eight trials. Higher arousal increased both head-height and antenna-spread excursion in all four pairs. The lower setting moved the head about 10 mm and opened the antenna spread by 85–90°. The higher setting gave about 14 mm and 113–120°. Each full native performance took about 3.1–3.3 seconds including the intervals between worker decisions.

Three mid-gesture head holds settled with under 0.001° of subsequent head or torso drift. Antennas moved in one head-only hold. Three cuts of the outgoing audio canceled all remaining celebration bursts. A new room speaker interrupted four more performances. Loopy turned its head at least 5° toward that person in 0.34–0.64 seconds on all four, finishing 24–33° toward them. The same four microphone-silent controls produced zero such turns. These simulations supplied the speaker’s head-relative bearing.

One of the three System 2 curiosity requests initially canceled the celebration and left the body still. Ongoing self-speech won the next decision and the affect request aged out. The app now gives a newly streamed, demonstrated affect its first decision even while the previous utterance is audible. **All three retests reached the curiosity reference shape**, with a replacement plan admitted in 0.08, 0.12 and 0.22 seconds. The previous run reached the shape on two. Delayed follow-through after a new directive, playback cut, camera timeout and new marked turn is also covered by regression tests. [Live worker](../body-gym/body_gym/celebration_performance.py) · [State routing](../body-gym/body_gym/expressive_policy.py) · [Mac replay instructions](/home/diwank/loopy-data/experiments/loopy-voiced-celebration-v24/replay.md)

## In the full Gemini Live app

The Mac app used its normal Gemini connection, local E4B worker, Atlas library room, HUD, SDK mockup and private file microphone and speaker. The first runs exposed a simulator fault. Bursts of network audio could reach the file speaker faster than real time. In one run 19 body observations contained Loopy’s recent speech, yet only four had an active turn marker and three had any audible transcript. Pacing the file speaker at 24 kHz brought those counts to 30/30 marked and 24/30 with words. The first two synthetic microphone WAVs were byte-identical between these trials. Gemini generated fresh replies in each. A separate deterministic test checks fifty consecutive 20 ms packets against the playback clock.

Two paced conversations used the same three microphone WAVs and the same E4B checkpoint, starting with news about a strawberry ripening. With its usual character sheet, Gemini replied with understated pleasure. The body initiated zero celebrations on those three replies. The audio-only reviewer read delight in each response. Asking the usual character to deliver three overtly excited lines produced three demurrals. The body made other speech gestures, including a head shake, and initiated zero celebrations.

Giving only Gemini an openly delighted voice prompt in the trial runner produced three full sets of admitted bursts on the three replies. The first measured movements crossed threshold 2.68, 2.78 and 1.11 seconds into the corresponding playback, all while the voice was audible. The independent audio reviewer called two of those replies delighted and the first a plain report. An exploratory one-reply session with that voice prompt also produced all three bursts. Its first measured movement arrived 0.63 seconds into the reply. The replica film uses the two speakers’ original PCM aligned to each file speaker’s clock and interpolates between observed body poses, sampled approximately four times a second. [Watch the strawberry replies from both voice prompts](/home/diwank/loopy-data/experiments/loopy-voiced-celebration-v24/full-app-voices.mp4) · [Full app observations and audio ratings](/home/diwank/loopy-data/experiments/loopy-voiced-celebration-v24/full-application.json)

These trials expose a gap in training on explicitly expressive speech. Quiet pleasure needs examples from the ordinary voice alongside neutral reports and exuberant celebration. A preference label can distinguish an attentive antenna lift from a full-body celebration at the same positive valence. The opt-in checkpoint and replay archive are under `/lambda/nfs/diwank-reachy-utah/loopy-voiced-celebration-v24/`. All movement results here use simulators.

The gym suite passed all 66 tests and the focused audio suite passed all 52. Across two application-suite shards 1,943 tests passed, one was skipped and one timing-sensitive reach-sweep assertion failed. It passed on a separate idle rerun using one BLAS thread. The initial unsharded run was interrupted after it stopped progressing in the output lifecycle tests. That section passed in the split run.
