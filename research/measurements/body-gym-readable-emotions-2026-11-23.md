# Reading Loopy's movement without speech

One person watched four silent simulator clips labeled A–D without seeing the requested states or a list of possible answers. Each clip used the same personality, camera, and starting scene. The intended labels were saved before the review. [Watch the 14-second clip](/home/diwank/loopy-data/experiments/loopy-performance-v4/silent-review.mp4)

| Clip | Requested state | What the viewer saw |
| --- | --- | --- |
| A | Disappointment | “sad” |
| B | Hold the head still | “just still (didnt do anything)” |
| C | Curiosity | “confused (or curious?)” |
| D | Delight | “excited (or celebrating?)” |

Sadness, stillness and celebration came through. The forward head tilt conveyed a questioning attitude. This review leaves curiosity and confusion unresolved. It covers one performance of each state with the good-guy personality. [Sealed key](/home/diwank/loopy-data/experiments/loopy-performance-v4/review-key.json) · [Recorded response](/home/diwank/loopy-data/experiments/loopy-performance-v4/operator-review.json)

## How the movement was generated

The new library contains 472 demonstrations admitted by the simulation's production motion writer and checked against the SDK linkage. Delight compresses, springs up, rebounds and lifts again. Curiosity leads with one antenna, leans forward and holds a lateral head tilt. Disappointment withdraws and sustains a low head and drooped antennas. Each performance preserves the current speaker heading. A learned policy selects from the library using the system prompt, state, pose and current input.

In 32 directly requested state trials across eight personalities, the intended joint motion appeared on all 24 expressive requests, and all eight head holds stayed still. A separate Gemini video judge saw continuous silent SDK mesh video at 10 frames per second. It identified the physical movement on 7/8 calibration clips, including both still controls. Its emotion judgments varied considerably.

| Correct visual judgments across eight personalities | Previous controller | Human-reviewed library | Alternate spring |
| --- | ---: | ---: | ---: |
| Curiosity | 8 | 8 | 8 |
| Disappointment | 4 | 8 | 8 |
| Stillness | 8 | 8 | 8 |
| Delight | 0 | 0 | 5 |

The judge called the human-recognized celebration curious. The alternate spring uses larger synchronized antenna movements and has no human rating. The simulator checkpoint preserves the reviewed version of D.

## When the robot chooses the motion from speech

The simulator replays marked, mono PCM from Loopy's own voice at its measured Mac worker decision rate. Camera observations arrive at 1 Hz, while a single writer and SDK linkage advance at 50 Hz. The speech policy has access to the audio samples available at each decision. The scoring code reads the resulting pose trajectory. A successful manually requested expression measures a different ability from recognizing when to perform it during a conversation.

| Matched replay | Previous expressive v3 | Reviewed v4 | v4 with quote filter and retreat recovery |
| --- | ---: | ---: | ---: |
| Own emotional utterances produced the intended shape, familiar Gemini voices | 31/36 | 31/36 | 30/36 |
| Own plain or reported speech omitted all three shapes | 23/24 | 23/24 | 23/24 |
| Yes, no and unsure produced exactly the requested gesture | 45/48 | 44/48 | 45/48 |
| Correct gesture within 600 ms of the spoken cue ending | 36/48 | 36/48 | 36/48 |
| False gestures on own neutral or quoted words | 3/48 | 5/48 | 3/48 |
| Mid-stroke holds succeeded | 26/32 | 25/32 | 26/32 |

The recovery library adds 386 writer-verified retreats from intermediate expressive poses. In a recorded “Hmm, possibly the model train” example, the controller first cocked its head and leaned forward. With the correction, it then moved visibly back 620 ms after the uncertainty cue ended. That was 160 ms faster than v3 in this example. The original 600 ms timing gate still counts this response as late. [Side-by-side replay with the original audio and measured fore–aft travel](/home/diwank/loopy-data/experiments/loopy-performance-v4/recovery-comparison.mp4)

In a further 96 loosely worded replies about new objects, three previously unevaluated Gemini voices changed the picture. Both v3 and the reviewed v4 produced the intended emotional shape on 17/36 lines. The more selective recovery checkpoint produced it on 10/36. It passed 22/24 factual and reported controls, but produced the exact yes/no/uncertain gesture on only 2/36. Some prompts to agree elicited simple praise of an object, which is ambiguous in isolation. The test records compliance with the requested conversational intention. It also exposes a real shortfall on unambiguous lines such as “I'm really not sure about that detail myself.” These results support using the reviewed movements for streamed states while treating speech-triggered expression on new voices as experimental.

## Listener and intensity experiments

A separate speech-intensity experiment used 264 synthetic recordings with matched words and voice at two instructed strengths, and acted recordings from RAVDESS. Another experiment used 806 hash-verified CREMA-D voice clips with listener-voted labels. Across held-out CREMA-D actors and phrases, the stronger of two exploratory room-affect encoders found 4/10 happy voices and 1/11 sad voices. It left 77/80 other clips alone. This result does not support enabling an automatic happy/sad reaction to a person from their voice alone. [RAVDESS original recordings](https://zenodo.org/records/1188976) · [CREMA-D authors' dataset and listener labels](https://github.com/CheyneyComputerScience/CREMA-D)

## Native simulator check

The reviewed and recovery checkpoints ran through the Mac worker using recorded PCM and simulated 50 Hz movement. The recovery worker crossed the requested shapes at 1.02 s for delight, 1.48 s for curiosity, and 1.20 s for disappointment after playback began in one familiar-voice session. The plain and reported lines produced no submissions. Its separate directed right tilt produced 12° of roll and zero yaw. The room-speaker fixture produced 11.7° of yaw. Held-head fixtures stayed level. All 24 checkpoint files matched the training host by SHA-256. The body-gym suite passed 43 tests and the application body-policy suite passed 12. Physical tracking and human perception of the new retreat have not been measured. [Simulator instructions](../../docs/operation.md)

## Following Loopy's words during playback

The marked-speech experiment uses the same reviewed movements. The audio bridge tags each submitted chunk with its own utterance ID and estimated playback time. A new acoustic readout learns seven speech intentions from the resident Whisper encoder and the incoming sound. When Gemini supplies its incremental output transcription, a second learned readout uses the partial words. A prefix becomes eligible once playback reaches the amount of PCM the provider had delivered with it. A voiced audio window is required. The worker's receipt is consumed only when the simulator admits the movement. A head hold and an explicit body command retain priority. An interruption clears the word and sample history.

Sixty-six file-fed Gemini Live sessions supplied 528 short responses with timestamped transcription deltas. Training used 384 responses, validation 48 and testing 96. Topics and voices were disjoint across these partitions. The new voices in the test set were Algieba, Autonoe, and Iapetus. Each test voice answered about four new objects. The table compares the same audio, initial poses, fixed scoring functions, and simulator clock.

| Actual simulated response | Previous recovery controller | Retrained marked audio | Marked audio and timed words |
| --- | ---: | ---: | ---: |
| Yes, no and uncertainty produced exactly one correct semantic gesture | 19/36 | 35/36 | 36/36 |
| Delight, curiosity and disappointment produced the target joint shape | 17/36 | 32/36 | 32/36 |
| Factual or reported lines omitted semantic and emotional gestures | 22/24 | 21/24 | 24/24 |
| Total | 58/96 | 88/96 | 92/96 |
| Median motion onset from playback start, successful expressive cases | 1.16 s | 0.94 s | 0.76 s |

All 68 successful gestures in the last column began before speech ended, and the trajectory writer rejected zero proposals. The human review covers what four requested movements looked like. These speech results score joint motion against predefined criteria. The 29-second replay shows six replies in one held-out voice, with the original audio. [Watch Loopy speak and move](/home/diwank/loopy-data/experiments/loopy-performance-v4/marked-speech-demo.mp4)

On the separate earlier 96-turn panel of loosely worded praise, disagreement, and other conversational intentions, retraining raised the audio-only controller from 34 to 62 successes. This is a retrospective transfer check, and Aoede appears in the new training mix. Implicit disagreement remained especially difficult at 0/12. The short-turn model permits one marked gesture per utterance. It has not learned to perform a sequence of changing intentions across one long reply.

The native Mac body controller also ran a complete eight-reply file-fed session with the marked checkpoint. It admitted the six expected movements, submitted nothing on the two controls and rejected no trajectory. The checkpoint's 26 files matched the training host. This run exercised the production controller, audio window and worker with a simulated writer and estimated playback timestamps. The physical robot and laptop audio devices were outside the experiment.

On the older 462-episode regression panel, the retrained audio readout preserved 45/48 correct semantic gestures, but false gestures on quotes or neutral speech rose from 3/48 to 9/48. On-time gestures fell from 36/48 to 28/48 and successful mid-stroke holds from 26/32 to 18/32. The installed Live option uses the earlier acoustic controller whenever there are no eligible words. It reproduced 45/48 correct semantic gestures, 36/48 on time, 3/48 false gestures and 26/32 interrupted holds under those conditions. The explicit held-head checks passed 96/96 and room-speech checks passed 92/96.

## Transfer to ordinary conversations

In a second panel, Gemini answered everyday questions about four objects. One control asked it to read a visitor's note containing a positive exclamation and “yes”. All 12 quotations initially elicited an unwanted gesture. The text readout recognized the attribution. The final spoken words were still in the two-second acoustic history and they triggered a second decision during a pause or after the stream ended. The corrected controller lets the current gesture settle, while permitting a new speaker, a sound event or a System 2 directive to interrupt. The correction eliminated the false gestures on these 12 quotations.

New training text covered 16 everyday domains, with four reserved for validation. Gemini generated 14 replies for each of eight speech intentions in each domain. The training also included attributed speech, ordinary neutral text and earlier speech acts. A held-out domain and voice comparison selected a learned linear readout that combines word features with a frozen MiniLM sentence embedding. All inference, including the sentence encoder, runs locally. A third 96-reply conversation panel was recorded separately and kept out of selection. It included Loopy's default Laomedeia voice and two other voices, Schedar and Sulafat. [Pinned sentence encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)

| Correct body responses out of 96 | Original prompted replies | Everyday objects | Fresh everyday events |
| --- | ---: | ---: | ---: |
| Earlier recovery controller | 58 | 51 | 51 |
| Timed words, compact readout and corrected playback | 92 | 62 | 58 |
| Timed words, broader training and sentence embeddings | 88 | 74 | 69 |

The wider language model recognized curiosity on all 12 fresh examples, uncertainty on 8/12, disappointment on 8/12 and delight on 3/12. It left all 12 factual announcements and 9/12 quotations alone. Its trajectories passed the writer on all three panels without a rejection. In a native replay with Laomedeia, six of eight responses matched. Delight and disappointment missed. The recording shows all six expressive lines from that first session, with no selection by success. [Watch the 31-second default-voice replay](/home/diwank/loopy-data/experiments/loopy-performance-v4/default-voice-demo.mp4)

The native `expressive-v4-semantic` checkpoint matched its training host on all 32 files. The stricter fallback and the wider text model are opt-in. Measurements use a stationary simulated robot. The full application suite passed 1,925 tests with one skipped. The coordinator build and all 204 coordinator tests passed, as did 44 data-backed gym tests. The 185 affected application checks were also run after changing how the playback buffer settles. Traces, recordings, generated-text receipts, frozen checkpoints and hashes are on the shared filesystem in `/lambda/nfs/diwank-reachy-utah/loopy-performance-v4/results`.
