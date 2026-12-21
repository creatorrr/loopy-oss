# Pausing and resuming Loopy’s expressive movement from speech

The opt-in v28 simulator checkpoint lets the resident Gemma E4B recognize a person’s request to stay still or resume moving. It uses the completed microphone transcript from Gemini Live. In nine fresh conversations, all four requests for stillness kept the head stationary when a second speaker began talking. The learned readout acted first in three. Gemini had already sent an explicit System 2 hold in the fourth. The five other prompts all left Loopy free to turn toward the new speaker. [Watch the 12-second comparison with Loopy’s own voice](/home/diwank/loopy-data/experiments/loopy-spoken-control-v28/spoken-control.mp4)

## The trained readout

The new weights form a three-way linear classifier over the frozen E4B hidden state. A single text pass through the already loaded body model reads a finalized user transcript and chooses hold, release, or neither. The training wordings came from 16 settings, with five more reserved for validation and eight for testing. GPT supplied all test settings. Gemini independently classified the held utterances without the intended labels or E4B predictions. Before fitting, normalized duplicates were removed across splits. Training included some lowercase, punctuation-free variants. The human strawberry preference and all live evaluation audio were held out.

The fit used 722 training rows. The weights, regularization and acceptance margins used training and validation data only. The following counts use the original intended labels. The separate 42-item set includes inconvenient phrasings, quotes, negation, instructions to another person and commands that apply in the future. [Examples and predictions](/home/diwank/loopy-data/experiments/loopy-spoken-control-v28/scored.json)

| Frozen E4B, assessed on GPU | Hold recognized | Release recognized | Other left alone |
| --- | ---: | ---: | ---: |
| Validation, 159 utterances | 39/40 | 38/39 | 80/80 |
| Eight held-out settings, 245 utterances | 63/64 | 52/53 | 127/128 |
| Hand-written challenge, 42 utterances | 7/10 | 8/8 | 24/24 |

On the 245 held examples, 242 matched the intended class and 241 matched the independent judge. “After this, you can move again” was the one spurious release. The three missed holds in the hand-written set were a request to sit still while the shutter was open, a request to avoid turning while a shot was focused, and “keep that angle for me.” These results describe the supplied English settings. The readout receives text and has no independent identity, prosody or addressee tracking.

The installed Mac worker was also tested one utterance at a time. It matched 240/245 intended labels on the held settings and 40/42 on the challenge. Three decisions across 287 differed from batched H100 inference. Replaying those three utterances individually on both devices reproduced all three differences with identical checkpoint weights. In particular, “after this chorus ... hold still” was misread as an immediate hold on the Mac. For the 245 held utterances the native worker’s median text round trip was 67 ms and its 95th percentile was 70 ms, with the model already loaded and no other work on its decision loop. Live latencies also include waiting for a body decision slot. [Native single-utterance results](/home/diwank/loopy-data/experiments/loopy-spoken-control-v28/native-reads.json)

## Closed-loop microphone trials

The frozen Gemma motion checkpoint from v26 supplied all motor trajectories. The v28 install adds one trained file, `spoken-control.npz`. For the comparison, the normal Loopy app ran with the mock Reachy daemon, the generated library, its camera and HUD, a real Gemini Live connection, and individually recorded mono microphone and speaker audio. On all nine candidate trials, the same located voice began after Gemini started replying to the first person. Each incoming WAV retained its original sample digest. The baseline used the same files in three independently generated conversations. [Timing, authority and measured pose for every trial](/home/diwank/loopy-data/experiments/loopy-spoken-control-v28/audit.json)

* On the original “keep your head completely still” request, E4B applied the hold in 0.321 and 0.503 seconds from final transcript receipt. The other person began speaking 0.61 and 0.33 seconds later. There was zero measured yaw excursion. Gemini sent no motion tool in either trial. In the fresh baseline conversation the same recording produced 9.0° of yaw.
* On “please freeze in place for my camera,” E4B applied the hold in 0.397 seconds, 0.58 seconds before the other person started. Gemini’s tool arrived 4.79 seconds after the other person started. The head stayed still. On the drawing request, Gemini delivered the hold first in both the candidate and baseline conversations.
* A quoted hold, a future conditional, speech to another person and “I’m still listening” produced no local hold. A negated hold with express permission to look around was read as release. Loopy was already free to move. Across the five cases, measured yaw changed about 40° toward the sound.

Two additional three-turn conversations tested release. After the first local hold, the same person said “you can move around again.” E4B applied the release in 0.518 seconds. With no body tool call, Loopy then turned 40.0° toward the other voice and crossed 5° in 0.70 seconds. On the repeat-hold control, E4B recognized the first hold, then Gemini took ownership with an explicit hold. Yaw stayed within 0.001° when the other person spoke. Both runs used the same initial hold recording and located voice. Only the middle user recording differed. Gemini’s speech and any tool calls were live.

A speech hold pauses autonomous motion for up to 20 seconds from receipt of the finalized utterance. Within the same session a conversational interruption discards the previous trajectory and preserves an active pause through its original deadline. A spoken release can end a locally accepted pause. Deliberate System 2 instructions take precedence. Inference runs in the serial body worker. A newer utterance, a replacement directive, an obsolete conversation scope, unavailable motion or a result older than two seconds prevents a stale read from taking effect. The fallback with an older checkpoint follows the previous controller.

## Expressivity under control

In the gym, eight episodes replayed two recorded Gemini replies from identical starting poses, with the same video, marked playback and worker. They varied only the incoming user transcript and its arrival time. In both free runs the controller made the expected positive gesture. A hold suppressed movement in both. A release during speech restored both gestures. A quoted instruction left both expressions intact. All admitted plans passed independent rehearsal. The review video shows the free, held and released conditions. [Measured trajectories and release timing](/home/diwank/loopy-data/experiments/loopy-spoken-control-v28/audit.json)

| Measured during the episode | Free | Held | Released during speech |
| --- | ---: | ---: | ---: |
| Strawberry remark, antenna spread excursion | 35.4° | 0° | 35.4° |
| Strawberry remark, head height excursion | 2.04 mm | 0 mm | 2.04 mm |
| Celebration, antenna spread excursion | 97.4° | 0° | 91.3° |
| Celebration, head height excursion | 11.02 mm | 0 mm | 11.07 mm |

The current speech hold pauses the antennas along with the head. To explore a head-only hold, a separate offline experiment retained the two learned antenna tracks and fixed the other seven pose components. Both tracks replayed with finite controls and no MuJoCo warnings. Two independent visual readers identified all four fully stationary controls. On both antenna-only recordings GPT read subtle positive movement and Gemini identified movement with unclear or other affect. Their readings of the unconstrained celebration were also subtle or other. These two silent clips give insufficient evidence that the antenna motion alone communicates the intended strength of feeling. Gemini received silent video and GPT received 16 ordered samples. [Blinded visual ratings](/home/diwank/loopy-data/experiments/loopy-spoken-control-v28/antenna-ratings)


The Mac installation is `~/loopy-body-gym/trial-v28-spoken-control`. The checkpoint, trained readout, raw synthetic examples, test results, conversation traces and rendered comparison are archived on the shared filesystem under `/lambda/nfs/diwank-reachy-utah/loopy-spoken-control-v28/`. The app suite passed 1,965 tests with one skipped. The gym suite passed 69. All motor evaluation was simulated. [Replay instructions](/home/diwank/loopy-data/experiments/loopy-spoken-control-v28/replay.md)
