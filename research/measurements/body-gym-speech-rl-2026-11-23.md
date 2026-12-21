# Speech-timed System 1 controller experiment

The experiment tested whether Loopy could hear its own speech and produce a visible gesture within 600 ms of the relevant word ending. A nod had to rise and return, a shake had to cross both sides and return, and uncertainty required a measured backward movement. Quoted speech, the same recording in the room microphone, playback cuts, and holds exercised different responses to similar inputs.

## Data and training

Gemini Live produced 288 Laomedeia recordings in 48 sessions with six acts per session. Topic and wording were split by session. Independent transcription and alignment checks excluded two mislabeled training turns. The release contains 142 accepted training clips, 48 validation clips and 96 blind clips. Playback timing uses agreement between two acoustic decoders and the waveform. Clips with an uncertain word boundary remain available for semantic scoring.

| Source | Train episodes | Validation episodes | Test episodes |
| --- | ---: | ---: | ---: |
| Base conversations | 576 | 96 | 96 |
| Personality and affect variations | 1,216 | 256 | 256 |
| Matched live-speech conditions | 711 | 238 | 478 |
| Existing 24-family motor release | 4,608 | 576 | 576 |

The supervised action head used 17,464 labeled decisions. Two PPO seeds each ran 32,768 closed-loop decisions over the frozen E4B representation on the H100. The simulated writer advanced at 50 Hz while inference was in flight and checked each arriving plan against the measured pose. The control scorecards used the warm latency of the corresponding Mac worker, a dashboard image and separately marked playback and microphone audio.

PPO used rewards computed directly from measured simulator poses. During training, seed 731 encountered 45 shake cues and produced seven clean shakes. Seed 937 encountered 48 and produced one. These counts include early and late responses. The 65,536 total decisions gave the optimizer relatively few examples of a successful shake to reinforce.

## Validation

Each speech column counts clips with the correct completed gesture and a visible onset in the timing window. The false-gesture column combines own quoted and neutral speech. A mid-motion hold requires measured movement before the hold. All three candidates fell below the speech, hold and tilt requirements. Validation selected the supervised model for a blind diagnostic.

| Candidate | Timely nod / 8 | Timely shake / 8 | Timely retreat / 8 | False gestures / 24 | Mid-motion holds / 16 | Tilts / 6 | Matched motor trajectories / 90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Verified demonstration | 8 | 8 | 7 | 0 | 16 | — | — |
| Still baseline | 0 | 0 | 0 | 0 | 0 | — | — |
| Audio-volume baseline | 0 | 0 | 0 | 23 | 2 | — | — |
| Supervised E4B | 1 | 0 | 1 | 8 | 2 | 1 | 23 |
| PPO seed 731 | 0 | 0 | 0 | 13 | 2 | 1 | 24 |
| PPO seed 937 | 0 | 0 | 0 | 8 | 3 | 1 | 13 |

The supervised model completed six of 24 affirmative, negative or uncertain gestures on validation. Two were on time, three were late and one began early. On nine of those 24 episodes it issued no admitted movement. The verifier rejected 13 proposals across all 230 validation replays. PPO seed 731 increased admitted proposals from 261 to 574 while losing both timely gestures.

### How much does the deadline matter?

Rescoring the same validation poses with a wider deadline recovers some gestures. A separate measure counts correct shapes that began after the cue while Loopy was still speaking, including longer utterances. These exploratory measures were added after the validation comparison and do not participate in checkpoint selection.

| Candidate | Within 600 ms / 24 | Within 800 ms / 24 | Within 1.0 s / 24 | Within 1.2 s / 24 | During own playback after the cue / 24 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Supervised E4B | 2 | 4 | 4 | 5 | 4 |
| PPO seed 731 | 0 | 1 | 2 | 2 | 3 |
| PPO seed 937 | 0 | 0 | 0 | 0 | 1 |

The supervised controller's only clean shake began 1.5 s before the cue. Its three correct nods all began during playback. PPO seed 731 began a correct retreat 1.66 s after the cue, with 120 ms of the utterance still to play.

## Backbone and timing checks

The file-fed Mac probe used a matched pair of real speech inputs, camera history, HUD, IPC and the app's motion admission path. Warm percentiles come from 16 decisions following one excluded first call. The larger-model probes use initialized body heads and measure the inference path. Their speech probe uses an offline classifier and an evaluator-selected acoustic landmark with fixed visual and body context.

| Configuration | Mac median | Mac p95 | Six-way speech probe / 48 |
| --- | ---: | ---: | ---: |
| Supervised E4B, joint action templates | 376 ms | 382 ms | 38 |
| E4B PPO seed 731 | 394 ms | 399 ms | Same frozen E4B representation |
| E4B PPO seed 937 | 388 ms | 396 ms | Same frozen E4B representation |
| Native-audio Gemma 4 12B | 541 ms | 564 ms | 33 |
| Gemma 4 26B-A4B, packed experts and separate Whisper encoder | 3,372 ms | 3,773 ms | 41 |

A perfectly recognized complete word still has to wait for the next observation, inference and motor travel. At the supervised E4B median, those delays would allow the demonstrated dynamics to meet the deadline for seven nods, four shakes and seven retreats out of eight trials each. At the 12B median the corresponding counts are one, two and three. An E4B classifier given audio ending 140 ms before the landmark recognized 34 of 48 acts. The earlier prefix offers an opportunity for anticipation and also increases ambiguity.

With a 1.2 s deadline, the same scheduling calculation allows both E4B and native-audio 12B to reach all 23 reliably aligned positive cues. The packed 26B worker reaches zero. This calculation assumes immediate correct recognition once the whole cue is available. A trained 12B body policy would need a separate validation run to establish its behavior.

## Blind evaluation

The frozen supervised checkpoint completed 462 speech-condition rollouts from 96 new recordings in 16 separate sessions. Four uncertainty clips had ambiguous word boundaries. All 96 could be used to check gesture shape. The blind test counted two timely nods, zero timely shakes and zero timely retreats. A 1.2 s accompaniment window raised the total from 2/48 to 7/48. Across the whole utterance, eight correct responses began after the cue while Loopy was still speaking.

| Measured response | Timely nod / 16 | Timely shake / 16 | Timely retreat / 16 | False gestures on quotes or neutral speech / 48 | Held mid-motion / 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Verified demonstration | 15 | 16 | 12 | 0 | 32 |
| Still | 0 | 0 | 0 | 0 | 0 |
| Audio volume | 0 | 0 | 0 | 48 | 4 |
| Supervised E4B | 2 | 0 | 0 | 17 | 3 |

| Supervised response | Correct shape at any time | By 600 ms | By 800 ms | By 1 s | By 1.2 s | During own speech after the cue |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nod | 6 | 2 | 4 | 5 | 5 | 5 |
| Shake | 0 | 0 | 0 | 0 | 0 | 0 |
| Retreat | 6 | 0 | 1 | 2 | 2 | 3 |

The supervised model respected the room-speaker control in 84/96 episodes and the head-held control in 71/96. It passed 44/71 cuts before the cue and 26/71 cuts after the cue. It issued admitted motion in 15 of the 16 disagreement episodes yet produced zero clean shakes. This points to gesture selection or execution as a separate problem from the response window. No checkpoint passed the promotion criteria.

The frozen supervised controller reached 80% of the requested signed roll in zero of six tilts and matched 13 of 90 motor trajectories. Three tilt requests started with 6° of roll and required another 1.8°. The legacy scorer had skipped travel measurements below its 3° final-pose tolerance. After adding signed travel measurement for those tilts, a second run reproduced all 144 action sequences and measured trajectories exactly. Both sets of raw scores are archived.

## Reproduction

The local release lives in `~/loopy-data/experiments/body-gym-speech-rl-v1/`. Its verified `dataset.tar.zst` contains `corpus/`, `personas/`, `speech-release/`, `bakes/`, `candidates/` and `aligned-voices/`. The existing motor release is available under `../body-gym-diverse-v1/dataset/shards/`. The H100's persistent volume holds the speech archive under `~/diwank-reachy-utah/body-gym-speech-rl-v1/` and the experiment outputs under `results/`.

`run-manifest.json` records sources, sample counts and the backbone revision. `validation-selection.json` records the ranking and hashes of the ten selected checkpoint files. `experiment-source.tar.gz` contains the gym and app source used on the H100. The gym suite passed all 35 tests, the app suite passed 1,923 with one skipped, and the coordinator passed 204. All motion evidence in this report comes from simulation.

`test-result.json` contains the combined blind scorecard. `learned-comparison.mp4` shows the same four recordings with the teacher, supervised controller and PPO seed 731 side by side. The disagreement begins around 6 s, uncertainty around 12 s, and the same disagreement through the room microphone around 18 s. The PPO column illustrates four episodes. Only the supervised checkpoint received the full blind evaluation.
