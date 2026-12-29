# Teaching a conversational AI to inhabit a body

**Diwank Singh Tomer · Loopy research notes · December 2026**

[Watch the comparisons](https://creatorrr.github.io/loopy-oss/films/watch.html) · [Run the cookbook](../notebooks/README.md) · [Browse the experiments](archive.md)

## The nod that passed the test

We asked a small robot to say “yes” and nod twice. The pitch trace had two peaks. The audio contained “yes”. We could have declared success. Listening and watching together, the robot had already finished speaking by the time its head moved.

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/a-beat-behind-still.webp">
    <img src="illustrations/small/a-beat-behind.webp" width="400" alt="In the light of a yellow desk lamp, Loopy and her shadow take turns waving an antenna.">
  </picture></a>
</p>

Our first scripted test made the result look better than it was. It waited for the movement controller to accept a plan before sending the reply. Measured that way, motion followed speech by just **48 ms**. When we let speech start on its own clock, the plan took **508 ms** to arrive and the head took **694 ms** to move a degree. There was no audible overlap. Both tests counted two nods. [Rehearsal and independent timing](../research/measurements/gpt-live-1.2-simulator.md)

That experience changed how we tested Loopy. A conversation has several timelines. What someone hears in the room, what the language model believes it just said, and what the motors have managed to do can be three different things.

## Findings at a glance

| Question | Observation | How far it generalizes |
|---|---|---|
| Can a realtime model cooperate with a local body controller? | Two fast nods in 1.62 s became two in 3.38 s after a spoken follow-up. | One physical comparison with measured joint feedback. |
| Does the body know whose feelings to act out? | Correct final gesture family rose from 29 to 75 of 88 short scripted readings. | Paired voices repeat scripts. On 59 longer examples the baseline and release tied at 34. |
| Is it useful to learn when to mirror? | Correct tilt responses rose from 574 to 708 of 969 invitations. Unwanted responses fell from 147 to 94 in 1,259 quiet cases. | Generated face tracks, with a scripted definition of an invitation. |
| Does passing an offline task imply believable movement? | The first trained policy met its warm latency target but scored below holding still on pursuit. | Ideal kinematics and the first held-out library scenes. |
| Can a robot remember a correction? | A corrected report survived a conversation change. Replaying withdrawn work exposed a late-event bug. | Individual runs and record-derived retrieval tests. Long-term personal continuity is open. |

## 1 · Who owns a decision?

A conversation partner should be able to say “turn that way”, change their mind and continue speaking. A webcam stream keeps coming throughout. Letting every reader control the head independently would make the turn compete with the face tracker, the speech rhythm and the next instruction.

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/after-you-still.webp">
    <img src="illustrations/small/after-you.webp" width="400" alt="Loopy and a butter-yellow bird take turns bowing to one another.">
  </picture></a>
</p>

```text
                       conversation, vision, captions
                     ┌───────────────────────────────┐
                     │ GPT-Live 1.2 · WebRTC         │
                     └───────────┬───────────────▲───┘
                  speech, tools  │               │ observed outcomes
                                 ▼               │
  Chord memory & research ◀── Python host ───────┤
                        ┌────────┴────────┐      │
                        ▼                 ▼      │
                 local Gemma       explicit actions
                 acting, gaze      holds, counts, search
                        └────────┬────────┘      │
                                 ▼               │
                motion ownership and trajectory fit
                                 │               │
                         one 50 Hz writer ───────┘
                                 ▼
                    Reachy or simulated plant
```

GPT-Live handles voice and vision. In current Play it delegates actions to GPT-6.2 Astra, which returns a function name and arguments. The Mac checks whether the request still belongs to the current turn and runs the function locally. Earlier trials used client delegation and a local transcript grammar. Chord handles durable activities and research. The local body worker consumes recent camera frames, poses, speaker activity, instructions and what is actually playing through the speaker. A deliberate request can take precedence over a learned suggestion.

A request is a sequence of events. The model can propose an action. The controller can accept, adjust, supersede or refuse it. The writer may start sending targets. Feedback may show movement. A person may still see the wrong gesture. We keep those distinctions in recordings.

Important movements generate short, numbered, silent context updates for Live. Deliberate starts wait for a successful write. Large incidental gestures also need observed motion. An end, interruption, timeout or error closes the action with a measured span when available. Ordinary swaying and gaze updates stay local. Otherwise a 50 Hz body could fill the conversation with details about itself.

[Architecture](architecture.md) · [Movement events](../src/loopy/motion/movement_events.py) · [Function tools](../src/loopy/providers/gpt_tools.py) · [Coordination protocol](../research/chord-coordination.md)

## 2 · Listening from the other end of the room

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/one-small-solo-still.webp">
    <img src="illustrations/small/one-small-solo.webp" width="400" alt="A mouse plays a little cello. Loopy listens through the last bow stroke, then tips both antennae.">
  </picture></a>
</p>

We let Codex use the Mac as a test partner. Its speaker asked a question, Reachy's microphones heard it and the Mac listened to the reply. The room microphone could identify the robot’s output by matching a waveform. A side camera was an additional observer. A separate database kept test conversations out of personal memory.

The room exposed mistakes hidden by a local audio callback. In three checks, the Mac microphone heard the word 409, 406 and 431 ms after the SDK playback estimate. Motion started 299, 205 and 322 ms **early** against the microphone. The direction of the error had reversed from the simulator. We changed scheduling only on the network playback route. A constant correction for every path would have moved the simulator in the wrong direction.

We also trimmed queued silence after seeing microphone gaps and backwards timestamps. A playback boost with a soft knee brought one recorded comparison from −25.5 to −19 LUFS. Independent room measurements remain useful because a clean transport log can coexist with a cut-off sentence.

The most useful spoken probes were follow-ups. “Do that again but slower” requires memory of a count and an action. “Actually, the other way” tests whether a correction releases the previous target. A left hold measured +28° and the subsequent right correction moved −20.8° from that pose. Face following must yield until a hold ends.

[Physical GPT-Live trials](../research/measurements/gpt-live-1.2-play-2026-12-20.md) · [Partner implementation](../src/loopy/operator/partner.py) · [Timing notebook](../notebooks/09-timing.ipynb)

## 3 · Generating a world the policy can change

We started with a camera problem. Loopy saw a mug, turned away, and got up to three looks to find it. The mug could stay put or move left or right. Each group shared the same history up to relocation. Returning to a pose worked in all eight stationary desk tests and none of the sixteen moved ones. An RGB template finder got 13 of 16 relocations. With blank frames it still got 8. A fixed sweep happened to finish on the correct side half the time.

That control matters. A score above zero was possible with no visual evidence. The paired problem separates a policy that remembers a pose from one that uses an observation to recover. [Camera replay, seeds and geometry](../research/camera-replay/README.md)

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/firefly-still.webp">
    <img src="illustrations/small/firefly.webp" width="400" alt="A golden firefly circles over Loopy’s head. Loopy looks towards the light.">
  </picture></a>
</p>

For training we used World Labs Atlas to generate environments, placed calibrated virtual Reachy cameras in them and baked wide backgrounds for fast rollouts. We kept perches of the same room together across splits. A foreground renderer computed object motion, occlusion and instance masks using the moving camera. The fast background approximates parallax during small translations. An alternative MuJoCo desk renders the tabletop and moving geometry directly. These are generated scenes and scripted dynamics. We did not train a model to predict the full physics of a room.

The latest room bundle has 14 rooms and 768 replay episodes. The earlier pilot used six rooms. A body decision spans roughly a quarter second. While inference is pending, the virtual world, audio, camera and writer advance. An instruction change creates a new epoch. A delayed result from the previous epoch loses the right to act.

The observation contains six recent and older 320 × 180 RGB frames, their timestamps and exposure poses, two seconds of audio, current pose and an active plan. The introductory gym's seven-axis proposals and the conversational worker's nine-axis schema differ. The simulated writer uses SDK kinematics and ideal actuators. It can expose stale proposals and planning errors. It cannot establish how a particular physical servo will respond.

[Create a room](../notebooks/04-worlds.ipynb) · [Build a curriculum](../notebooks/05-demonstrations.ipynb) · [Gym implementation](../research/body-gym/body_gym/env.py)

## 4 · The first fast controller failed

An H100 run trained an E2B adapter and a waypoint head using two decisions from each of 512 episodes. The model met the 250 ms warm inference target on the development Mac. In closed loop, averaged over 128 held-out episodes, standing still scored 0.634, the trained policy 0.607 and the teacher 0.843.

A better diagnostic was to mirror trajectories while preserving prompt, pose and speech. The expert changed requested yaw by 35.2° on average. The model changed it by 0.84°. There was too little evidence that the visual input was controlling the action. Faster inference could not solve that.

We expanded the curriculum, moved to E4B for spatial and conversational work, added examples from states the learner actually visited, and kept specialized tracking and gesture readouts. A behavior that succeeds from neutral can fail after looking up at a standing person. For elevated waves we used the writer to rehearse candidate paths from varied poses. Among 689 feasible requests, the first proposal worked 591 times with v62 and 214 times with paced v60. Both ultimately completed all 689 in replay. The improvement was in the proposed path. The original 1,152 requests included infeasible starts.

[First results](../research/body-gym/RESULTS.md) · [Expanded curriculum](../research/body-gym/DIVERSE.md) · [Spatial corrections](../research/body-gym/SPATIAL.md) · [Wave study](../research/measurements/elevated-wave-2026-12-04.md) · [Checkpoint lineage](https://huggingface.co/diwank/loopy-controller-research)

## 5 · Who is sad?

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/empty-nest-still.webp">
    <img src="illustrations/small/empty-nest.webp" width="400" alt="A blue feather drifts down to an empty nest. Loopy lowers one antenna and a breeze carries the feather back up.">
  </picture></a>
</p>

Suppose Loopy says “The pilot asked, ‘Can we leave early?’ No, we have to stay until noon.” The question belongs to the pilot. The refusal belongs to Loopy. A classifier using the emotion of the whole sentence has already discarded the structure we need.

We trained on prefixes. In two lines identical up to a final adjective, the correct answer can be to wait. The speech director uses 7,680 features from the existing v62 speech adapter. A 144-unit layer predicts stance, narration and portrayal. A separate classifier reads the newly audible clause after a quote. The lighter fit used 17,776 examples with 2,640 for development. A separate comparison used three seeds each for a stateless head, a history-aware frozen-feature head and a rank-8 adapter.

| Same audio | v62 Playful | Standalone LoRA | Stage C |
|---|---:|---:|---:|
| Final gesture family on short scripts | 29/88 | 75/88 | 75/88 |
| Quote then response in order | 0/16 | 7/16 | 13/16 |
| Extra gesture on quiet scripts | 1/40 | 4/40 | 1/40 |
| Final family on longer speech | 34/59 | 22/59 | 34/59 |
| Repeated family on longer speech | 1 | 15 | 1 |
| Any gesture on longer quiet controls | 8/25 | 12/25 | 12/25 |

The longer lines changed our choice. The smaller director retained the original performance there, while the expressive adapter often repeated itself. The longer quiet controls are a remaining weakness for Stage C. Each short script has two voices. Treating the readings as 88 independent scripts would exaggerate the evidence.

A second lesson came at the end of playback. The correct response could already be in flight when the last sound ended. The app allows up to 120 ms for that pending response under the same turn and clause. An interruption cancels it. Fixed timing reproduced all 109 reference paths on the Mac. Measured worker timing preserved the gesture sequence on 94. The forward set of new final words scored 23/32 under measured timing.

[Watch at 13, 19 and 26 seconds](https://creatorrr.github.io/loopy-oss/films/watch.html) · [Study design and limitations](../research/body-gym/body_gym/interaction/acting/README.md) · [Train a readout](../notebooks/07-speech.ipynb) · [Recompute scores](../notebooks/08-ablation.ipynb)

## 6 · When to answer a face

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/copycat-still.webp">
    <img src="illustrations/small/copycat.webp" width="400" alt="An orange kitten peers over the rim of a box and tilts its head. Loopy leans in to match it.">
  </picture></a>
</p>

A steady face is helpful until it becomes a reason to cancel every glance away. The conversational tracker waits 240 ms for acquisition and has a 5.5° horizontal comfort zone. In replay a ±4° shift left the aim unchanged. A persistent 20° shift moved the target to 17.75°. Giving gaze priority over the expressive pose reserve helped preserve eye contact while the writer adapted available travel.

The 1,458-parameter mirroring model answers a narrower question. Is a tilt or lean an invitation? It sees noisy, delayed measurements and short histories. Existing geometry handles direction, scale and return. On 3,200 synthetic episodes, tilt hits rose from 574 to 708, lean hits from 728 to 878, and unwanted quiet responses fell from 147 to 94. Labels encode our preferred play convention. We still need evidence from varied real people.

**Release reproduction note.** Re-executing the audit reproduced all three headline counts. In zero-based episode 2067, opposite mode, the archived model trace starts once at 1.76 s. Current code adds an opposite-sign response at 4.38 s. That produces one repeat and one wrong-direction count on the same example. The other 3,199 traces matched. The 900-case stress summaries matched as well. We retain both the original evidence and this discrepancy.

[Train on synthetic invitations](../notebooks/03-mirror.ipynb) · [Reproduce case 2067](../notebooks/08-ablation.ipynb) · [Feedback from real play](../research/measurements/play-feedback-2026-12-21.md)

## 7 · A memory is also a correction

Loopy started as a way to explore episodic and autobiographical memory. A system that repeats a mistaken detail after the speaker corrects it feels less continuous even if it retrieves more history.

The host distinguishes conversation history, durable Chord records and optional personal or workspace retrieval. A correction can invalidate a task revision and its eventual result. Reconstruction should preserve the corrected answer and omit the withdrawn exchange. Background research uses a separate worker. The Mac profile used GPT-6.2 Astra at high effort and Ultrafast speed. GPT-6.3 Astra in Codex helped develop and test the project.

In a local test on 183 records we used 29 two-word cues, both alone and embedded in longer questions. The old retrieval placed 8 of 29 short cues first and no long questions in the top eight. Frequency weighting and question-word filtering moved all 29 to first place in both forms. The cues came from the records. This is a lexical regression test. It leaves paraphrase, identity and whether the original event was understood unresolved.

Could emotional valence affect which experiences resurface? Could Loopy acquire a consistent account of its own past without treating a guess as an event? These remain research questions. Preserve the source, correction and outcome before giving the character a chance to narrate any of them.

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/second-thoughts-still.webp">
    <img src="illustrations/small/second-thoughts.webp" width="400" alt="A brass key turns into a teaspoon in a thought bubble. Loopy looks away, then does a double take.">
  </picture></a>
</p>

[Continuity](../src/loopy/recording/continuity.py) · [Memory design](../research/associative-cognition-design-2026-10-25.md) · [Recall probes](../research/measurements/gpt-live-1.2-play-2026-12-20.md)

## 8 · What we would ask from a realtime model

1. **Expose a playback timeline.** Stable turn IDs, audible word boundaries and explicit cancellation would help controllers act on what a person has heard. A gesture tied to “yes” has a different deadline from a reaction after a quote.
2. **Make revisions cheap.** Let a client retract one delegation, keep the corrected answer and reject a stale result across reconnects. A later caption can reverse an earlier instruction.
3. **Accept quiet feedback.** A model needs to know that a requested turn failed, or that the robot has finally found the object. It rarely needs to hear about every tracking adjustment.
4. **Keep evidence tied to a view.** Loopy reacquired a displayed ball after a measured 83.47° turn and relocation. A previous run claimed success without a fresh detection. After moving, a cached view is history.
5. **Evaluate with the person in the room.** In the last explicit acting comparison the joyful gesture began 54 ms early and the heartbroken gesture began 1.30 s late. Both finished. A command-completion score would hide the difference.

The robot has shown deliberate contrast on request. Automatic expression in ordinary conversation, reliable mirroring across people and a fair blinded provider comparison remain open. [Physical acceptance notes](../research/measurements/stage-c-physical-2026-12-21.md) · [GPT-Live protocol choices](../research/gpt-live-1.2-rfc.md) · [Everything we tried](archive.md)
