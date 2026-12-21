# Testing recorded emotion phrases and speech timing

I would keep the v20 Gemma E4B two-beat antenna celebration. The v21 challenger learned a four-waypoint excerpt from a published excitement recording. It rolled its head farther and passed every direct-request rehearsal on twelve held postures. Both independent readers preferred v20 more often, and the new speech motor fit had more clearance or duration rejections. [Previous celebration experiment](body-gym-visible-celebration-2026-11-24.md) · [Same new utterance on both Mac controllers](/home/diwank/loopy-data/experiments/loopy-performed-affect-v21/shared-voice.mp4)

## What survives the transfer from a published performance

The study used seven published celebrations, three sad performances and three puzzled or inquisitive performances. The Pollen Robotics dataset supplies full head poses, antenna angles and body yaw. The team also publishes rendered previews. We pinned both revisions and muted the previews before showing them to the readers. The published names supplied the intended feelings. Whether a viewer can read them is a separate measurement. [Recorded performances](https://huggingface.co/datasets/pollen-robotics/reachy-mini-emotions-library/tree/873ae49f0b89114b7e535eff0c1f7560d21d9357) · [Published previews](https://huggingface.co/datasets/pollen-robotics/robot-previews/tree/eedde5797028dda35e241efe991ecabce4b348af/reachy-mini/moves/pollen-robotics--reachy-mini-emotions-library)

| Reading of the published silent previews | Gemini 3.8 Flash | GPT-5.4 |
| --- | ---: | ---: |
| Delight | 0/7 | 1/7 |
| Disappointment | 3/3 | 3/3 |
| Curiosity or confusion | 2/3 | 3/3 |

Gemini saw video at 12.5 fps. GPT saw twelve ordered high-detail frames per clip. Four original recordings produced nonfinite inverse-kinematics targets on at least one sample in our pinned simulator. For those recordings the published preview supplies the visual reference. Across the remaining four original celebrations filmed in our simulator at two angles, both readers gave zero delight labels in eight views. Replaying the previous v15 four-waypoint adaptations in the same mesh also produced zero across fourteen celebration views. Every adapted path used in the study had finite control targets and completed its dynamics audit without a reset or simulator warning. [Earlier four-waypoint and streamed adaptations](body-gym-motion-shapes-2026-11-24.md)

For the new fit, we chose one short phrase per source by minimizing four-leg reconstruction error and rewarding captured changes of direction. Roll, elevation, horizontal travel and the antennas had separate scaling limits so that a large movement on one axis could preserve movement elsewhere. All eight candidates, four sources with or without a two-beat antenna accent, passed rehearsal in the six development situations. The best candidate used the recorded `enthusiastic1` head movement with the antenna accent. Gemini preferred this candidate to v20 in both presentation orders in one development case, preferred v20 in two and switched choices in three. None of the eight candidates beat v20 across development cases.

We took the strongest challenger through the full comparison. A supervised pose- and personality-conditioned regression fit 884 admitted demonstrations from 930 attempts. A further 240 demonstrations from eight validation poses selected the regularization strength. The checkpoint also incorporates the recorded phrase in 1,018 follow-up speech performances. Both versions use the same semantic and timing policy. The complete checkpoint has 41 files. The three changed files hold the celebration weights, their axis mask and the movement library. All 12,191 non-celebration entries in that library are identical.

## Held controller trials

Twelve further poses crossed with ten personalities and three arousal levels supplied 360 matched situations. Direct requests used retrieval from each checkpoint. The speech motor test supplied the correct gesture identity and measured the fitted waypoints. Every action went through Loopy’s path rehearsal, the independent gym verifier and the 50 Hz writer.

| Measured outcome | v20 | v21 |
| --- | ---: | ---: |
| Direct requests admitted | 360/360 | 360/360 |
| Direct movements closest to the earlier human-reviewed delight reference | 359/360 | 288/360 |
| Fitted speech motor proposals admitted | 358/360 | 316/360 |
| Fitted speech movements closest to the reference | 358/360 | 269/360 |
| Direct movements with increased total travel when only arousal increased | 120/120 | 97/120 |
| Median direct head roll excursion | 3.9° | 6.8° |

We filmed two prespecified cases per held pose. Each judge saw both left–right orders. Gemini preferred v20 in 12 cases and v21 in three, tied three and changed its choice in six. GPT preferred v20 in 17 and v21 in four, and changed in three. With the clips shown alone, Gemini identified two celebrations per controller out of 24. GPT identified two for v20 and one for v21. A source recording can produce more head motion while making a less legible or less controllable performance.

Three further file-fed Gemini conversations supplied nine new personal celebrations and three quotations. The subjects, voices and waveforms differed from the earlier v20 panel. Both native Mac controllers claimed a gesture during all nine personal celebrations and held back on the three quotations. V20 produced the reference motion on 9/9 and v21 on 6/9. Five v20 onsets and three v21 onsets were inside the interval from 0.3 s before to 1.0 s after the first word prefix independently labeled delight. On the three recordings of one personality and starting pose, v21’s movement was consistently closest to the disappointed reference. The linked video shows one of these cases. All native admitted plans passed the independent verifier.

## What a visual reward can measure

We repeated twenty v20 performances and six earlier operator-labeled references with the background changed from the checkerboard to light gray. The measured mesh trajectories were bit-identical on all 26 comparisons. Gemini’s standalone delight count increased from 1/20 to 5/20. Five clips gained the label and one lost it. Its agreement on the six operator references stayed at 4/6. Camera presentation can move the score even when the motor output is exactly the same.

For timing, both robots performed the identical celebration and shared one spoken track. Each positive utterance appeared in both screen orders. In the large-delay control, one gesture began near the first agreed word cue and the other started after speech ended. Gemini picked the during-speech gesture in both orders for 7/9 utterances. Qwen3-Omni’s native audio-video reader did so for 0/9. In the smaller-offset test, Gemini consistently preferred the earlier gesture in all five cases that offered a roughly 0.9 s lead over the reference onset. Qwen called all nine smaller-offset comparisons ties. Gemini called eight of nine identical presentations ties and Qwen called all nine ties. Qwen processed the actual audio samples and video frames together. [Qwen audio-video inference](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)

Across the two independent nine-celebration Mac panels, all 18 v20 movements started during speech. Widening the accepted anticipation from 0.3 s to 0.9 s increased the measured timing score from 10/18 to 13/18, with the late tolerance held at 1.0 s. Those three extra passes result from a different definition of success. The controller performed the same movements.

### Does the judge follow the sound?

For each of the nine utterances, we placed one gesture 1.28 s after the other. We kept the encoded video stream identical and moved the soundtrack by exactly 1.28 s. This changes which robot is aligned to the marked words. The two screen orders and a muted copy yielded 54 presentations. All eighteen visual streams had the same hash across their early, late and muted versions. Cross-correlation of the decoded audio recovered the full 1.28 s delay in every pair. [Hear two takes with identical pictures](</home/diwank/loopy-data/experiments/loopy-performed-affect-v21/audio-swap-example.mp4>)

| Timing comparison | Correct with early audio in both orders | Correct with delayed audio in both orders | Switched correctly on both takes |
| --- | ---: | ---: | ---: |
| Gemini, video with embedded audio | 7/9 | 0/9 | 0/9 |
| Gemini, identical pictures and a separate synchronized PCM track | 8/9 | 0/9 | 0/9 |
| Qwen3-Omni, interleaved audio and video | 0/9 | 0/9 | 0/9 |
| Blind audio-only Gemini phrase, CTC word time and measured movement | 9/9 | 2/9 | 2/9 |
| Frozen Qwen reading independent ASR prefixes, with measured movement | 9/9 | 3/9 | 3/9 |
| Known cue on the playback clock, with measured movement | 9/9 | 9/9 | 9/9 |

Gemini still consistently preferred the earlier movement in seven of nine muted comparisons with the embedded track. On a separate transcription check, Gemini and Qwen each recovered at least 80% of the reference words on all six audible examples. Gemini supplied words on all three muted examples under both input formats. Qwen declared silence on all three. These checks distinguish hearing the utterance from connecting its timing to a particular robot.

The grounded comparison measures visible onset independently from each half of the video and uses one frame of uncertainty. The two inferred-cue approaches had access to sound or words only. The full-audio listener and the prefix classifier both tended to mark delight earlier than the word-consensus target. On the separate 18 native positive utterances, the prefix classifier supplied a cue for all 18, came within one second of the earlier consensus on ten, and held back on only three of six quotations. The known-cue row is a positive control for composition and clocks. Its annotation also determined where the test clips were placed.

For speech-timing reward, I would use a known playback cue when available, retain signed measured lag, and leave uncertain cases out of preference training. The black-box scores here would reward premature gestures even when the speech moves. The gym now includes a comparator that keeps a known quiet example distinct from an unresolved cue. It can replay these judgments from a JSONL file without a provider call. [Gym timing comparator](../body-gym/body_gym/grounded_timing.py) · [Measured inputs](/home/diwank/loopy-data/experiments/loopy-performed-affect-v21/grounded-onsets.jsonl)

## Artifacts

The experiment ran in simulation with recorded speech. The shared archive is `/lambda/nfs/diwank-reachy-utah/loopy-performed-affect-v21/`. The experimental checkpoint on the Mac is `~/loopy-body-gym/trial-v21-performed`. The preference export contains 48 development pairs and 24 held comparisons with numeric starting poses, personality instructions, both proposed actions and per-order judgments. Twelve held pairs earned a consistent preference from both judges. They favored v20 ten times and v21 twice. [Measured outcomes](/home/diwank/loopy-data/experiments/loopy-performed-affect-v21/report-data.json) · [Paired action data](/home/diwank/loopy-data/experiments/loopy-performed-affect-v21/motion-preferences.jsonl)
