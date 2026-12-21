# Learning the shape of Loopy’s speech gestures

We held the v11 Gemma 4 E4B gesture chooser and word clock fixed and fitted the waypoints that perform delight and uncertainty. The experiment covers the native Mac body controller, a 50 Hz dynamics and linkage simulator, and offline video judgments. The reference checkpoint is `expressive-v11-speech-stance`. [Previous preference experiment](body-gym-speech-preferences-2026-11-24.md)

## Generating and fitting the performances

GPT-5.4 proposed six four-beat performances per feeling for each of ten personality prompts. Each beat specified roll, pitch, forward travel, head elevation, the two antenna angles, travel time and dwell. We evaluated one hand-authored movement per feeling under each of the ten personalities as a common comparator. Each of the 140 auditions ran at the same starting pose and arousal, using the standard retimer, simulated writer and path verification. Four needed reduced amplitude to pass. A silent Gemini Flash judge identified zero as delight or uncertainty. Most were read as curious or unclear. The experiment therefore also compared movements with actual spoken audio.

For each of the 20 personality/feeling combinations, three proposals from that personality and one from another personality were shown together with the same spoken excerpt from the training set. All four started at the same acoustically aligned word. A Gemini audiovisual judge ranked them twice with the panel positions rotated. The aggregate ranking selected a teacher for that combination. Three of 20 first-place choices survived the rotation. With few consistent winners the rankings constitute noisy supervision. Six winners came from a different persona’s proposals and two were the hand-authored comparator.

The first fit used 1,850 writer-admitted demonstrations across 24 training poses, ten personalities, four arousal levels and both signs of valence. The delight head learned a conditional waypoint regression. The uncertainty fit updated its existing E4B motor projection and personality prototypes. The second fit generated demonstrations with extra head-to-shell clearance by adjusting pitch, forward displacement and roll during offline generation. It accepted 5,194/5,280 training, 1,009/1,040 validation and 799/800 held-out teacher paths. It fitted a separate waypoint regression for each feeling using pose, personality, arousal, valence and their existing interactions. The checkpoint stores the extra uncertainty weights in `speech-motor/uncertainty.npy`. The normal E4B controller still owns selection, retiming and submission to the existing writer.

## Fixed-onset motor comparisons

Every paired trial used the same recording, initial pose, arousal, valence, personality and first-action tick. We forced the intended feeling and personality code at the adapter output in this diagnostic. Each decoder then computed and attempted its actual waypoints. The separate Mac runs below allowed the controller to select its own action.

| Decoder | Completed on the first seven poses, 560 attempts | Completed on 16 fresh poses, 1,280 attempts |
| --- | ---: | ---: |
| v11 | 537 | 1,170 |
| First motor fit | 502 | — |
| Fit with clearance in the demonstrations | 560 | 1,199 |

One of the 16 fresh starting poses was already inside the simulator’s clearance margin before the first command. The path verifier includes that starting pose, so all 80 attempts from it stayed stationary under both controllers. Across the other 15 starting poses the revised fit completed **1,199/1,200**, with one clearance rejection. V11 completed **1,170/1,200**, with 30 empty proposals. All figures describe simulator behavior.

On the first seven poses, the open-ended silent judge recognized **6/20** intended v11 celebrations and **1/20** uncertain gestures. It recognized **0/20 in each class** for both new fits. In a separate test the judge saw two videos and tried to identify which expressed a specified emotion or personality, twice with the positions reversed. Consistent correct emotion identifications went from 12/20 for v11 to 10/20 on the first fit and 7/20 on the clearance-trained fit. Consistent correct personality identifications went from 0/10 to 3/10 and 6/10 respectively. The last result included one consistent wrong choice and three order-dependent choices. The personality pairs shared the same starting pose, speech, valence, strength and intended emotion. These tests share a model judge and do not establish how a person would read the movements.

## Native playback

Gemini Live recorded 32 new utterances across four scenes. An independent GPT-5.4 transcript pass assigned 12 personal delights, nine uncertain replies, four quiet replies, four curious replies and three refusals. The Mac controller saw timed partial words, playback audio, the same room fixture and measured ongoing body state. The file-fed worker controlled a simulated writer.

All three controllers made the same first gesture decision at the same 20 ms tick on all 32 recordings. V11 and the first fit met the measured movement criterion on 27/32. The clearance-trained fit met it on 28/32. Its extra correct shape occurred on a curious utterance. All three missed the three refusals. The clearance-trained fit changed 17 whole trajectories, with zero writer rejections. The later-clause branch supplies some movements independently of this first-gesture decoder.

Across the 32 counterbalanced audiovisual comparisons between v11 and the clearance-trained fit there were eight consistent preferences for v11, three for the new fit, 13 ties and eight order-dependent choices. All three preferences for the new fit came from the 12 delighted utterances (one v11 win, four ties and four order-dependent choices). On the nine uncertain utterances v11 won six and three tied. Four of six identical-motion controls tied consistently and two changed with position. On the 24 non-speech packets the new checkpoint gave the same actions within the existing numerical tolerances.

## Testing the celebration change alone

After the 32-recording comparison, we built a checkpoint that inherited v11 uncertainty and used the new fit for celebrations. An audit of all 39 installed Mac checkpoint files found two content changes, the celebration coefficients and the delight waypoint offsets. The word clock, personality reader and gesture chooser came from v11. We then generated 24 fresh recordings across three additional topics. Neither their audio hashes nor their full normalized transcripts occurred among the 264 training, 60 earlier evaluation or 32 initial comparison recordings.

| Outcome on the 24 new recordings | v11 | Celebration trial |
| --- | ---: | ---: |
| Met the measured movement objective | 20/24 | 20/24 |
| Met the delight objective | 12/12 | 12/12 |
| Met the uncertainty objective | 5/5 | 5/5 |
| Writer rejections | 0 | 0 |

The first action and its onset tick matched on all 24. Seven recordings had different trajectories. On those seven, the audiovisual judge preferred the trial twice, preferred v11 once, and changed its verdict when the clips switched sides four times. Across the full panel it gave nine consistent ties, ten position-dependent verdicts and two unrated comparisons, in addition to the three consistent preferences. Of six identical-motion controls, four tied, one switched and one could not be rated. This sample gives little evidence for promoting the trial. The celebration trial reproduced the reference commands on all 24 non-speech environment packets within the existing tolerances. The final file-fed tests exercised the Mac worker and simulated mechanism.

One early celebration illustrates the tradeoff in the default shy personality. Increasing arousal from 0.15 to 0.88 took the mean antenna excursion from 22.9° to 57.5° in v11, and from 19.7° to 22.5° in the trial. Head roll spanned 4.8° and 5.5° in the trial versus 1.2° and under 0.1° in v11. Each started on tick 108 with the same recording. Across five tested personalities and two arousal values, six cases reached the first-gesture decoder and four used a later phrase. Later-phrase movements have their own decoder. For the next comparison we retain v11 as reference and require both recognizable emotion and a readable difference in strength.

## Testing longer recorded gestures

We adapted 16 published Reachy movements to the gym, covering delight, uncertainty, curiosity, yes, no and disappointment. We rendered the source motions offline and applied the gym’s linkage, clearance and slew checks to every proposed action in the adaptations. Adding successive four-waypoint actions preserved more of the timing and shape than fitting one action to the whole move. All 16 matched comparisons used the same per-recording amplitude. They produced 16 individual actions in the single-action condition and 64 across the streamed condition. The median phase-aligned trajectory error, in units normalized by each actuator’s movement range, fell from 0.0516 to 0.0278. For these two matched conditions, the silent judge identified the intended category in one of 16 movements each. On the original recordings rendered in the same viewer it identified five of 16. On six prior human-labeled examples it agreed on four. These results make the silent judge a weak standalone training reward for emotion. [Pinned Pollen Robotics source recordings](https://huggingface.co/datasets/pollen-robotics/reachy-mini-emotions-library/tree/873ae49f0b89114b7e535eff0c1f7560d21d9357)

## Reproduction and clips

The shared experiment is at `/lambda/nfs/diwank-reachy-utah/loopy-motion-shapes-v15/results`. It includes the fitted motor heads, training and holdout rows, measured Mac traces, provider judgments, adapted source motions, experiment scripts and a SHA-256 manifest. The 53 body-gym tests passed with the optional uncertainty decoder. In the local experiment directory under `~/loopy-data/experiments/loopy-motion-shapes-v15`, `celebration-comparison.mp4` compares v11 on the left with the celebration trial on the right. It contains the first visibly changed recording per speech form in sorted order, up to three examples. `follow-results.json` includes all 24 recordings, and `follow-av/scores.json` preserves both votes for every comparison and control.
