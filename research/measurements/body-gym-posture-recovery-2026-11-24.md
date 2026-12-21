# Emotional gestures and speaker turns from an off-center pose

The Gemma E4B simulator controller can now recover an emotional gesture from an awkward starting pose and turn toward someone who starts speaking while Loopy is bowed. In 244 matched conversations, it ended within 15° of the speaker in 235 episodes, up from 165. It gained 70 turns and lost none. The visible meaning of Loopy’s emotional gestures remains a separate, unresolved problem.

## Listening after Loopy speaks

A shy or disappointed Loopy sometimes finished speaking with its head low. In one such episode Loopy was pitched down 10.4° with its head 4 mm below neutral. The ordinary listening turn left the head low as it rotated. The clearance check rejected it. Across 24 diagnostic conversations the writer rejected 206 post-speech proposals, including retries.

I fit a two-waypoint response that lets Loopy raise its head while it starts the turn. The controller first tries its existing listening movement from its measured pose. When that path fails its check, it tries the learned recovery. Both paths use the existing speaker bearing and torso assistance. The writer still checks the proposed trajectory against its own current state. I tested nine profiles on 570 training and 220 validation turns, with originating poses kept separate across splits. On 280 held-out starts, admission increased from 247 to 277. This fit used simulator outcomes. The E4B weights and speech adapter stayed fixed.

The conversation test used timed recordings of Loopy speaking, a separate room voice with a supplied microphone bearing, camera frames sampled at 1 fps from the simulated room, and the body writer running at 50 Hz. The comparison isolates the listening change by giving both versions the same emotional-gesture selector. Success measures average absolute head-direction error over the final half-second of a three-second listening window. Latency measures the first 6° of motion toward the speaker among episodes reaching that threshold.

| Room | Facing speaker before | Facing speaker after | Median latency before → after |
| --- | ---: | ---: | ---: |
| Pottery studio | 39/72 | 71/72 | 600 → 600 ms |
| Library | 46/72 | 69/72 | 480 → 520 ms |
| Coworking office | 80/100 | 95/100 | 580 → 580 ms |

The result also held under a stricter 10° tolerance, with 152/244 successful turns before and 220/244 after. The 90th-percentile error decreased from 32° to 8° in the studio, 38° to 8.7° in the library, and 29.9° to 11.6° in the office.

The office covered all ten personalities, 16 recordings across four voices, and bearings ranging from 29° to 53° on either side. The office recordings had been used in an earlier study and were held out from this fit. Across all rooms, the measured trajectories were bit-identical until the other person began speaking. Both versions matched the expected own-speech response in 163/204 freely moving episodes and respected all 40 holds. Rejected proposals, including retries, fell from 1,001 to 178. The independent trajectory verifier reported zero faults. These experiments used recorded sound and simulated bearings. They establish how the controller uses direction once it receives it.

I repeated all 100 office conversations on the native Mac worker. Facing the speaker improved from 83/100 to 93/100, with ten gains and zero losses. Both versions matched 60/80 expected own-speech gestures, maintained all 20 holds, and had a median 580 ms to turn the first 6°. All 100 pairs had identical movement until the room speaker started. Rejected proposals fell from 261 to 125. Mac and H100 differed in a few individual executions despite having identical checkpoint files. The two sets of office results measure the same fixtures on different backends. A native numerical library emitted warnings during acoustic matrix multiplication. In an instrumented repeat of one episode, both sampled products were finite and agreed with an independent double-precision calculation to within 0.000000084. All 200 native office pose traces contained only finite values.

## Following emotional state requests

The existing controller sometimes selected a good demonstration whose opening movement was infeasible from its current posture. I fit a ranking over demonstrations of the same emotion and personality, using 465 training and 180 validation examples. A first version improved its 255-example held-out score but regressed from 53/60 to 50/60 on a full-controller test. The adopted controller rehearses the existing choice first, then tries up to four ranked alternatives when necessary.

| 576 fresh requests from 32 starting poses | Admitted | Matched reviewed movement | High arousal increased measured amplitude¹ |
| --- | ---: | ---: | ---: |
| Previous controller | 421 | 385 | 156/288 |
| Rehearse and try nearest demonstrations | 541 | 487 | 192/288 |
| Rehearse and use fitted ranking | 568 | 512 | 197/288 |

¹ The criterion is a measured amplitude increase greater than 0.05 on the experiment’s normalized scale. The movement match compares a measured path to a human-reviewed example of delight, disappointment or curiosity. It measures how faithfully Loopy can reproduce that movement.

The full E4B worker improved from 53/60 to 60/60 emotional gestures from a fixed off-center start on H100, and from 18/24 to 23/24 in the native Mac subset. On the Mac, all 24 neutral-start requests and all ten holds succeeded in both versions. Off-center paraphrased requests improved from 8/10 to 10/10.

I also timed the first emotional state request after the Mac worker signaled ready. Three fresh workers per version received the same sequence in counterbalanced order. Rehearsing one discarded emotional state during startup reduced the median first decision from 287 ms to 43 ms. The three unprimed times were 307, 273 and 287 ms. The primed times were 41, 43 and 43 ms. All three requested gestures produced bit-identical measured trajectories across all six workers. These timings include the app’s admission check and exclude model startup and motor travel.

## What a viewer could read

I auditioned an ear-led anticipation and an additional movement beat for each of four personalities, preserving duration and final pose. Gemini judged anonymous clips from two views with answer order reversed, then judged emotion separately. Shy-companion identification rose from 2/4 to 4/4 with the ear-led movement, but curiosity fell from 2/2 to 1/2. One view read as disappointment. The sulking version also gained personality recognition at the expense of the intended emotion. The toddler and outgoing versions had no gain. The checkpoint retains the original four performances.

For a separate test, Gemini and GPT each judged 30 off-center state requests balanced across three emotions. With the SDK’s MuJoCo robot rendered from measured trajectories, Gemini got 11/30 correct before and after, and GPT got 10/30 before and after. Both labeled most gestures curious. Against six previously human-rated clips, both agreed on just three. On direct CAD renders Gemini went from 11/30 to 12/30, and GPT stayed at 10/30. These data support improved control from awkward poses. Whether people can more reliably read Loopy’s feelings still needs new blind human observations.

### Can the judges choose an exemplar for preference training?

Using the same six human-labeled clips, I compared every positive and differently labeled example for each feeling. Each trace was rendered at the same angle for 3.2 seconds, and each pair was shown twice with the sides reversed. Gemini saw the video and GPT saw eight equally spaced paired frames. A pair counts as correct only when the judge picks the human-labeled exemplar in both orders.

| Judge | Delight | Disappointment | Curiosity | Correct ties on identical clips |
| --- | ---: | ---: | ---: | ---: |
| Gemini 3.8 Flash | 2/5 | 5/8 | 8/8 | 6/6 |
| GPT-5.4 | 3/5 | 5/8 | 8/8 | 4/6 |

Gemini got 15/21 pairs correct in both orders and GPT got 16/21. The target set before testing was 18/21, with at least three correct delight pairs and five correct ties. Both judges consistently reversed the human reading on the same disappointment-versus-curiosity pair from the follow-up video. These judgments use the labels of one person on six clips, with several comparisons sharing the same example. I would use the judges to nominate clips for review. The reward for an expressive gesture still needs human calibration.

## Reproduce and inspect

On the Mac, use the [simulator command](../../docs/operation.md#run-gemini-live-with-the-trained-gemma-body-controller) with `--body-controller gemma --body-hud --body-checkpoint '~/loopy-body-gym/trial-v18-responsive'`. For the comparator with emotional-gesture recovery alone, use `~/loopy-body-gym/trial-v18-rehearsed`.

The shared experiment is at `/lambda/nfs/diwank-reachy-utah/loopy-acting-sequences-v18/`. The two checkpoints are under `rehearsed/` and `responsive/`. Under `results/`, `turn-conversation-results.json` contains per-room listening and hold scores, `scores.json` contains state requests and visual judgments, and `source/` contains the corresponding controller and tests. The videos `shy-companion-listening.mp4` and `off-center-recovery.mp4` show matched executions. The first includes file-fed speech and the room camera corresponding to each controller’s measured heading. All movement reported here was simulated.

The earlier `loopy-reviewed-performances-v16` and `loopy-personality-performance-v17` experiments on the same shared filesystem contain the source recordings, reviewed gestures and parent checkpoint. Mac and H100 checkpoints matched file by file across all 41 files in each new checkpoint. The application suite passed 1,938 tests with one skip, and the gym suite passed all 58 tests.
