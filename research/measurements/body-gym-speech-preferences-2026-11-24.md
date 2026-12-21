# Learning when Loopy should gesture from paired simulator performances

## What the preference changes

Gemma 4 E4B supplies the representation of the personality prompt and the words Loopy has heard itself say. The speech readout sees that representation, elapsed time and recent playback energy. It chooses whether to wait or issue the first nod, shake, uncertain retreat, inquisitive look, celebration or disappointed droop. The existing motion decoder turns that choice into personality- and state-conditioned waypoints and durations. This experiment trains the readout. A choice can change which trajectory the viewer sees and when it starts. It cannot teach a new shape for a gesture. [Parent checkpoint and training data](body-gym-speech-commit-2026-11-24.md)

We rendered v11 and v13 on the same 264 training recordings with matching voices, initial poses and personalities within each pair. We kept the original 42 label-stratified comparisons and sampled 132 additional recordings with at least one degree or one millimeter of trajectory difference. Sampling balanced the available stances and speech forms. Gemini Flash judged how the measured movement accompanied Loopy’s actual speech, then judged the same recording with the two robots swapped. Only a consistent preference across both presentations of a real, visibly different pair supplied a training label. This oversamples differences and the resulting preferences do not estimate a deployment win rate.

The training worker ran the parent’s real first-gesture decision path on the H100 and captured the Gemma features, timing inputs and decision ticks while asking the readout to wait. The likelihood of an admitted first gesture includes the probability of waiting at every earlier decision and taking the selected action at the corresponding tick. For a quiet performance it includes waiting throughout the eligible decisions. We excluded pairs with multiple admissions, identical action paths or a first gesture more than 120 ms from an eligible decision. This limits attribution of whole-video preferences to a single modeled action. The judge watched both eventual performances. The controller only received information available at each simulated decision.

We compared direct preference optimization (DPO) on all readout weights, DPO restricted to the timing network, and supervised imitation of the preferred first-action path. All three started from the v13 readout. DPO used the difference between the preferred and rejected path log probabilities relative to v13, with beta 0.15. A per-frame KL loss on other training observations anchored all three fits to the parent. The E4B backbone, speech adapter and motor decoder were frozen. This is offline preference training with a cached audiovisual judge.

Four of the 22 training topics were reserved for selecting among the preference fits. Their pairwise labels were excluded from gradient updates. The independent 60-utterance validation panel measured the resulting closed-loop behavior. Selection weighted macro-average personal gesture correctness (40%), quiet correctness (24%), a correct first gesture visibly starting between 650 ms before and 1.6 s after the acoustic cue (16%), and held-topic preference probability relative to v13 (20%). The same rule ranked all three fits before the final Mac replays.

## Reading the performances

The frozen test has 60 recordings from five topics and was previously used to evaluate v11 and v13. We also recorded 24 new Gemini Live utterances from three new situations, including robots giving their own reaction, reporting a visitor’s reaction, and expressing agreement or disagreement after a quote. GPT-5.4 labeled the actual transcripts and marked the earliest supporting words. A separate CTC recognizer aligned those words to the waveform where they could be matched. All recordings were replayed through the native Mac policy worker and the simulator’s 50 Hz body writer.

The audiovisual comparison used a fixed 16-clip panel from the earlier test and all 24 new recordings. Each performance was shown twice with sides swapped. Additional comparisons presented the same trajectory on both sides. A second task asked a silent-video judge what feeling it could read from one robot at a time. Each silent clip covered 3.2 seconds, starting 320 ms before the first admitted speech gesture or at playback age 300 ms if none was admitted. Identical frame sequences shared one cached judgment. This task measures recognition of the visible movement without speech context.

The silent-video judge recognized all ten frozen-pose controls. On the six clips previously rated by the operator, it matched four readings. It called the operator’s celebration and slightly disappointed reaction curious. We also tested GPT-5.4 on time-ordered still-frame grids. It inferred a movement on every one of ten motionless controls. Its grid ratings were excluded from model selection and interpretation.

## What the audiovisual judge rewarded

Across 174 real training comparisons, the judge consistently preferred v11 on 76 and v13 on 39. Fifteen tied, 40 changed choice when the sides were swapped, and four were unrated. On the 14 additional identical-motion controls it tied eight consistently and changed choice on six. The 115 consistent preferences contained 85 usable first-action comparisons. Fifteen had multiple gestures, nine had the same modeled first action and timing, and six had an unmatched decision time. Of those 85, 68 supplied gradient updates and 17 were reserved by topic.

When the two trajectories used the same single gesture, the preferred movement generally began earlier. The median difference was 720 ms earlier on 17 direct responses, 480 ms earlier on 21 shared reactions, and 240 ms earlier on 17 reactions opposing the quoted speaker. The preference therefore varied with what Loopy was doing in the conversation. There were too few differences on pure reporting and neutral clips for a timing estimate.

In 51 of the 115 decisive pairs, only one model chose the independently labeled personal gesture or correctly stayed quiet. The audiovisual judge preferred the semantically correct one 22 times and the other one 29 times. Three pure reports and one neutral comparison all favored a semantically wrong first action. A follow-up validation experiment removed preference pairs whose chosen first action conflicted with the independently labeled stance. The original three-way model selection was fixed before this follow-up.

## Supervised imitation and DPO

Supervised imitation of the winning paths ranked first under the declared validation weights (0.731). It met 32/43 personal and 17/17 quiet objectives in the H100 simulator. Full-readout DPO scored 0.707 (32/43 personal, 16/17 quiet), and timing-only DPO scored 0.700 (34/43 personal, 14/17 quiet). Restricting the training preferences to 46 semantically correct winners gave full DPO 34/43 personal and 15/17 quiet on validation. It traded a quiet case for two more correct personal movements. Supervised imitation on the filtered data again scored 32/43 and 17/17.

| H100 simulator, correct visible performances | Frozen 60 | Prospective 24 |
| --- | ---: | ---: |
| E4B v11 | 42 | 17 |
| Supervised imitation of winners | 42 | 18 |
| Full-readout DPO | 47 | 20 |
| Timing-only DPO | 44 | 21 |

These H100 simulator runs rotate the personality across situations. For the Mac tests the production body loop used its default personality, native MPS inference and the existing file-fed camera fixture. Both paths exercised the simulator’s measured poses and motor checks. The H100 panel results prompted a separate retrospective native comparison of supervised imitation with full-readout DPO on the 24 fresh recordings.

## Mac simulator results

| Measured objective | E4B v11 | Supervised imitation | Full-readout DPO |
| --- | ---: | ---: | ---: |
| Correct personal reaction, frozen panel | 29/43 | 27/43 | — |
| Correct quiet behavior, frozen panel | 15/17 | 17/17 | — |
| Correct first gesture meeting the 180 ms lead criterion, frozen panel | 11/39 | 18/39 | — |
| Correct personal reaction, new situations | 12/17 | 14/17 | 14/17 |
| Correct quiet behavior, new situations | 5/7 | 6/7 | 6/7 |
| Correct first gesture meeting the 180 ms lead criterion, new situations | 3/15 | 10/15 | 10/15 |
| Median signed delay of correct first movements, new situations | −400 ms | +520 ms | +240 ms |

The 180 ms criterion counts a recognizable correct gesture that starts no earlier than 180 ms before the acoustic evidence. It has no upper bound. The median only includes correctly signed, measurable first movements. The median duration of a policy decision on a packet with playback words was 13 ms for v11 and 72 ms for imitation on the prospective panel. Those times include quiet decisions and depend on which branch runs. They exclude the time spent waiting for evidence and the physical duration of the gesture. There were zero simulator path rejections. The imitation checkpoint produced equivalent actions on all 24 non-speech control packets.

On the fixed 16-clip audiovisual panel, v11 earned seven consistent preferences, imitation earned zero, six tied, two depended on side, and one was unrated. On the 24 fresh clips v11 earned **13**, imitation **4**, five tied, one depended on side and one was unrated. Among the six fresh identical-motion controls there were two consistent ties, three order-dependent choices and one unrated. The prospective comparison between the two updated models gave DPO three wins, imitation two, 13 ties, five order-dependent choices and one unrated. One of six identical-motion controls received a consistent false preference in this comparison. The available visual evidence supports continuing to use v11 for performance.

On the prospective silent-video task the judge identified the intended personal gesture on 2/17 v11 clips and 5/17 imitation clips. It identified quiet on 6/7 and 7/7 respectively. On the frozen panel both models scored 9/43 personal gestures. The judge called zero of 18 intended celebrations across the two panels delight for either model, and it also missed the previously human-recognized celebration control. Human ratings would be especially valuable for distinguishing subtle curiosity, uncertainty and delight.

The local experiment is in `~/loopy-data/experiments/loopy-speech-preferences-v14`. The 30-second `preference-training.mp4` compares v11, supervised imitation and DPO with the same audio in four new situations. Episodes in the reel were chosen by speech form and trajectory difference, independently of the winner. The shared archive is `/lambda/nfs/diwank-reachy-utah/loopy-speech-preferences-v14/results`. It includes training code and features, model weights, timed provider transcripts and PCM, both review positions, receipts, raw votes and native trajectories. `parents.json` identifies inherited assets in the earlier archive. The optional Mac checkpoints used for this experiment are `~/loopy-body-gym/trial-v14-imitate` and `~/loopy-body-gym/trial-v14-dpo`. All native checks used a file-fed worker and simulated robot.
