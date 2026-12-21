# Moving on Loopy’s own feelings during speech

The optional Mac checkpoint `~/loopy-body-gym/expressive-v11-speech-stance` learns when Loopy's playback is quoting another person. This matters when an enthusiastic quotation such as “The visitor wrote: I was so excited to see that, yes!” would otherwise trigger a nod. The extra readout uses the same Gemma 4 E4B forward pass as the v10 speech motor. It can defer movement and reconsider as further words become audible. The actuator head, arousal-dependent celebrations and trajectory checks come from v10. [Previous speech-motor experiment](body-gym-celebration-sft-2026-11-23.md)

## Training

Gemini authored genuine reactions, neutral reports and genuine endorsements of another person's reaction, covering six stances in 32 situations. GPT-5.4 labeled each full sentence and a sampled prefix independently from the supplied words. The rater saw neither the author's intention nor the continuation of a prefix. The fit combined those examples with labeled historical speech. It used 5,425 training rows, 360 validation rows and 360 test rows. The new situation families were split 22/5/5, and short strings shared with a later partition were removed from earlier ones.

The supervision target was whether the robot was reporting someone else's stance. Validation selected a linear projection of E4B's final embedding, considering mistaken suppression of genuine endorsements alongside correct handling of reports. On the held-out text examples it detected 136/149 reporting frames and let all 178 independently labeled personal stances through. It also suppressed five neutral or ambiguous inputs. This is a text test. In deployment the readout influences an actual trajectory only when the existing speech actor would move.

## Measured movement in simulation

Six new Gemini Live sessions in two voices covered three topics. Each paired another person's agreement, refusal, doubt, delight, curiosity or disappointment with a personal response involving someone else. An independent text read of the actual replies supplied the expected outcome. The simulator replayed audio, incremental transcripts, previous motion and measured pose on the same clocks for each checkpoint. The H100 replay used six gym personalities. A correct result required a measured movement or appropriate stillness. The counts for an emotional shape indicate that it crossed a displacement threshold. Human readability needs separate observations.

| New recordings | v8 retrieval | v10 motor SFT | v11 with attribution |
| --- | ---: | ---: | ---: |
| Personal response produced the intended measured shape | 28/34 | 32/34 | 32/34 |
| Factual or attributed reply stayed still | 36/38 | 26/38 | 35/38 |
| Total | 64/72 | 58/72 | 67/72 |
| Median first admission on correct moving personal replies | 0.90 s | 0.90 s | 0.90 s |

An independent read of the words available at each first admission found ten v10 gestures while Loopy was still reporting another person's stance, compared with one for v11. The nine corrections occurred across five of the six recording sessions. All 34 recorded personal responses produced sample-identical measured pose traces across the two policies. Separate replays joined each recorded pair into a single marked turn in both orders, with known 220–540 ms pauses. V10 completed both clauses on 49/72 joined turns and v11 on 58/72. These pairs reuse the single-reply recordings. The native Mac runs below provide a separate check.

| Earlier replay panel | v10 | v11 |
| --- | ---: | ---: |
| Ordinary | 76/96 | 84/96 |
| Third | 80/96 | 80/96 |
| Short | 85/96 | 84/96 |
| Fourth | 90/96 | 90/96 |
| Earlier prospective, rated from the actual words | 71/72 | 71/72 |
| Natural two-clause replies, rated from the actual words | 34/48 | 35/48 |

All eight misfires in the ordinary panel involved variants of one quotation. The third panel retained a different failure, where an emphatic first-person quote overwhelmed the initial attribution. Across the single-reply and joined-turn panels there were zero rejected trajectories for v11. The 14-second comparison includes a corrected report, the corresponding genuine expression of delight and a remaining false reaction. [Watch the synchronized replay with recorded audio](/home/diwank/loopy-data/experiments/loopy-speech-attribution-v11/attribution-replay.mp4)

On eight separate persona-room episodes using the camera, both audio roles, body feedback and directives, the two H100 policies produced identical measured trajectories in all eight. They each achieved 29/39 eligible events, including attention, scans, holds, centering, speech and sudden sound. These episodes exercise the other controller paths.

## Native Mac

The initial production Mac body loop and worker replayed all 72 new recordings with the default shy personality and a fixed camera input. The simulated writer measured 65/72 correct with both versions, comprising 28/34 personal reactions and 37/38 quiet replies. Neither run rejected a path. One admission moved from 0.68 s to 1.40 s. A separate worker command probe accepted a held right tilt of 12° with zero horizontal head rotation. A native replay with a generic prompt also reproduced a remaining error on “Sam says this looks absolutely stellar!” [Native evidence and checkpoints](/home/diwank/loopy-data/experiments/loopy-speech-attribution-v11)

To distinguish observation timing from inference differences, we captured 24 complete H100 simulator observations from the first two recording sessions and sent the same packets to the native Mac worker. Selection used the first previous-policy speech proposal per clip, or the first eligible prefix on clips without one. The original Mac worker matched only 14/24 H100 decisions with v10 and 18/24 with v11. Both installations used PyTorch 2.15.0, Transformers 5.23.0, PEFT 0.21.3, and the same model, tokenizer and configuration file hashes.

On the exact same words and personality, the MPS implementation of scaled-dot-product attention (SDPA) gave different speech representations. Token IDs matched. Median final-layer cosine similarity across the packets was 0.691 for Mac BF16 SDPA against H100 BF16 SDPA. Mac BF16 eager attention raised it to 0.999 and reproduced all 24 raw H100 speech-head decisions. H100 BF16 eager and H100 FP32 eager also reproduced all 24. The installed worker now uses eager text attention on MPS during the speech-adapter forward and restores the previous attention setting and adapter afterwards. This comparison covers the Loopy E4B adapter and device versions used here.

Through the application IPC path, eager attention brought v10 to 24/24 matching proposals and v11 to 23/24. The remaining v11 decision was a near-threshold report of someone else's delight. The native worker waited on that report. The H100 worker admitted a celebration. The classifier margins were +0.031 on MPS eager and −0.219 on CUDA SDPA, with a threshold of zero.

With the corrected attention path, the default-personality Mac replay scored 59/72 for v10 and 64/72 for v11. The attribution readout increased appropriate stillness from 28/38 to 34/38. Personal reactions moved from 31/34 to 30/34. The missed nod was “They were absolutely right about those seeds needing more sunlight to sprout properly.” Median admission for a correct moving personal response was 0.68 s for both versions. The median time for the native worker plus admission checks on decisions that actually produced a gesture was 82 ms and 91 ms respectively. Both 72-clip replays had zero rejected paths and zero stale decisions. The right-tilt and hold probe passed again after the attention change.

For comparison with the original Mac setup, v10 before the attention correction scored 65/72, comprising 28 personal reactions and 37 appropriate quiet replies. The corrected v11 produced two additional correct personal reactions and three fewer appropriate quiet replies against that original setup. The comparison video shows a corrected report, genuine delight and a remaining false reaction in the native Mac simulation. [Watch both native workers on the same audio](/home/diwank/loopy-data/experiments/loopy-speech-attribution-v11/eager-attribution.mp4)

We separately sampled three observations from each of the eight environment episodes above, outside marked speech. All 24 native proposals matched H100 in waypoint count, axis mask, target and duration at a numerical tolerance of 0.00001. Three packets produced new plans. The other 21 continued the current movement. These packets included camera and audio. A diagnostic run changing the attention setting globally also matched on those 24 packets.

## Quotation followed by personal endorsement

A further 48 real utterances in two voices tested quoting a visitor and then personally endorsing the quote. One ambiguous transcript was excluded from the primary measured-outcome score. V10 achieved 32/47, v11 achieved 35/47 and v8 retrieval achieved 29/47. V11 stayed still on 23/24 quiet replies. Both v10 and v11 achieved only 12/23 on personal responses. For example, agreement with the visitor's refusal can lead to a nod. A separate blinded rubric allowed either a primary gesture or a defensible alternative and scored against the words already audible at admission.

A temporal attribution readout trained on matched quotations with and without explicit endorsement recognized both members of 104/113 held-out text pairs, compared with 25/113 for the linear readout. It tied the linear readout at 35/47 on the new spoken challenge and achieved 66/72 on the first new recording panel. A separate seven-way SFT head improved personal reactions on the challenge to 16/23 but allowed more false gestures. It scored 46/72 on the first panel and 37/72 on the joined turns. The installed v11 uses the linear readout.

We also tested letting that seven-way head choose a gesture only after the existing actor and attribution readout had agreed to move. This variant achieved 68/72 on the first panel and 37/47 on the quote-and-endorse panel, including 14/23 personal responses. It matched v11 on joined turns and dropped from 90/96 to 88/96 on the earlier fourth single-reply panel. Its weights and forward-pass experiment are available in the shared archive.

The full weights, source snapshots, generated utterances, judgment receipts, numerical diagnostic fixtures and measured trajectories are archived at `/lambda/nfs/diwank-reachy-utah/loopy-speech-attribution-v11/results`. The runtime and gym checks covered 60 application tests and 49 gym tests, with two skipped gym cases.
