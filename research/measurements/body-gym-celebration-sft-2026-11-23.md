# Controlling the strength of a speech-linked celebration

The optional Mac simulator checkpoint `~/loopy-body-gym/expressive-v10-motor-sft` shares the v8 Gemma 4 E4B backbone with a second LoRA adapter. On a fresh, audible first phrase with partial words and an available body, the adapter chooses a gesture and style and predicts continuous waypoints. The phrase controller handles subsequent clauses, interruptions, and speech with no words available. Existing paths handle room input and explicit System 2 requests. [Earlier SFT training and preference experiment](body-gym-gemma-motor-sft-2026-11-23.md)

## Controlling intensity

In a previous silent review the operator described an upward bounce as “excited (or celebrating?)”. The measured motion rose 8.9 mm, with 29° of antenna excursion. A second teacher performance had two upward peaks and 58° of antenna excursion. We used the first performance family for lower arousal and the second for stronger arousal.

The training generator attempted 1,280 combinations of 32 starting poses, ten personalities and four arousal levels. The production trajectory checks accepted 1,216 demonstrations. A first supervised fit on the last layer brought the normalized validation error down but blurred the timing of the two peaks. On 20 other starting poses, it produced two peaks in only five high-arousal cases. The subsequent fit preserved each teacher's timing. It used separate low and elevated arousal regimes, with a fixed breakpoint at 0.32. Ridge regression learned waypoint targets and durations from starting pose, arousal, valence, predicted personality and their interactions. We fitted 988 demonstrations and used the remaining 228, split by starting pose, to select regularization. The existing language adapter and other gesture outputs retained their v9 parameters.

Each row below covers the same 20 previously unused starting poses, ten prompts and held-out spoken celebrations. Peaks come from the measured vertical position with a 1.3 mm prominence threshold. Antenna excursion is the range of half the difference between the two antenna angles.

| Arousal | Previous v9 peaks | Updated peaks | Median height range | Median antenna excursion |
| --- | --- | --- | ---: | ---: |
| 0.16 | One on 20/20 | One on 20/20 | 7.1 mm | 22.8° |
| 0.50 | One on 20/20 | Two on 20/20 | 8.5 mm | 44.2° |
| 0.84 | One on 20/20 | Two on 20/20 | 10.5 mm | 54.7° |

All 60 updated plans passed rehearsal. A file-fed native Mac replay using the shy prompt, identical recorded speech, and identical starting pose reproduced the one- and two-bounce responses. Both were admitted at 1.16 s after speech started. The measured antenna excursions were 23.1° and 56.6°. [Silent synchronized Mac comparison](/home/diwank/loopy-data/experiments/loopy-celebration-sft-v10/arousal-blind.mp4)

## Speech, competing inputs and readability

The full optional checkpoint scored 71/72 on the previously recorded prospective replies when evaluated against independent labels of the actual spoken words. The v8 reference also scored 71/72. The following panels expose important regressions. Each single-reply score requires a measured motion, or appropriate stillness. Multi-clause scores require the complete sequence.

| Replay set | v8 reference | v10 integrated |
| --- | ---: | ---: |
| Short replies | 89/96 | 85/96 |
| Ordinary replies | 86/96 | 76/96 |
| Third single-reply panel | 89/96 | 80/96 |
| Fourth single-reply panel | 96/96 | 90/96 |
| Connected clauses, aligned clips | 39/44 | 36/44 |
| Natural clauses, labels from the actual words | 35/48 | 34/48 |

In the ordinary panel the new controller waited appropriately on only 4/12 reported-speech clips. All five single-reply panels and both multi-clause panels finished with zero path rejections. H100 closed-loop playback simulated the previously measured worker timing. A separate native Mac test fed recorded speech through the actual body loop and inference worker. The controller remained still on neutral and quoted speech in that particular eight-reply session, nodded for yes, shook for no and retreated for doubt. There were zero rejections or stale decisions across the eight replies. An independent IPC command probe decoded a held right tilt of 12° with zero horizontal head rotation and a hold with negligible drift. These measurements cover simulation.

The automated visual judges only partly agreed with the operator. Gemini's silent-video classifier correctly read the previously reviewed curiosity, sadness and stillness examples but called the operator-recognized celebration unclear. GPT-5.4 classified ordered frames of that same celebration as curiosity. On eight held-out actual celebrations Gemini recognized 0/8 from v9, 1/8 from the revised speech adapter in isolation, and 2/8 from the integrated checkpoint. GPT-5.4 recognized 0/8 from all three. Recognition on those recordings needs independent human review before treating this update as a gain in emotiveness.

The [experiment directory](/home/diwank/loopy-data/experiments/loopy-celebration-sft-v10) contains training scripts, measured traces, recorded-utterance labels, video-rating receipts and native results. The full combined checkpoint and reproducibility bundle are on the shared filesystem at `/lambda/nfs/diwank-reachy-utah/loopy-celebration-sft-v10/results`.
