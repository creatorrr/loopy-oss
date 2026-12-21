# How uncertainty reads in Loopy's simulated body

In the last human review, the viewer saw slight disappointment after a delay in A and curiosity in B. A's factual update actually triggered a disappointment action. B contained an uncertainty action followed by an investigation. The language correction for A and this experiment on the appearance of uncertainty address two different observations. [First correction and original clip](body-gym-disappointment-evidence-2026-11-23.md)

The optional Mac checkpoint `~/loopy-body-gym/expressive-v7-uncertainty` adds a small backward shift, alternating head roll and an asymmetric antenna movement when Loopy expresses doubt in its own speech. It carries forward the previous text classifier and speech timing. Each panel of the comparison shows the measured simulated pose, with the same recorded voice, camera angle and scale. The second utterance is a curiosity control. [Watch the 11-second comparison with sound](/home/diwank/loopy-data/experiments/loopy-uncertainty-v7/uncertainty-comparison.mp4)

## Silent comparison from unfamiliar starting poses

We tried 14 gesture families from three starting poses. A family could win only if all three paths passed clearance and tracking checks and the motion detector saw a retreat without a nod or head shake. We selected the highest combined doubt recognition count from Gemini 3.8 Flash on silent video and GPT-5.4 on frame sequences. The following 12 seeded starting postures were held out from selection. They vary head roll, pitch, yaw, body yaw, antenna positions and translation.

| Observer | Previous uncertainty movement | New uncertainty movement |
|---|---|---|
| Simulated writer | Admitted 11/12 | Admitted 12/12, each measured as a retreat |
| Gemini, silent video | Called all 11 admitted movements still | Called 10/12 unsure, one curious and one unclear |
| GPT, paired sequences of frames from 11 mutually admitted starts | Called 1/11 unsure | Called 4/11 unsure, six curious and one still |

The explicit curiosity control also produced some ambiguity. Gemini saw curiosity on four, doubt on three and stillness on two of its nine admitted paths. GPT recognized curiosity in six of eight matched pairs.

## Speech replay and controllability

The new bank contains 712 verified demonstrations built from 858 training origins across ten personality descriptions. The speech controller uses it when it recognizes uncertainty and the previous action has finished. A hold still takes priority. The existing recovery action handles uncertainty while a preceding delivery is still moving.

We replayed four panels of 96 single utterances and two panels of 48 connected utterances. There were zero rejected or stale decisions in these 480 replays. The single-utterance scores matched the earlier results at 89, 86, 89 and 96. Both phrases matched on 39/44 aligned scripted replies and 35/48 improvised replies scored against what was actually said, also matching the earlier results.

On the fresh panel, 12 uncertainty recordings across three voices produced just one distinct rendered pose sequence in the rating window. Gemini called that sequence unsure. Twelve recordings of the curiosity control matched the previous version frame for frame. GPT still labeled seven of the twelve new uncertainty presentations curious, three unsure and two no. These repeated presentations cannot establish a recognition rate across independent movements.

A separate test fixed the starting pose and crossed the ten canonical personalities with three arousal values. All 30 movements passed the simulated writer and measured as retreats. At low and medium arousal, the peak-to-peak head roll was 14.5° and the largest antenna excursion was 29.8°. At high arousal these rose to 17.5° and 35.0°. Each personality produced the same excursions at a given arousal. This leaves a concrete gap in personality control for this gesture.

A file-fed trial exercised the native Mac body worker on eight recordings. It admitted uncertainty 680 ms after simulated playback onset, expressed curiosity, delight, disappointment, yes and no, and issued no speech gesture on the plain or reported lines. The logged motor rejections were zero. The 680 ms measures the simulated timeline. The Mac numerical libraries emitted warnings during feature extraction. All tests here used simulation. Recognition of the new gesture by a human and tracking on physical hardware are still open. [Experiment files and evaluator receipts](/home/diwank/loopy-data/experiments/loopy-uncertainty-v7)
