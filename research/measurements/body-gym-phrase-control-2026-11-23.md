# Changing expression during one spoken reply

Loopy can now celebrate, hesitate, agree or disagree at different points in a single Gemini Live reply. The Mac simulator checkpoint is `~/loopy-body-gym/expressive-v5-phrases`. The 31-second comparison uses the same Gemini audio and camera angle on both sides. It includes a quotation and a refusal spoken from a slumped pose. [Watch the comparison](/home/diwank/loopy-data/experiments/loopy-speech-phrases-v5/conversation-comparison.mp4)

The operator previously read disappointment as sad, a deliberate hold as still, curiosity as confused or curious, and delight as excited or celebrating. That was one silent sample per state. The experiment below tests two further questions. Does Loopy pick an appropriate motion at the right point in a reply? Can a viewer recognize that motion without the words? [Original blind review](body-gym-readable-emotions-2026-11-23.md)

## Training and playback

Gemma E4B supplies the multimodal body policy. A fine-tuned DeBERTa-v3-small classifies the partial words in Loopy's own speech. Training included 9,244 distinct fragments labeled independently from their unspoken continuations, plus labeled complete utterances. The classifier can wait for more evidence, recognize an attribution, or select a speech act. We compared two encoder families and two seeds per family. We selected weights and thresholds on separate validation topics and voices. The second training round added 840 logistical, emotional and contrastive utterances after an intermediate model reacted to a neutral announcement. Those recordings remain identified as development evidence below. [Text encoder checkpoint](https://huggingface.co/cross-encoder/nli-deberta-v3-small)

Gemini supplies partial transcriptions alongside PCM. The amount of received PCM can lead or lag the words coming out of the speaker. We used acoustic word alignment on training recordings to fit a small timing model. It uses the amount of audio received and the words seen so far. On 185 held-out fragments, median absolute timing error fell from 270 to 183 ms. A second readout uses pauses in Loopy's already audible audio to help locate a change of sentence. Across 23 validation recordings, its mean absolute boundary error fell from 758 to 350 ms. Acoustic word alignments were available only for training and scoring. Both runtime decisions use the ordinary audio and text stream.

A proposed speech motion carries its utterance and clause identifiers. The app checks both at admission and after path rehearsal. A hold, interruption, or new directive retains the ordinary body-controller precedence. New motion examples start in poses left by earlier expressions. There are 1,353 verified nods and shakes from expressive poses, 1,716 variants that first make room to move, and 2,279 emotional transitions. Each training path went through the existing simulator writer, tracking and clearance checks. Ten personality descriptions are represented. The existing simulator entry points and motion writer serve the installed checkpoint.

## Measured motion

For two-part replies, each part needs the correct admitted action and the corresponding excursion in the 50 Hz pose trace. A control requires a quiet segment. A movement can lead the next spoken sentence by up to 180 ms. A correct whole reply requires both parts to pass.

| Genuine Gemini audio | Previous semantic checkpoint | Phrase checkpoint |
|---|---:|---:|
| Two specified sentences in four voices, both parts correct | 7/44 | 39/44 |
| Two improvised sentences in three voices, both requested parts correct | 0/48 | 34/48 |
| Same improvised replies scored against an independent reading of the actual words | 3/48 | 34/48 |
| Second requested part correct in the improvised replies | 6/48 | 41/48 |

Four of the 48 scripted recordings departed from the script and could not be aligned to its two intended clauses. All 48 improvised replies aligned. An independent GPT-5.4 text judge, blind to the original prompt and to the robot, agreed with 85 of 96 requested clauses. Among the 35 correct second movements in improvised replies, median admission was 660 ms after the second sentence began. The 90th percentile was 1.72 s. Holds are excluded from these timing figures. Both two-part panels had zero rejected paths in the final replay.

In a separate three-sentence test, 10 of 18 recordings produced all three requested outcomes. The third part passed on 13/18. One otherwise audible recording contained no provider transcript. Its eight fallback proposals failed the speed check. The simulator kept all eight out of the writer.

Single-reply results below use the same pose-only scorer as the previous experiment. Each panel has 96 recordings, with repeated situations across voices. The last panel was generated independently and was withheld from model fitting and checkpoint selection.

| Single-reply panel | Previous semantic checkpoint | Phrase checkpoint |
|---|---:|---:|
| Short prompted replies | 88/96 | 89/96 |
| First everyday conversation panel | 74/96 | 88/96 |
| Second everyday conversation panel | 69/96 | 89/96 |
| Fresh conversation panel, three voices and four events | 69/96 | 96/96 |

Removing every provider word while retaining the identical PCM on the fresh panel reduced the score from 96/96 to 51/96. The acoustic fallback missed all 12 uncertain replies and recognized one of 12 celebrations. That comparison isolates a practical dependency on the output transcription. A separate offline probe recovered partial words from the already audible PCM with wav2vec2. It evaluated 1,615 prefixes and applied an assumed 60 ms processing delay. That brought the same panel to 68/96, including 11/12 uncertain replies, while agreement and disagreement fell to 3/12 each. The probe is experimental. The Mac checkpoint uses the original audio fallback.

On the second everyday panel, delight went from 3/12 to 12/12. All 12 factual announcements stayed quiet. One of 12 quotations still elicited a movement there. On the fresh panel, both factual announcements and attributed speech stayed quiet in all 24 cases.

## Mac and control checks

The installed Mac policy subprocess, production body-policy parent, and file-fed simulated writer replayed 12 paired recordings in the default Gemini voice. The 18 signed motion admissions took a median 23 ms and a 95th percentile of 29 ms for the native decision call. Both quote controls stayed quiet. Four native interruptions just before the second sentence produced zero later admissions. The direct request to tilt right produced 12° of roll and 0° of yaw in all three repetitions. No microphone, speaker, live conversation, or physical robot was required.

The original 462-case audio and command regression produced identical per-episode results. Sustained holds passed 96/96 and mid-stroke interruptions passed 26/32. Three of 48 older acoustic-only neutral or quotation cases still produced an unwanted gesture. The overall legacy speech gate remains open.

## Silent readability

A GPT-5.4 viewer received order-randomized pairs of silent, unlabeled frame sequences from the second clause of the 48 improvised replies. It matched the independently judged spoken stance on 17/48 for the phrase controller and 7/48 for the previous controller. It read five of six curious movements correctly. It frequently read uncertainty as curiosity, and several agreements looked still. On the four original human-reviewed clips, the same frame-based viewer recognized the hold, curiosity and disappointment, and called the celebration unclear. The operator recognized the celebration.

A second viewer, Gemini 3.8 Flash, watched continuous silent video of those same movements, one clip at a time. It matched 16/48 for the phrase controller and 12/48 for the previous checkpoint. For the new checkpoint it recognized ten still segments, three curious segments and three disappointed ones. It missed all five uncertainty segments and all eight celebrations. The two automatic viewers see a single front view. The user's earlier recognition of celebration remains the available human evidence for that expression. [Seven-second silent follow-up](/home/diwank/loopy-data/experiments/loopy-speech-phrases-v5/silent-followup.mp4)

In the second blind operator review, A read as “stands still for a bit and then disappointed slightly” and B as “curious”. A had requested hesitation, but the spoken sentence simply observed that the meeting spot was undecided. The independent text judge called it plain. After 2.28 s the controller selected disappointment and the operator read it correctly. In B, the speaker asked about a golden seal on a parcel. Curiosity was admitted after 0.30 s and the operator recognized it. This pair isolates a language-selection error from the readability of its resulting motion.

## Reproduction

Training manifests, original Gemini audio, partial transcript timings, per-episode pose traces, judge receipts, motion examples and native checks are in the experiment directory. The archive also contains the code used for each experiment. The model, its readouts and its timing coefficients share one verified checkpoint manifest. The native and GPU runs use the same weights. [Local experiment](/home/diwank/loopy-data/experiments/loopy-speech-phrases-v5) · [Simulator setup](../../docs/operation.md)

The reproducibility copy is at `/lambda/nfs/diwank-reachy-utah/loopy-speech-phrases-v5/results` on the eight-H100 instance. The `release` directory holds the installed model. The `release-*` directories contain the pose traces and scores. The two independent judgments of silent readability are in `silent-summary.json` and `video-summary.json`. `release.sha256` covers each model file and `EVIDENCE-SHA256SUMS` covers the archived evidence and source snapshot.
