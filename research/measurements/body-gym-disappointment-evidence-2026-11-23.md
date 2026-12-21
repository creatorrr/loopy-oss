# When a factual update looks disappointed

The operator watched two unlabeled silent clips from the default Gemini voice. In A they saw a pause followed by slight disappointment. Loopy really did admit a disappointed movement 2.28 seconds after the second sentence began. The spoken line observed that a meeting spot had yet to be decided. An independent reading of the text classified it as factual. In B the operator read curiosity. Loopy had admitted curiosity 0.30 seconds into a question about a golden seal. [Original blind clips](</home/diwank/loopy-data/experiments/loopy-speech-phrases-v5/silent-followup.mp4>)

The optional Mac simulator checkpoint `~/loopy-body-gym/expressive-v6-evidence` requires additional evidence from the words before admitting disappointment. In the native simulator replay it celebrates the good news at the start of A, then lets the pose settle during the factual update. It still leans back and subsequently investigates in B. The correction concerns the motion selected from Loopy's own speech. A System 2 request for disappointment continues to use the existing directed performance. [Watch both replies before and after calibration](/home/diwank/loopy-data/experiments/loopy-affect-evidence-v6/operator-correction.mp4)

For a direct visual comparison, two separate trials start at the same measured pose and use the same voice and personality. Both actions were admitted 540 ms after speech onset. The silent comparison is synchronized to the admissions. [Compare an actual uncertainty motion with curiosity](/home/diwank/loopy-data/experiments/loopy-affect-evidence-v6/uncertainty-and-curiosity.mp4)

## How the checkpoint was selected

Gemini generated 180 matched triplets about practical arrangements. Each triplet describes the same situation as a fact, the robot's own uncertainty, and the robot's disappointment. Twelve domains supplied training, three supplied validation and three supplied the final text test. Training also used the earlier prefix and full-sentence examples. No training triplet used the meeting spot or golden seal from the review.

Only the speech classifier's original disappointment predictions were eligible for correction. We compared confidence thresholds and a fitted linear classifier on the existing text encoder's final first-token representation. The selected classifier reduced false disappointment from 3/60 to 0/60 on the validation contrasts and from 1/60 to 0/60 on unseen domains. It retained 29/30 positive test cases. At inference the controller can wait for a later word to supply more evidence.

## Listening and motion checks

| Measured result | Phrase checkpoint | Calibrated checkpoint |
|---|---:|---:|
| Real sadness expressed on 54 verbatim recordings | 18/18 | 18/18 |
| Unwanted disappointment in the other verbatim recordings | 0/36 | 0/36 |
| Real sadness expressed in 54 improvised replies | 11/12 | 10/12 |
| Unwanted disappointment in the other improvised replies | 12/42 | 10/42 |
| Both parts match the actual words on 48 prior improvised replies | 34/48 | 35/48 |

The first pass at recording the new stimuli produced conversational replies to the supplied lines. We preserved them as the improvised test. A second pass asked for a verbatim reading. All 54 second-pass transcriptions closely matched the supplied scripts. A separate GPT-5.4 call classified the actual spoken words before the motor results were scored. In the lost improvised positive, the earlier controller acted on “It's always hard”. The calibrated controller waited and then selected uncertainty on “It's always hard to say goodbye”.

The original four single-reply panels scored 89, 86, 89 and 96 out of 96 with the calibrated checkpoint. The phrase checkpoint scored 89, 88, 89 and 96. The two lost points were captioned as requests for uncertainty. Gemini actually said the items had cost no money and were priceless. The older controller chose disappointment on both, and incidental backward motion earned credit as uncertainty. The calibrated version stayed quiet on both utterances.

The practical distinction is small on aggregate and visible in the reviewed example. Both model versions remain available for comparison. The correction was verified with the installed Mac subprocess and the simulated writer. The other tests used saved audio, ordinary controller observations and measured 50 Hz pose traces. [Full phrase experiment](body-gym-phrase-control-2026-11-23.md) · [Correction artifacts](/home/diwank/loopy-data/experiments/loopy-affect-evidence-v6)
