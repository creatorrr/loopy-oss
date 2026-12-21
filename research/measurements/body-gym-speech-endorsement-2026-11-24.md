# Choosing Loopy’s body backbone on attributed speech

Gemma 4 E4B remains the first choice for Loopy's System 1 controller. In the earlier matched closed-loop trial Gemma and Qwen3-Omni each met 27 of 40 objectives using the same trajectory head. Liquid met 22 and Nemotron met 20. The established E4B controller with its specialized heads met 29. The current study isolates a frequent speech error in which Loopy acts out somebody else's feelings while quoting them. [Earlier multimodal controller trial](body-gym-omni-motion-2026-11-23.md)

## Frozen backbones choosing one gesture

Four instruction-tuned backbones received identical transcribed words from Gemini Live recordings. There were 79 scored utterances across four voices, including 47 personal reactions and 32 reports or neutral statements. A separate set of 23 prefixes ended while Loopy was still quoting. GPT-5.4 labeled the words without seeing any controller outputs. The 23 prefixes came from the 79 utterances. One ambiguous full utterance was excluded.

Each model selected a letter for one of seven actions, including waiting. The order of answers was shuffled per recording and then reversed. The second and third columns show why answer order matters. These are text decisions with a single scored token per prompt. Latency is the warm median H100 forward pass. Camera, speech acoustics, motion decoding, and extended reasoning were outside this probe.

| Backbone | Correct in each order (of 79) | Correct in both orders | Quiet in both orders | Waited on incomplete reports in both orders | H100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 E4B | 64, 64 | 63/79 | 31/32 | 22/23 | 37 ms |
| Nemotron 3 Nano Omni 30B A3B | 57, 56 | 50/79 | 17/32 | 9/23 | 367 ms |
| Qwen3-Omni 30B A3B Instruct | 40, 43 | 34/79 | 2/32 | 1/23 | 48 ms |
| LFM3-Omni 2B | 35, 37 | 31/79 | 1/32 | 3/23 | 17 ms |

On the 47 personal reactions Nemotron chose the expected gesture in both orders 33 times, Gemma and Qwen 32 times and Liquid 30 times. Most of Gemma's advantage came from withholding movement during reports.

## Training and replay

The experimental observation carries earlier words from the same turn, cut at the same playback-clock timestamp as the active clause. Interruption or a new turn clears that context. A linear eight-way readout on the existing E4B speech adapter can defer to the installed policy, wait, or select one of the six gestures. It reuses the learned personality and numeric motion decoder. Both versions were eligible to make a decision in a later clause when no earlier gesture had been claimed. The suffix-only ablation omits the earlier clause from that input.

The supervised fit used 9,542 training examples with demonstrations, direct speech, reported speech, incomplete continuations, and matched changes in the robot’s own stance. Source situations and the new ending templates were separated across training, validation and text test. The 48 original challenge recordings and 32 fresh prospective recordings were reserved for simulation. No examples from those recordings went into the fits. The fresh set crosses two new topics with two voices and includes adopting an emotion, opposing a quote, and remaining neutral. GPT-5.4 independently assigned the whole-utterance reference from what Gemini actually said.

The distillation trial used the frozen instruction-tuned E4B with a gesture rubric as a teacher on the training split. It blended its seven soft class probabilities with demonstration targets for quoted examples. Direct-speech anchors retained their inherited-policy targets. The student saw the same runtime inputs and used the same one-pass readout. This was offline supervised distillation. The separate teacher replay looked up decisions precomputed solely from the exact available prefix. It used the student fallback on disagreement between answer orders and the standard simulated decision delay, so it measures potential guidance quality without charging extra teacher inference latency.

| H100 closed-loop trajectory score | Original challenge | Fresh recordings | Earlier general speech | Earlier 96-recording suite |
| --- | ---: | ---: | ---: | ---: |
| Installed v11 | 35/47 | 16/32 | 67/72 | 90/96 |
| Supervised earlier-clause readout | 39/47 | 16/32 | 66/72 | 90/96 |
| Distilled earlier-clause readout | 35/47 | 16/32 | 67/72 | 90/96 |
| Frozen E4B teacher with student fallback | 39/47 | 19/32 | 67/72 | 87/96 |

The earlier two-clause suite requires both timed motions to pass on one recording. Scores were 58/72 for v11, 57/72 for the supervised readout, 56/72 for the cached teacher experiment and 57/72 for the distilled readout.

On the H100, the suffix-only supervised variant scored 38/47 and 15/32. Restoring earlier words accounted for one additional correct clip in each panel. Changing the training and allowing a new decision in later clauses accounted for the remaining difference from v11. These trials share small panels, so they give a weak estimate of the average gain from context alone.

| Mac simulator, same audio, camera input, starting pose and production worker | Personal after a quotation | Quiet on reports | Fresh personal reactions | Fresh quiet | General |
| --- | ---: | ---: | ---: | ---: | ---: |
| Installed v11 | 13/23 | 24/24 | 8/24 | 7/8 | 64/72 |
| Supervised earlier-clause readout | 17/23 | 21/24 | 11/24 | 7/8 | 64/72 |

For example, the new Mac readout celebrated when Loopy said it too was thrilled by the lantern display. It shook its head on a visitor's reported kayak refusal. The 24.64-second side-by-side video includes both examples and a genuine refusal. All native trials used simulated poses and file-fed audio.

## Timing at the decisive words

An independent GPT-5.4 pass identified the earliest words supporting the final personal stance. A CTC recognizer aligned the decisive word against the waveform when its text and an adjacent word matched. It aligned 44 of 47 personal utterances. We counted movement when two consecutive 50 Hz samples crossed 1° on a relevant head axis, 2° on an antenna, or 0.6 mm of translation from the pose just before admission. A lead of more than 180 ms was flagged. The metric refers to the onset of the first signed movement, which can have the wrong meaning.

On the original challenge, 9/16 measured onsets preceded that boundary with v11 and 12/20 with the supervised readout. On the fresh recordings, the counts were 14/18 and 15/20. Of 15 early onsets with the new head on fresh recordings, four occurred after the clock had already released the decisive words into the observation. In another nine, a judge who saw only the available prefix already heard a personal stance, which could be a different stance from the final label. Two acted on words the prefix judge read as reported. These ratings expose the ambiguity of retrospective timing labels and the effect of transcript-to-audio alignment. An across-the-board timing relaxation would conflate those errors.

The admitted movements passed the simulator's trajectory checks on all three native panels. Human judgments of emotional legibility and physical motor tracking remain open. The speech branch with earlier words stays experimental.

## Artifacts

The shared experiment is under `/lambda/nfs/diwank-reachy-utah/loopy-speech-endorsement-v12/results`. It contains words and provider receipts, recordings, both answer orderings, fitted heads, the exact experimental source, scores, native measured traces and `endorsements.mp4`. The three small readout checkpoints extend the archived v11 candidate by placing the corresponding `.pt` at `speech-motor/endorsement.pt` and using the included source. Its deterministic safety geometry comes from the checkout’s `assets` directory. The source regression run covered the new playback-clock test and the gym's speech delivery tests.
