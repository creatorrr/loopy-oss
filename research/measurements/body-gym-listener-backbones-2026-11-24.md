# Can a larger model hear a listener's mood?

Qwen3-Omni-30B-A3B correctly labeled 77 of 137 completed utterances. Gemma 4 E4B correctly labeled 57. Each frozen instruction-tuned model heard the same normalized audio and chose among pleased, downcast, and ordinary or another feeling. Each label appeared in all three answer positions. The final decision used the mean log probability of each class. Both models labeled silence as ordinary or other. The previously evaluated acoustic panel includes 78 human recordings and 59 synthetic recordings.

| Acoustic result | Gemma E4B | Qwen3-Omni-30B-A3B |
| --- | ---: | ---: |
| Correctly identified pleased delivery | 5/38 | 16/38 |
| Correctly identified downcast delivery | 6/48 | 14/48 |
| Correctly identified ordinary or other | 46/51 | 47/51 |
| Same speaker and words, correctly identified both deliveries in the group | 0/22 | 6/22 |
| Human recordings, correct class | 33/78 | 38/78 |
| Synthetic recordings, correct class | 24/59 | 39/59 |

Qwen got 24 examples right that E4B missed. E4B got four right that Qwen missed. Five of Qwen's six successful same-speaker contrasts came from synthetic Gemini speech. Both models missed all 16 emotional examples from the two Toronto actresses. A frozen model can also exploit the words it hears, even when there is no transcript. The matched-speaker, matched-word groups give a stricter test of delivery. [Per-source confusion matrices](/home/diwank/loopy-data/experiments/loopy-streamed-control-v43/listener-summary.json) · [Protocol](/home/diwank/loopy-data/experiments/loopy-streamed-control-v43/probe-protocol.md)

The existing v42 controller visibly responded to 15 of the 48 downcast examples. Of these, Qwen's audio-only decision caught five. Qwen identified nine further downcast examples that the controller missed. This overlap makes Qwen a candidate for finding training examples worth listening to. It heard the entire target utterance in isolation, with no model-selected onset, response deadline, robot pose, or gesture to execute. The live system faces all four constraints. [Earlier acoustic controls and rendered movements](body-gym-listener-affect-2026-11-24.md)

For the body controller, the earlier matched fine-tune with one checkpoint per backbone and the same trajectory recovery produced 230/288 successful measured responses for E4B and 187/288 for Qwen. Explicit System 2 emotion requests accounted for much of the gap. E4B realized 71/72 and Qwen 25/72. Separately, changing the local command clock recovered all six delayed instructions at the same E4B weights. The current evidence favors keeping E4B on the Mac and using Qwen on H100 to nominate contrasting examples for the listener curriculum. [Matched acting study](body-gym-matched-acting-sft-2026-11-24.md) · [Delayed commands in the Mac simulator](body-gym-streamed-control-2026-11-24.md)
