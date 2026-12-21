# Structured reads on an autoregressive model: Qwen 3.8 27B through llama.cpp

> 2026-10-11: only Distill and dense Q6 remain launchable. Runners, reports and result files for the other models named here were retired; they are in git history at 139f75a.

Run on 2026-09-20, same machine, same committed items (`eval_items.py`), same
questions, same system prompt text (byte-identical, checked by hash) and same
scoring as the DiffusionGemma run in `RESULTS.md`. Only the reader differs:
`ar_read.py` talks to `llama-server` and asks for the next-token distribution at
each answer slot. Raw data: `results_ar_*.json`, `think_*.json`, `vision_ar_*.json`.

Two quantised files of the same dense, vision-capable, thinking model:

- **Q6**: `unsloth/Qwen3.8-27B-GGUF`, `Qwen3.8-27B-UD-Q6_K.gguf`, 20.5 GiB.
- **IQ3_S**: `ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`, `Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf`,
  11.0 GiB, the largest file in that repo (it publishes only 2 and 3 bit files).
  The `-mtp` variant was not used: its extra heads only serve speculative decoding.

Both ran with their own `mmproj` file (vision) loaded, thinking switched off
through the chat template unless a row says otherwise.

## Accuracy, thinking off

| Suite | DiffusionGemma 26B-A4B bf16 | Qwen 3.8 27B Q6 | Qwen 3.8 27B Q6, compact reply | Qwen 3.8 27B GSQ-RCO IQ3_S |
|---|---|---|---|---|
| programming language | 10/10 | 10/10 | 10/10 | 10/10 |
| human language | 10/10 | 10/10 | 10/10 | 10/10 |
| unit comparison | 11/12 | **7/12** | 8/12 | 8/12 |
| support tickets | 17/17 | 17/17 | 17/17 | 17/17 |
| robot (heard sentence) | 14/15 | 15/15 | 15/15 | 15/15 |
| **total** | **62/64** | **59/64** | 60/64 | 60/64 |
| agrees with ordinary generation | 5/5 | 5/5 | 5/5 | 5/5 |

Every Qwen miss is in the unit suite, which needs a conversion fact worked out
(3 km against 2 miles, 1 pound against 500 g). The misses were not confident:
Q6 confidences 0.12 to 0.67, against a median of 0.996 on correct answers. A
confidence floor of 0.7 would have flagged all five Q6 misses and 12% of the
correct answers (IQ3_S: three of four misses, one at 0.79).

## Accuracy with a short thought before the read

The model thinks inside its own think block, the block is closed for it, and the
read happens as usual. "Seed" is text placed at the start of the thought:
`Short on time. The key fact that decides each answer: `. A thought that runs
out of budget is closed with the cut-off sentence from the Qwen documentation.

| Model | Suite | Budget (tokens) | Seed | Score | Thought closed by itself | Median time per request |
|---|---|---|---|---|---|---|
| Q6 | unit | 0 | – | 7/12 | – | 0.64 s |
| Q6 | unit | 256 | none | 12/12 | 12 of 12 (median 108 tokens) | 13.2 s |
| Q6 | unit | 50 | none | 9/12 | 0 of 12 | 6.7 s |
| Q6 | unit | 50 | key fact | 12/12 | 9 of 12 | 5.1 s |
| Q6 | unit | 50 | `Quick take: basically, ` | 11/12 | 9 of 12 | 4.5 s |
| Q6 | unit | 25 | key fact | **12/12** | 3 of 12 | 4.1 s |
| Q6 | unit | 12 | key fact | 11/12 | 1 of 12 | 2.6 s |
| Q6 | tickets | 25 | key fact | 17/17 | 0 of 6 | 5.2 s |
| Q6 | robot | 25 | key fact | 15/15 | 1 of 8 | 4.7 s |
| IQ3_S | unit | 256 | none | 12/12 | 12 of 12 (median 105 tokens) | 9.7 s |
| IQ3_S | unit | 25 | key fact | 11/12 | 7 of 12 | 2.9 s |
| IQ3_S | unit | 50 | key fact | 11/12 | 10 of 12 | 2.9 s |
| IQ3_S | tickets | 25 | key fact | 17/17 | 0 of 6 | 4.1 s |
| IQ3_S | robot | 25 | key fact | 15/15 | 0 of 8 | 3.8 s |

A seeded thought looks like: *"2 miles is approximately 3.2 kilometers.
Therefore, 3 kilometers is less than 2 miles."* Without the seed the same 50
tokens are spent restating the task. The one IQ3_S miss with a seed is a wrong
fact stated plainly (*"1 pound is larger than 500 grams"*), and the read then
reported it at confidence 0.96: a thought makes a wrong answer confident, so the
confidence floor stops protecting you. Q6 wrote 453.6 g for the same item.

## Latency before the latency work (three ticket questions, median of six)

These are the first measurements: one server slot, context checkpoints on. The
final configuration is in `README.md` and in "Latency work" below.

| Case | Q6 | Q6 compact | IQ3_S | DiffusionGemma |
|---|---|---|---|---|
| system prefix cached | 1455 ms | 1217 ms | 1414 ms | 496 ms (1 read), 832 ms (4 reads) |
| one question, prefix cached | 697 ms | 679 ms | 672 ms | – |
| schema never seen before | 2512 ms | 2067 ms | 2385 ms | 670 ms (1 read), 1398 ms (4 reads) |
| prompt cache off | 2879 ms | 2717 ms | 2389 ms | – |

Where the time goes, from `llama-bench` on the same files:

| Tokens in one batch | Q6 | IQ3_S |
|---|---|---|
| 1 (generation) | 9.3 tok/s, 108 ms per token | 13.6 tok/s, 74 ms per token |
| 4 | 30 tok/s, 133 ms | 31 tok/s |
| 8 | 41 tok/s, 195 ms | – |
| 16 | 101 tok/s, 158 ms | 75 tok/s (noisy run) |
| 64 | 187 tok/s, 342 ms | 211 tok/s |
| 256 | 268 tok/s, 954 ms | 311 tok/s |

A dense 27B model reads all its weights for every token, so each extra question
costs 320 to 440 ms for its four or five forced tokens, and a first question
costs about 690 ms even when only about 40 state tokens are new. Requests of one
to five tokens take about 120 ms longer in the server than the bench predicts;
the likely cause is the recurrent-state checkpoint the server saves for this
hybrid model, not verified.

## Memory and load time

| | DiffusionGemma bf16 | Qwen 3.8 27B Q6 + vision | Qwen 3.8 27B IQ3_S + vision |
|---|---|---|---|
| GPU dedicated while loaded | 63.4 of 64 GiB (+11.7 shared) | 22.7 GiB | 14.0 GiB |
| load time | 228 to 326 s | 27 s | 15 s |
| after stopping | 1.4 GiB | 1.4 GiB | 1.4 GiB |

## Vision (same four images, two questions each)

| | DiffusionGemma | Q6 | IQ3_S |
|---|---|---|---|
| correct | 4/4 | 4/4 | 4/4 |
| lowest winning probability | 0.9995 | 0.9987 | 0.9967 |
| time per new image | 7.4 to 8.0 s (four slow-path reads) | 2.5 to 3.7 s | 2.2 to 3.6 s |
| prompt tokens | 417 to 427 | 260 to 641 | 260 to 641 |

## What had to be built or worked around

- **llama.cpp on this GPU from WSL, no sudo.** The prebuilt ROCm gfx1151 build
  (lemonade-sdk b1328) crashes at start because its bundled ROCm runtime needs a
  newer `librocdxg` than exists. Putting the torch wheel's `libhsa-runtime64` and
  `libamdhip64` first on the library path fixes it (`env_llama.sh`).
- **No shared-prefix reuse by default.** Qwen 3.8 is a hybrid model (recurrent
  layers), so the server cannot roll its state back to the end of the system
  prompt. `ARReader.warm()` sends the shared prefix once so the server keeps a
  checkpoint there; `-cms 0` lets checkpoints sit that close together. This took
  the first question from about 955 ms to about 690 ms.
- **The image placeholder is random per server start**; it is read from `/props`.
- **Compact reply** (`yes A 2` instead of `id: label` lines) saves 240 ms per
  request but the labels hold less of the probability mass (25 of 64 decisions
  under 0.9, against 17) and confidence on correct answers drops (median 0.956
  against 0.996). Not worth it.

## The read-then-think policy (`ARReader.read_auto`, `eval_auto.py`)

Read with thinking off; if any yes/no or choice answer has confidence under 0.7,
think for 25 seeded tokens and read everything again. Score questions do not
trigger it: a score split between neighbouring levels is an ordinary ordinal
answer. All 46 requests of the five suites:

| Model and configuration | Score | Requests with a second pass | Median | Without / with a thought |
|---|---|---|---|---|
| Q6, one slot, checkpoints on, back to back | 64/64 | 10 | 1.03 s | 0.80 s / 5.67 s |
| IQ3_S, same | 63/64 | 10 | 0.95 s | 0.70 s / 4.99 s |
| Swift Q6_K_S, four slots, pre-loading, back to back | 62/64 | 9 | 1.10 s | 0.99 s / 4.72 s |
| Q6, four slots, pre-loading, back to back | 64/64 | 10 | 1.13 s | 0.98 s / 4.97 s |
| **Q6 final: eight slots, pre-loading, MTP, 2 s between requests** | **64/64** | 10 | **0.61 s** | **0.52 s / 2.69 s** |

The IQ3_S run predates the rule that score questions do not trigger a second
pass (one of its ten was for a score alone). IQ3_S's miss (1 pound against 500 grams) came back at confidence 0.79 with no
thought, so the policy never gave it a second pass. Swift's two misses: the same
item at 0.79, and a 25-token thought cut off mid-sum ("3 kilometers is about 1").
In no run did a thought turn a right answer into a wrong one.

## Swift-Qwen3.8-27B (`ukisai/Swift-Qwen3.8-27B-GGUF`, Q6_K_S, 21.5 GiB)

| | Qwen 3.8 27B UD-Q6_K | Swift Q6_K_S |
|---|---|---|
| all suites, thinking off | 59/64 (unit 7/12) | 59/64 (unit 7/12, the same five items) |
| unit suite, free thought, 256-token budget | 12/12, median 108 tokens (66 to 148) | 12/12, median 88 tokens (61 to 138) |
| unit suite, 25 seeded tokens | 12/12 | 11/12 |
| agreement with ordinary generation | 5/5 | 5/5 |

On thoughts this short Swift saves 19%, not the 58% its card reports for long
reasoning. Its GGUF carries the MTP layers at Q8_0.

## MTP speculative decoding (`--spec-type draft-mtp --spec-draft-n-max 3`)

Only the thought is generated text, so only the thought gets faster.

| | Thought, ms per token | 25-token seeded thought | Plain 3-question read |
|---|---|---|---|
| Swift, MTP off | 123 | 3.65 s | – |
| Swift, built-in MTP head (Q8_0) | 67 | 2.34 s | 0.61 s |
| Qwen Q6, MTP off | 139 | 3.47 s | 0.55 s |
| Qwen Q6 + `unsloth` `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` as `-md` | 119 | 2.77 s | 0.56 s |

Accuracy was unchanged (unit suite 12/12 with the seeded thought on Q6 + MTP).
Switching speculation off per request (`speculative.n_max: 0`) gained nothing.

## Latency work (Q6, three ticket questions unless noted)

| Step | Request time |
|---|---|
| start: one slot, checkpoints on, prefix warm-up | 1.46 s (first question 694 ms, then 321 and 442 ms) |
| `-cms 64`, `-cms 256`, `--cache-ram 0`, `-ctxcp 2` | no change (1.47 to 1.51 s; `-ctxcp 2` 2.20 s) |
| `-ctxcp 0`: no checkpoints, full prompt every time | 1.03 s (first question 760 to 900 ms, then 130 and 137 ms) |
| + idle slots pre-loaded with the system prompt | 0.55 s (272, 130, 137 ms) with 1 s or more of idle time; 1.01 s back to back |
| + thought continued from the generated token ids | second pass 4.2 s instead of 5.6 s |
| + MTP draft head | whole request with a second pass 2.5 s (one question), 3.4 s (three questions); plain read 0.56 s |
| + eight slots | burst of two 0.65 s each, burst of four 1.0 to 1.2 s each (four slots: 3.1 s) |

Checkpoints are 149.6 MiB each (server log). `ROCBLAS_USE_HIPBLASLT=1` or `=0`
changed nothing (`pp64` 187, `pp192` 248 to 250 tokens per second). Without
pre-loading, concurrent plain reads gain nothing from batching: two at once took
1.83 s each and four took 3.44 s each, because prompt processing is
compute-bound. Four concurrent thoughts took 8.6 s each against 4.4 s for one.

## Mixture of experts: Qwen 3.6 35B-A3B (`unsloth/Qwen3.6-35B-A3B-GGUF`)

35B parameters, about 3B active per token. Same reader, prompt, items, server
flags (`-np 8 -c 32768 -ctxcp 0`) and policy (floor 0.7, 25-token seeded thought,
2 s between requests). No MTP draft was used. Each file was loaded, measured with
`bench_model.sh` and unloaded; raw output is in `results_ar_moe{8,6}_lines.json`,
`auto_moe{8,6}_0.7_25_gap2.0.json`, `vision_ar_moe{8,6}.json` and
`think_unit_moe{8,6}_25_keyfact.json`.

| | MoE Q8_0 (34.4 GiB file) | MoE UD-Q6_K (27.3 GiB file) | Dense 27B UD-Q6_K |
|---|---|---|---|
| Thinking off | 58/64 | 58/64 | 59/64 |
| With the policy | 61/64 | 62/64 | **64/64** |
| Requests that took a second pass | 13 of 46 | 12 of 46 | 10 of 46 |
| Request without a thought, median | 0.22 s | **0.19 s** | 0.52 s |
| Request with a thought, median | 1.26 s | **1.04 s** | 2.69 s |
| Mean over the 46 requests | 0.57 s | **0.50 s** | 1.08 s |
| Each question after the first | 62 to 70 ms | 41 to 46 ms | about 190 ms |
| Ticket request back to back, nothing pre-loaded | 0.81 s | 0.68 s | about 1.0 s |
| Two at the same moment (1.5 s idle between rounds) | 0.67 s each | 0.44 s each | 0.65 s each |
| Four at the same moment | 1.56 s each | 1.28 s each | 1.0 to 1.2 s each |
| Unit suite, always a 25-token seeded thought | 11/12 | 9/12 | 12/12 |
| Agreement with ordinary generation | 4/5 | 4/5 | 5/5 |
| Image questions | 4/4 | 4/4 | 4/4 |
| GPU memory as configured | 37.2 GiB | 30.3 GiB | 30.1 GiB |
| Load time (first load, file not yet in the page cache) | 110 s | 149 s | 15 to 30 s warm |

What the misses are:

- **Language, ten options.** With thinking off both files call the German
  sentence "dutch" and the Italian one "french". Q8 answers both above the 0.7 floor, so
  the policy never questions them; Q6 is unsure about the German
  one, thinks, and gets it right. The Italian miss survives in both. The one
  disagreement with ordinary generation is the same kind: on the Portuguese item
  the read says F (right) and free generation says B. This looks like the model
  losing track of which letter is which option when there are ten; the dense 27B
  does not do it.
- **Units.** Four of twelve wrong with thinking off, as with the dense model, but
  the thought repairs fewer of them: one miss left under the policy in each file
  (a different item in each), and the always-think run drops to 9/12 on Q6.
- Tickets 17/17 and robot 15/15 in every run, thinking on or off.

What the speed is and is not:

- One forward pass for one token is 3 to 4 times cheaper than on the dense model
  (41 to 70 ms against 190 ms), and a second pass adds about 0.85 s instead of
  2.2 s. That is where the policy numbers come from.
- Reading the prompt is no faster. 182 tokens took 590 to 680 ms, about 270 to
  310 tokens per second, the same as the dense model. With many tokens in a batch
  nearly every expert is touched, so the saving disappears.
- For the same reason four simultaneous requests are no faster than on the dense
  model, and on Q8 slower.
- Q6 is faster than Q8 everywhere and no less accurate on this eval (62 against
  61; the always-think unit run goes the other way, 9 against 11). Twelve items
  cannot separate the two files.

## Distilled MoE: empero-ai Qwen3.8-35B-A3B-Distill (`Qwen3.8-35B-A3B-Q6_K.gguf`, 29.2 GB)

Qwen3.8 distilled into the Qwen3.6-35B-A3B MoE architecture (same `qwen35moe`
GGUF arch string as the MoE files above; loads on the same build). Same reader,
prompt, items, server flags and policy as the MoE runs. Raw output in
`results_ar_distill6_lines.json`, `auto_distill6_0.7_25_gap2.0.json`,
`vision_ar_distill6.json` and `think_unit_distill6_25_keyfact.json`.

| | Distill Q6_K | MoE UD-Q6_K | Dense 27B UD-Q6_K |
|---|---|---|---|
| Thinking off | 62/64 | 58/64 | 59/64 |
| With the policy | **64/64** | 62/64 | **64/64** |
| Requests that took a second pass | 15 of 46 | 12 of 46 | 10 of 46 |
| Request without a thought, median | 0.26 s | 0.19 s | 0.52 s |
| Request with a thought, median | 1.03 s | 1.04 s | 2.69 s |
| Each question after the first | 41 to 47 ms | 41 to 46 ms | about 190 ms |
| Ticket request back to back, nothing pre-loaded | 0.64 s | 0.68 s | about 1.0 s |
| Two at the same moment (1.5 s idle between rounds) | 0.69 s each | 0.44 s each | 0.65 s each |
| Four at the same moment | 1.60 s each | 1.28 s each | 1.0 to 1.2 s each |
| Unit suite, always a 25-token seeded thought | 12/12 | 9/12 | 12/12 |
| Agreement with ordinary generation | 5/5 | 4/5 | 5/5 |
| Image questions | 4/4 | 4/4 | 4/4 |
| GPU memory as configured | 29.7 GiB | 30.3 GiB | 30.1 GiB |

What changed against the MoE Q6 it distills from: human language 10/10
(the german/italian ten-option misses are gone), unit 10/12 thinking off with
both misses repaired by a thought, and the always-think unit run back at 12/12.
It escalates slightly more often (15 of 46 requests), so its thinking-off
confidences run a touch lower; nothing was flipped from right to wrong by a
thought. Latency is the same MoE class: cheap forwards, prefill-bound prompt
reads, no gain from batching four at once.

## Dense 9B: XiaomiMiMo MiMo-V2.6-Distill-Qwen-9B (`ggml-org/…-GGUF`, Q8_0, 8.9 GiB)

Qwen3.5-9B distilled from MiMo V2.6, with its own vision projector. Same reader,
prompt, items, flags and policy; `bench_model.sh mimo9`. Raw output in
`results_ar_mimo9_lines.json`, `auto_mimo9_0.7_25_gap2.0.json`,
`vision_ar_mimo9.json`, `think_unit_mimo9_25_keyfact.json`.

| | MiMo 9B Q8_0 | Distill 35B-A3B Q6_K | Dense 27B UD-Q6_K |
|---|---|---|---|
| Thinking off | 56/64 | 62/64 | 59/64 |
| With the policy | 56/64 | **64/64** | **64/64** |
| Requests that took a second pass | 29 of 46 | 15 of 46 | 10 of 46 |
| Answers the thought flipped from right to wrong | 5 | 0 | 0 |
| Request without a thought, median | **0.14 s** | 0.26 s | 0.52 s |
| Request with a thought, median | 1.39 s | 1.03 s | 2.69 s |
| Each question after the first | 51 ms | 41 to 47 ms | about 190 ms |
| Ticket request, nothing pre-loaded | 0.41 s | 0.64 s | about 1.0 s |
| Two at the same moment | 0.35 s each | 0.69 s each | 0.65 s each |
| Four at the same moment | **0.54 s each** | 1.60 s each | 1.0 to 1.2 s each |
| Unit suite, always a 25-token seeded thought | 8/12 | 12/12 | 12/12 |
| Agreement with ordinary generation | 5/5 in substance (0/5 by the strict parser: it writes "Question urgent: no", "A: outage (…)") | 5/5 | 5/5 |
| Image questions | 4/4 | 4/4 | 4/4 |
| GPU memory as configured | **11.6 GiB** | 29.7 GiB | 30.1 GiB |
| Load time | **11 s** | minutes | 15 to 30 s |

What the misses are, thinking off: three language identifications out of ten
options (Italian as French, Japanese as Polish at p 0.19, Polish as Dutch at
p 0.01), one programming language (C as JavaScript), four unit conversions.
Tickets 17/17 and robot 15/15. On the ten-option programming question the
labels carried only 9 to 65% of the probability mass (`label_mass`); the model
wanted to write something other than a letter there, which the read cannot see.

The seeded policy does not help this model: 29 of 46 requests take a second
pass and the thought flips five right answers to wrong (a ticket's urgency and
tone, a robot reaction, a language, a unit), while fixing about as many. Net 56
either way.

**The seed is the problem, not the thought.** Unit suite, always thinking
(`think_unit_mimo9_*.json`):

| Thought | Score | Closed itself within budget | Median wall |
|---|---|---|---|
| 25 tokens, seeded (the policy) | 8/12 | 2/12 | 1.4 s |
| 25 tokens, free | 9/12 | 4/12 | 1.4 s |
| 50 tokens, free | 10/12 | 9/12 | 1.7 s |
| **256 tokens, free** | **12/12** | 12/12 | **1.7 s** |
| 256 tokens, seeded | 10/12 | 11/12 | 2.3 s |

This is a reasoning distill: left alone it writes two or three lines of the
kind it was trained on ("1 pound = 453.592 grams. So 1 pound > 500 grams? No,
453.592 < 500. So 500 grams is larger.") and stops on its own, so a 256-token
cap costs no more than a 50-token one. Seeded with "Short on time. The key fact
that decides each answer:" it completes the sentence with whatever is most
fluent, which is often a false fact stated flatly ("2 liters is equivalent to
about 5.28 US gallons"; "18°F > 0°F. 32°F = 0°C. So first is larger"), then at
256 tokens wanders: it invents four extra comparisons that were never asked,
repeats the seed sentence verbatim, or announces it will answer in Chinese.
The seed was tuned on the dense Qwen 3.8, where it turned a 108-token ramble
into a 25-token answer; on this model it replaces a good short thought with a
worse one. `run_service.sh mimo9` therefore starts the API with
`--think 256 --think-seed ""` (new flag). The 64-decision policy eval was not
re-run with that setting.

**Calibration.** The 0.7 floor was set on the dense Qwen. Checked on Kev's
946 knowable choice/noul records, using our confidence (1 - H/ln K) against
correctness:

| Confidence at least | Distill: covered / accurate | MiMo: covered / accurate |
|---|---|---|
| 0.5 | 50% / 0.883 | 30% / 0.868 |
| 0.7 | 36% / 0.930 | 17% / 0.939 |
| 0.9 | 21% / 0.960 | 6% / 0.948 |
| cutoff for 95% accuracy | 0.88 (covers 24%) | 0.74 (covers 16%) |
| below 0.7 | accurate 0.551 | accurate 0.545 |

On Loopy's held-out act question both models are 100% right at or above 0.7
(Distill 52 reads, MiMo 69) and about 80 to 87% right below it. So 0.7 happens
to mean the same thing on MiMo as on Distill; what differs is how much it
covers on general questions (half as much). The number survives; it was checked
rather than assumed, and it needs checking again for any new model.

**Images** (`vision_ar_mimo9.json`, two passes): 4/4 both passes, and more
decisive than Distill on two of the four (binoculars not a person at 0.0003
against 0.095; chart not a person at 0.004 against 0.010), less decisive on the
subject question (robot 0.85 against 0.999, chart 0.86 against 0.994). 0.65 to
1.26 s per new image against 1.0 to 1.8 s.

On Kev's transfer-v9 (`kevbench/mimo9-never-report.json`, think never):
accuracy 0.635, Brier 0.478, ECE 0.061, confident errors 2.2%, automatable at
5% error 0.17, unknowable answered at >= 0.9 0.18, option-order flips 22.2%,
median 0.30 s per cold record. Against Distill: 0.709 / 0.377 / 0.063 / 2.5% /
0.40 / 0.25 / 13.9% / 0.58 s. It is as well calibrated, knows less (MMLU 0.55
against 0.65, MMLU-Pro 0.32 against 0.39, SciQ 0.85 against 0.94) and is more
sensitive to option order.

On Loopy's schema (`../behavior/mimo9-heldout.json`, `mimo9-robustness.json`,
legacy 0.7 gate, think never): act right on 105/115 (Distill 107/115), addressed
right on 105/115, 33 proposals all appropriate, timely coverage 33/65 (Distill
27/65), one confident mismatch (an addressed utterance read as not addressed,
act none, the harmless direction), p50 0.55 s against Distill's 1.0 s. Of 30
no-evidence cases none named an act and passed the gate, addressed yes on 0 of
30, act none on 23. Option shuffles changed the act on 19 of 115 cases, none of
them gate-admitted; all 46 admitted reads had the right act.

## Two more: Qwen3.5-2B and Gemma 4 26B-A4B (2026-09-23)

Both through `bench_model.sh`; raw output in `*_qwen35-2b*` and `*_gemma4*`.

**Qwen3.5-2B Q8_0** (`unsloth/Qwen3.5-2B-GGUF`, 2.0 GiB, with its projector;
`run_service.sh qwen35-2b`): 30/64 with thinking off (programming languages
2/10, human languages 1/10, units 4/12, tickets 16/17, robot 8/15), 30/64 with
the policy (45 of 46 requests took a thought, which flipped six right answers
wrong). Images 2/4: the person and the robot head are right, but the binoculars
are "a person" at 0.63 and the results chart "a person" at 0.53. 4.7 GiB, 5 s to
load, 0.12 s per read, four at once 0.20 s each. Too small for the method: the
ten-option questions collapse onto one label ("javascript" for eight of ten
programs) and the addressed question on the robot suite is near chance.

**Gemma 4 26B-A4B it, UD-Q6_K** (`unsloth/gemma-4-26B-A4B-it-GGUF`, 21.6 GiB,
projector, MTP draft; `run_service.sh gemma4`). Thinking off 59/64 (prog 10/10,
human 8/10, unit 9/12, ticket 17/17, robot 14/15); with the seeded policy 59/64
(5 second passes, one flipped wrong); unit suite with a 25-token seeded thought
8/12 in 1.2 s, with a free 256-token thought 11/12 but 4.4 s (only 3 of 12
closed within the cap: it thinks long). Images 4/4. Crosscheck 5/5 in substance
(it appends the option name: "team: A: outage (…)"). The one robot miss is
"Loopy, bad news, my grandmother's in the hospital" read as not addressed at
p 0.01, which is a bad miss for our use.

Gemma's thought block is `<|channel>thought … <channel|>`, not `<think>`;
`ar_read.py` now reads the tags off the chat template (`think_tags`), and the
Qwen path is unchanged (regression-checked on the 2B).

Latency needed a server flag. Gemma 4 has sliding-window attention layers, and
with context checkpoints off llama-server cannot reuse a prompt prefix on them:
every question re-read the whole prompt (`cached [0, 0, 0]`). With `--swa-full`
(the sliding layers keep a full cache, at about 4 GiB more memory):

| Three ticket questions | `-ctxcp 0` alone | `-ctxcp 0 --swa-full` |
|---|---|---|
| Request, nothing pre-loaded | 1.02 s (354 / 316 / 354 ms per question) | 0.45 s (354 / 42 / 43 ms) |
| Two at the same moment | 1.77 s each | 0.38 s each |
| Four at the same moment | 2.88 s each | 0.63 s each |
| GPU memory | 27.9 GiB | 31.8 GiB |

The accuracy numbers above were measured before the flag (it does not change
what is computed); the policy-eval latencies in `auto_gemma4_*.json` are the
slow ones. With the flag Gemma sits between Distill and the dense 27B: 59/64,
0.45 s, 32 GiB, thoughts that are accurate but long.

## Not done

- Image reads in the final configuration: 1.8 to 3.1 s per new image with the MTP
  head, 1.7 to 3.0 s without. One earlier run showed 4.7 to 5.3 s; a second
  reader was pre-loading slots on the same server at the time.
- Gemma 4 26B-A4B behind llama-server was not run.
