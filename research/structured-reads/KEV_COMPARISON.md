# Structured reads against jaredpalmer/kev (2026-09-21)

> 2026-10-11: only Distill and dense Q6 remain launchable. Runners, reports and result files for the other models named here were retired; they are in git history at 139f75a.

[Kev](https://github.com/jaredpalmer/kev) (read at `4f8110a`) serves the same
`POST /v1/systemone` API from small trained models: a LoRA adapter and a pointer
head on Qwen3.5 0.8B, 4B and 9B bases. It has no thinking, no images and no
`context` field, and it scores every option from one forward pass. Our service
reads next-token probabilities from a stock 35B-A3B model behind llama.cpp.

Four things were done. All runs used the Distill Q6_K default with `n_probs=64`,
one model on the GPU at a time, and nothing was tuned on any of these numbers.

## 1. Special tokens in caller text: TODO only

`ar_read.py: ServerTok.encode` tokenizes the rendered prompt with `parse_special`,
so caller text containing `<|im_end|>` becomes control tokens. Kev rewrites
`<|name|>` to `<¦name¦>` first. The service is private for now, so this is a TODO
comment at that line and nothing else.

## 2. Kev's benchmark against our service

`python -m kev.benchmark --remote http://127.0.0.1:8080 --remote-model openjev-latest --suite evals/v9/transfer-v9`,
development split, 1,264 single-question records from sources Kev was not trained
on: MMLU, 10-way MMLU-Pro, SciQ, emotion, PAWS, QNLI, offensive tweets, policy
rules, records buried among unrelated text, and 110 "unknowable" records whose
deciding evidence was removed. Run once with the service started `--think 0` and
once with the default policy (25-token seeded thought under 0.7 confidence).
Reports: `kevbench/distill-{never,auto}-report.json`. Reference columns are
reports saved in Kev's repo under `runs/` for the same suite and split; its
Kev-4B run predates the 2026-09-21 weights, whose model card gives 0.00 for the
unknowable row.

| transfer-v9, development | Ours, think never | Ours, think auto | Kev-4B (saved run) | Jev (hosted) | Untrained Qwen3.5-35B-A3B base + prompt (Kev's run) |
|---|---|---|---|---|---|
| Accuracy | 0.709 | 0.701 | 0.729 | 0.854 | 0.703 |
| Brier score (lower is better) | **0.377** | 0.429 | 0.395 | 0.212 | 0.372 |
| Calibration error (ECE) | **0.063** | 0.119 | 0.094 | 0.033 | 0.029 |
| Wrong at confidence >= 0.9, share of all answers | **2.5%** | 8.1% | 6.8% | 2.7% | 1.6% |
| Share of decisions automatable at <= 5% error | 0.40 | 0.12 | 0.25 | 0.70 | 0.40 |
| Unknowable records answered at >= 0.9 | 0.25 | 0.29 | 0.44 (0.00 after their update) | 0.09 | 0.05 |
| Option order: answer changes / mean largest probability change (36 pairs) | 13.9% / 0.17 | 8.3% / 0.19 | 5.6% / 0.05 | 0% / 0.02 | not run |
| Latency per record, median | 0.58 s | 1.73 s | 0.05 s on an H100 | 0.23 s | – |

Per task, never / auto / Jev: MMLU 0.65 / 0.63 / 0.90; MMLU-Pro 0.39 / 0.41 /
0.84; SciQ 0.94 / 0.96 / 0.99; emotion 0.59 / 0.65 / 0.59; PAWS 0.76 / 0.69 /
0.80; QNLI 0.93 / 0.86 / 0.91; offensive 0.80 / 0.80 / 0.81; buried 0.61 / 0.55;
composition 0.71 / 0.66.

What this says:

- **With thinking off our read is about as good as a trained Kev-4B and better
  calibrated**: similar accuracy, lower Brier, and a third of its confident
  errors. It lands where Kev's own run of an untrained 35B-A3B base landed, which
  is the same idea as ours. Jev is well ahead of both, mostly on knowledge (MMLU,
  MMLU-Pro).
- **The think policy makes this benchmark worse on every measure that matters
  for a gate.** Accuracy is flat, confident errors triple (2.5% to 8.1%), the
  automatable share falls from 0.40 to 0.12, and latency triples. The policy was
  tuned on our 64 decisions, where its wins are unit conversions; it does not
  generalise. `think: "auto"` should not be a default for anything that gates an
  action. `"never"` plus abstaining under the floor is the safer reading, which
  is what the Loopy runtime already does.
- **Missing evidence is our weak spot**: a quarter of unknowable records still
  get >= 0.9. Kev trains against this directly; we can only prompt or gate.
- **Option order matters to us more than to a trained head.** Part of the 13.9%
  is an artefact: Kev names MMLU and SciQ options `a`..`d`, and our prompt then
  shows lines like `B: c (…)`. But the emotion set has word names and moved as
  much (0.20), so the effect is real.
- These are cold schemas, one per record, so 0.58 s is a full prompt read every
  time, not the 0.26 s a repeated schema gets.

## 3. The same two checks on Loopy's own schema

`tools/diagnostics/loopy_read_robustness.py`, results and tables in
`../behavior/README.md` ("Read robustness"). In short: of 30 no-evidence cases
none named an act and passed the gate (the addressed question is what stops the
unattributed ones, once by a thin margin); of 115 held-out cases 8 change their
act under some shuffle of the ten options, all of them reads the gate already
blocks, and all 64 admitted reads had the right act. The generic weaknesses above
show up on Loopy's schema only below the gate.

## 4. Kev-4B on our benchmarks (a vibe check)

`jaredpalmer/kev-4b` served with `kev.serve` in bf16 from our ROCm venv
(`peft`, `datasets`, `scikit-learn` added with torch pinned; no
`flash-linear-attention`, so the Gated DeltaNet layers run the slow path).
10.4 GiB of GPU memory while loaded. `eval_remote.py --dialect strict` sends only
what System One allows: choice options as a mapping, and the robot suite's
context folded into the state.

| Our 64 decisions | Kev-4B | Distill, think never | Distill, policy | Dense 27B Q6, policy |
|---|---|---|---|---|
| Total | 60/64 | 62/64 | 64/64 | 64/64 |
| prog / human / unit / ticket / robot | 10 / 10 / 8 / 17 / 15 | | | |
| Wrong at confidence >= 0.9 | 0 of 4 | | | |
| Request latency, median | 0.15 s | 0.26 s | 0.26 s, 1.03 s with a thought | 0.52 s, 2.69 s with a thought |

For scale, the other stock models scored 58 to 60 with thinking off (`RESULTS_AR.md`).

All four Kev-4B misses are unit conversions, which is knowledge a 4B base does
not have and a thought cannot be bought for. Everything else is right, including
the ten-option language questions that tripped the Qwen 3.6 MoE, at about
150 ms per request for one to three questions.

| Loopy behavior held-out (115) and no-evidence (30), no gate, no tuning | Kev-4B | Distill |
|---|---|---|
| Act right | 91/115 (79%) | 107/115 (93%) |
| Addressed right | 100/115 | – |
| Wrong act at probability >= 0.9 | 7 | 0 among the 64 gate-admitted reads |
| Most common confusion | joke read as none (7) | |
| No-evidence: act none / addressed yes | 22 of 30 / 0 of 30 | 21 of 30 / 2 of 30 |
| Request latency, median (context folded into the state) | 0.27 s | about 0.26 s warm |

Raw rows: `results_remote_kev4b.json`, `../behavior/kev4b-vibe.json`.

Verdict: untouched, Kev-4B is a credible generic decision model in 10 GiB and is
not good enough on Loopy's act question to stand in for Distill: seven confident
wrong acts in 115 is what the gate exists to prevent. It is also no faster here,
because Loopy's context rides in the state on every request and this GPU lacks
the fast DeltaNet kernels. Its addressed answers on missing evidence are better
than ours (0 of 30 yes). The path that could make it a real fallback is the one
Kev documents: `kev.train --init_from jaredpalmer/kev-4b` on a few hundred
labelled Loopy reads. We do not have those labels yet; 115 held-out and 24 dev
cases are for measuring, not training.

## 5. MiMo-V2.6-Distill-Qwen-9B (2026-09-22)

The same three measurements on Xiaomi's 9B distill of Qwen3.5 (`run_service.sh
mimo9`, Q8_0, think never). Full tables in `RESULTS_AR.md`.

| | MiMo 9B | Distill 35B-A3B | Kev-4B |
|---|---|---|---|
| transfer-v9 accuracy / Brier / ECE | 0.635 / 0.478 / 0.061 | 0.709 / 0.377 / 0.063 | 0.729 / 0.395 / 0.094 |
| Wrong at confidence >= 0.9 | 2.2% | 2.5% | 6.8% |
| Automatable at <= 5% error | 0.17 | 0.40 | 0.25 |
| Unknowable answered at >= 0.9 | 0.18 | 0.25 | 0.44 |
| Option-order flips | 22.2% | 13.9% | 5.6% |
| Our 64 decisions, thinking off | 56 | 62 | 60 |
| Loopy held-out act right / confident wrong | 105/115 / 1 (harmless) | 107/115 / 3 | 91/115 / 7 |
| Loopy no-evidence: passed the gate / addressed yes | 0 / 0 of 30 | 0 / 2 of 30 | 0 / 0 of 30 |
| Median request, Loopy schema | 0.55 s | 1.0 s | 0.27 s |
| GPU memory | 11.6 GiB | 29.7 GiB | 10.4 GiB |

Between the two small models MiMo is the better fit for Loopy: same memory as
Kev-4B, far fewer confident wrong acts, vision, and no training pipeline. It is
not a Distill replacement on general questions (ten-option picks, knowledge),
and the seeded 25-token thought hurts it; a free thought with a 256 cap fixes
the unit suite 12/12 in 1.7 s (`RESULTS_AR.md`), which is what `run_service.sh
mimo9` now configures. The 0.7 floor was re-checked on this model and holds.

## What to carry forward

1. Treat `think: "auto"` as a tool for questions known to need a fact worked out,
   not as a default. The 64-decision score that justified it does not transfer.
2. Keep the act option order fixed; re-run `loopy_read_robustness.py` whenever
   the schema, the gate or the model changes.
3. If the addressed gate is ever loosened below 0.85, the no-evidence file is the
   first thing to re-run.
4. `python -m kev.benchmark --remote` is now a 12-minute, comparable health check
   for any model we put behind the service.
