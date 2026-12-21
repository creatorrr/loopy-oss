> Runtime source moved to [services/structured_reads](../../services/structured_reads/). Run service commands there; evaluation evidence stays here.

# Structured reads: a local decision service for Loopy

**Status (2026-10-11): Qwen is the decision model. Qwen 3.8 35B-A3B Distill Q6_K
is the default and dense Qwen 3.8 27B Q6 the fallback; the user decided to stop
evaluating other candidates. The managed app runs with behavior off;
`--behavior shadow|on` (with `--behavior-gate distill`) enables reads.**

The [2026-10-11 Qwen inference pilot](evaluations/qwen-pilot-2026-10-11/README.md)
compared exact candidate scoring, temperature calibration and independent
questions. None showed a reliable improvement; the endpoint remains unchanged.

A *structured read* answers typed questions about a piece of state (a heard
sentence, a camera frame, a ticket) with probabilities, without generating an
answer in text. The model is shown the questions and the state, the reply is
laid out for it as `id: label` lines, and the answer to each question is the
model's next-token distribution over that question's labels. Three question
types: `noul` (yes/no), `choice` (one of N), `score` (ordinal scale).

The supervised Loopy app calls it over HTTP when behavior reads are enabled.
It is not meant to run on the robot's own hardware. The wire shape is the
Jev/OpenJev one (`POST /v1/systemone`), so the app can be pointed at this laptop,
another machine or a hosted endpoint by changing a base URL.

## Evaluated and not chosen

Besides the earlier models in the comparison below, four were evaluated on
2026-10-10/11 against the same 1,264 frozen transfer records and Loopy's act
labels, with no generated reasoning (saved Qwen: 70.9% knowable accuracy,
107/115 acts, median 1.0 s):

| Model | Knowable accuracy | Loopy acts | Loopy median | Note |
|---|---:|---:|---:|---|
| PPLX Decider Q5_K_M-dyn | 84.7% | 109/115 | 2.0 s | Best calibration, slowest |
| Bespoke Nimble v3 Q8 | 76.7% | 88/115 | 0.62 s | More confidently wrong answers |
| Blink v0.4 Q6_K | 78.5% | 99/115 | 0.90 s | 10/36 option-order flips |
| MiMo-Embodied Q6 + Q8 projector | 53.7% | 92/115 | 0.22 s | Left/right 8/16, constant left bias |

The user kept Qwen (2026-10-11). These reports, their runners and the per-model
results of every model not chosen were retired and are in git history at 139f75a.

## Current candidate

`./run_service.sh` selects the installed Distill Q6_K and its matching
projector. `distill` and `distill6` are aliases; `q6` selects the dense
fallback. No other modes remain. The behavior eval runner defaults to `distill6`.
If the legacy `~/dgemma-reads/models/` copy is absent, the launcher also checks
the local Hugging Face cache for that exact Distill Q6_K file and its matching
F16 projector; these lookups do not download anything. Without an installed projector it starts in
text-only mode, sufficient for behavior Shadow but not face matching or image
reads. The projector must be installed before enabling those visual features.
Managed restarts wait for the previous local launcher to finish shutting down
its model and API before reusing their ports. A failed model process ends the
startup attempt promptly rather than waiting out the full cold-load allowance.
See [the next implementation steps](../behavior/next-steps-2026-09-21.md).
Candidate choice does not enable robot accompaniment or lower confidence gates.

## Earlier dense baseline

| | |
|---|---|
| Model | Qwen 3.8 27B (dense, vision, thinking), `unsloth/Qwen3.8-27B-GGUF`: `Qwen3.8-27B-UD-Q6_K.gguf` (20.5 GiB), `mmproj-BF16.gguf` (vision), `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` (draft head for speculative decoding) |
| Runtime | llama.cpp `llama-server`, lemonade-sdk ROCm build b1328 for gfx1151, run from WSL2 with no sudo (`env_llama.sh`) |
| Server flags | `-ngl 99 -c 32768 -np 8 -fa on --jinja -ctxcp 0 --spec-type draft-mtp --spec-draft-n-max 3 -md <mtp file>` |
| Reader | `ar_read.py`: one 1-token request per question, earlier answers teacher-forced, idle slots kept pre-loaded with each schema's system prompt |
| Policy | Read with thinking off. If any yes/no or choice answer has confidence under 0.7, let the model think for 25 tokens, seeded with `Short on time. The key fact that decides each answer: `, then read everything again ("second pass") |
| API | `server_ar.py`, Jev-compatible, tested with `curl`-style requests and `typesafe-sdk` 0.7.0 |
| GPU memory | 30.1 GiB of the 64 GiB pool while loaded, 1.4 GiB after stopping. Loads in about 30 s |

The local behavior integration adds ordered `images: [{id, data}]` while retaining
the single `image` field. They are mutually exclusive; IDs must be unique, at
most 16 images and 16 MB encoded total. This is an experimental multi-image
path for an observe-only identity trial. See [behavior-controller.md](../behavior-controller.md)
for the actual-task schema, deadlines and separate acceptance gates. No generic
benchmark establishes robot accompaniment or face identity quality.

`ARReader` and `eval_ar.py` now default to `n_probs=64`; `/healthz` reports it.
The separate MoE optimization retained 58/64 thinking-off accuracy with no
floored labels according to the supplied result; earlier tables below retain
their original settings. `distill6` selects the installed Qwen 3.8 35B-A3B
Distill Q6_K with its matching projector. Run one model at a time and check
`/healthz.backend`; the launcher may reuse an already healthy model.

### Measured on the committed eval (64 decisions, 46 requests)

Items and intended labels were committed before any model saw them
(`eval_items.py`; the original history is in `history.bundle`).

| | Result |
|---|---|
| Accuracy with the policy | **64/64** (three separate runs, including the final configuration) |
| Accuracy with thinking off only | 59/64; all five misses are unit conversions, all at confidence 0.12 to 0.67 |
| Requests that needed the second pass | 10 of 46 |
| Latency per request, 2 s between requests | median 0.61 s; without a thought 0.52 s; with a thought 2.7 s; mean 1.08 s |
| Agreement with ordinary generation | 5/5 |
| Image questions (four images, two questions each) | 4/4, lowest winning probability 0.9985 |

### Latency of the running service (HTTP round trip, steady state)

| Request | Time |
|---|---|
| Heard sentence, 2 questions | 0.37 to 0.43 s |
| Ticket, 3 questions | 0.57 to 0.58 s |
| Same with a second pass (thought) | 3.3 to 3.5 s |
| One unit-conversion question with a second pass | 2.5 s |
| Two requests at the same moment | 0.65 s each |
| Four requests at the same moment | 1.0 to 1.2 s each |
| Requests back to back with no idle time | about 1.0 s each |
| Through `typesafe-sdk` 0.7.0 | 0.68 s |
| New image, 2 questions | 1.8 to 3.1 s |

"Steady state" means the schema has been seen before and the server had about a
second of idle time since the last request, which is what a robot produces. The
service is tuned for one to four requests at a time, not for throughput.

## How it compares

Same items, prompt and scoring throughout. Detail in `RESULTS_AR.md`. The
DiffusionGemma `RESULTS.md` and the result files of models not chosen are in git
history at 139f75a; only Distill and dense Q6 can still be launched.

| | Thinking off | With the policy | GPU memory | Notes |
|---|---|---|---|---|
| **Qwen 3.8 27B UD-Q6_K** (original baseline) | 59/64 | **64/64** | 22.7 GiB, 30.1 as configured | |
| Qwen 3.8 27B GSQ-RCO IQ3_S (ISTA-DASLab) | 60/64 | 63/64 | 14.0 GiB | States "1 pound is larger than 500 grams"; after a thought that wrong answer came back at confidence 0.96. 45% faster generation. The low-memory option |
| Swift-Qwen3.8-27B Q6_K_S (UkisAI) | 59/64 | 62/64 | 24.5 GiB | Free thoughts 19% shorter here (median 88 tokens against 108), not the 58% claimed for long reasoning. One 25-token thought was cut off mid-sum. Built-in MTP head is better than unsloth's: thought 1.84 times faster. Licence: free under US$1M revenue |
| Qwen 3.6 35B-A3B UD-Q6_K (mixture of experts, 3B active) | 58/64 | 62/64 | 30.3 GiB | **The fast option**: 0.19 s without a thought, 1.04 s with one (dense: 0.52 s and 2.7 s). Calls an Italian sentence "french" at confidence 0.98 out of ten options; a thought repairs fewer unit conversions. Bursts of four are no faster than the dense model. |
| Gemma 4 26B-A4B it UD-Q6_K (Google MoE, 4B active) | 59/64 | 59/64 | 31.8 GiB | 0.45 s per request with `--swa-full` (1.0 s without: its sliding-window layers cannot reuse a prompt prefix otherwise). Images 4/4. Read "my grandmother's in the hospital" as not addressed. Free thoughts are accurate (11/12 units) but long (4.4 s). |
| Qwen3.5-2B Q8_0 | 30/64 | 30/64 | 4.7 GiB | Too small: ten-option questions collapse onto one label, images 2/4 (binoculars and a chart both "a person"). |
| MiMo-V2.6-Distill-Qwen-9B Q8_0 (Xiaomi, dense 9B) | 56/64 | 56/64 | 11.6 GiB | **The small option**: 0.14 s per read, four at once in 0.54 s each, loads in 11 s, vision works. Weak on ten-option picks; a free 256-token thought fixes units 12/12 in 1.7 s, the seeded one makes it worse. On Loopy's schema it matches Distill (105 vs 107 acts right) at half the latency. |
| Qwen 3.6 35B-A3B Q8_0 | 58/64 | 61/64 | 37.2 GiB | Slower than its Q6 file (0.22 s and 1.26 s) and no more accurate here. |
| empero-ai Qwen3.8-35B-A3B-Distill Q6_K | 62/64 | **64/64** | 29.7 GiB | Distilled into the Qwen3.6 MoE arch: dense-level accuracy at MoE speed (0.26 s without a thought, 1.03 s with one). Escalates 15 of 46. |
| DiffusionGemma 26B-A4B bf16 (first trial) | 62/64 | – | 63.4 GiB + 11.7 shared | All answers in one forward, 0.50 to 0.83 s, 4 to 5½ min to load. See `../diffusiongemma-structured-reads.md` |

Weights of models not chosen were deleted after measurement to save disk.

The method does not need a diffusion model. What diffusion buys is every answer
from one forward pass; the autoregressive reader pays about 135 ms per extra
question instead.

## What made it fast

In order of effect, all measured on the three-question ticket request.

1. **Context checkpoints off (`-ctxcp 0`).** Qwen 3.8 is a hybrid model with
   recurrent layers, so llama-server saves a 150 MiB copy of the recurrent state
   off the GPU on every request. Under WSL that costs about 190 ms to save and
   230 ms to restore, more than the prompt it saves. Per question 321 and 442 ms
   became 130 and 137 ms; the request went from 1.46 s to 1.03 s.
2. **Idle slots pre-loaded with the system prompt.** Without checkpoints the
   server cannot go back to the end of a shared prefix, so instead idle slots are
   left sitting at it. One background thread primes them only while no request
   is in flight, in 96-token chunks, and backs off when a request arrives. A
   request then only reads its own state: 1.03 s became 0.55 s. Back-to-back
   requests get no benefit and pay nothing.
3. **Thought continued from the exact token ids.** The reads after a thought
   extend the same slot instead of making the server read the prompt again
   (about 0.9 s saved per second pass).
4. **MTP draft head.** Speculative decoding speeds up only the thought: 25
   tokens in 2.8 s instead of 3.5 s. Costs 20 ms on a plain read.
5. **Eight slots.** With two schemas in use each keeps four slots pre-loaded, so
   a burst of four costs 1.0 to 1.2 s each instead of 3.1 to 3.4 s.

Tried and dropped: `-cms`, `--cache-ram 0`, `-ctxcp 2` (no effect);
`ROCBLAS_USE_HIPBLASLT` (no effect on quantised prompt processing, about 250
tokens per second either way); a compact `yes A 2` reply (240 ms faster, worse
calibration); batching plain reads (prompt processing is compute-bound, four at
once took 3.4 s each before pre-loading).

## Running it

Code lives here. The venv, models (about 55 GiB), the llama.cpp build and logs
live in `$DGEMMA_HOME`, default `~/dgemma-reads`.

```bash
cd research/structured-reads
./run_service.sh              # llama-server on :8090 plus the API on 127.0.0.1:8080
./run_service.sh q6           # the dense fallback instead
./run_service.sh stop         # always stop it when done; it holds 30 GiB of GPU memory
```

```bash
curl -s http://127.0.0.1:8080/v1/systemone -H 'content-type: application/json' -d '{
  "state": {"heard": "Loopy, look at this!"},
  "context": "You are the attention system of a small desk robot named Loopy.",
  "questions": {
    "addressed": {"type": "noul", "instructions": "Is the speaker talking to the robot?"},
    "reaction":  {"type": "choice", "instructions": "Which expression fits?",
                  "criteria": ["happy", "curious", "sad", "startled", "none"]}}}'
```

The response carries `answers` (each with `type`; `noul` a probability, `choice`
plus `probabilities` and `confidence`, `score` an expected level plus `legend`),
`usage`, `timing` and, when a second pass ran, `thought` with its text and the
questions that triggered it. Extensions beyond Jev: `context`, `image` (base64),
`think` (`"auto"`, `"never"`, `"always"`), `think_tokens`. Diagnostics ride under
`_read` in each answer, which `typesafe-sdk` ignores.

To rebuild the assets directory from nothing: `NOTES.md` Phase 0 (torch ROCm
wheels and `librocdxg`, no sudo) and Phase 8 (llama.cpp build and the library
shim), then `dl_gguf.sh` for the model files.

## Using it from the app

- An async client that turns answers into frozen intents on a bounded queue.
  Never inside the 50 Hz motion writer.
- A timeout (about 1.5 s for reflex-like reads, with `"think": "never"`), and no
  decision when the service is slow or absent.
- Treat a `choice` or `noul` under 0.7 confidence as "not sure" when the second
  pass is switched off.
- A question of taste will often land under 0.7 and buy a thought that cannot
  settle it. The example above does: "happy" against "curious" came back at 0.53
  and the request took 3.7 s. Send `"think": "never"` for questions like that.
- A thought makes answers confident whether or not they are right. Confidence
  after a second pass is not a safety signal.

## Open items

- The confidence floor and the 25-token budget were tuned on these 64 decisions.
  Loopy's real schemas need their own small eval before the numbers are trusted.
- llama-server only returns distributions for generated tokens. A custom runner
  could read every slot of the reply in one forward pass.
- The API binds to 127.0.0.1 with no authentication, and was never run while the
  Loopy app was running.
- Only text and single images were tried; no audio, no video.

## Against Kev (2026-09-21)

`KEV_COMPARISON.md`: Kev's 1,264-record benchmark run against this service, the
missing-evidence and option-order checks on Loopy's schema, and Kev-4B run on our
evals. The finding that changes advice: with thinking off the read is calibrated
about as well as a trained Kev-4B (2.5% confident errors), and **the think policy
makes a broad benchmark worse** (8.1% confident errors, a third of the
automatable share, three times the latency). `think: "auto"` stays available but
is no longer the recommendation for anything that gates an action. The Kev
benchmark reports (`kevbench/`) and `eval_remote.py` are in git history at 139f75a.

## Files

| | |
|---|---|
| `ar_read.py` | The reader: prompt, per-question requests, slot pool and primer, thought, policy (`read_auto`) |
| `server_ar.py`, `run_service.sh`, `serve_llama.sh`, `env_llama.sh` | The service and its launchers |
| `eval_items.py`, `eval.py`, `eval_ar.py`, `eval_auto.py`, `think_suite.py`, `vision_ar.py` | Eval items and drivers |
| `lat_probe.py`, `gap_probe.py`, `conc_probe.py` | Latency probes |
| `bench_model.sh` | Load a model, run the short evals and probes, unload it |
| `KEV_COMPARISON.md` | The comparison against Kev |
| `RESULTS_AR.md`, `results_ar_*.json`, `auto_*.json`, `think_*.json`, `vision_ar_*.json` | Results for Distill and dense Q6 |
| `structured_read.py`, `server.py` | From the DiffusionGemma trial; `server_ar.py` still imports their shared request model and answer shaping |
| `dl_gguf.sh`, `restart_llama.sh`, `gpumem.sh`, `env.sh` | Model download, llama-server restart, GPU memory, the torch environment |
| `NOTES.md` | The working log, including every dead end |
| `history.bundle` | Git history of the original experiment repo (`git clone history.bundle`) |
