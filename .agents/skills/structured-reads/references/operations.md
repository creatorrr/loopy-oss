# Running the service

Runtime scripts are in `services/structured_reads/`; evaluation utilities remain in `research/structured-reads/`. Assets (venv, llama.cpp ROCm build, GGUF files, logs) are in `${DGEMMA_HOME:-~/dgemma-reads}`, outside the repo.

## Start, stop, check

```bash
./run_service.sh [distill|q6] [--port 8080 --floor 0.7 --think 25]   # foreground; backgrounds llama-server
./run_service.sh stop
curl -s localhost:8080/healthz          # API + model ready
../../research/structured-reads/gpumem.sh                             # dedicated GPU memory in GiB (asks Windows; WSL has no rocm-smi)
tail ~/dgemma-reads/logs/llama_server.log
```

| Variant | Accuracy with the policy | GPU memory | Pick it when |
|---|---|---|---|
| `distill` (default) empero-ai Qwen3.8-35B-A3B-Distill Q6_K | 64/64 | 30 GiB | Always: dense-level accuracy at MoE speed (0.26 s without a thought, 1.0 s with one) |
| `q6` Qwen 3.8 27B UD-Q6_K + MTP draft | 64/64 | 30 GiB | The fallback if Distill misbehaves on a schema |

Other models were evaluated and not chosen (user decision 2026-10-11, stick to Qwen); their
modes and results were retired and are in git history at 139f75a.

Two processes: llama-server on :8090 (the model) and `server_ar.py` on :8080 (the API). Pids are in `$DGEMMA_HOME/logs/{llama,api}.pid`. **Stop by pidfile only.** `pkill -f <pattern>` matches the calling shell's own command line and kills it.

**Run one API process per llama-server.** The API keeps idle slots pre-loaded; two of them pointed at one server fight over slots and reads get several times slower. The same applies to running an eval script while the API is up: eval scripts create their own reader, so stop the API first or point them at it over HTTP.

Stop the service when a session ends. It holds tens of GiB of a GPU pool that is shared with everything else on the machine, and reloading takes only 30 s.

## Server flags that matter (in `serve_llama.sh`)

| Flag | Why |
|---|---|
| `-ctxcp 0` | Qwen 3.8 has recurrent layers, so llama-server checkpoints 150 MiB of state per request. Under WSL that costs about 0.4 s per request and saves nothing here |
| `-np 8 -c 32768` | Eight slots of 4096 tokens. Enough for two warm schemas plus a burst of four |
| `--spec-type draft-mtp --spec-draft-n-max 3 -md <mtp gguf>` | Speeds up the thought only (3.5 s to 2.8 s). Reads never use it |
| `--jinja` | Needed for `enable_thinking` in the chat template |
| `--mmproj` | Needed for `image` |

Tried and useless: `-cms`, `--cache-ram 0`, `-ctxcp 2`, `ROCBLAS_USE_HIPBLASLT`, per-request `speculative.n_max: 0`.

## Troubleshooting

| Symptom | Cause |
|---|---|
| llama-server dies at start with `undefined symbol: hsaKmtGetDefaultHostGpu` | `env_llama.sh` was not sourced. It builds a shim directory with `libhsa-runtime64.so.1` and `libamdhip64.so.7` from the torch ROCm wheel; both are needed |
| Every request about 1 s, never 0.5 s | Requests arrive with no idle gap (priming only runs when nothing is in flight), or `context`/`questions` differ between calls, or more than two schemas are in rotation |
| Reads suddenly 3 to 5 s | A second reader is attached to the same llama-server |
| 400 "number of media markers" from llama-server | Only if you bypass the API: the image marker is random per server start; read it from `/props` |
| 502 on image requests | Server started without `--mmproj` |
| Negative or odd timings in your own probes | `time.time()` can step backwards under WSL; use `time.perf_counter()` |

## Adding a model

1. `./dl_gguf.sh <hf repo> <file.gguf> [mmproj file]` (resumable, logs to `$DGEMMA_HOME/logs/dl_gguf.log`).
2. Add a case to `run_service.sh`.
3. `./bench_model.sh TAG MODEL.gguf [MMPROJ.gguf]` loads it, runs the short evals and latency probes, and unloads it (about 10 minutes). Record results in `RESULTS_AR.md`.
4. Check that ` yes`/` no`, ` A`.. and ` 1`.. are single tokens in the new tokenizer; if not, the first read fails with a schema error ("label ... is not a single token").
