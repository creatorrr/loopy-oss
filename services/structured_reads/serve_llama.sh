#!/usr/bin/env bash
# Start llama-server on the GPU for ar_read.py.  ./serve_llama.sh MODEL.gguf [MMPROJ.gguf] [PORT]
# Eight slots (4096 tokens each): concurrent reads are batched together, and with two
# schemas in use each keeps four slots pre-loaded, enough for a burst of four.
# Context checkpoints are OFF. For this hybrid model a checkpoint is a 150 MiB
# copy of the recurrent state off the GPU, made on every request; under WSL that
# costs 190 ms to save and about 230 ms to restore, more than re-reading the
# 146-token system prompt it would have saved (measured, RESULTS_AR.md).
source "$(cd "$(dirname "$0")" && pwd)/env_llama.sh"
cd "$DGEMMA_HOME"  # model paths and logs/ are relative to the assets directory
model="$1"; mmproj="${2:-}"; port="${3:-8090}"
args=(-m "$model" -ngl 99 -c 32768 -np 8 -fa on --host 127.0.0.1 --port "$port" --no-webui --jinja -ctxcp 0)
[ -n "$mmproj" ] && args+=(--mmproj "$mmproj")
# LLAMA_EXTRA: extra flags, space separated; a later flag overrides an earlier one
[ -n "${LLAMA_EXTRA:-}" ] && args+=(${LLAMA_EXTRA})
mkdir -p logs; echo $$ > logs/llama.pid
exec llama-server "${args[@]}"
