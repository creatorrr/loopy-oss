#!/usr/bin/env bash
# ./restart_llama.sh MODEL.gguf MMPROJ.gguf|"" ["extra llama-server flags"]   (stops the old one by pidfile, waits for health)
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/env_llama.sh"; cd "$DGEMMA_HOME"
[ -f logs/llama.pid ] && kill "$(cat logs/llama.pid)" 2>/dev/null
for _ in $(seq 1 30); do curl -s -m 1 http://127.0.0.1:8090/health >/dev/null 2>&1 || break; sleep 1; done
LLAMA_EXTRA="${3:-}" setsid nohup "$HERE/serve_llama.sh" "$1" "$2" 8090 > logs/llama_server.log 2>&1 &
for _ in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:8090/health | grep -q '"ok"' && { echo ready; exit 0; }; sleep 2; done
echo "not ready; see logs/llama_server.log"; exit 1
