#!/usr/bin/env bash
# The decision service: llama-server on the GPU plus the Jev-compatible API.
#   ./run_service.sh            Qwen 3.8 35B-A3B Distill Q6_K candidate (default), API on 127.0.0.1:8080
#   ./run_service.sh q6         Dense Qwen 3.8 27B Q6 + MTP draft head, the fallback
#   ./run_service.sh distill|distill6  empero-ai Qwen3.8-35B-A3B-Distill Q6_K, own vision projector, no MTP draft
#   ./run_service.sh stop
# Extra arguments after the model name go to server_ar.py (--host, --port, --floor, --think).
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/env_llama.sh"; cd "$DGEMMA_HOME"  # models/ and logs/ live there
mkdir -p logs
api_extra=()
managed=0
if [ "${1:-}" = --managed ]; then managed=1; shift; fi
case "${1:-distill}" in
  stop) for f in logs/api.pid logs/llama.pid; do [ -f "$f" ] && kill "$(cat "$f")" 2>/dev/null; rm -f "$f"; done; echo stopped; exit 0 ;;
  q6)   model=models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q6_K.gguf; mmproj=models/Qwen3.8-27B-GGUF/mmproj-BF16.gguf
        extra="--spec-type draft-mtp --spec-draft-n-max 3 -md models/Qwen3.8-27B-GGUF/MTP/mtp-Qwen3.8-27B-Q4_0.gguf" ;;
  distill|distill6) model=models/Qwen3.8-35B-A3B-Distill-GGUF/Qwen3.8-35B-A3B-Q6_K.gguf; mmproj=models/Qwen3.8-35B-A3B-Distill-GGUF/mmproj-Qwen3.8-35B-A3B-F16.gguf ;;
  *) echo "usage: $0 [distill|distill6|q6|stop] [server_ar.py options]"; exit 2 ;;
esac
shift || true
# Reuse an already downloaded Distill model without copying it into models/.
# Cache lookup is local-only and never downloads or substitutes another model.
if [ ! -f "$model" ] && [[ "$model" == *Qwen3.8-35B-A3B-Distill-GGUF* ]]; then
  cached_model=$("$DGEMMA_HOME/.venv/bin/python" - <<'PY'
from huggingface_hub import try_to_load_from_cache
path = try_to_load_from_cache('empero-ai/Qwen3.8-35B-A3B-Distill-GGUF', 'Qwen3.8-35B-A3B-Q6_K.gguf')
if isinstance(path, str):
    print(path)
PY
  )
  [ -f "$cached_model" ] && model="$cached_model"
fi
[ -f "$model" ] || { echo "missing $DGEMMA_HOME/$model (deleted to save disk?); fetch it again with dl_gguf.sh REPO FILE"; exit 1; }
if [ ! -f "$mmproj" ] && [[ "$model" == *Qwen3.8-35B-A3B* ]]; then
  cached_mmproj=$("$DGEMMA_HOME/.venv/bin/python" - <<'PY'
from huggingface_hub import try_to_load_from_cache
path = try_to_load_from_cache('empero-ai/Qwen3.8-35B-A3B-Distill-GGUF', 'mmproj-Qwen3.8-35B-A3B-F16.gguf')
if isinstance(path, str):
    print(path)
PY
  )
  [ -f "$cached_mmproj" ] && mmproj="$cached_mmproj"
fi
if [ ! -f "$mmproj" ]; then
  echo "Vision projector unavailable; starting text-only decision service."
  mmproj=""
fi
if ! curl -s -m 2 http://127.0.0.1:8090/health | grep -q '"ok"'; then
  if [ "$managed" = 1 ]; then
    LLAMA_EXTRA="${extra:-}" "$HERE/serve_llama.sh" "$model" "$mmproj" 8090 > logs/llama_server.log 2>&1 &
    managed_llama=$!
    trap 'kill "$managed_llama" "${managed_api:-}" 2>/dev/null || true; wait 2>/dev/null || true' EXIT
    trap 'exit 143' TERM INT
  else
    LLAMA_EXTRA="${extra:-}" setsid nohup "$HERE/serve_llama.sh" "$model" "$mmproj" 8090 > logs/llama_server.log 2>&1 &
  fi
  for _ in $(seq 1 300); do
    curl -s -m 2 http://127.0.0.1:8090/health | grep -q '"ok"' && break
    if [ "$managed" = 1 ] && ! kill -0 "$managed_llama" 2>/dev/null; then
      wait "$managed_llama"
      echo "llama-server exited before becoming ready; see logs/llama_server.log"
      exit 1
    fi
    sleep 2
  done
fi
curl -s -m 2 http://127.0.0.1:8090/health | grep -q '"ok"' || { echo "llama-server did not come up; see logs/llama_server.log"; exit 1; }
echo $$ > logs/api.pid  # the pid survives exec, so "stop" never has to match process names
if [ "$managed" = 1 ]; then
  "$DGEMMA_HOME/.venv/bin/python" "$HERE/server_ar.py" "${api_extra[@]}" "$@" &
  managed_api=$!
  trap 'kill "${managed_llama:-}" "$managed_api" 2>/dev/null || true; wait 2>/dev/null || true' EXIT
  trap 'exit 143' TERM INT
  wait "$managed_api"
else
  exec "$DGEMMA_HOME/.venv/bin/python" "$HERE/server_ar.py" "${api_extra[@]}" "$@"
fi
