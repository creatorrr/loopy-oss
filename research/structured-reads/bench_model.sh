#!/usr/bin/env bash
# One short, self-cleaning pass over a model: load, measure, unload.
#   ./bench_model.sh TAG MODEL.gguf [MMPROJ.gguf]      paths relative to $DGEMMA_HOME
# Runs thinking-off accuracy, the policy eval (2 s gaps), vision, the latency
# probes and a thought-speed check, then stops llama-server whatever happened.
# Full output goes to $DGEMMA_HOME/logs/bench_<TAG>.log; only summaries are printed.
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/env_llama.sh"
tag="$1"; model="$2"; mmproj="${3:-}"; log="$DGEMMA_HOME/logs/bench_$tag.log"; py="$DGEMMA_HOME/.venv/bin/python"
stop() { [ -f "$DGEMMA_HOME/logs/llama.pid" ] && kill "$(cat "$DGEMMA_HOME/logs/llama.pid")" 2>/dev/null; rm -f "$DGEMMA_HOME/logs/llama.pid"; }
trap stop EXIT
curl -s -m 2 http://127.0.0.1:8090/health | grep -q '"ok"' && { echo "a llama-server is already up on :8090; stop it first"; trap - EXIT; exit 1; }
echo "before load: $("$HERE/gpumem.sh" 2>/dev/null | tail -1)"
t0=$SECONDS
LLAMA_EXTRA="${LLAMA_EXTRA:-}" setsid nohup "$HERE/serve_llama.sh" "$model" "$mmproj" 8090 > "$DGEMMA_HOME/logs/llama_server.log" 2>&1 &
for _ in $(seq 1 150); do curl -s -m 2 http://127.0.0.1:8090/health | grep -q '"ok"' && break; sleep 2; done
curl -s -m 2 http://127.0.0.1:8090/health | grep -q '"ok"' || { echo "did not load:"; tail -5 "$DGEMMA_HOME/logs/llama_server.log"; exit 1; }
echo "loaded in $((SECONDS - t0)) s; $("$HERE/gpumem.sh" 2>/dev/null | tail -1)"
cd "$HERE"; : > "$log"
run() { echo "== $*" >> "$log"; "$py" "$@" >> "$log" 2>&1; }
run eval_ar.py --tag "$tag" --style lines;  grep -E "^(prog|human|unit|ticket|robot): |^misses" "$log" | cut -c1-400; echo "crosscheck agree: $(grep -c "^crosscheck.* agree" "$log")/$(grep -c "^crosscheck" "$log")"
run eval_auto.py "$tag" 0.7 25 2;           tail -7 "$log"
[ -n "$mmproj" ] && { run vision_ar.py "$tag"; tail -4 "$log" | cut -c1-220; }
run lat_probe.py "$tag";                    tail -1 "$log"
run conc_probe.py 2 0 1.5;                  tail -1 "$log"
run conc_probe.py 4 0 1.5;                  tail -1 "$log"
run think_suite.py unit 25 "$tag" keyfact;  tail -2 "$log"
echo "at end: $("$HERE/gpumem.sh" 2>/dev/null | tail -1)"
