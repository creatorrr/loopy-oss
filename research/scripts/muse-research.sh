#!/usr/bin/env bash
# Run the Loopy literature notes through muse (headless), one chain per note:
#   research takeover  ->  independent fact-check in a fresh muse session.
# Sandbox stays ON; only interactive approval is disabled, because the run is headless.
# Usage: research/scripts/muse-research.sh [slug ...]      (default: all notes)
# Env:   MUSE_MODEL (default muse-spark-1.3-contributor), MUSE_JOBS (default 3).
#        Meta's streaming endpoint drops connections when many sessions start at once, so starts are
#        staggered and a job that dies within two minutes is retried with a growing, jittered delay.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
DIR="research/personality/_salvage/muse"; mkdir -p "$DIR/logs"
MODEL="${MUSE_MODEL:-muse-spark-1.3-contributor}"
run_stage() {  # stage slug timeout_seconds
  local stage="$1" slug="$2" limit="$3" log="$DIR/logs/$1-$2.log"
  [[ -f "$DIR/logs/$stage-$slug.done" ]] && { echo "[skip] $stage $slug already done"; return 0; }
  local rc=1 attempt began
  for attempt in 1 2 3 4 5 6 7 8; do
    echo "[start] $stage $slug attempt=$attempt $(date +%H:%M:%S)"; began=$SECONDS
    timeout "$limit" muse exec --model "$MODEL" --workspace . --disable-approval \
        --prompt-file "$DIR/prompts/$stage-$slug.txt" </dev/null >"$log" 2>&1
    rc=$?
    # A job that dies within two minutes never did any work (provider or network blip): wait and retry.
    if [[ $rc -ne 0 && $((SECONDS - began)) -lt 120 ]]; then
      echo "[retry] $stage $slug rc=$rc after $((SECONDS - began))s: $(tail -n1 "$log" | cut -c1-120)"; sleep $((attempt * 60 + RANDOM % 45)); continue
    fi
    break
  done
  echo "[end] $stage $slug rc=$rc $(date +%H:%M:%S)"
  [[ $rc -eq 0 ]] && echo "$rc $(date -Is)" > "$DIR/logs/$stage-$slug.done"
  return $rc
}
chain() {
  local slug="$1"
  sleep $((RANDOM % 40))   # stagger simultaneous starts
  if [[ "$slug" == "blend-craft" ]]; then   # needs the WALL-E anatomy note to exist first
    for _ in $(seq 1 160); do [[ -f "$DIR/logs/research-walle-anatomy.done" ]] && break; sleep 30; done
  fi
  if [[ -f "$DIR/prompts/research-$slug.txt" ]]; then run_stage research "$slug" 5400 || echo "[warn] research $slug did not exit cleanly; verifying what is on disk"; fi
  run_stage verify "$slug" 3600
}
export -f run_stage chain; export DIR MODEL
if [[ $# -gt 0 ]]; then SLUGS=("$@"); else
  SLUGS=(walle-anatomy animal-robots cogsci-humor-perception-ethics dog-cognition-and-body-language craft-story-and-comedy
         llm-voice-persona-engineering cogsci-affect-motivation craft-robot-character-teams hri-robot-personality
         cogsci-traits-and-dynamics snoopy-anatomy blend-craft)
fi
printf '%s\n' "${SLUGS[@]}" | xargs -P "${MUSE_JOBS:-3}" -I{} bash -c 'chain "$@"' _ {}
echo "[all done] $(date +%H:%M:%S)"; ls "$DIR/logs"/*.done 2>/dev/null | wc -l
