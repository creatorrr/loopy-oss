#!/usr/bin/env bash
# Replay every analysed Live connection under each variant; variants run in parallel,
# connections within a variant run one after another. Skips finished replays.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
py="${PY:-$HOME/loopy-data/analysis/mishearing-2026-09-27/venv/bin/python}"
out="$HOME/loopy-data/analysis/mishearing-2026-09-27/replay"
conns=(
  "20260927T080742Z-e00-baseline 01-live"
  "20260927T082525Z-e00-baseline-2 01-live"
  "20260927T083301Z-er-shadow 01-live"
  "20260927T090653Z-objects-800ms 01-live"
  "20260927T092004Z-er-gate-fixed 01-live"
  "20260927T093720Z-er-on 01-live"
  "20260927T120157Z-retest-fixes 01-live"
  "20260927T120157Z-retest-fixes 03-live"
  "20260927T123925Z-er-audio-direction 01-live"
)
run_variant() {
  local v="$1"
  for c in "${conns[@]}"; do
    set -- $c
    local f="$out/$v/${1:0:16}-$2.jsonl"
    if [ -s "$f" ] && grep -q "done" "$out/logs/$v-${1:0:16}-$2.log" 2>/dev/null; then continue; fi
    "$py" "$here/live_replay.py" "$1" "$2" "$v" > "$out/logs/$v-${1:0:16}-$2.log" 2>&1
  done
}
mkdir -p "$out/logs"
for v in "$@"; do run_variant "$v" & done
wait
