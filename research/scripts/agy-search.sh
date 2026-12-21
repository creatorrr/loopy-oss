#!/usr/bin/env bash
# Batched web search through the agy CLI (Gemini Flash), for use when Claude Code's
# session-wide WebSearch budget is spent. Results are LEADS, not citations: Gemini
# sometimes returns dead or mismatched URLs, so open every URL before citing it.
#
# Usage:  research/scripts/agy-search.sh "query one" "query two" ...   (up to 8 per call)
#         research/scripts/agy-search.sh -f queries.txt                (one query per line)
# Env:    AGY_MODEL (default gemini-3.8-flash-medium), AGY_TIMEOUT seconds (default 240)
# Output: printed to stdout and cached under research/personality/_salvage/agy/
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CACHE="$ROOT/research/personality/_salvage/agy"; mkdir -p "$CACHE"
if [[ "${1:-}" == "-f" ]]; then mapfile -t QUERIES < <(grep -v '^\s*$' "$2"); else QUERIES=("$@"); fi
(( ${#QUERIES[@]} >= 1 )) || { echo "no queries given" >&2; exit 2; }
(( ${#QUERIES[@]} <= 8 )) || { echo "max 8 queries per call; split the batch" >&2; exit 2; }
PROMPT="You are a web search assistant. Use your web search tool for EACH numbered query below; do not answer from memory and do not read or write any files.
For each query give up to 6 results, one per line, in exactly this form:
- <title> | <URL> | <year or n.d.> | <one sentence taken from the search snippet>
Hard rules: copy each URL verbatim from the search tool's results. Never construct, guess, shorten, or repair a URL. If you are not certain a URL came from the tool, leave it out. Prefer primary sources (papers, DOIs, PMC, arXiv, the practitioner's own site, official pages, interviews, talks) over aggregators. If a query finds nothing reliable, write: - NO RESULT.
Start each block with a line '### Q<n>: <the query>'.
"
i=0; for q in "${QUERIES[@]}"; do i=$((i+1)); PROMPT+=$'\n'"$i. $q"; done
SCRATCH="$(mktemp -d /tmp/agy-search.XXXXXX)"; OUT="$CACHE/$(date +%Y%m%dT%H%M%S)-$$.md"
{ echo "<!-- agy search batch, model ${AGY_MODEL:-gemini-3.8-flash-medium}, $(date -Is). LEADS ONLY: verify URLs before citing. -->"
  cd "$SCRATCH" && timeout "${AGY_TIMEOUT:-240}" agy --model "${AGY_MODEL:-gemini-3.8-flash-medium}" \
      --print-timeout "${AGY_TIMEOUT:-240}s" -p="$PROMPT" </dev/null 2>&1 || echo "[agy-search] agy exited with status $? (timeout or error)"
} > "$OUT.raw"
# Gemini returns opaque Google grounding redirects. Resolve each to its real URL so
# results are readable and checkable. Unresolvable links are kept and flagged.
python3 - "$OUT.raw" "$OUT" <<'PY'
import re, sys, subprocess
from concurrent.futures import ThreadPoolExecutor
raw = open(sys.argv[1]).read()
links = sorted(set(re.findall(r"https://vertexaisearch\.cloud\.google\.com/grounding-api-redirect/[A-Za-z0-9_\-=]+", raw)))
def resolve(u):
    try:
        r = subprocess.run(["curl", "-s", "-o", "/dev/null", "-m", "20", "-A", "Mozilla/5.0",
                            "-w", "%{redirect_url}", u], capture_output=True, text=True, timeout=30)
        return u, (r.stdout.strip() or None)
    except Exception:
        return u, None
with ThreadPoolExecutor(8) as ex:
    for u, final in ex.map(resolve, links):
        raw = raw.replace(u, final if final else u + " (UNRESOLVED redirect)")
open(sys.argv[2], "w").write(raw)
PY
rm -f "$OUT.raw"; cat "$OUT"
rmdir "$SCRATCH" 2>/dev/null || true
