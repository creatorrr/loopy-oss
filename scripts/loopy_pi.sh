#!/usr/bin/env bash
# Attach Pi's regular coding-agent UI. This script never launches the robot app.
set -euo pipefail
LOOPY_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
LOOPY_COORDINATOR_DIR="$LOOPY_REPO_ROOT/coordinator"
if [[ ! -f "$LOOPY_COORDINATOR_DIR/node_modules/@earendil-works/pi-coding-agent/dist/cli.js" || ! -f "$LOOPY_COORDINATOR_DIR/dist/operator/pi-extension.js" ]]; then
  printf '%s\n' 'Build the Loopy Pi extension first: cd coordinator && pnpm install --frozen-lockfile && pnpm build' >&2
  exit 1
fi
if [[ ! -x "${PY:-$LOOPY_REPO_ROOT/.venv/bin/python}" ]]; then
  printf '%s\n' 'Install the project environment first: uv sync' >&2
  exit 1
fi
exec "${PY:-$LOOPY_REPO_ROOT/.venv/bin/python}" "$LOOPY_REPO_ROOT/scripts/loopy_pi.py" "$@"
