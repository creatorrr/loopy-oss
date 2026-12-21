#!/usr/bin/env bash
set -euo pipefail
LOOPY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$HOME/.local/bin"
if [[ -e "$HOME/.local/bin/loopy" && ! -L "$HOME/.local/bin/loopy" ]]; then
  echo 'Existing ~/.local/bin/loopy is not a symlink; left untouched.' >&2
  exit 1
fi
ln -sfn "$LOOPY_ROOT/scripts/loopy" "$HOME/.local/bin/loopy"
echo 'Installed ~/.local/bin/loopy. Ensure ~/.local/bin is on PATH.'
