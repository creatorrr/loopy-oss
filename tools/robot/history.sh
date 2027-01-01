#!/usr/bin/env bash
# What was said and seen on other days, on the Mac: history.sh search "the walrus hat", build, close, forget, status or setup, as loopy history --help tells. For a tree that isn't installed.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
root="$(cd -- "$here/../.." && pwd -P)"
if [[ $(uname -s) != Darwin ]]; then
    cd "$root"
    exec mac bash tools/robot/history.sh "$@"
fi
umask 077
export PATH="$HOME/.local/bin:$PATH"  # uv, for setup
PYTHONPATH="$root/src" PYTHONDONTWRITEBYTECODE=1 exec "$HOME/.local/share/loopy/simulator-venv/bin/python" -m loopy.history "$@"
