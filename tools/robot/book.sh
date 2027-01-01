#!/usr/bin/env bash
# Loopy's memory on the Mac, while she sleeps: book.sh morning, show, reads, night, strike, erase, looked, dreams or seed, as python -m loopy.book --help tells.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
root="$(cd -- "$here/../.." && pwd -P)"
if [[ $(uname -s) != Darwin ]]; then
    cd "$root"
    exec mac bash tools/robot/book.sh "$@"
fi
umask 077
cd "$root"
PYTHONPATH="$root/src" PYTHONDONTWRITEBYTECODE=1 exec "$HOME/.local/share/loopy/simulator-venv/bin/python" -m loopy.book "$@"
