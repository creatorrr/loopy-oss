#!/usr/bin/env bash
# Start Play from this tree on the Mac, apart from the installed one. What it can do is written at the top of preflight.py.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
root="$(cd -- "$here/../.." && pwd -P)"
if [[ $(uname -s) != Darwin ]]; then
    # In the Linux machine: copy the tree, take this side of the project's lock, and go on on the Mac.
    copies="${LOOPY_COPIES:-$HOME/.local/share/loopy/rehearsals/copies}"
    main="$(dirname "$(git -C "$root" rev-parse --path-format=absolute --git-common-dir)")"
    case " $* " in
        *" --status "* | *" --end "*) copy="$copies/latest" ;;
        *)
            copy="$("$main/.venv/bin/python" -P "$here/preflight.py" _copy "$copies")"
            (cd "$copy/coordinator" && node node_modules/typescript/bin/tsc -p tsconfig.json)
            ln -sfn "$(basename "$copy")" "$copies/latest"
            if [[ " $* " == *" --yes-the-robot-is-clear "* ]]; then
                # A lock taken on the Mac is not seen in here, and the other way round. The app takes the one on the Mac.
                exec 9<>"$main/.reachy-app.lock"
                flock -n 9 || { echo "Something in the Linux machine holds the robot's lock" >&2; exit 2; }
            fi
            ;;
    esac
    cd -P "$copy"
    exec mac bash tools/robot/launch.sh "$@"
fi
# As scripts/loopy sets it up.
base="$HOME/.local/share/loopy"
sim="$base/simulator-venv"
gst="$sim/lib/python3.12/site-packages/gstreamer_python/lib"
export PY="$sim/bin/python" REACHY_FACE_PYTHON="$base/simulator-face-venv/bin/python"
export LOOPY_GESTURE_PYTHON="$base/gesture-venv/bin/python"
export PYTHONPATH="$root/src:$root:$root/research/body-gym:$gst/python3.12/site-packages"
export GI_TYPELIB_PATH="$gst/girepository-1.0" HF_HUB_OFFLINE=1
export LOOPY_PYTHON="$PY"
if [[ "$root" == "$HOME"/OrbStack/dev/* ]]; then export LOOPY_WAKE_GUEST=dev; fi
umask 077
cd "$root"
exec "$PY" -u "$here/preflight.py" "$@"
