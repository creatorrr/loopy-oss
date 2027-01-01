#!/usr/bin/env bash
# Start Play from this tree on the Mac, apart from the installed one. What it can do is written at the top of preflight.py.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
root="$(cd -- "$here/../.." && pwd -P)"
if [[ $(uname -s) != Darwin ]]; then
    # In the Linux machine: copy the tree, take this side of the robot's two locks, and go on on the Mac.
    copies="${LOOPY_COPIES:-$HOME/.local/share/loopy/rehearsals/copies}"
    main="$(dirname "$(git -C "$root" rev-parse --path-format=absolute --git-common-dir)")"
    case " $* " in
        *" --status "* | *" --end "* | *" --wake "*) copy="$copies/latest" ;;
        *)
            copy="$("$main/.venv/bin/python" -P "$here/preflight.py" _copy "$copies")"
            (cd "$copy/coordinator" && node node_modules/typescript/bin/tsc -p tsconfig.json)
            ln -sfn "$(basename "$copy")" "$copies/latest"
            if [[ " $* " == *" --yes-the-robot-is-clear "* ]]; then
                # A lock taken on the Mac is not seen in here, and the other way round. The app takes the ones on the Mac,
                # and so does every tool that somebody starts in here (robot_owner in devices.py).
                # The project's comes first, then the robot's own, at which the checkouts of other repositories look too.
                shared="$(PYTHONPATH="$root/src" "$main/.venv/bin/python" -P "$here/preflight.py" _lock)"
                exec 9<>"$main/.reachy-app.lock" 8<>"$shared"
                flock -n 9 && flock -n 8 || { echo "Something in the Linux machine holds the robot's lock" >&2; exit 2; }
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
# Her notebook runs in node, and the path here may be shorter than the one of your Terminal. So look where Nix and others put it, and then ask your own shell.
if ! command -v node >/dev/null; then
    for bin in "$HOME/.nix-profile/bin" "/etc/profiles/per-user/${USER:-$(id -un)}/bin" /opt/homebrew/bin /usr/local/bin /opt/local/bin "$HOME/.local/bin" "$HOME/.local/share/mise/shims" "$HOME/.volta/bin" "$HOME/.asdf/shims"; do
        if [[ -x "$bin/node" ]]; then export PATH="$PATH:$bin"; break; fi
    done
fi
if ! command -v node >/dev/null; then
    node="$("${SHELL:-/bin/zsh}" -lc 'command -v node' </dev/null 2>/dev/null | tail -n 1)" || node=""
    if [[ "$node" == /* && -x "$node" ]]; then export PATH="$PATH:$(dirname -- "$node")"; fi
fi
umask 077
cd "$root"
exec "$PY" -u "$here/preflight.py" "$@"
