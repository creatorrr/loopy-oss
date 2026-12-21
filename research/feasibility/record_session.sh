#!/usr/bin/env bash
# One attended Loopy session with every stream recorded (record-everything policy, 2026-09-27).
#
#   research/feasibility/record_session.sh LABEL [--no-laptop-mic] [--mic SOURCE] -- <loopy_app args>
#
# Starts, in order: read-only robot/app pollers, the host-clocked laptop microphone, then the
# unchanged app under `e00 app-trace` (timestamp hooks + session recorder). Everything lands in
# ~/loopy-data/sessions/<UTC stamp>-LABEL/ (never in git). Stop the app with SIGINT or SIGTERM to
# the pid in app.pid (or Ctrl-C when run in a terminal); the helpers are stopped after it exits.
set -u
# The whole body is one function, parsed before anything runs: editing this file while a session
# is recording can no longer break the running launcher (bash otherwise reads scripts incrementally).
main() {
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
# A git worktree has no virtualenvs of its own: fall back to the main checkout's.
MAIN="$(dirname "$(git -C "$REPO" rev-parse --path-format=absolute --git-common-dir)")"
PY="${PY:-$( [ -x "$REPO/.venv/bin/python" ] && echo "$REPO/.venv/bin/python" || echo "$MAIN/.venv/bin/python")}"
if [ -z "${REACHY_FACE_PYTHON:-}" ] && [ ! -x "$REPO/.venv-face/bin/python" ] && [ -x "$MAIN/.venv-face/bin/python" ]; then
  export REACHY_FACE_PYTHON="$MAIN/.venv-face/bin/python"  # without it face tracking silently turns off
fi
# Match loopy_app's default; an environment-only poller override could record
# a different robot because the application does not read LOOPY_HOST.
HOST=reachy-mini.local
label="${1:?usage: record_session.sh LABEL [--no-laptop-mic] [--mic SOURCE] -- <loopy_app args>}"; shift
mic=RDPSource
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
  case "$1" in
    --no-laptop-mic) mic="" ;;
    --mic) shift; mic="$1" ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
[ "${1:-}" = "--" ] && shift

# Mirror the application's effective endpoints without consuming or rewriting
# its arguments. In particular, an explicit socket overrides XDG_RUNTIME_DIR.
app_args=("$@")
poller_socket=()
app_mode=network
for ((i = 0; i < ${#app_args[@]}; i++)); do
  arg="${app_args[i]}"
  case "$arg" in
    --host|--socket|--mode)
      if ((i + 1 >= ${#app_args[@]})); then
        echo "missing value for $arg" >&2
        return 2
      fi
      ((i += 1))
      value="${app_args[i]}"
      case "$arg" in
        --host) HOST="$value" ;;
        --socket) poller_socket=(--socket "$value") ;;
        --mode) app_mode="$value" ;;
      esac
      ;;
    --host=*) HOST="${arg#--host=}" ;;
    --socket=*) poller_socket=(--socket "${arg#--socket=}") ;;
    --mode=*) app_mode="${arg#--mode=}" ;;
  esac
done
case "$app_mode" in local|simulator) HOST=127.0.0.1 ;; esac

SESSION="${LOOPY_SESSION_ROOT:-$HOME/loopy-data/sessions}/$(date -u +%Y%m%dT%H%M%SZ)-$label"
mkdir -p "$SESSION"
echo "$SESSION"
{
  echo "{\"label\": \"$label\", \"started_utc\": \"$(date -u +%FT%TZ)\", \"host\": \"$HOST\","
  echo " \"repo\": \"$REPO\", \"commit\": \"$(git -C "$REPO" rev-parse HEAD)\","
  echo " \"dirty\": $([ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ] && echo true || echo false)}"
} > "$SESSION/session.json"

cd "$REPO"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
# 4 Hz by default: at 10 Hz the extra HTTP load sat alongside frequent 1-2 s Wi-Fi stalls (2026-09-27).
"$PY" src/loopy/recording/session_pollers.py "$SESSION" --host "$HOST" \
  --state-hz "${LOOPY_STATE_HZ:-4}" "${poller_socket[@]}" \
  > "$SESSION/pollers.log" 2>&1 &
POLLERS=$!
MIC=""
if [ -n "$mic" ]; then
  "$PY" -u research/feasibility/run.py e00 record "$SESSION/laptop_mic" --source "$mic" --apply \
    > "$SESSION/laptop_mic.log" 2>&1 &
  MIC=$!
fi
stop_helpers() {
  [ -n "$MIC" ] && kill -TERM "$MIC" 2>/dev/null
  kill -TERM "$POLLERS" 2>/dev/null
  wait 2>/dev/null
}
trap stop_helpers EXIT

export GST_PLUGIN_PATH="/opt/gst-plugins-rs/lib/x86_64-linux-gnu${GST_PLUGIN_PATH:+:$GST_PLUGIN_PATH}"
# The app runs in the foreground (so SIGINT is not ignored) and records its own pid for a clean stop.
sh -c 'echo $$ > "$0/app.pid"; exec "$@"' "$SESSION" \
  "$PY" -u research/feasibility/run.py e00 app-trace --runs-root "$SESSION/traces" --session-dir "$SESSION" --session-label "$label" \
  -- "$@" 2>&1 | tee "$SESSION/app.log"
code=${PIPESTATUS[0]}
echo "{\"app_exit\": $code, \"ended_utc\": \"$(date -u +%FT%TZ)\"}" > "$SESSION/exit.json"
return "$code"
}
main "$@"
exit $?
