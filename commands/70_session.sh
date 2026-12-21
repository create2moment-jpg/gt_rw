#!/usr/bin/env sh
# See, follow and stop the commands that run detached (they keep running when the SSH connection drops).
#
# You do not need this to start anything: long commands (the workbench, captures, validations, ...) started from an
# SSH terminal detach by themselves and the terminal follows their output (commands/_common.sh, GTWB_DETACH). Nothing
# is needed on the host: no tmux, screen, nohup or setsid (tools/session/gtsession.py, stdlib python).
#
#   sh commands/70_session.sh                       list what runs detached (and what ended, with the exit code)
#   sh commands/70_session.sh attach [name]         follow its output again (default: the newest running one);
#                                                   Ctrl-C stops watching and asks whether to stop it as well
#   sh commands/70_session.sh stop <name>|all [-y]  stop it (Ctrl-C to its processes, then TERM, then KILL)
#   sh commands/70_session.sh restart [name]        stop and start again with the same arguments (default: workbench)
#   sh commands/70_session.sh workbench [args]      start the workbench detached and return (no following)
#   sh commands/70_session.sh run <script> [args]   any commands/ script detached, and return
#
# After a disconnect: ssh in again (with the same -L port forward for the browser); the browser page reconnects by
# itself. `sh commands/70_session.sh attach` shows the live output. Output files: artifacts/command_runs/_detached/.
WS="$(cd "$(dirname "$0")/.." && pwd)"
cd "$WS" || exit 1
if [ -f "$WS/commands/env.local.sh" ]; then . "$WS/commands/env.local.sh"; fi

if [ -x "$WS/.venv/bin/python" ]; then PY="$WS/.venv/bin/python"
else PY="$(command -v python3 || command -v python || true)"; fi
[ -n "$PY" ] || { echo "70_session.sh: no python found (the workspace .venv or python3)" >&2; exit 2; }
gs() { "$PY" -I -B "$WS/tools/session/gtsession.py" "$@"; }

legacy_note() {   # a session of the old tmux based version of this script
  if command -v tmux >/dev/null 2>&1 && tmux has-session -t "${GTWB_SESSION:-gtwb}" 2>/dev/null; then
    echo "(an older tmux session '${GTWB_SESSION:-gtwb}' exists: tmux attach -t ${GTWB_SESSION:-gtwb})"
  fi
}

# start_detached <name> <script in commands/> [args]: start it and return (the terminal is free again)
start_detached() {
  _n="$1"
  _s="$2"
  shift 2
  _c=""
  if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then _c=1; fi
  GTWB_COLOR="$_c" gs start "$_n" --cwd "$WS" -- sh "$WS/commands/$_s" "$@" || return $?
  echo "follow it: sh commands/70_session.sh attach $_n    stop it: sh commands/70_session.sh stop $_n"
}

cmd="${1:-list}"
[ $# -gt 0 ] && shift
case "$cmd" in
  list|ls)
    gs list
    legacy_note ;;
  attach|follow)
    gs follow "$@" ;;
  stop)
    _n="${1:-}"
    [ -n "$_n" ] || { echo "usage: sh commands/70_session.sh stop <name>|all [-y]  (names: sh commands/70_session.sh)" >&2; exit 2; }
    if [ "${2:-}" != "-y" ] && [ -t 0 ]; then
      if [ "$_n" = all ]; then _what="everything running detached"; else _what="'$_n'"; fi
      printf "stop %s? [y/N] " "$_what"
      read -r _a
      case "$_a" in y|Y|yes) ;; *) echo "nothing stopped"; exit 0 ;; esac
    fi
    # STOP_GRACE_S (env.local.sh, as 95_processes.sh): seconds after Ctrl-C and after TERM before the next signal
    if [ "$_n" = all ]; then gs stop --all --timeout "${STOP_GRACE_S:-20}"; else gs stop "$_n" --timeout "${STOP_GRACE_S:-20}"; fi ;;
  restart)
    gs restart "${1:-workbench}" ;;
  workbench)
    if gs status workbench >/dev/null 2>&1; then
      echo "the workbench already runs detached (sh commands/70_session.sh attach workbench)"
      exit 0
    fi
    start_detached workbench 60_workbench.sh "$@" ;;
  run)
    [ $# -ge 1 ] || { echo "usage: sh commands/70_session.sh run <script in commands/> [args]" >&2; exit 2; }
    s="${1#commands/}"
    shift
    case "$s" in */*|""|_*|70_session.sh) echo "only scripts in commands/ (got $s)" >&2; exit 2 ;; esac
    [ -f "$WS/commands/$s" ] || { echo "no commands/$s" >&2; exit 2; }
    if [ "$s" = 60_workbench.sh ]; then exec sh "$0" workbench "$@"; fi
    start_detached "${s%.sh}_$(date +%m%d_%H%M%S)" "$s" "$@" ;;
  help|-h|--help) sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//' ;;
  *) echo "unknown: $cmd (list | attach | stop | restart | workbench | run); sh commands/70_session.sh help" >&2; exit 2 ;;
esac
