#!/usr/bin/env sh
# Keep the workbench and long commands running when the SSH connection drops, and get back to them after reconnecting.
# Uses a tmux session "gtwb" (else GNU screen; else setsid + nohup with the output in the run folder).
#
#   sh commands/70_session.sh workbench                 start the workbench in the session (window "workbench")
#   sh commands/70_session.sh run 21_full_trifocal_remote.sh [args]   any commands/ script in its own window
#   sh commands/70_session.sh attach                    look at the session (tmux: Ctrl-b d detaches again,
#                                                       Ctrl-b w lists windows; screen: Ctrl-a d / Ctrl-a ")
#   sh commands/70_session.sh list                      what runs in the session
#   sh commands/70_session.sh stop [-y]                 end the session and everything in it
#
# After a disconnect: ssh in again (with the same -L port forward for the browser), the browser page reconnects by
# itself; `sh commands/70_session.sh attach` shows the live output. Runs started in Run Control are independent of
# SSH anyway (own process session); only the workbench and terminal commands need this.
WS="$(cd "$(dirname "$0")/.." && pwd)"
cd "$WS" || exit 1
NAME="${GTWB_SESSION:-gtwb}"
if [ -f "$WS/commands/env.local.sh" ]; then . "$WS/commands/env.local.sh"; fi

tool() {
  if [ -n "${GTWB_SESSION_TOOL:-}" ]; then echo "$GTWB_SESSION_TOOL"; return; fi
  if command -v tmux >/dev/null 2>&1; then echo tmux
  elif command -v screen >/dev/null 2>&1; then echo screen
  else echo nohup
  fi
}
T="$(tool)"

has_session() {
  case "$T" in
    tmux) tmux has-session -t "$NAME" 2>/dev/null ;;
    screen) screen -ls 2>/dev/null | grep -q "[.]$NAME[[:space:]]" ;;
    *) [ -f "$WS/artifacts/command_runs/_detached/$NAME.pids" ] ;;
  esac
}

# start_window <window name> <command line (already quoted)>
start_window() {
  _w="$1"
  _cmd="$2"
  _d="$WS/artifacts/command_runs/_detached"
  mkdir -p "$_d"
  # the window runs a small script (no nested quoting); the shell stays open after the command ends, so its last
  # output can still be read after reconnecting
  _f="$_d/${NAME}_${_w}.sh"
  {
    echo "cd $(q "$WS")"
    echo "$_cmd"
    echo '_rc=$?'
    echo "echo; echo \"[$_w finished: exit \$_rc] - press Enter to close this window\"; read _x"
  } > "$_f"
  case "$T" in
    tmux)
      if has_session; then tmux new-window -d -t "$NAME" -n "$_w" "sh $(q "$_f")"
      else tmux new-session -d -s "$NAME" -n "$_w" "sh $(q "$_f")"; fi
      echo "started '$_w' in tmux session '$NAME'. Look at it: sh commands/70_session.sh attach  (Ctrl-b d detaches)" ;;
    screen)
      if has_session; then screen -S "$NAME" -X screen -t "$_w" sh "$_f"
      else screen -dmS "$NAME" -t "$_w" sh "$_f"; fi
      echo "started '$_w' in screen session '$NAME'. Look at it: sh commands/70_session.sh attach  (Ctrl-a d detaches)" ;;
    *)
      _out="$_d/${NAME}_${_w}.out"
      setsid nohup sh -c "$_cmd" > "$_out" 2>&1 < /dev/null &
      echo "$! $_w" >> "$_d/$NAME.pids"
      echo "no tmux / screen here: started '$_w' detached (setsid + nohup); its output: $_out"
      echo "follow it: tail -f $_out   (and the run folder: artifacts/command_runs/latest/log.txt)" ;;
  esac
}

q() { printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"; }

cmd="${1:-help}"
[ $# -gt 0 ] && shift
case "$cmd" in
  workbench)
    if has_session && [ "$T" = tmux ] && tmux list-windows -t "$NAME" -F '#W' 2>/dev/null | grep -qx workbench; then
      echo "the workbench already runs in session '$NAME' (sh commands/70_session.sh attach)"
      exit 0
    fi
    line="sh commands/60_workbench.sh"
    for a in "$@"; do line="$line $(q "$a")"; done
    start_window workbench "$line"
    echo "browser: the URL printed in the window (attach), usually http://localhost:${WORKBENCH_PORT:-8765}/ through your ssh -L forward" ;;
  run)
    [ $# -ge 1 ] || { echo "usage: sh commands/70_session.sh run <script in commands/> [args]" >&2; exit 2; }
    s="$1"
    shift
    s="${s#commands/}"
    case "$s" in */*|"") echo "only scripts in commands/ (got $s)" >&2; exit 2 ;; esac
    [ -f "$WS/commands/$s" ] || { echo "no commands/$s" >&2; exit 2; }
    line="sh commands/$(q "$s")"
    for a in "$@"; do line="$line $(q "$a")"; done
    start_window "${s%.sh}" "$line" ;;
  attach)
    case "$T" in
      tmux) has_session || { echo "no session '$NAME' (start one: sh commands/70_session.sh workbench)"; exit 1; }
            exec tmux attach -t "$NAME" ;;
      screen) has_session || { echo "no session '$NAME'"; exit 1; }
              exec screen -r "$NAME" ;;
      *) f="$(ls -t "$WS"/artifacts/command_runs/_detached/"${NAME}"_*.out 2>/dev/null | head -1)"
         [ -n "$f" ] || { echo "nothing detached yet"; exit 1; }
         echo "following $f (Ctrl-C stops following, not the command)"
         exec tail -f "$f" ;;
    esac ;;
  list|ls)
    case "$T" in
      tmux) has_session && tmux list-windows -t "$NAME" -F '#I #W  (#{pane_current_command}, active: #{window_active})' \
              || echo "no session '$NAME'" ;;
      screen) screen -ls | grep "[.]$NAME" || echo "no session '$NAME'" ;;
      *) f="$WS/artifacts/command_runs/_detached/$NAME.pids"
         if [ -f "$f" ]; then while read -r pid w; do
             if kill -0 "$pid" 2>/dev/null; then echo "$w (pid $pid) running"; else echo "$w (pid $pid) ended"; fi
           done < "$f"; else echo "nothing detached"; fi ;;
    esac ;;
  stop)
    has_session || { echo "no session '$NAME'"; exit 0; }
    if [ "${1:-}" != "-y" ] && [ -t 0 ]; then
      printf "end session '%s' and everything running in it? [y/N] " "$NAME"
      read -r a
      case "$a" in y|Y|yes) ;; *) echo "nothing stopped"; exit 0 ;; esac
    fi
    case "$T" in
      tmux) tmux kill-session -t "$NAME" ;;
      screen) screen -S "$NAME" -X quit ;;
      *) while read -r pid w; do kill -s INT -- "-$pid" 2>/dev/null || kill "$pid" 2>/dev/null; echo "stopped $w"; done \
           < "$WS/artifacts/command_runs/_detached/$NAME.pids"
         rm -f "$WS/artifacts/command_runs/_detached/$NAME.pids" ;;
    esac
    echo "session '$NAME' ended" ;;
  help|-h|--help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//' ;;
  *) echo "unknown: $cmd (workbench | run <script> | attach | list | stop); sh commands/70_session.sh help" >&2; exit 2 ;;
esac
