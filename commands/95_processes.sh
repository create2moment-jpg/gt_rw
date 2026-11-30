#!/usr/bin/env sh
# List and stop the processes started by the commands/ scripts (captures, validator, workbench, their worker
# processes, and heartbeats left over from an interrupted run). Linux (ps from procps); only your own processes.
#
#   sh commands/95_processes.sh                     list, grouped per run (one group = one started command)
#   sh commands/95_processes.sh stop 12345          stop the group 12345 (a pid works too: its whole group)
#   sh commands/95_processes.sh stop 12345 23456    several groups
#   sh commands/95_processes.sh stop --only 12345   just that one process, not its group
#   sh commands/95_processes.sh stop stale          every group marked STALE (leftovers, no real work running)
#   sh commands/95_processes.sh stop all [-y]       every listed group (asks first unless -y)
#
# Stopping is gentle first: Ctrl-C (SIGINT, so the validator still writes its report), after STOP_GRACE_S
# seconds (default 20) SIGTERM, 3 s later SIGKILL. The run folder of a stopped run gets .done and exit_code.
. "$(dirname "$0")/_common.sh"
RUNS="${COMMAND_RUNS_ROOT:-$WS/artifacts/command_runs}"
GRACE="${STOP_GRACE_S:-20}"
ME_PGID="$(COLUMNS=8192 LINES=1000 ps -o pgid= -p $$ 2>/dev/null | tr -d ' ')"
PARENT_PGID="$(COLUMNS=8192 LINES=1000 ps -o pgid= -p "$PPID" 2>/dev/null | tr -d ' ')"
TMPD="$(mktemp -d)"
trap 'rm -rf "$TMPD"' EXIT

# pid pgid ppid etime rss_kb args  (own processes; this script's group and the calling shell's group left out)
snapshot() {
  # wide fixed width: no truncated command lines, no "screen size is bogus" warnings without a terminal
  COLUMNS=8192 LINES=1000 ps -ww -u "$(id -u)" -o pid=,pgid=,ppid=,etime=,rss=,args= 2>/dev/null \
    | awk -v me="$ME_PGID" -v par="${PARENT_PGID:-x}" '$2!=me && $2!=par'
}

# group ids that contain at least one process of this workspace
groups_of() {
  awk -v ws="$WS" '
    { a=$0; sub(/^ *([^ ]+ +){5}/, "", a) }
    (ws != "" && index(a, ws)) || a ~ /commands\/[0-9][0-9]_[A-Za-z0-9_]*\.sh/ \
      || a ~ /run_capture|gtdebug_capture|run_backend\.py|gpuval|run_validation\.sh|fix_gt_classes/ { print $2 }' \
    "$1" | sort -un
}

# run folder of a group: logged() writes "<script pid> <group id>" to <run folder>/pid
run_dir_of() {
  for _p in "$RUNS"/*/pid; do
    [ -f "$_p" ] || continue
    if [ "$(awk '{print $2}' "$_p")" = "$1" ]; then dirname "$_p"; return 0; fi
  done
  return 0
}

gpu_table() {
  : > "$TMPD/gpu"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
      | tr -d ' ' | tr ',' ' ' > "$TMPD/gpu" || true
  fi
}

# STALE = the group's leader is gone and nothing but shells/sleep is left (e.g. a heartbeat of an old wrapper)
is_stale() {
  awk -v g="$1" '
    $2==g { a=$0; sub(/^ *([^ ]+ +){5}/, "", a); split(a, w, " ")
            if ($1==g) leader=1
            if (w[1] !~ /(^|\/)(sh|dash|bash|sleep|tee|cat|date|wc|tr)$/) work=1 }
    END { exit (leader || work) ? 1 : 0 }' "$TMPD/snap"
}

list() {
  snapshot > "$TMPD/snap"
  groups_of "$TMPD/snap" > "$TMPD/groups"
  gpu_table
  if [ ! -s "$TMPD/groups" ]; then
    echo "no processes of this workspace are running"
    return 0
  fi
  while read -r G; do
    _rd="$(run_dir_of "$G")"
    _st=""
    if is_stale "$G"; then _st="  STALE (leftover, no work running; safe to stop)"; fi
    echo
    echo "group $G${_rd:+  run folder ${_rd#"$WS"/}}$_st"
    printf '  %-8s %-8s %-11s %8s %8s  %-10s %s\n' pid ppid elapsed "RAM MB" "GPU MB" what command
    awk -v g="$G" -v gpuf="$TMPD/gpu" '
      FILENAME==gpuf { gpu[$1]=$2; next }
      $2==g {
        a=$0; sub(/^ *([^ ]+ +){5}/, "", a)
        what="other"
        if (a ~ /run_capture|gtdebug_capture/) what="capture"
        else if (a ~ /gpuval|run_validation/) what="validator"
        else if (a ~ /run_backend\.py/) what="workbench"
        else if (a ~ /multiprocessing|spawn_main|forkserver/) what="worker"
        else if (a ~ /^(\/[^ ]*\/)?sleep /) what="sleep"
        else if (a ~ /commands\/[0-9][0-9]_/) what="script"
        if (length(a) > 110) a=substr(a, 1, 107) "..."
        printf "  %-8s %-8s %-11s %8.0f %8s  %-10s %s\n", $1, $3, $4, $5/1024, ($1 in gpu ? gpu[$1] : "-"), what, a
      }' "$TMPD/gpu" "$TMPD/snap"
  done < "$TMPD/groups"
  echo
  echo "stop one:  sh commands/95_processes.sh stop <group>     leftovers:  sh commands/95_processes.sh stop stale"
}

alive_in_group() { snapshot | awk -v g="$1" '$2==g' | wc -l | tr -d ' '; }

mark_run_stopped() {
  _rd="$(run_dir_of "$1")"
  [ -n "$_rd" ] || return 0
  touch "$_rd/.done"
  [ -f "$_rd/exit_code" ] || echo 143 > "$_rd/exit_code"
  printf '%s stopped by commands/95_processes.sh\n' "$(date +%H:%M:%S)" >> "$_rd/log.txt"
}

stop_group() {
  G="$1"
  if [ "$G" = "$ME_PGID" ] || [ "$G" = "${PARENT_PGID:-x}" ]; then
    echo "group $G is this shell's own group - not stopping it" >&2
    return 0
  fi
  if [ "$(alive_in_group "$G")" = "0" ]; then echo "group $G: nothing running"; mark_run_stopped "$G"; return 0; fi
  echo "group $G: Ctrl-C (SIGINT) ..."
  kill -s INT -- "-$G" 2>/dev/null || true
  _t=0
  while [ "$(alive_in_group "$G")" != "0" ] && [ "$_t" -lt "$GRACE" ]; do sleep 1; _t=$((_t + 1)); done
  if [ "$(alive_in_group "$G")" != "0" ]; then
    echo "group $G: still running after ${GRACE}s -> SIGTERM"
    kill -s TERM -- "-$G" 2>/dev/null || true
    sleep 3
  fi
  if [ "$(alive_in_group "$G")" != "0" ]; then
    echo "group $G: still running -> SIGKILL"
    kill -s KILL -- "-$G" 2>/dev/null || true
    sleep 1
  fi
  mark_run_stopped "$G"
  echo "group $G: stopped ($(alive_in_group "$G") process(es) left)"
}

stop_pid() {
  _p="$1"
  kill -s INT "$_p" 2>/dev/null || { echo "pid $_p: not running"; return 0; }
  _t=0
  while kill -0 "$_p" 2>/dev/null && [ "$_t" -lt "$GRACE" ]; do sleep 1; _t=$((_t + 1)); done
  if kill -0 "$_p" 2>/dev/null; then kill -s TERM "$_p" 2>/dev/null || true; sleep 3; fi
  if kill -0 "$_p" 2>/dev/null; then kill -s KILL "$_p" 2>/dev/null || true; fi
  echo "pid $_p: stopped"
}

# a pid or group id -> its group id (only groups of this workspace)
resolve_group() {
  _g="$(snapshot | awk -v x="$1" '$1==x {print $2; exit}')"
  [ -n "$_g" ] || _g="$1"
  if grep -qx "$_g" "$TMPD/groups"; then echo "$_g"; else echo ""; fi
}

cmd="${1:-list}"
[ $# -gt 0 ] && shift
case "$cmd" in
  list|ls) list ;;
  stop|kill)
    [ $# -ge 1 ] || { echo "usage: sh commands/95_processes.sh stop <group|pid>... | --only <pid> | stale | all [-y]" >&2; exit 2; }
    snapshot > "$TMPD/snap"
    groups_of "$TMPD/snap" > "$TMPD/groups"
    case "$1" in
      --only)
        shift
        for p in "$@"; do
          if [ -n "$(resolve_group "$p")" ]; then stop_pid "$p"; else echo "pid $p: not a process of this workspace - skipped"; fi
        done ;;
      stale)
        _n=0
        while read -r G; do
          if is_stale "$G"; then stop_group "$G"; _n=$((_n + 1)); fi
        done < "$TMPD/groups"
        echo "$_n stale group(s) stopped" ;;
      all)
        _n="$(wc -l < "$TMPD/groups" | tr -d ' ')"
        [ "$_n" != "0" ] || { echo "nothing to stop"; exit 0; }
        if [ "${2:-}" != "-y" ] && [ -t 0 ]; then
          printf 'stop %s group(s): %s ? [y/N] ' "$_n" "$(tr '\n' ' ' < "$TMPD/groups")"
          read -r _a
          case "$_a" in y|Y|yes) ;; *) echo "nothing stopped"; exit 0 ;; esac
        fi
        while read -r G; do stop_group "$G"; done < "$TMPD/groups" ;;
      *)
        for x in "$@"; do
          G="$(resolve_group "$x")"
          if [ -n "$G" ]; then stop_group "$G"; else echo "$x: not a process/group of this workspace - skipped (see the list)"; fi
        done ;;
    esac ;;
  -h|--help|help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//' ;;
  *) echo "unknown command '$cmd' (list | stop ...); see: sh commands/95_processes.sh help" >&2; exit 2 ;;
esac
