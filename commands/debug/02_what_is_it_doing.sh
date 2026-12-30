#!/usr/bin/env sh
# What is the running overnight job (or rehearsal) doing right now: working, busy but silent, or hanging? Only reads; the job goes on.
#
#   sh commands/debug/02_what_is_it_doing.sh
#
# What it runs, in this order (Linux):
#   1. ps: the evaluator, since when it runs, its CPU load over 3 seconds
#   2. nvidia-smi: GPU load and memory
#   3. the evaluator's own log: how old its last line is; prediction files written so far
#   4. a verdict in one line
#   5. the last DEBUG_LINES (40) lines of the evaluator's log
if [ "${1:-}" != "--inner" ]; then
  . "$(dirname "$0")/../_common.sh"
  start_run
  DEBUG_RUNS="$COMMAND_RUNS_ROOT" DEBUG_LINES="${DEBUG_LINES:-40}"
  export DEBUG_RUNS DEBUG_LINES
  HEARTBEAT_S=0
  logged sh "$WS/commands/debug/02_what_is_it_doing.sh" --inner
  exit $?
fi
set -u
title() { printf '\n===== %s\n' "$*"; }
ago() { echo $(( $(date +%s) - $(stat -c %Y "$1") )); }          # seconds since a file was written

title "1. processes"
LIST="$(COLUMNS=8192 LINES=1000 ps -ww -u "$(id -u)" -o pid=,etime=,stat=,args= | grep -E 'python[^ ]* .*[e]valuate[^ ]*\.py .*--output_folder ' | sort -n)"
PID="$(echo "$LIST" | awk 'NR==1 {print $1}')"
RUN="$(ls -td "$DEBUG_RUNS"/*_63_overnight*/ 2>/dev/null | head -n 1)"
if [ -z "$PID" ]; then
  echo "The model evaluation is not running now (no evaluator process)."
  if [ -n "$RUN" ]; then
    echo "End of the newest overnight log, last line $(ago "${RUN}log.txt") s ago: ${RUN}log.txt"
    tail -n 12 "${RUN}log.txt"
    echo "If it failed: sh commands/debug/01_why_did_it_fail.sh (Run Control: Why did it fail?)"
  fi
  exit 0
fi
# CPU seconds of the evaluator and its workers, twice
cpu_ticks() { cat $(echo "$LIST" | awk '{print "/proc/" $1 "/stat"}') 2>/dev/null | sed 's/.*) //' | awk '{t += $12 + $13} END {print t + 0}'; }
A="$(cpu_ticks)"; sleep 3; B="$(cpu_ticks)"
CPU=$(( (B - A) * 100 / ($(getconf CLK_TCK) * 3) ))
echo "evaluator: pid $PID, running for $(echo "$LIST" | awk 'NR==1 {print $2}'), $(echo "$LIST" | wc -l | tr -d ' ') process(es)"
echo "CPU now: $CPU % (100 % = one core)"

title "2. GPU"
GPU="$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1)"
echo "${GPU:-nvidia-smi gives no answer}" | awk -F', *' 'NF==3 {print "load " $1 " %, memory " $2 " of " $3 " MB"; next} {print}'
LOAD="$(echo "$GPU" | awk -F', *' '$1 ~ /^[0-9]+$/ {print $1; next} {print 0}')"

title "3. what it wrote"
DIR="$(echo "$LIST" | sed -n '1s/.*--output_folder \(.*\/chunks\/[^/]*\)\/out .*/\1/p')"
[ -n "$DIR" ] || DIR="$(readlink "/proc/$PID/cwd")"
LOG="$DIR/log.txt"
if [ ! -f "$LOG" ]; then echo "no log at $LOG"; exit 1; fi
QUIET="$(ago "$LOG")"
echo "$LOG"
echo "last line $QUIET s ago"
STEP="$(tr '\r' '\n' < "$LOG" | grep -oE 'step=[0-9]+/[0-9]+' | tail -n 1)"
[ -z "$STEP" ] || echo "progress in its log: $STEP"
FILES="$(find "$DIR/dump" -type f 2>/dev/null | wc -l | tr -d ' ')"
LAST="$(find "$DIR/dump" -type f -printf '%T@\n' 2>/dev/null | sort -n | tail -n 1 | cut -d. -f1)"
if [ -n "$LAST" ]; then
  FRESH=$(( $(date +%s) - LAST ))
  echo "prediction files: $FILES, newest $FRESH s ago"
else
  FRESH=999999
  echo "prediction files: none yet"
fi

title "4. verdict"
if [ "$FRESH" -lt 120 ]; then echo "WORKING: predictions are being written."
elif [ "$QUIET" -lt 120 ]; then echo "WORKING: its log is still growing."
elif [ "$LOAD" -ge 10 ] || [ "$CPU" -ge 50 ]; then echo "BUSY BUT SILENT: it computes, but wrote nothing for $QUIET s. Look again in a few minutes."
else echo "PROBABLY HANGING: nothing written for $QUIET s and almost no load. The last lines below show where it stopped."
fi

title "5. last $DEBUG_LINES lines of its log"
tail -n "$DEBUG_LINES" "$LOG" | tr '\r' '\n' | tail -n "$DEBUG_LINES" | cut -c1-600
