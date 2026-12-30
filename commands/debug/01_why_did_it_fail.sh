#!/usr/bin/env sh
# Why did the newest overnight run or rehearsal fail? Prints the reason from the evaluator's own logs. Only reads.
#
#   sh commands/debug/01_why_did_it_fail.sh            finds the newest run by itself
#   DEBUG_FOLDER=/path/to/results sh commands/debug/01_why_did_it_fail.sh     look in this results folder
#
# What it runs, in this order:
#   1. version of the workbench
#   2. warnings and the end of the newest overnight log
#   3. the reasons in all evaluator logs of that run, counted (tools/sensor_state/failure.py)
#   4. the last DEBUG_LINES (40) lines of one evaluator log that failed
if [ "${1:-}" != "--inner" ]; then
  . "$(dirname "$0")/../_common.sh"
  start_run
  DEBUG_RUNS="$COMMAND_RUNS_ROOT" DEBUG_FOLDER="${DEBUG_FOLDER:-}" DEBUG_LINES="${DEBUG_LINES:-40}"
  export DEBUG_RUNS DEBUG_FOLDER DEBUG_LINES
  HEARTBEAT_S=0
  logged sh "$WS/commands/debug/01_why_did_it_fail.sh" --inner
  exit $?
fi
set -u
title() { printf '\n===== %s\n' "$*"; }
FAILURE="$PWD/tools/sensor_state/failure.py"
ERRORS='error:|[A-Za-z]*(Error|Exception)(:|$)|out of memory|No such file|not found|Killed|Segmentation'

title "1. workbench"
echo "v$(cat VERSION).$(git rev-list --count HEAD 2>/dev/null) ($(git rev-parse --short HEAD 2>/dev/null))"

title "2. newest overnight log"
RUN="$(ls -td "$DEBUG_RUNS"/*_63_overnight*/ 2>/dev/null | head -n 1)"
if [ -n "$RUN" ] && [ -f "${RUN}log.txt" ]; then
  echo "${RUN}log.txt"
  grep -vE '^[0-9: ]*DEBUG ' "${RUN}log.txt" | grep -E 'WARNING|STOP|refused' | head -n 6   # DEBUG: passed on from the evaluator, see part 4
  echo "..."
  grep -vE '^[0-9: ]*DEBUG ' "${RUN}log.txt" | tail -n 8
else
  echo "none in $DEBUG_RUNS"
fi

# the evaluator logs: <work folder>/chunks/<chunk>/log.txt, next to or below the results folder
if [ -n "$DEBUG_FOLDER" ]; then
  set -- "$DEBUG_FOLDER"/chunks/*/log.txt "$DEBUG_FOLDER"/night*/chunks/*/log.txt "$DEBUG_FOLDER"/*/night*/chunks/*/log.txt "$DEBUG_FOLDER".night*/chunks/*/log.txt
else
  OUT=""
  if [ -n "$RUN" ]; then OUT="$(sed -n 's/.*"folder": "\([^"]*\)\/export\/.*/\1/p' "${RUN}log.txt" 2>/dev/null | tail -n 1)"; fi
  # a run that evaluated nothing has no export; it names the log of each part that failed
  LOG1="$(sed -n 's/.*Full log: \(.*\/chunks\/.*\/log\.txt\).*/\1/p' "${RUN}log.txt" 2>/dev/null | tail -n 1)"
  if [ -z "$OUT$LOG1" ] && [ -n "$RUN" ] && [ -f "${RUN}report/evaluator_check.txt" ]; then
    title "3. the check of the evaluator's options failed, nothing was started"
    python3 "$FAILURE" "${RUN}report/evaluator_check.txt"
    title "4. last $DEBUG_LINES lines of ${RUN}report/evaluator_check.txt"
    tail -n "$DEBUG_LINES" "${RUN}report/evaluator_check.txt" | cut -c1-600
    exit 0
  fi
  if [ -n "$RUN" ] && [ -f "${RUN}report/tuning.txt" ]; then   # a tuning keeps only the logs of the trials that failed
    title "3. a tuning: its result"
    cat "${RUN}report/tuning.txt"
    set -- "${RUN}report"/evaluator_*.txt
    if [ -f "$1" ]; then
      title "4. the reasons of the trials that failed, counted"
      python3 "$FAILURE" "$@"
      title "5. last $DEBUG_LINES lines of $1"
      tail -n "$DEBUG_LINES" "$1" | cut -c1-600
    fi
    exit 0
  fi
  if [ -z "$OUT$LOG1" ]; then
    title "3. evaluator logs"
    echo "The log does not name a results folder. Give it: fill in 'Results folder' in Run Control, or DEBUG_FOLDER=<folder> in a terminal."
    exit 1
  fi
  if [ -n "$LOG1" ]; then
    set -- "$(dirname "$(dirname "$LOG1")")"/*/log.txt
  else
    P="$(dirname "$OUT")"
    set -- "$P"/*/chunks/*/log.txt "$P"/*/night*/chunks/*/log.txt "$P"/*/*/night*/chunks/*/log.txt
  fi
fi
NEW="$(ls -td "$@" 2>/dev/null | head -n 1)"
title "3. the reasons in the evaluator logs, counted"
if [ -z "$NEW" ]; then
  echo "No evaluator log found: the run stopped before the model was started. The reason is in part 2."
  exit 1
fi
CHUNKS="$(dirname "$(dirname "$NEW")")"
echo "$CHUNKS"
python3 "$FAILURE" "$CHUNKS"/*/log.txt ||   # no python3, or an old one: the plain error lines
  grep -hE "$ERRORS" "$CHUNKS"/*/log.txt | cut -c1-400 | sort | uniq -c | sort -rn | head -n 12

BAD="$(grep -lE "$ERRORS" "$CHUNKS"/*/log.txt 2>/dev/null | head -n 1)"
title "4. last $DEBUG_LINES lines of ${BAD:-$NEW}"
tail -n "$DEBUG_LINES" "${BAD:-$NEW}" | cut -c1-600
