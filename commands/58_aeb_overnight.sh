#!/usr/bin/env sh
# GPU, WITH checkpoint, overnight: capture a LIST of recordings with the AEB flight-recorder trigger, run the AEB SURROGATE
# report on each, build a short review clip per activation and collect everything in the review store; in the morning open
# the workbench, tab AEB, view Review (events across nights, click a row to play the clip, set a verdict and a note).
# Primary source: raw recordings (.scene / sequence runner, 15 Hz, every frame = EVAL_SCENE_EVERY_N=1, absolute odometry ego). Loomy 15 Hz runs are for
# GT calibration; Loomy 2 Hz runs are flagged "coarse (timing approximate)" and kept out of the headline false-activation rate.
# The simulator is a SURROGATE (labelled so everywhere), not the production AEB. A normal labelling drive is a known-negative
# drive: every activation is a false-activation candidate (AEB_EXPECT=none, the default here).
#   sh commands/58_aeb_overnight.sh <list> [<list> ...]
#     <list>   a folder of .scene files | a .scene file | a YAML scene list (one unit) | a text file, one entry per line:
#              a path as above, or  env:EVAL_DATA=local,EVAL_SPLIT=TEST,EVAL_SEQUENCES=5,name=my_loomy_run  (Loomy runs)
#   AEB_BATCH         batch name (default night_<date>)           AEB_NIGHT   YYYY-MM-DD (default today)
#   AEB_PROFILE       config/aeb/<name>.toml (default: default)   AEB_EXPECT  none (default) | unknown
#   AEB_FRAMES        max frames per recording (default 3000)     AEB_SEC_PER_FRAME  seconds per frame for the estimate (default
#                     0.5; replaced by the value measured on earlier batches when there is one)
#   AEB_TIMEOUT_MIN   kill one capture (and its whole process tree) after N minutes (default: 3 x the estimate, at least 30; 0 = no limit)
#   AEB_PRE_S / AEB_POST_S   seconds of camera video before / after the activation (default 4.0 / 1.5)
#   AEB_STAGE         fcw (default, wide net) | partial | full: stage that opens a camera window
#   AEB_REDO=1        ignore the done markers (default: finished recordings are skipped, failed ones retried)
#   AEB_DRY_RUN=1     print the recordings and the run-time estimate, run nothing
#   all EVAL_* variables of 25_eval_capture.sh (EVAL_CONFIG, EVAL_CHECKPOINT_PATH, EVAL_ODOM_SOURCE, ...) apply to every capture
# Output: artifacts/aeb/overnight/<batch>/{progress.log,state/,logs/}, artifacts/aeb/clips/, artifacts/aeb/review.sqlite and
# the morning report artifacts/aeb/batches/<batch>/batch.html (+ .csv, .json). Resumable: run the same command again.
. "$(dirname "$0")/_common.sh"
# one python for the whole night: the model environment (the capture needs torch; the AEB report steps are stdlib and run in it too)
if [ "${AEB_DRY_RUN:-0}" = "1" ]; then use_workspace_python; else use_model_python; fi
if [ $# -eq 0 ]; then
  echo "usage: sh commands/58_aeb_overnight.sh <folder of .scene | .scene | YAML | list.txt> [...]" >&2
  exit 2
fi
_n=$#
_i=0
while [ "$_i" -lt "$_n" ]; do   # relative paths are relative to the workspace
  _a="$1"
  shift
  _i=$((_i + 1))
  [ -n "$_a" ] || continue
  case "$_a" in
    /*|[A-Za-z]:*) set -- "$@" "$_a" ;;
    *) set -- "$@" "$WS/$_a" ;;
  esac
done
set -- "$@" --profile "${AEB_PROFILE:-default}" --expect "${AEB_EXPECT-none}" --frames "${AEB_FRAMES:-3000}" \
  --sec-per-frame "${AEB_SEC_PER_FRAME:-0.5}" --pre-s "${AEB_PRE_S:-4.0}" --post-s "${AEB_POST_S:-1.5}" --stage "${AEB_STAGE:-fcw}"
if [ -n "${AEB_BATCH:-}" ]; then set -- "$@" --batch "$AEB_BATCH"; fi
if [ -n "${AEB_NIGHT:-}" ]; then set -- "$@" --night "$AEB_NIGHT"; fi
if [ -n "${AEB_TIMEOUT_MIN:-}" ]; then set -- "$@" --timeout-min "$AEB_TIMEOUT_MIN"; fi
if [ "${AEB_REDO:-0}" = "1" ]; then set -- "$@" --redo; fi
if [ "${AEB_DRY_RUN:-0}" = "1" ]; then set -- "$@" --dry-run; fi
set -- "$@" --capture-cmd "sh $WS/commands/25_eval_capture.sh"
start_run
echo "+ python -B tools/aeb/aeb_overnight.py $*" | tee -a "$LOG"
logged "$GTVAL_PYTHON" -I -B "$WS/tools/aeb/aeb_overnight.py" "$@"
