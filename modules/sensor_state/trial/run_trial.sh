#!/usr/bin/env sh
# The sensor state trial: one command on a new machine (README.md next to this file). POSIX sh, standard library Python only.
#   sh trial/run_trial.sh DATA_FOLDER [WORK_FOLDER] [more arguments of `python -m sensor_state trial`]
# DATA_FOLDER: the dataset (read only). WORK_FOLDER (default ./sensor_state_trial): store and report; run again to continue.
# Settings (environment):
#   TRIAL_N             recordings of the first build (default 20)
#   TRIAL_PREDICTIONS   folder of saved predictions (optional; without it the report holds facts only)
#   TRIAL_LIMITS        limits of the model, e.g. "score_min=0.05 max_boxes=224" (what the saver's folder does not tell)
#   TRIAL_WORKERS       build workers: a number or auto (default 1)
#   TRIAL_SET           more reader settings, e.g. "reader.<name>.lake_dir=/mnt/lake reader.<name>.path_map=OLD=NEW" (no spaces inside a value)
#   TRIAL_SPLIT         usage folder of the dataset reader (default: the reader's own, usually train)
#   SS_PLUGIN / SS_READER / SS_PROFILE   dataset plug-in (default: the only folder sensor_state_* next to this one), its reader and profile
#   PYTHON              interpreter (default python3, else python); needs numpy, pyarrow, duckdb
# Writes only into WORK_FOLDER. Changes nothing in the dataset or the project, sends nothing anywhere.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
CORE="$(dirname "$HERE")"
PARENT="$(dirname "$CORE")"
PY="${PYTHON:-$(command -v python3 || command -v python || true)}"
[ -n "$PY" ] || { echo "run_trial.sh: no python found (set PYTHON)" >&2; exit 2; }
[ $# -ge 1 ] || { echo "usage: sh trial/run_trial.sh DATA_FOLDER [WORK_FOLDER]" >&2; exit 2; }
DATA="$1"; shift
WORK="./sensor_state_trial"
if [ $# -ge 1 ]; then case "$1" in -*) ;; *) WORK="$1"; shift ;; esac; fi

PP="$CORE/src"
PLUGINS=""
for d in "$PARENT"/sensor_state_*; do
  [ -d "$d/src" ] || continue
  PP="$PP:$d/src"
  PLUGINS="$PLUGINS $(basename "$d")"
done
PLUGIN="${SS_PLUGIN:-}"
if [ -z "$PLUGIN" ]; then
  N=0
  for n in $PLUGINS; do N=$((N + 1)); PLUGIN="$n"; done
  [ "$N" -eq 1 ] || PLUGIN=""
  [ -n "$PLUGIN" ] || { echo "run_trial.sh: put exactly one dataset plug-in folder (sensor_state_...) next to sensor_state, or set SS_PLUGIN (found:${PLUGINS:- none})" >&2; exit 2; }
fi
READER="${SS_READER:-${PLUGIN#sensor_state_}}"
PROFILE="${SS_PROFILE:-$READER}"

EXTRA=""
[ -z "${TRIAL_SPLIT:-}" ] || EXTRA="$EXTRA --set reader.$READER.split=$TRIAL_SPLIT"
for kv in ${TRIAL_SET:-}; do EXTRA="$EXTRA --set $kv"; done
for l in ${TRIAL_LIMITS:-}; do EXTRA="$EXTRA --limit $l"; done
[ -z "${TRIAL_PREDICTIONS:-}" ] || EXTRA="$EXTRA --predictions $TRIAL_PREDICTIONS"
[ -z "${TRIAL_WORKERS:-}" ] || EXTRA="$EXTRA --workers $TRIAL_WORKERS"

echo "+ python -m sensor_state trial --plugin $PLUGIN --reader $READER --profile $PROFILE -n ${TRIAL_N:-20} --work $WORK (data: read only)"
rc=0
# shellcheck disable=SC2086
PYTHONPATH="$PP${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1 "$PY" -B -m sensor_state trial \
  --plugin "$PLUGIN" --reader "$READER" --profile "$PROFILE" --data "$DATA" --work "$WORK" -n "${TRIAL_N:-20}" $EXTRA "$@" || rc=$?
echo "report: $WORK/report.txt  (send this file; it holds no recording names, keys, folders or file names)"
exit $rc
