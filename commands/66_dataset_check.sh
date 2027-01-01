#!/usr/bin/env sh
# NO checkpoint, NO torch, NO GPU: one CHECK of the dataset itself over a few or all recordings (docs/dataset_checks/README.md lists them).
# The dataset is only read. Calling it again continues; Ctrl-C is safe. The test split is refused. Sends nothing.
#   DCHECK_MODE=try sh commands/66_dataset_check.sh   5 recordings: does it read, and how long do all take
#   DCHECK_MODE=run sh commands/66_dataset_check.sh   all recordings with the chosen labels (or DCHECK_RECORDINGS of them)
# Settings (commands/env.local.sh, the environment or the Run Control form; the first two have no default):
#   DCHECK_DATA             the local Loomy folder            DCHECK_OUT   folder for the reports (outside the dataset)
#   DCHECK_NAME             lidar_clock (default) | lidar_turn | label_quality | basic_counts
#   DCHECK_SPLIT            TRAIN (default) | VAL             DCHECK_LABELS  all (default, reported apart) | manual | auto
#   DCHECK_RECORDINGS       empty = all; else so many of each kind of label, spread over the list
#   DCHECK_WORKERS          auto (default) or a number        DCHECK_LABEL_STREAM  label_dyo_ground_truth (default) | label_dyo
#   DCHECK_DATASET_NAME     default dyo_ground_truth          DCHECK_DATASET_VERSION  a number; default as the training reads them: TRAIN 13, VAL 14
. "$(dirname "$0")/_common.sh"
use_workspace_python
need DCHECK_DATA
need DCHECK_OUT
case "${DCHECK_SPLIT:-TRAIN}" in VAL|val) version=14 ;; *) version=13 ;; esac   # DYO_OFFLINE_GROUND_TRUTH_DATASET_CONFIG of the model project
HEARTBEAT_S=0   # the check prints its own progress lines
start_run
echo "+ python tools/dataset_checks/run.py --check ${DCHECK_NAME:-lidar_clock} --mode ${DCHECK_MODE:-try}" | tee -a "$LOG"
logged "$GTVAL_PYTHON" -I -B "$WS/tools/dataset_checks/run.py" --check "${DCHECK_NAME:-lidar_clock}" --mode "${DCHECK_MODE:-try}" \
  --data "$DCHECK_DATA" --out "$DCHECK_OUT" --split "${DCHECK_SPLIT:-TRAIN}" --labels "${DCHECK_LABELS:-all}" \
  --recordings "${DCHECK_RECORDINGS:-}" --workers "${DCHECK_WORKERS:-auto}" --label-stream "${DCHECK_LABEL_STREAM:-label_dyo_ground_truth}" \
  --dataset-name "${DCHECK_DATASET_NAME:-dyo_ground_truth}" --dataset-version "${DCHECK_DATASET_VERSION:-$version}"
