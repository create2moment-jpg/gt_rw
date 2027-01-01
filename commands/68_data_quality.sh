#!/usr/bin/env sh
# NO checkpoint, NO torch, NO GPU: what would we lose? Takes a FINISHED run of "Labels that contradict themselves" (66_dataset_check.sh, DCHECK_NAME=label_quality,
# DCHECK_MODE=run) and shows if the faults pile up in a few splits and what each limit would leave out. Nothing is measured again: a few minutes at most.
# The dataset is only read (its list of recordings). Every start decides anew in the folder of its own run. Sends nothing.
#   DQ_RESULTS=/data/checks/label_quality sh commands/68_data_quality.sh                      report only: nothing is left out
#   DQ_RESULTS=... DQ_POLICY=my_policy.toml sh commands/68_data_quality.sh                    with limits; a list only if the policy asks for one
# Settings (commands/env.local.sh, the environment or the Run Control form; only the first is needed):
#   DQ_RESULTS              the folder label_quality in the report folder of the check; the result of a Try is refused
#   DQ_POLICY               empty = report only (default); else a policy file (modules/split_quality/README.md)
#   DQ_DATA                 the local Loomy folder; empty = the one the check has read
#   DQ_DATASET_NAME         empty = as the check has read; another one is refused
#   DQ_DATASET_VERSION      the same for the version
# Exit 3: the policy asks for a list, but it was not written; the log says why.
. "$(dirname "$0")/_common.sh"
use_workspace_python
need DQ_RESULTS
start_run
echo "+ python tools/dataset_checks/_data_quality.py --results $DQ_RESULTS" | tee -a "$LOG"
logged "$GTVAL_PYTHON" -I -B "$WS/tools/dataset_checks/_data_quality.py" --results "$DQ_RESULTS" --policy "${DQ_POLICY:-}" --data "${DQ_DATA:-}" \
  --dataset-name "${DQ_DATASET_NAME:-}" --dataset-version "${DQ_DATASET_VERSION:-}" --run-dir "$RUN_DIR"
