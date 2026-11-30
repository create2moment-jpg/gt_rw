#!/usr/bin/env sh
# NO checkpoint, NO torch, works on any machine (also the dev box): export the reference's local Loomy test data
# (5 cameras, lidar, radar, labels, ego motion) into a workbench run with the stdlib reader, then open it with
# 60_workbench.sh -> Sensor Player. Reads the data in place (read-only); writes only artifacts/runs/<run id>.
# This reader is for local test data only; the config-driven path (local or remote) is 51 / 52.
. "$(dirname "$0")/_common.sh"
use_workspace_python
SPLIT="${STDLIB_SPLIT:-tiny_test}"
RUN_ID="${STDLIB_RUN_ID:-real_dyo_gt_$SPLIT}"
set -- --split "$SPLIT" --run-id "$RUN_ID" --overwrite "$@"
if [ -n "${LOCAL_DATA_ROOT:-}" ] && [ -d "$LOCAL_DATA_ROOT" ]; then set -- --data-root "$LOCAL_DATA_ROOT" "$@"; fi
echo "+ python -B adapters/loomy_direct/run_export.py $*"
PYTHONDONTWRITEBYTECODE=1 "$GTVAL_PYTHON" -I -B adapters/loomy_direct/run_export.py "$@"
echo "open it: sh commands/60_workbench.sh   then the Sensor Player tab, run $RUN_ID"
