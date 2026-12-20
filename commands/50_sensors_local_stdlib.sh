#!/usr/bin/env sh
# NO checkpoint, NO torch, works on any machine (also the dev box): export the reference's local Loomy test data
# (5 cameras, lidar, radar, labels, ego motion) into a workbench run with the stdlib reader, then open it with
# 60_workbench.sh -> Sensor Player. Reads the data in place (read-only); writes only artifacts/runs/<run id>.
# This reader is for local test data only; the config-driven path (local or remote) is 51 / 52.
# STDLIB_LIDAR=1: also read and store the reference lidar points (opt-in: decoding up to 460k points per frame is the slow
# step). Without it the frames are the same (a frame still needs a lidar sample, as the GT loader selects) but no lidar
# points are read or written, and the run has no lidar sensor.
. "$(dirname "$0")/_common.sh"
use_workspace_python
SPLIT="${STDLIB_SPLIT:-tiny_test}"
RUN_ID="${STDLIB_RUN_ID:-real_dyo_gt_$SPLIT}"
set -- --split "$SPLIT" --run-id "$RUN_ID" --overwrite "$@"
if [ -n "${LOCAL_DATA_ROOT:-}" ] && [ -d "$LOCAL_DATA_ROOT" ]; then set -- --data-root "$LOCAL_DATA_ROOT" "$@"; fi
if [ "${STDLIB_LIDAR:-0}" = "1" ]; then set -- --with-lidar "$@"; fi
start_run
BUNDLE_DIR="$WS/artifacts/runs/$RUN_ID"; export BUNDLE_DIR
echo "$BUNDLE_DIR" > "$RUN_DIR/bundle_path.txt"; ln -sfn "$BUNDLE_DIR" "$RUN_DIR/bundle" 2>/dev/null || true
echo "+ python -B adapters/loomy_direct/run_export.py $*" | tee -a "$LOG"
PYTHONDONTWRITEBYTECODE=1 logged "$GTVAL_PYTHON" -I -B adapters/loomy_direct/run_export.py "$@"
echo "open it: sh commands/60_workbench.sh   then the Sensor Player tab, run $RUN_ID"
