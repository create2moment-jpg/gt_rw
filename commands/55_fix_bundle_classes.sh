#!/usr/bin/env sh
# No GPU, no torch: repair GT class ids in an already exported run (Loomy ignore class -1 -> ignore box with
# cls_raw kept; model.classes extended to cover subclass ids). Fixes the workbench's
# "422 schema_error: gt[i].cls" / "detections[i].cls: expected integer in [0, n)" (model subclass ids).
# Runs exported / captured after the fix don't need it. Also takes a path (e.g. artifacts/runs/gpuval_.../cap_standard).
#   sh commands/55_fix_bundle_classes.sh <run id> [--dry-run]       (run id = folder name in artifacts/runs)
. "$(dirname "$0")/_common.sh"
use_workspace_python
if [ $# -lt 1 ]; then
  echo "usage: sh commands/55_fix_bundle_classes.sh <run id> [--dry-run]   e.g. sensors_remote_20261130T185339" >&2
  exit 2
fi
RUN="$1"
shift
case "$RUN" in
  */*) DIR="$RUN" ;;
  *) DIR="$WS/artifacts/runs/$RUN" ;;
esac
echo "+ python -B adapters/capture/gtdebug_capture/fix_gt_classes.py $DIR $*"
logged "$GTVAL_PYTHON" -I -B adapters/capture/gtdebug_capture/fix_gt_classes.py "$DIR" "$@"
