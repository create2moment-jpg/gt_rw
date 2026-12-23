#!/usr/bin/env sh
# NO GPU: gives an earlier model run a results folder of its own, linked to a store with scene facts that is only read. The boxes, the matches
# and the sensor set of the run are copied (same ids); the store it comes from is only read. Calling it again continues; Ctrl-C is safe.
#   TAKE_MODE=take  sh commands/65_take_run.sh   take the run over (default). Exit 1: it is there, but was matched to other scene facts
#   TAKE_MODE=match sh commands/65_take_run.sh   then compare its boxes with these scene facts again (CPU only)
# Settings (the environment or the Run Control form):
#   TAKE_FROM    the store that has the run         TAKE_RUN     its run name or run id
#   TAKE_STORE   the results folder of this run     TAKE_BASE    the store with the scene facts
. "$(dirname "$0")/_common.sh"
use_workspace_python
_mode="${TAKE_MODE:-take}"
case "$_mode" in take|match) ;; *) echo "$(basename "$0"): TAKE_MODE must be take or match" >&2; exit 2 ;; esac
[ "$_mode" = match ] || need TAKE_FROM
need TAKE_RUN
need TAKE_STORE
need TAKE_BASE
start_run
echo "+ python tools/sensor_state/take_run.py --mode $_mode" | tee -a "$LOG"
logged "$GTVAL_PYTHON" -I -B "$WS/tools/sensor_state/take_run.py" --mode "$_mode" --run "$TAKE_RUN" --store "$TAKE_STORE" \
  --base "$TAKE_BASE" --from "${TAKE_FROM:-}" --python "$GTVAL_PYTHON"
