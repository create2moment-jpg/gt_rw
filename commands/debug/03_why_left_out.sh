#!/usr/bin/env sh
# Why do some recordings of the newest overnight run have no result? Names the reason for each: no labels for the task, a missing sensor, ... Only reads.
#
#   sh commands/debug/03_why_left_out.sh                       the newest overnight run
#   DEBUG_FOLDER=/path/to/results sh commands/debug/03_why_left_out.sh     the run in this results folder
#
# What it runs: tools/sensor_state/left_out.py (the rules of the project, applied to the index of the dataset; no sensor file is opened).
. "$(dirname "$0")/../_common.sh"
use_workspace_python
start_run
HEARTBEAT_S=15   # the index of a large dataset on a slow disk takes a minute or two
if [ -n "${DEBUG_FOLDER:-}" ]; then
  logged "$GTVAL_PYTHON" -I -B "$WS/tools/sensor_state/left_out.py" --work "$DEBUG_FOLDER"
else
  logged "$GTVAL_PYTHON" -I -B "$WS/tools/sensor_state/left_out.py" --runs "$COMMAND_RUNS_ROOT"
fi
