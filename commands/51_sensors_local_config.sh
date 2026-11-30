#!/usr/bin/env sh
# NO checkpoint, model environment (Loomy + the reference's data module): sensor-only export through the config's
# own data pipeline with use_local_dataset=True -> Loomy reads the config's local_dataset_basepath (from its
# definitions.py). LOCAL_DATA_ROOT replaces that local path if set. Open the run with 60_workbench.sh.
. "$(dirname "$0")/_common.sh"
use_model_python
CONFIG="${SENSOR_CONFIG:-sparse_detection_temporal_1v5r_loomy_trifocal}"
RUN_ID="${SENSOR_RUN_ID:-sensors_local_$(date +%Y%m%dT%H%M%S)}"
set -- --no-model --config_name "$CONFIG" --split "${LOCAL_SPLIT:-TINY_VAL}" \
  --max_frames "${SENSOR_FRAMES:-20}" --run_id "$RUN_ID" "$@"
if [ -n "${LOCAL_DATA_ROOT:-}" ]; then set -- "$@" --data_root "$LOCAL_DATA_ROOT"; fi
# only when set in env.local.sh: a number (the first N sequences) or comma-separated names; unset = all sequences
if [ -n "${SENSOR_SEQUENCES:-}" ]; then set -- "$@" --sequences "$SENSOR_SEQUENCES"; fi
capture "$@"
echo "open it: sh commands/60_workbench.sh   then the Sensor Player tab, run $RUN_ID"
