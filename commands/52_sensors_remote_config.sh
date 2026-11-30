#!/usr/bin/env sh
# NO checkpoint, model environment: sensor-only export through the config's data pipeline with
# use_local_dataset=False -> Loomy reads the config's REMOTE dataset_basepath (Azure, from its definitions.py;
# needs Azure access on this machine). Open the run with 60_workbench.sh.
. "$(dirname "$0")/_common.sh"
use_model_python
CONFIG="${SENSOR_CONFIG:-sparse_detection_temporal_1v5r_loomy_trifocal}"
RUN_ID="${SENSOR_RUN_ID:-sensors_remote_$(date +%Y%m%dT%H%M%S)}"
capture --no-model --config_name "$CONFIG" --split "${REMOTE_SPLIT:-TEST}" \
  --sequences "${SENSOR_SEQUENCES:-1}" --max_frames "${SENSOR_FRAMES:-20}" --run_id "$RUN_ID" \
  --overrides loomy_data_config.use_local_dataset=False "$@"
echo "open it: sh commands/60_workbench.sh   then the Sensor Player tab, run $RUN_ID"
