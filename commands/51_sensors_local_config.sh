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
if [ -n "${SPLIT_SHA:-}" ]; then set -- "$@" --split_sha "$SPLIT_SHA"; fi   # only these Loomy split SHAs
if [ "${SENSOR_WORKERS:-0}" != "0" ]; then set -- "$@" --num_workers "$SENSOR_WORKERS"; fi   # W33 data workers
# reuse an identical earlier export (FORCE_EXPORT=1 to export again)
KEY="sensors|local|$CONFIG|split=${LOCAL_SPLIT:-TINY_VAL}|root=${LOCAL_DATA_ROOT:-config}"
KEY="$KEY|seq=${SENSOR_SEQUENCES:-all}|frames=${SENSOR_FRAMES:-20}"
KEY="$KEY|args=$(printf '%s ' "$@" | sed 's/--run_id [^ ]* //')|$(capture_version)"
# batch size: sequences exported side by side (own share of the recordings each), merged into one run
CAPTURE_PARALLEL="${SENSOR_PARALLEL:-auto}"
if export_or_reuse "$KEY" "$RUN_ID" "$@"; then _erc=0; else _erc=$?; fi
if [ -z "$EXPORT_RUN_ID" ]; then exit "$_erc"; fi
echo "open it: sh commands/60_workbench.sh   then the Sensor Player tab, run $EXPORT_RUN_ID"
exit "$_erc"
