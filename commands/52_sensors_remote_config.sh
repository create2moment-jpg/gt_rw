#!/usr/bin/env sh
# NO checkpoint, model environment: sensor-only export through the config's data pipeline with
# use_local_dataset=False -> Loomy reads the config's REMOTE dataset_basepath (Azure, from its definitions.py;
# needs Azure access on this machine). Open the run with 60_workbench.sh.
. "$(dirname "$0")/_common.sh"
use_model_python
CONFIG="${SENSOR_CONFIG:-sparse_detection_temporal_1v5r_loomy_trifocal}"
RUN_ID="${SENSOR_RUN_ID:-sensors_remote_$(date +%Y_%m_%d_%H%M%S)}"
set -- --no-model --config_name "$CONFIG" --split "${REMOTE_SPLIT:-TEST}" \
  --max_frames "${SENSOR_FRAMES:-20}" --run_id "$RUN_ID" \
  --overrides loomy_data_config.use_local_dataset=False "$@"
# only when set in env.local.sh: a number (the first N sequences) or comma-separated names; unset = all sequences
if [ -n "${SENSOR_SEQUENCES:-}" ]; then set -- "$@" --sequences "$SENSOR_SEQUENCES"; fi
if [ -n "${SPLIT_SHA:-}" ]; then set -- "$@" --split_sha "$SPLIT_SHA"; fi   # only these Loomy split SHAs
if [ "${SENSOR_WORKERS:-0}" != "0" ]; then set -- "$@" --num_workers "$SENSOR_WORKERS"; fi   # W33 data workers
# SENSOR_SURROUND=1: also load the 4 surround (TV) cameras of a 1v5r config (views tv_front / tv_left / tv_right / tv_rear;
# 4 more images per frame); a dataset without TV streams gives no tv_* cameras and a WARNING. features/model_capture.md
# SENSOR_SHUFFLE=recording (default none = the config's order) and SENSOR_SEED=<n>: random recordings for the Sensor Player
# (SENSOR_SEQUENCES=5 = 5 random recordings of the seed, each in order). The same seed gives the same selection; with a shuffle and no seed one is drawn from the clock and printed (so FORCE_EXPORT is not
# needed for a new sample and the bundle says how it was sampled: manifest.source.sampling).
if [ "${SENSOR_SHUFFLE:-none}" != none ]; then
  if [ -z "${SENSOR_SEED:-}" ]; then SENSOR_SEED=$(( $(date +%s) % 4294967296 )); echo "SENSOR_SEED not set: using $SENSOR_SEED"; fi
  set -- "$@" --loomy-shuffle "$SENSOR_SHUFFLE" --loomy-seed "$SENSOR_SEED"
elif [ -n "${SENSOR_SEED:-}" ]; then set -- "$@" --loomy-seed "$SENSOR_SEED"; fi
# SENSOR_LIDAR=1: also load and store the reference lidar (opt-in; slow: up to 460k points per frame). Default: not loaded
# (a ground-truth config's exports then have no lidar sensor; the frame set can differ, see features/model_capture.md)
if [ "${SENSOR_LIDAR:-0}" = "1" ]; then set -- "$@" --with-lidar; fi
if [ "${SENSOR_SURROUND:-0}" = "1" ]; then set -- "$@" --surround-cameras; fi
# reuse an identical earlier export instead of downloading again (FORCE_EXPORT=1 to re-download)
KEY="sensors|remote|$CONFIG|split=${REMOTE_SPLIT:-TEST}|seq=${SENSOR_SEQUENCES:-all}|frames=${SENSOR_FRAMES:-20}"
KEY="$KEY|args=$(printf '%s ' "$@" | sed 's/--run_id [^ ]* //')|$(capture_version)"
# batch size: sequences exported side by side (own share of the recordings each), merged into one run
CAPTURE_PARALLEL="${SENSOR_PARALLEL:-auto}"
if export_or_reuse "$KEY" "$RUN_ID" "$@"; then _erc=0; else _erc=$?; fi
if [ -z "$EXPORT_RUN_ID" ]; then exit "$_erc"; fi
echo "open it: sh commands/60_workbench.sh   then the Sensor Player tab, run $EXPORT_RUN_ID"
exit "$_erc"
