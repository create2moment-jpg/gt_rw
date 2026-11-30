#!/usr/bin/env sh
# NO checkpoint, model environment: validator S0 + S1 only (environment, Loomy data, frame spacing, ego motion,
# 250-box cap, F-94; F-58 SKIP for camera + radar configs) on the config's remote data.
. "$(dirname "$0")/_common.sh"
use_model_python
if [ -n "${SPLIT_SHA:-}" ]; then set -- --split-sha "$SPLIT_SHA" "$@"; fi   # only these Loomy split SHAs
run_validation --stages S0,S1 \
  --config-name "${SENSOR_CONFIG:-sparse_detection_temporal_1v5r_loomy_trifocal}" \
  --split "${REMOTE_SPLIT:-TEST}" \
  --overrides loomy_data_config.use_local_dataset=False "$@"
