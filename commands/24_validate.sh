#!/usr/bin/env sh
# Validate a checkpoint: EITHER a config OR a preset, never both (owner request 2026-12-05).
#   VAL_PRESET        empty = use VAL_CONFIG / VAL_DATA / VAL_SPLIT below; or one of the fixed set-ups (they replace
#                     config, data and split; VAL_CONFIG / VAL_DATA / VAL_SPLIT are then ignored and the log says so):
#                       trifocal_remote    1v5r trifocal config, remote data, REMOTE_SPLIT (default TEST)
#                       trifocal_local     1v5r trifocal config, local data (LOCAL_DATA_ROOT_TRIFOCAL), LOCAL_SPLIT
#                       gt_local_testdata  GT config on the local test data (LOCAL_DATA_ROOT, 10_prepare_local_testdata.sh)
#                       gt_remote          GT config, remote data, REMOTE_SPLIT
#   VAL_CONFIG        any config of config_collection.py (without a preset); the checkpoint follows it:
#                     *ground_truth* -> GT_CHECKPOINT_PATH, others -> TRIFOCAL_CHECKPOINT_PATH (VAL_CHECKPOINT_PATH wins)
#   VAL_DATA          remote (default) | local (LOCAL_DATA_ROOT or the config's local_dataset_basepath)
#   VAL_SPLIT         split (default TEST; local test data: TINY_VAL)
#   VAL_CHECK         quick (S0-S2, default) | full (every stage + bundle report) | stages (VAL_STAGES) | dry_run
#   VAL_STAGES        with VAL_CHECK=stages: e.g. S3 or S3,S5
#   VAL_SEQUENCES, VAL_FRAMES, SPLIT_SHA, VAL_WORKERS as in the other validation commands
. "$(dirname "$0")/_common.sh"
PRESET="${VAL_PRESET:-}"
CHECK="${VAL_CHECK:-quick}"
CONFIG="${VAL_CONFIG:-sparse_detection_temporal_1v5r_loomy_trifocal}"
DATA="${VAL_DATA:-remote}"
SPLIT="${VAL_SPLIT:-TEST}"
DATA_ROOT="${LOCAL_DATA_ROOT:-}"
if [ -n "$PRESET" ]; then
  _was="config=${VAL_CONFIG:-} data=${VAL_DATA:-} split=${VAL_SPLIT:-}"
  case "$PRESET" in
    trifocal_remote) CONFIG=sparse_detection_temporal_1v5r_loomy_trifocal; DATA=remote; SPLIT="${REMOTE_SPLIT:-TEST}" ;;
    trifocal_local) CONFIG=sparse_detection_temporal_1v5r_loomy_trifocal; DATA=local; SPLIT="${LOCAL_SPLIT:-TINY_VAL}"
      DATA_ROOT="${LOCAL_DATA_ROOT_TRIFOCAL:-}" ;;
    gt_local_testdata) CONFIG=sparse_detection_temporal_ground_truth_loomy; DATA=local; SPLIT=TINY_VAL
      DATA_ROOT="${LOCAL_DATA_ROOT:-artifacts/data/dyo_ground_truth_loomy}" ;;
    gt_remote) CONFIG=sparse_detection_temporal_ground_truth_loomy; DATA=remote; SPLIT="${REMOTE_SPLIT:-TEST}" ;;
    *) echo "$(basename "$0"): unknown VAL_PRESET $PRESET (trifocal_remote | trifocal_local | gt_local_testdata | gt_remote)" >&2
       exit 2 ;;
  esac
  echo "preset $PRESET: config $CONFIG, $DATA data, split $SPLIT (the preset decides; ignored: $_was)"
else
  echo "config $CONFIG, $DATA data, split $SPLIT"
fi
case "$CONFIG" in
  *ground_truth*) CK="${VAL_CHECKPOINT_PATH:-${GT_CHECKPOINT_PATH:-}}"; CKVAR=GT_CHECKPOINT_PATH ;;
  *) CK="${VAL_CHECKPOINT_PATH:-${TRIFOCAL_CHECKPOINT_PATH:-}}"; CKVAR=TRIFOCAL_CHECKPOINT_PATH ;;
esac
set -- --config-name "$CONFIG" --split "$SPLIT" "$@"
case "$DATA" in
  remote) set -- "$@" --overrides loomy_data_config.use_local_dataset=False ;;
  local) if [ -n "$DATA_ROOT" ]; then set -- "$@" --data-root "$DATA_ROOT"; fi ;;
  *) echo "$(basename "$0"): VAL_DATA must be remote or local" >&2; exit 2 ;;
esac
if [ -n "${SPLIT_SHA:-}" ]; then set -- "$@" --split-sha "$SPLIT_SHA"; fi   # only these Loomy split SHAs
if [ "$CHECK" = "dry_run" ]; then
  use_workspace_python
  run_validation --dry-run "$@"
  exit $?
fi
use_model_python
if [ -z "$CK" ]; then
  echo "$(basename "$0"): set VAL_CHECKPOINT_PATH or $CKVAR in commands/env.local.sh" >&2
  exit 2
fi
set -- "$@" --checkpoint "$CK" --sequences "${VAL_SEQUENCES:-1}" --frames "${VAL_FRAMES:-20}"
case "$CHECK" in
  quick) run_validation --quick --stages S0,S1,S2 "$@" ;;
  full) run_validation "$@" --bundle-report ;;
  stages)
    if [ -z "${VAL_STAGES:-}" ]; then echo "$(basename "$0"): VAL_CHECK=stages needs VAL_STAGES (e.g. S3,S5)" >&2; exit 2; fi
    run_validation --stages "$VAL_STAGES" "$@" ;;
  *) echo "$(basename "$0"): VAL_CHECK must be quick, full, stages or dry_run" >&2; exit 2 ;;
esac
