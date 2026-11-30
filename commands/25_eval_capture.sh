#!/usr/bin/env sh
# GPU, WITH checkpoint: evaluate a checkpoint on chosen data and look at it in the workbench. One capture of the
# model (no validation stages) on N sequences x M frames, written to artifacts/runs/<run id>, which the workbench
# lists right away: Detections, FP / FN Investigation, FP Backtrace, Sparse Internals, Queries, Tracking, ...
#   EVAL_CONFIG       config (default the 1v5r trifocal; *ground_truth* configs use GT_CHECKPOINT_PATH)
#   EVAL_CHECKPOINT_PATH  checkpoint (default TRIFOCAL_CHECKPOINT_PATH / GT_CHECKPOINT_PATH by config)
#   EVAL_DATA         remote (default, the config's dataset_basepath) | local (local_dataset_basepath or LOCAL_DATA_ROOT)
#   EVAL_SPLIT        split (default TEST; local test data: TINY_VAL)
#   EVAL_SEQUENCES    a number (the first N) or comma-separated names (default 1); EVAL_FRAMES frames each (default 20)
#   EVAL_LEVEL        explain (default: everything the FP Backtrace needs) | detailed | standard | minimal | full
#   SPLIT_SHA         only recordings of these Loomy split SHAs (comma-separated; full or >= 7-char prefix)
#   EVAL_WORKERS      DataLoader workers (default 0; frames are kept in sequence order, needs EVAL_FRAMES)
#   EVAL_PARALLEL     captures at once on the GPU, each on its own share of the recordings (default 1); the
#                     sequences are split over them; one bundle each: <run id>_p0, _p1, ...
. "$(dirname "$0")/_common.sh"
use_model_python
CONFIG="${EVAL_CONFIG:-sparse_detection_temporal_1v5r_loomy_trifocal}"
case "$CONFIG" in
  *ground_truth*) CK="${EVAL_CHECKPOINT_PATH:-${GT_CHECKPOINT_PATH:-}}" ;;
  *) CK="${EVAL_CHECKPOINT_PATH:-${TRIFOCAL_CHECKPOINT_PATH:-}}" ;;
esac
if [ -z "$CK" ]; then
  echo "$(basename "$0"): set EVAL_CHECKPOINT_PATH (or TRIFOCAL_CHECKPOINT_PATH / GT_CHECKPOINT_PATH) in commands/env.local.sh" >&2
  exit 2
fi
RUN_ID="${EVAL_RUN_ID:-eval_$(date +%Y%m%dT%H%M%S)}"
set -- --config_name "$CONFIG" --checkpoint "$CK" --level "${EVAL_LEVEL:-explain}" --split "${EVAL_SPLIT:-TEST}" \
  --sequences "${EVAL_SEQUENCES:-1}" --max_frames "${EVAL_FRAMES:-20}" --run_id "$RUN_ID" "$@"
case "${EVAL_DATA:-remote}" in
  remote) set -- "$@" --overrides loomy_data_config.use_local_dataset=False ;;
  local) if [ -n "${LOCAL_DATA_ROOT:-}" ]; then set -- "$@" --data_root "$LOCAL_DATA_ROOT"; fi ;;
  *) echo "$(basename "$0"): EVAL_DATA must be remote or local" >&2; exit 2 ;;
esac
if [ -n "${SPLIT_SHA:-}" ]; then set -- "$@" --split_sha "$SPLIT_SHA"; fi
if [ "${EVAL_WORKERS:-0}" != "0" ]; then set -- "$@" --num_workers "$EVAL_WORKERS"; fi
CAPTURE_PARALLEL="${EVAL_PARALLEL:-1}"
capture "$@"
if [ "$CAPTURE_PARALLEL" -gt 1 ] 2>/dev/null; then RUN_ID="${RUN_ID}_p0"; fi
echo "open it: sh commands/60_workbench.sh   then the Detections tab, run $RUN_ID"
