#!/usr/bin/env sh
# GPU, WITH checkpoint: evaluate a checkpoint on chosen data and look at it in the workbench. One capture of the
# model (no validation stages) on N sequences x M frames, written to artifacts/runs/<run id>, which the workbench
# lists right away: Detections, FP / FN Investigation, FP Backtrace, Sparse Internals, Queries, Tracking, ...
#   EVAL_CONFIG       config (default the 1v5r trifocal; *ground_truth* configs use GT_CHECKPOINT_PATH)
#   EVAL_CHECKPOINT_PATH  checkpoint (default TRIFOCAL_CHECKPOINT_PATH / GT_CHECKPOINT_PATH by config)
#   EVAL_DATA         remote (default, the config's dataset_basepath) | local (local_dataset_basepath or LOCAL_DATA_ROOT)
#                     | mirror (a local copy made by 16_mirror_split.sh: MIRROR_DIR, else the newest complete mirror
#                     for this config / split / SPLIT_SHA under MIRROR_ROOT, default artifacts/data_mirror)
#   EVAL_SPLIT        split (default TEST; local test data: TINY_VAL)
#   EVAL_SEQUENCES    a number (the first N) or comma-separated names (default 1); EVAL_FRAMES frames each (default 20)
#   EVAL_LEVEL        explain (default: everything the FP Backtrace needs) | detailed | standard | minimal | full
#   SPLIT_SHA         only recordings of these Loomy split SHAs (comma-separated; full or >= 7-char prefix)
#   EVAL_WORKERS      DataLoader workers (default 0; frames are kept in sequence order, needs EVAL_FRAMES)
#   EVAL_PARALLEL     batch size: sequences at once (default auto = the config's eval batch_size_val, e.g. 8; a
#                     number sets it; never more than the sequences asked for). Levels minimal..full run them in
#                     ONE model forward (one sequence per batch slot, as the reference evaluates); explain, patches
#                     and head inputs need one frame per forward, so they run that many captures side by side on
#                     their own share of the recordings (auto there: lowered to free GPU memory / RAM), merged
#                     into one bundle <run id>.
#   EVAL_BATCH_MODE   auto (default, as above) | model (refuse when the level cannot batch) | processes (always
#                     captures side by side)
#   EVAL_VRAM_PER_CAPTURE_MB / EVAL_RAM_PER_CAPTURE_MB   memory per capture for auto (default 3000 / 6000)
#   EVAL_HEAD_INPUTS  1 = also save the fusion-head inputs of every frame (artifacts/runs/<run id>/head_inputs/):
#                     27_head_replay.sh then re-runs only the head with changed settings (large: MBs per frame)
#   EVAL_POINTS       1 = also store the lidar / radar point clouds (Sensor Player: queries and detections on the
#                     real points; larger bundle, lidar capped by EVAL_MAX_LIDAR_POINTS, default 120000)
#   EVAL_PATCHES      1 = feature patches (camera crops, lidar / radar windows, feature-map patches at the sample
#                     points of the selected slots: FP Backtrace "What it saw", Sampling Microscope)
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
  mirror)  # 16_mirror_split.sh: --data_root / --dataset_name (/ local version) of the mirror, from its manifest
    if [ -n "${MIRROR_DIR:-}" ]; then
      _margs="$(PYTHONPATH="$WS/adapters/capture" "$GTVAL_PYTHON" -B -m gtdebug_capture.mirror \
        --capture-args "$MIRROR_DIR")" || exit 2
    else
      _margs="$(PYTHONPATH="$WS/adapters/capture" "$GTVAL_PYTHON" -B -m gtdebug_capture.mirror --capture-args-for \
        --config_name "$CONFIG" --split "${EVAL_SPLIT:-TEST}" ${SPLIT_SHA:+--split_sha "$SPLIT_SHA"} \
        ${MIRROR_ROOT:+--root "$MIRROR_ROOT"})" || exit 2
    fi
    # one option per line (a path with spaces stays one word; a trailing CR of a Windows python is dropped)
    _cr="$(printf '\r')"
    while IFS= read -r _a; do
      _a="${_a%"$_cr"}"
      if [ -n "$_a" ]; then set -- "$@" "$_a"; fi
    done <<MIRROR_ARGS
$_margs
MIRROR_ARGS
    echo "data: local mirror: $(printf '%s ' "$_margs" | tr '\n' ' ')" ;;
  *) echo "$(basename "$0"): EVAL_DATA must be remote, local or mirror" >&2; exit 2 ;;
esac
if [ -n "${SPLIT_SHA:-}" ]; then set -- "$@" --split_sha "$SPLIT_SHA"; fi
if [ "${EVAL_WORKERS:-0}" != "0" ]; then set -- "$@" --num_workers "$EVAL_WORKERS"; fi
if [ "${EVAL_POINTS:-0}" = "1" ]; then set -- "$@" --sensor-points --max_lidar_points "${EVAL_MAX_LIDAR_POINTS:-120000}"; fi
if [ "${EVAL_PATCHES:-0}" = "1" ]; then set -- "$@" --patches; fi
if [ "${EVAL_HEAD_INPUTS:-0}" = "1" ]; then set -- "$@" --save-head-inputs; fi
CAPTURE_PARALLEL="${EVAL_PARALLEL:-auto}"
CAPTURE_BATCH_MODE="${EVAL_BATCH_MODE:-auto}"
CAPTURE_VRAM_PER_MB="${EVAL_VRAM_PER_CAPTURE_MB:-}"
CAPTURE_RAM_PER_MB="${EVAL_RAM_PER_CAPTURE_MB:-}"
capture "$@"
echo "open it: sh commands/60_workbench.sh   then the Detections tab, run $RUN_ID"
