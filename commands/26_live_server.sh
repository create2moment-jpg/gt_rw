#!/usr/bin/env sh
# GPU, WITH checkpoint: the What-if model server (W19, head-only recompute). It loads the model, runs the encoders
# once per frame of the chosen sequences (cached head inputs) and then re-runs only the fusion head for every
# intervention in the What-if tab (engine: model server): drop / scale a sensor or map, clear memory, move or inject
# a query, threshold / top-k / memory size, ego motion / dt. Runs until stopped (Ctrl-C or Run Control's stop).
# Same data options as 25_eval_capture.sh, so the sequence names match an eval run of the same settings:
#   EVAL_CONFIG, EVAL_CHECKPOINT_PATH, EVAL_DATA (remote | local | mirror), EVAL_SPLIT, EVAL_SEQUENCES, EVAL_FRAMES,
#   SPLIT_SHA                 as in 25_eval_capture.sh (frames: how many per sequence get cached head inputs)
#   LIVE_PORT                 port (default 8790 = config/live.toml [live] model_server_url; change both together)
#   LIVE_CACHE_DEVICE         auto (default) | cpu | cuda: where cached head inputs stay between replays
#   LIVE_PRECISION            auto (default) | config | bf16 | fp16 | fp32
# Binds 127.0.0.1 only; writes only below artifacts/live; checks the weights after every intervention.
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
_ref="$(reference_path)"
if [ -z "$_ref" ]; then
  echo "$(basename "$0"): set the reference path (config/reference_project.local.toml or GTDEBUG_REFERENCE_PATH)" >&2
  exit 2
fi
case "${EVAL_FRAMES:-20}" in   # -1 = all frames belongs to 25_eval_capture.sh only: the server caches this many frames
  ''|*[!0-9]*|0) echo "$(basename "$0"): EVAL_FRAMES must be a positive number here (got '${EVAL_FRAMES:-}'; -1 = all frames is for" \
                      "25_eval_capture.sh)" >&2; exit 2 ;;
esac
set -- --config_name "$CONFIG" --checkpoint "$CK" --split "${EVAL_SPLIT:-TEST}" \
  --sequences "${EVAL_SEQUENCES:-1}" --max_frames "${EVAL_FRAMES:-20}" \
  --port "${LIVE_PORT:-8790}" --cache-device "${LIVE_CACHE_DEVICE:-auto}" --live-precision "${LIVE_PRECISION:-auto}" "$@"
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
    _cr="$(printf '\r')"
    while IFS= read -r _a; do
      _a="${_a%"$_cr"}"
      if [ -n "$_a" ]; then set -- "$@" "$_a"; fi
    done <<MIRROR_ARGS
$_margs
MIRROR_ARGS
    echo "data: local mirror: $(printf '%s ' "$_margs" | tr '\n' ' ')" ;;
  scene) echo "$(basename "$0"): EVAL_DATA=scene (raw recordings) is not supported by the What-if model server yet:" \
           "capture with 25_eval_capture.sh EVAL_HEAD_INPUTS=1, then re-run the head with 27_head_replay.sh" >&2; exit 2 ;;
  *) echo "$(basename "$0"): EVAL_DATA must be remote, local or mirror" >&2; exit 2 ;;
esac
if [ -n "${SPLIT_SHA:-}" ]; then set -- "$@" --split_sha "$SPLIT_SHA"; fi
# the same PYTHONPATH as capture(): the reference */src packages + the workspace adapters
_pp="${PYTHONPATH:-}"
for _s in xtorch_usecases/src xtorch/src xtorch_common/src xtorch_extensions/src xcontract/src xusecases/src \
          loomy/src loomy_usecases/src evil/src; do
  if [ -d "$_ref/$_s" ]; then _pp="${_pp:+$_pp:}$_ref/$_s"; fi
done
_pp="$_pp:$WS/adapters/capture:$WS/adapters/live"
start_run
echo "then: workbench What-if tab, 'engine: model server', a run of the same sequences (e.g. 25_eval_capture.sh with the same settings)" | tee -a "$LOG"
echo "+ python -B -m gtdebug_live.run_live_server $*" | tee -a "$LOG"
PYTHONPATH="$_pp" GTDEBUG_REFERENCE_PATH="$_ref" PYTHONDONTWRITEBYTECODE=1 \
  logged "$GTVAL_PYTHON" -B -m gtdebug_live.run_live_server "$@"
