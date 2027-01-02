#!/usr/bin/env sh
# GPU, WITH checkpoint: head-only re-run of a full evaluation with changed settings (W28). The full run must have
# saved its head inputs (25_eval_capture.sh with EVAL_HEAD_INPUTS=1). Loads the same checkpoint, runs ONLY the fusion
# head + box decoder on the saved inputs (memory chained frame to frame from each sequence's saved start state) and
# writes a new run artifacts/runs/<HR_RUN_ID>: open it in Compare against the full run. Minutes instead of a full run.
#   HR_FROM_RUN        the full run (artifacts/runs/<id>) with head_inputs/        (required)
#   HR_PRESET          none (parity check: must reproduce the full run) | fewer_queries | drop_camera | drop_lidar |
#                      drop_radar | radar_off | ego_off | ego_no_yaw | ego_no_translation | no_memory | fewer_tracked   (default none)
#   HR_KEEP_QUERIES    fewer_queries: learned queries that stay on (the rest are switched off); fewer_tracked: how many are carried over
#   HR_CHANGES         optional JSON list of What-if interventions added after the preset, e.g.
#                      '[{"op":"top_k","value":100},{"op":"drop_input","target":"radar"}]'
#   HR_SEQUENCES       optional comma-separated sequence ids (default every saved sequence)
#   HR_RUN_ID          name of the new run (default <HR_FROM_RUN>__hr_<time>)
#   EVAL_CHECKPOINT_PATH  default: the checkpoint the full run used (sha256 must match)
. "$(dirname "$0")/_common.sh"
use_model_python
if [ -z "${HR_FROM_RUN:-}" ]; then
  echo "$(basename "$0"): set HR_FROM_RUN (a run evaluated with EVAL_HEAD_INPUTS=1)" >&2
  exit 2
fi
if [ ! -f "$WS/artifacts/runs/$HR_FROM_RUN/head_inputs/head_inputs.json" ]; then
  echo "$(basename "$0"): artifacts/runs/$HR_FROM_RUN has no saved head inputs: evaluate it with EVAL_HEAD_INPUTS=1" >&2
  exit 2
fi
_ref="$(reference_path)"
if [ -z "$_ref" ]; then
  echo "$(basename "$0"): set the reference path (config/reference_project.local.toml or GTDEBUG_REFERENCE_PATH)" >&2
  exit 2
fi
set -- --from-run "$HR_FROM_RUN" --preset "${HR_PRESET:-none}" "$@"
if [ -n "${HR_KEEP_QUERIES:-}" ]; then set -- "$@" --keep "$HR_KEEP_QUERIES"; fi
if [ -n "${HR_CHANGES:-}" ]; then set -- "$@" --changes "$HR_CHANGES"; fi
if [ -n "${HR_SEQUENCES:-}" ]; then set -- "$@" --seq "$HR_SEQUENCES"; fi
if [ -n "${EVAL_CHECKPOINT_PATH:-}" ]; then set -- "$@" --checkpoint "$EVAL_CHECKPOINT_PATH"; fi
RUN_ID="${HR_RUN_ID:-${HR_FROM_RUN}__hr_$(date +%Y_%m_%d_%H%M%S)}"
set -- "$@" --run_id "$RUN_ID"
_pp="${PYTHONPATH:-}"
for _s in xtorch_usecases/src xtorch/src xtorch_common/src xtorch_extensions/src xcontract/src xusecases/src \
          loomy/src loomy_usecases/src evil/src; do
  if [ -d "$_ref/$_s" ]; then _pp="${_pp:+$_pp:}$_ref/$_s"; fi
done
_pp="$_pp:$WS/adapters/capture:$WS/adapters/live"
start_run
BUNDLE_DIR="$WS/artifacts/runs/$RUN_ID"; export BUNDLE_DIR
echo "$BUNDLE_DIR" > "$RUN_DIR/bundle_path.txt"; ln -sfn "$BUNDLE_DIR" "$RUN_DIR/bundle" 2>/dev/null || true
echo "+ python -B -m gtdebug_live.head_replay $*" | tee -a "$LOG"
PYTHONPATH="$_pp" GTDEBUG_REFERENCE_PATH="$_ref" PYTHONDONTWRITEBYTECODE=1 \
  logged "$GTVAL_PYTHON" -B -m gtdebug_live.head_replay "$@"
echo "open it: sh commands/60_workbench.sh   then the Detections tab, run $RUN_ID"
