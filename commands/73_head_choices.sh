#!/usr/bin/env sh
# GPU, WITH checkpoint: is the tracking worth it? One captured run again without tracked queries, with half, a quarter and an eighth
# of them, and without the own motion (all, turning, travel): one table of what is found at the same number of false boxes.
# Only the detection head runs again. The run must have saved its head inputs (25_eval_capture.sh with EVAL_HEAD_INPUTS=1).
# Every variant stays as a run for Compare; calling it again goes on and repeats nothing. Guide: features/head_choices.md
#   HC_FROM_RUN      the full run (artifacts/runs/<id>) with head_inputs/        (required)
#   HC_KEEP          numbers of tracked queries to try, e.g. 128,64,32            (default half, a quarter, an eighth)
#   HC_SEQUENCES     optional comma-separated sequence ids (default every saved sequence)
#   EVAL_CHECKPOINT_PATH  default: the checkpoint the full run used (sha256 must match)
. "$(dirname "$0")/_common.sh"
use_model_python
need HC_FROM_RUN
_ref="$(reference_path)"
if [ -z "$_ref" ]; then
  echo "$(basename "$0"): set the model project in Settings > Paths & variables > Model project (or GTDEBUG_REFERENCE_PATH)" >&2
  exit 2
fi
start_run
PYTHONPATH="$(capture_pythonpath "$_ref")"
GTDEBUG_REFERENCE_PATH="$_ref"
PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH GTDEBUG_REFERENCE_PATH PYTHONDONTWRITEBYTECODE
logged "$GTVAL_PYTHON" -B -m gtdebug_live.choices --from-run "$HC_FROM_RUN" --runs "$WS/artifacts/runs" \
  --out "$WS/artifacts/head_choices" --python "$GTVAL_PYTHON" --keep "${HC_KEEP:-}" --seq "${HC_SEQUENCES:-}" \
  --checkpoint "${EVAL_CHECKPOINT_PATH:-}"
