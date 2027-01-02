#!/usr/bin/env sh
# GPU, WITH the checkpoints of a recorded training: what does every saved checkpoint find on the same unseen validation recordings?
# A fixed list of recordings (drawn once by hash) goes through the capture tool once per checkpoint; each capture is a run
# <training>_step_<n> for Compare. Result: artifacts/training_records/<training>/heldout/result.json. Only validation data: the test
# part and recordings the training has seen are refused. Calling it again goes on and repeats nothing. Guide: features/check_checkpoints.md
#   HO_TRAINING      name (or folder) of a recorded training with checkpoints        (required)
#   HO_MODE          rehearse (default: 2 recordings, 5 frames, first and last checkpoint) | all
#   HO_DATA          local dataset folder with the validation part (default LOCAL_DATA_ROOT)
#   HO_DATASET_NAME  HO_DATASET_VERSION   the dataset (defaults dyo_ground_truth 14); what the training was given wins
#   HO_RECORDINGS (30)  HO_FRAMES (40 per recording)   for "all"
#   HO_STEPS         steps to check, e.g. 0,300,1000 (default every saved one)
#   HO_FALSE_PER_FRAME  false boxes per frame to compare at (default as the first step that has enough boxes)
#   HO_CONFIG        only for a training that did not write its config down
#   HO_PARALLEL      recordings side by side in one model forward (default auto)
. "$(dirname "$0")/_common.sh"
use_model_python
need HO_TRAINING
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
logged "$GTVAL_PYTHON" -B "$WS/tools/training_recorder/heldout.py" --training "$HO_TRAINING" \
  --root "$WS/artifacts/training_records" --runs "$WS/artifacts/runs" --command-runs "$COMMAND_RUNS_ROOT" --python "$GTVAL_PYTHON" --mode "${HO_MODE:-rehearse}" \
  --data "${HO_DATA:-${LOCAL_DATA_ROOT:-}}" --dataset-name "${HO_DATASET_NAME:-dyo_ground_truth}" \
  --dataset-version "${HO_DATASET_VERSION:-14}" --recordings "${HO_RECORDINGS:-30}" \
  --frames "${HO_FRAMES:-40}" --steps "${HO_STEPS:-}" --false-per-frame "${HO_FALSE_PER_FRAME:-}" \
  --config "${HO_CONFIG:-sparse_detection_temporal_1v5r_loomy_trifocal}" --parallel "${HO_PARALLEL:-auto}"
