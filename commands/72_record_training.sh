#!/usr/bin/env sh
# GPU: a SHORT training of the model project with the recorder on: what the detection head does while it learns.
# Nothing of the project is changed and nothing is sent anywhere. Result: workbench tab "Head in training".
#   TRAIN_MODE        smoke (default, 20 steps: does everything work?) | finetune (1000 steps) | night (TRAIN_HOURS)
#   TRAIN_CONFIG      config (default as everywhere: 1v5r trifocal; for the ground-truth model pick its config)
#   TRAIN_CHECKPOINT  weights to start from (finetune: required; empty = new weights)
#   TRAIN_DATA        local dataset folder (empty = where the config reads from); only TRAIN is read
#   TRAIN_NAME  TRAIN_STEPS  TRAIN_HOURS (night, default 8)  TRAIN_BATCH  TRAIN_WORKERS  TRAIN_LR   empty = the config's own
#   TRAIN_EVERY       look at one batch each so many updates        TRAIN_SAVE_STEPS  checkpoints, e.g. 0,100,300,1000
#   TRAIN_DATASET_NAME  TRAIN_DATASET_VERSIONS (TRAIN,VAL e.g. 13,14)   TRAIN_EXTRA  more overrides, separated by spaces
#   TRAIN_SEED        fixes the start weights and the order of the data (empty = another order each run)
#   TRAIN_LEDGER      1 (default) = also write down every batch (start check, recordings, losses per frame); 0 = off
#   TRAIN_LEDGER_PARTS all (default) | none | some of slices,time,signal,print (what is written beside the batches)
#   TRAIN_DRY_RUN=1   only show the command
. "$(dirname "$0")/_common.sh"
use_model_python
_ref="$(reference_path)"
if [ -z "$_ref" ]; then
  echo "$(basename "$0"): set the model project in Settings > Paths & variables > Model project (or GTDEBUG_REFERENCE_PATH)" >&2
  exit 2
fi
start_run
PYTHONPATH="$(capture_pythonpath "$_ref")"
export PYTHONPATH
if [ "${TRAIN_DRY_RUN:-}" = 1 ]; then set -- --dry-run; else set --; fi
if [ -n "${TRAIN_SAVE_STEPS:-}" ]; then set -- "$@" --checkpoint-steps "$TRAIN_SAVE_STEPS"; fi
case "${TRAIN_LEDGER-1}" in ""|0) set -- "$@" --no-ledger ;; esac
logged "$GTVAL_PYTHON" -B "$WS/tools/training_recorder/run.py" --mode "${TRAIN_MODE:-smoke}" --name "${TRAIN_NAME:-}" \
  --root "$WS/artifacts/training_records" --reference "$_ref" --python "$GTVAL_PYTHON" \
  --config "${TRAIN_CONFIG:-sparse_detection_temporal_1v5r_loomy_trifocal}" --checkpoint "${TRAIN_CHECKPOINT:-}" \
  --data "${TRAIN_DATA:-}" --dataset-name "${TRAIN_DATASET_NAME:-}" --versions "${TRAIN_DATASET_VERSIONS:-}" \
  --steps "${TRAIN_STEPS:-}" --hours "${TRAIN_HOURS:-8}" --batch "${TRAIN_BATCH:-}" --workers "${TRAIN_WORKERS:-}" \
  --learning-rate "${TRAIN_LR:-}" --every "${TRAIN_EVERY:-}" --extra "${TRAIN_EXTRA:-}" --seed "${TRAIN_SEED:-}" \
  --ledger-parts "${TRAIN_LEDGER_PARTS:-all}" "$@"
