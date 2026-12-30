#!/usr/bin/env sh
# GPU, WITH checkpoint: ready-made target check of the batched eval, no arguments needed. Same setup as the owner's
# Run Control test that used to hang at 292/300 frames: local data, TEST split, 10 sequences x 30 frames, level full,
# batch auto (the config's eval batch size), DataLoader workers 0, profiling L0 (report in <run>/profile/report.html).
# Expected: the run ends by itself; the log shows [status] lines and a [summary] line with the stop reason and any
# frame shortfall ("Loomy reported N dropped frames" when the loader dropped frames). Open the run in the workbench.
# Every value is only a default: set the EVAL_* variable to change it (see 25_eval_capture.sh), e.g.
#   EVAL_WORKERS=6 sh commands/29_target_eval.sh
# Needs LOCAL_DATA_ROOT (or the config's local data) and TRIFOCAL_CHECKPOINT_PATH / EVAL_CHECKPOINT_PATH in env.local.sh.
: "${EVAL_DATA:=local}" "${EVAL_SPLIT:=TEST}" "${EVAL_SEQUENCES:=10}" "${EVAL_FRAMES:=30}" "${EVAL_LEVEL:=full}"
: "${EVAL_PARALLEL:=auto}" "${EVAL_WORKERS:=0}" "${EVAL_PROFILE:=L0}"
: "${EVAL_RUN_ID:=target_eval_$(date +%Y_%m_%d_%H%M%S)}"
export EVAL_AEB_REPORT="${EVAL_AEB_REPORT-1}"   # surrogate AEB report of the new run afterwards (25_eval_capture.sh; 0 = off)
export EVAL_DATA EVAL_SPLIT EVAL_SEQUENCES EVAL_FRAMES EVAL_LEVEL EVAL_PARALLEL EVAL_WORKERS EVAL_PROFILE EVAL_RUN_ID
echo "target eval: data=$EVAL_DATA split=$EVAL_SPLIT ${EVAL_SEQUENCES} seq x ${EVAL_FRAMES} frames level=$EVAL_LEVEL" \
     "batch=$EVAL_PARALLEL workers=$EVAL_WORKERS profile=$EVAL_PROFILE run=$EVAL_RUN_ID"
exec sh "$(dirname "$0")/25_eval_capture.sh" "$@"
