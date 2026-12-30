#!/usr/bin/env sh
# GPU, WITH checkpoint: batch-size bench of the capture (W42, features/profiling.md "Batch-size bench"). Runs the same
# capture as 25_eval_capture.sh for every cell of a matrix (batch x workers x level x profile), a few repeats each, reads
# each run's L0 profile and writes ONE table with the cost and time per stage and a recommendation:
#   artifacts/bench/<tag>/bench.md | bench.html | results/capture_<tag>.json | cells/<cell>/r<n>/profile/report.html
# Only profile/ and manifest.json of each run's bundle are kept (the heavy data is deleted after every run).
#   BENCH_BATCH       frames per model forward, comma-separated (default 1,2,4,8)
#   BENCH_WORKERS     DataLoader workers, comma-separated (default 0,6)
#   BENCH_FRAMES      frames PER SEQUENCE (default 40); a run reads BENCH_SEQUENCES x BENCH_FRAMES frames. Each batch slot is
#                     one sequence stream: with fewer sequences than the batch size some slots hold no kept frame (low
#                     "fill"), the model still runs them and big batches look slow; such cells are never recommended
#   BENCH_SEQUENCES   a number (the first N) or comma-separated names (default: as many as the largest batch; fewer is refused)
#   BENCH_REPEATS     runs per cell (default 3; the spread and the noise band need >= 3); BENCH_WARMUP forwards left out (default 3)
#   BENCH_LEVEL       capture level(s), comma-separated (default minimal; explain / --recorder / --patches cannot batch:
#                     those cells are skipped with the reason)
#   BENCH_PROFILE     L0 (default) | off | off,L0 (off cells give only process time: the profiling cost)
#   BENCH_CONFIG      config (default the 1v5r trifocal; *ground_truth* configs use GT_CHECKPOINT_PATH)
#   BENCH_CHECKPOINT_PATH  checkpoint (default TRIFOCAL_CHECKPOINT_PATH / GT_CHECKPOINT_PATH by config);
#   BENCH_RANDOM_WEIGHTS=1  no checkpoint (plumbing only, the numbers are those of the architecture)
#   BENCH_SPLIT       split (default TEST)
#   BENCH_DATA        local (default: LOCAL_DATA_ROOT or the config's local data; no network in the numbers) | remote
#   BENCH_DEVICE      cuda (default) | cpu
#   BENCH_TIMEOUT_S   seconds per run before it is killed and the cell is recorded as failed (default: 60 + 15 x sequences x
#                     frames, at least 1800). --dry-run prints the worst case (cells x repeats x timeout)
#   BENCH_TAG         name of the bench (default bench_<time>);  BENCH_KEEP_BUNDLES=1  keep the bundles' heavy data
# Extra options on the command line go to tools/bench/capture_bench.py (e.g. --dry-run lists the cells and what is skipped).
# Run it on a quiet GPU and on LOCAL data: other jobs and remote reads change the numbers (features/profiling.md).
. "$(dirname "$0")/_common.sh"
use_model_python
_nu=$#   # the caller's own options (for capture_bench.py): moved to the end below, so they win
CONFIG="${BENCH_CONFIG:-sparse_detection_temporal_1v5r_loomy_trifocal}"
_ref="$(reference_path)"
if [ -z "$_ref" ]; then
  echo "$(basename "$0"): set the reference path (config/reference_project.local.toml or GTDEBUG_REFERENCE_PATH)" >&2
  exit 2
fi
TAG="${BENCH_TAG:-bench_$(date +%Y_%m_%d_%H%M%S)}"
set -- "$@" --config "$CONFIG" --batch "${BENCH_BATCH:-1,2,4,8}" --workers "${BENCH_WORKERS:-0,6}" \
  --max_frames "${BENCH_FRAMES:-40}" --repeats "${BENCH_REPEATS:-3}" --warmup "${BENCH_WARMUP:-3}" \
  --level "${BENCH_LEVEL:-minimal}" --profile "${BENCH_PROFILE:-L0}" \
  --split "${BENCH_SPLIT:-TEST}" --device "${BENCH_DEVICE:-cuda}" ${BENCH_TIMEOUT_S:+--timeout "$BENCH_TIMEOUT_S"} --tag "$TAG" \
  --python "$GTVAL_PYTHON" --pythonpath "$(capture_pythonpath "$_ref")" --reference "$_ref" \
  ${BENCH_SEQUENCES:+--sequences "$BENCH_SEQUENCES"}
if [ "${BENCH_RANDOM_WEIGHTS:-0}" = "1" ]; then
  set -- "$@" --random_weights
else
  case "$CONFIG" in
    *ground_truth*) CK="${BENCH_CHECKPOINT_PATH:-${GT_CHECKPOINT_PATH:-}}" ;;
    *) CK="${BENCH_CHECKPOINT_PATH:-${TRIFOCAL_CHECKPOINT_PATH:-}}" ;;
  esac
  if [ -z "$CK" ]; then
    echo "$(basename "$0"): set BENCH_CHECKPOINT_PATH (or TRIFOCAL_CHECKPOINT_PATH / GT_CHECKPOINT_PATH), or BENCH_RANDOM_WEIGHTS=1" >&2
    exit 2
  fi
  set -- "$@" --checkpoint "$CK"
fi
if [ "${BENCH_KEEP_BUNDLES:-0}" = "1" ]; then set -- "$@" --keep-bundles; fi
case "${BENCH_DATA:-local}" in
  local) if [ -n "${LOCAL_DATA_ROOT:-}" ]; then set -- "$@" --capture-arg=--data_root --capture-arg="$LOCAL_DATA_ROOT"; fi ;;
  remote) set -- "$@" --capture-arg=--overrides --capture-arg=loomy_data_config.use_local_dataset=False ;;
  *) echo "$(basename "$0"): BENCH_DATA must be local or remote" >&2; exit 2 ;;
esac
_i=0
while [ "$_i" -lt "$_nu" ]; do set -- "$@" "$1"; shift; _i=$((_i + 1)); done
start_run
echo "+ python -B tools/bench/capture_bench.py $*" | tee -a "$LOG"
logged "$GTVAL_PYTHON" -B "$WS/tools/bench/capture_bench.py" "$@"
echo "bench report: $WS/artifacts/bench/$TAG/bench.md   (bench.html next to it; per-run reports in cells/)"
