#!/usr/bin/env sh
# Open the captures of a validation run (21/31/20/22/30) in the workbench - also while the run is still going.
# The validator writes its captures to artifacts/runs/gpuval_<timestamp>/<capture>/ (r0_standard, explain_fp32,
# explain_bf16, patches, recorder, r1_nomodel, ...); the normal workbench only lists artifacts/runs/<run>.
#   sh commands/61_workbench_validation.sh                  newest validation run
#   sh commands/61_workbench_validation.sh gpuval_20261201_101500
. "$(dirname "$0")/_common.sh"
use_workspace_python
if [ $# -ge 1 ] && [ "${1#-}" = "$1" ]; then
  DIR="$WS/artifacts/runs/$1"
  shift
else
  DIR="$(ls -d "$WS"/artifacts/runs/gpuval_* 2>/dev/null | grep -v '_dry$' | sort | tail -1)"
fi
if [ -z "$DIR" ] || [ ! -d "$DIR" ]; then
  echo "no validation run found (artifacts/runs/gpuval_*); run 20/21/22 first" >&2
  exit 2
fi
echo "validation captures in $DIR:"
for m in "$DIR"/*/manifest.json; do
  [ -f "$m" ] && echo "  $(basename "$(dirname "$m")")"
done
HEARTBEAT_S=0
RUN_PROFILER=0  # a server that runs for days is not a run to measure
set -- --host 127.0.0.1 --runs-dir "$DIR" "$@"
if [ -n "${WORKBENCH_PORT:-}" ]; then set -- "$@" --port "$WORKBENCH_PORT"; fi
echo "+ python -I -B backend/run_backend.py $*"
logged "$GTVAL_PYTHON" -I -B backend/run_backend.py "$@"
