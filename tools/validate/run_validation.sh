#!/usr/bin/env sh
# One command for the GPU / Linux validation of the GT Research Workspace (docs/runbooks/GPU_VALIDATION.md).
#
#   tools/validate/run_validation.sh --checkpoint /ckpt/gt.ckpt --data-root ~/GT_Research_Workspace/artifacts/data/dyo_ground_truth_loomy
#   tools/validate/run_validation.sh --checkpoint ... --quick --bundle-report
#   tools/validate/run_validation.sh --dry-run
#
# The interpreter is the model environment's python (torch + the reference's requirements): $GTVAL_PYTHON, else the
# active virtualenv, else `python` / `python3` on PATH. The validator itself is stdlib only; it runs from the
# workspace root and never writes into the reference (integrity snapshot before, verify after).
# POSIX sh (works when called as `sh run_validation.sh`, `bash …`, or directly). Do not run it with python
# (python would report "invalid syntax" on the first shell line) and do not `source` it.
set -u

# refuse to be sourced: `exec` below would replace the caller's shell
case "${0##*/}" in
  run_validation.sh) ;;
  *) if [ -z "${GTVAL_ALLOW_SOURCED:-}" ]; then
       echo "run_validation.sh: run it (sh tools/validate/run_validation.sh ...), don't source it" >&2
       return 2 2>/dev/null || exit 2
     fi ;;
esac

# workspace root: from this script's path, else git, else the current directory (verified below)
HERE="$(cd "$(dirname "$0")" 2>/dev/null && pwd)"
if [ -n "$HERE" ] && [ -f "$HERE/validate_gpu.py" ]; then
  WS="$(cd "$HERE/../.." && pwd)"
else
  WS="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
fi
if [ ! -f "$WS/tools/validate/validate_gpu.py" ]; then
  echo "run_validation.sh: cannot find the workspace (tools/validate/validate_gpu.py) from $0 or $(pwd)" >&2
  exit 2
fi
cd "$WS" || exit 2

PY="${GTVAL_PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
    PY="$VIRTUAL_ENV/bin/python"
  elif command -v python >/dev/null 2>&1; then
    PY="python"
  else
    PY="python3"
  fi
fi
export PYTHONDONTWRITEBYTECODE=1
echo "validator python: $(command -v "$PY" || echo "$PY")   workspace: $WS"
if [ -n "${PROFILER_OUT:-}" ]; then   # RUN_PROFILER=1 (commands/_common.sh): the profile goes into this folder
  _out="$PROFILER_OUT"
  unset PROFILER_OUT
  exec "$PY" -B tools/profiling/sampler.py --out "$_out" -- tools/validate/validate_gpu.py "$@"
fi
exec "$PY" -B tools/validate/validate_gpu.py "$@"
