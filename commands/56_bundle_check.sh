#!/usr/bin/env sh
# No GPU, no torch: check capture bundles against the workbench's schema rules (every frame), one line per broken
# rule with frame count and an example. For "SchemaError" in the workbench or in validation S2 open_cap_*.
# Writes into its run folder: log.txt (the result), bundle_check.json (everything), <bundle>_frame_head.txt (the
# start of the first failing frame: frame JSON only, no images / tensors). Send these to get it fixed.
#   sh commands/56_bundle_check.sh                    the captures of the newest validation (artifacts/runs/gpuval_*)
#   sh commands/56_bundle_check.sh <name> [<name>..]  a bundle, or a validation work folder (all its cap_* captures);
#                                                     name = folder in artifacts/runs, or a path
. "$(dirname "$0")/_common.sh"
use_workspace_python
RUNS="$WS/artifacts/runs"
if [ $# -eq 1 ] && [ -z "$1" ]; then shift; fi
if [ $# -eq 0 ]; then
  # the newest validation work folder that has captures
  for _d in $(ls -1dt "$RUNS"/gpuval_* 2>/dev/null); do
    if ls -d "$_d"/cap_* >/dev/null 2>&1; then set -- "$_d"; break; fi
  done
  if [ $# -eq 0 ]; then
    echo "no validation captures found (artifacts/runs/gpuval_*/cap_*); name a bundle: sh commands/56_bundle_check.sh <run id>" >&2
    exit 2
  fi
fi
# names -> bundle folders (a work folder expands to its cap_* bundles)
_n=$#
_i=0
while [ "$_i" -lt "$_n" ]; do
  _a="$1"
  shift
  _i=$((_i + 1))
  [ -n "$_a" ] || continue
  case "$_a" in
    */*) _p="$_a" ;;
    *) _p="$RUNS/$_a" ;;
  esac
  if [ -f "$_p/manifest.json" ]; then
    set -- "$@" "$_p"
  else
    _found=0
    for _c in "$_p"/cap_*; do
      if [ -f "$_c/manifest.json" ]; then set -- "$@" "$_c"; _found=1; fi
    done
    if [ "$_found" = 0 ]; then echo "not a bundle and no cap_* bundles in it: $_p" >&2; exit 2; fi
  fi
done
start_run
echo "+ python -B tools/validate/bundle_check.py $* --save $RUN_DIR" | tee -a "$LOG"
logged "$GTVAL_PYTHON" -I -B "$WS/tools/validate/bundle_check.py" "$@" --save "$RUN_DIR"
