#!/usr/bin/env sh
# NO checkpoint, NO GPU, no download, model environment: the data sources of one config (gtdebug_capture.data_source),
# for Run Control's Source panel (as loomy_browser's azure / local switch). Prints ONE line
# "GTDEBUG_DATA_SOURCE {json}": the remote (Azure) base path, dataset name and versions; the local base path (the
# config's local_dataset_basepath, or LOCAL_DATA_ROOT) and which splits it holds on this machine; the complete
# mirrors per split (16_mirror_split.sh). No run folder is made.
#   DS_CONFIG        config (default EVAL_CONFIG, else the 1v5r trifocal)
#   LOCAL_DATA_ROOT  local folder to look at instead of the config's local_dataset_basepath
#   SPLIT_SHA        only mirrors that hold these split SHAs (as 25_eval_capture.sh picks one)
#   MIRROR_DIR       the mirror a capture would use (as 25_eval_capture.sh), instead of searching MIRROR_ROOT
#   MIRROR_ROOT      root of the mirrors (default <workspace>/artifacts/data_mirror)
. "$(dirname "$0")/_common.sh"
use_model_python
CONFIG="${DS_CONFIG:-${EVAL_CONFIG:-sparse_detection_temporal_1v5r_loomy_trifocal}}"
_ref="$(reference_path)"
if [ -z "$_ref" ]; then
  echo "$(basename "$0"): set the reference path (config/reference_project.local.toml or GTDEBUG_REFERENCE_PATH)" >&2
  exit 2
fi
_pp="${PYTHONPATH:-}"
for _s in xtorch_usecases/src xtorch/src xtorch_common/src xtorch_extensions/src xcontract/src xusecases/src \
          loomy/src loomy_usecases/src evil/src; do
  if [ -d "$_ref/$_s" ]; then _pp="${_pp:+$_pp:}$_ref/$_s"; fi
done
_pp="$_pp:$WS/adapters/capture"
set -- --config_name "$CONFIG"
if [ -n "${LOCAL_DATA_ROOT:-}" ]; then set -- "$@" --data_root "$LOCAL_DATA_ROOT"; fi
if [ -n "${MIRROR_ROOT:-}" ]; then set -- "$@" --mirror_root "$MIRROR_ROOT"; fi
if [ -n "${SPLIT_SHA:-}" ]; then set -- "$@" --split_sha "$SPLIT_SHA"; fi
if [ -n "${MIRROR_DIR:-}" ]; then set -- "$@" --mirror_dir "$MIRROR_DIR"; fi
PYTHONPATH="$_pp" GTDEBUG_REFERENCE_PATH="$_ref" PYTHONDONTWRITEBYTECODE=1 \
  "$GTVAL_PYTHON" -B -m gtdebug_capture.data_source "$@"
