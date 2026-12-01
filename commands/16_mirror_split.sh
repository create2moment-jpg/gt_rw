#!/usr/bin/env sh
# NO checkpoint, model environment, Azure access: local mirror of a remote Loomy split or of some split SHAs (W33
# step 4: download once, evaluate many times; gtdebug_capture.mirror). DEFAULT IS A DRY RUN: it prints the dataset,
# version, partitions, recordings and the target folder. MIRROR_RUN=1 downloads the catalog and the raw data with the
# reference's Loomy downloader. A second run with the same request reuses the mirror (no download).
# Afterwards evaluate on it with:  EVAL_DATA=mirror sh commands/25_eval_capture.sh   (same config, split, SPLIT_SHA)
#   MIRROR_CONFIG       config whose REMOTE dataset is mirrored (default EVAL_CONFIG, else the 1v5r trifocal)
#   REMOTE_SPLIT        split (default TEST)
#   SPLIT_SHA           split SHAs to mirror (comma-separated, full or >= 7-char prefix); unset = the whole split,
#                       which also needs MIRROR_ALL=1 for MIRROR_RUN=1 (can be terabytes)
#   MIRROR_RUN          1 = download (default: dry run)
#   MIRROR_ROOT         root of the mirror folders (default <workspace>/artifacts/data_mirror, git-ignored); a fast
#                       local NVMe disk is the point. 25_eval_capture.sh looks there too
#   MIRROR_CONCURRENCY  parallel downloads inside Loomy (LOOMY_ASYNC_POOL_NUM_CONCURRENT; Loomy default 4)
. "$(dirname "$0")/_common.sh"
use_model_python
CONFIG="${MIRROR_CONFIG:-${EVAL_CONFIG:-sparse_detection_temporal_1v5r_loomy_trifocal}}"
_ref="$(reference_path)"
if [ -z "$_ref" ]; then
  echo "$(basename "$0"): set the reference path (config/reference_project.local.toml or GTDEBUG_REFERENCE_PATH)" >&2
  exit 2
fi
# the same PYTHONPATH as capture() in _common.sh: the reference */src packages + the workspace adapters
_pp="${PYTHONPATH:-}"
for _s in xtorch_usecases/src xtorch/src xtorch_common/src xtorch_extensions/src xcontract/src xusecases/src \
          loomy/src loomy_usecases/src evil/src; do
  if [ -d "$_ref/$_s" ]; then _pp="${_pp:+$_pp:}$_ref/$_s"; fi
done
_pp="$_pp:$WS/adapters/capture"
set -- --config_name "$CONFIG" --split "${REMOTE_SPLIT:-TEST}" "$@"
if [ -n "${SPLIT_SHA:-}" ]; then set -- "$@" --split_sha "$SPLIT_SHA"; fi
if [ "${MIRROR_ALL:-0}" = "1" ]; then set -- "$@" --all; fi
if [ -n "${MIRROR_ROOT:-}" ]; then set -- "$@" --root "$MIRROR_ROOT"; fi
if [ -n "${MIRROR_CONCURRENCY:-}" ]; then set -- "$@" --concurrency "$MIRROR_CONCURRENCY"; fi
if [ "${MIRROR_RUN:-0}" = "1" ]; then set -- "$@" --run; fi
start_run
echo "+ python -B -m gtdebug_capture.mirror $*" | tee -a "$LOG"
PYTHONPATH="$_pp" GTDEBUG_REFERENCE_PATH="$_ref" PYTHONDONTWRITEBYTECODE=1 \
  logged "$GTVAL_PYTHON" -B -m gtdebug_capture.mirror "$@"
if [ "${MIRROR_RUN:-0}" != "1" ]; then
  echo "dry run only. Download with: MIRROR_RUN=1 sh commands/16_mirror_split.sh"
fi
