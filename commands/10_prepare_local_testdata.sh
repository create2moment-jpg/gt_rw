#!/usr/bin/env sh
# No GPU needed: copy the reference's 20-frame Loomy test data into the workspace (the source is only read;
# cp -a keeps the dataset's internal symlinks).
. "$(dirname "$0")/_common.sh"
use_workspace_python
REF="$(reference_path)"
if [ -z "$REF" ]; then
  echo "set the reference path (config/reference_project.local.toml or GTDEBUG_REFERENCE_PATH)" >&2
  exit 2
fi
SRC="$REF/xtorch_usecases/tests/xtorch_usecases_tests/test_data/multimodal/dyo_ground_truth_loomy"
DST="${LOCAL_DATA_ROOT:-artifacts/data/dyo_ground_truth_loomy}"
if [ ! -d "$SRC" ]; then
  echo "not found: $SRC" >&2
  exit 2
fi
if [ -e "$DST" ]; then
  echo "already there: $DST"
  exit 0
fi
mkdir -p "$(dirname "$DST")"
cp -a "$SRC" "$DST"
echo "copied to $DST"
