#!/usr/bin/env sh
# GPU: does the capture still give the same results as an older version? Runs the same small captures with both and
# compares the bundles. Writes only below artifacts/runs (ids ab_*) and one extra checkout next to this one.
#   sh tools/dev/capture_ab.sh [OLD_COMMIT]      default 7de8751, the last version before the capture restructuring
#   AB_CASES="std explain radar batch"           cases to run (scene is added when EVAL_SCENE is set)
#   AB_FRAMES=20
# The old version runs "std" twice: that difference is the GPU's own noise, the yardstick for the others.
# Uses commands/env.local.sh (checkpoint, data) and config/reference_project.local.toml of this checkout.
# Remove afterwards:  git worktree remove --force ../<this folder>_ab_old
set -eu
WS="$(cd "$(dirname "$0")/../.." && pwd)"
OLD_REV="${1:-7de8751}"
OLD="${WS}_ab_old"
STAMP="$(date +%m%dT%H%M%S)"
CASES="${AB_CASES:-std explain radar batch${EVAL_SCENE:+ scene}}"
[ -d "$OLD" ] || git -C "$WS" worktree add --detach "$OLD" "$OLD_REV"
want="$(git -C "$WS" rev-parse "$OLD_REV^{commit}")"
if [ "$(git -C "$OLD" rev-parse HEAD)" != "$want" ]; then
  echo "capture_ab: $OLD is not at $OLD_REV; remove it first: git worktree remove --force $OLD" >&2
  exit 2
fi
for f in commands/env.local.sh config/reference_project.local.toml; do
  if [ -f "$WS/$f" ]; then cp -p "$WS/$f" "$OLD/$f"; fi
done
PY="${GTVAL_PYTHON:-}"
if [ -x "$WS/.venv/bin/python" ]; then PY="$WS/.venv/bin/python"; fi
PY="${PY:-python3}"

run() {  # run ROOT RUN_ID CASE; the listed names win over env.local.sh (commands/_common.sh)
  (
    EVAL_RUN_ID="$2"; EVAL_PARALLEL=1; EVAL_SEQUENCES=2; EVAL_FRAMES="${AB_FRAMES:-20}"; EVAL_AEB_REPORT=0
    EVAL_LEVEL=standard; EVAL_HEAD_INPUTS=0; EVAL_RADAR_FRAMES=; EVAL_RADAR_FILTER=
    case "$3" in
      explain) EVAL_LEVEL=explain; EVAL_HEAD_INPUTS=1 ;;
      radar) EVAL_RADAR_FRAMES=3; EVAL_RADAR_FILTER='rcs < -20' ;;
      batch) EVAL_PARALLEL=2 ;;
      scene) EVAL_DATA=scene; EVAL_LEVEL=detailed; EVAL_SEQUENCES=; export EVAL_DATA ;;
    esac
    GTWB_LAUNCH_VARS="EVAL_RUN_ID EVAL_PARALLEL EVAL_SEQUENCES EVAL_FRAMES EVAL_AEB_REPORT EVAL_LEVEL EVAL_HEAD_INPUTS EVAL_RADAR_FRAMES EVAL_RADAR_FILTER"
    if [ "$3" = scene ]; then GTWB_LAUNCH_VARS="$GTWB_LAUNCH_VARS EVAL_DATA EVAL_SCENE"; fi
    export GTWB_LAUNCH_VARS EVAL_RUN_ID EVAL_PARALLEL EVAL_SEQUENCES EVAL_FRAMES EVAL_AEB_REPORT EVAL_LEVEL \
      EVAL_HEAD_INPUTS EVAL_RADAR_FRAMES EVAL_RADAR_FILTER
    cd "$1" && sh commands/25_eval_capture.sh --deterministic
  )
}

compare() {  # compare LABEL A B
  echo "== $1"
  if "$PY" -B "$WS/tools/dev/bundle_diff.py" "$2" "$3" --ignore-run-id --max 5; then echo "RESULT $1: identical"
  else echo "RESULT $1: DIFFERENT"; fi
  PYTHONPATH="$WS/adapters/capture" "$PY" -B -m gtdebug_capture.compare_bundles "$2" "$3" || true
}

for c in $CASES; do
  run "$OLD" "ab_${STAMP}_old_$c" "$c"
  run "$WS" "ab_${STAMP}_new_$c" "$c"
done
run "$OLD" "ab_${STAMP}_noise" std
o="$OLD/artifacts/runs/ab_${STAMP}"
n="$WS/artifacts/runs/ab_${STAMP}"
case " $CASES " in *" std "*) compare "noise (old against old)" "${o}_old_std" "${o}_noise" ;; esac
for c in $CASES; do compare "$c" "${o}_old_$c" "${n}_new_$c"; done
