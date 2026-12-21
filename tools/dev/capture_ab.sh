#!/usr/bin/env sh
# GPU: does the capture still give the same results as an older version? Runs the same small captures with both and
# compares the bundles. Writes only below artifacts/runs (ids ab_*) and one extra checkout next to this one.
#   sh tools/dev/capture_ab.sh [OLD_COMMIT]      default 7de8751, the last version before the capture restructuring
#   AB_CASES="std explain radar batch"           cases to run (scene is added when EVAL_SCENE is set)
#   AB_FRAMES=20
# The old version runs "std" twice: that difference is the GPU's own noise, the yardstick for the others.
# Exit code: 0 all identical, 1 a case differs (compare it with the noise), 2 a run is empty or unreadable.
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
# a PYTHONPATH that names an adapters folder (shell or env.local.sh) would load that version in both trees: drop those
# entries in the old checkout; loaded_from below checks both
cat >> "$OLD/commands/env.local.sh" <<'EOT'

PYTHONPATH="$(printf '%s\n' "${PYTHONPATH:-}" | tr ':' '\n' | grep -vE '/adapters/(capture|live|perfkit)/*$' | paste -sd: -)"
export PYTHONPATH
EOT
PY="${GTVAL_PYTHON:-}"
if [ -x "$WS/.venv/bin/python" ]; then PY="$WS/.venv/bin/python"; fi
PY="${PY:-python3}"

loaded_from() {  # stop unless ROOT really captures with its own code (same setup as commands/25_eval_capture.sh)
  _got="$(sh -c '. "$(dirname "$0")/_common.sh"; use_model_python >&2
    PYTHONPATH="$(capture_pythonpath "$(reference_path)")" "$GTVAL_PYTHON" -B -c "import gtdebug_capture as g; print(g.__file__)"' \
    "$1/commands/capture_ab" | tail -n 1)"
  echo "capture code: $_got"
  case "$_got" in
    "$1"/adapters/capture/*) ;;
    *) echo "capture_ab: $1 would run the capture from $_got; remove that folder from PYTHONPATH" >&2; exit 2 ;;
  esac
}

frames() {  # number of frames in a bundle, 0 when it cannot be read
  "$PY" -c 'import json, sys
try:
    print(sum(len(s["frames"]) for s in json.load(open(sys.argv[1] + "/manifest.json", encoding="utf-8"))["sequences"]))
except (OSError, ValueError, KeyError, TypeError):
    print(0)' "$1"
}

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
  _na="$(frames "$2")"; _nb="$(frames "$3")"
  if [ "$_na" -eq 0 ] || [ "$_nb" -eq 0 ]; then
    echo "RESULT $1: INVALID, nothing was compared (frames: $_na and $_nb); check the data settings"
    STATUS=2
    return 0
  fi
  _rc=0   # the integrity baseline differs between the checkouts, it says nothing about the capture
  "$PY" -B "$WS/tools/dev/bundle_diff.py" "$2" "$3" --ignore-run-id --max 20 \
    --ignore-field manifest.json:source.reference_baseline_manifest_sha256 || _rc=$?
  case "$_rc" in
    0) echo "RESULT $1: identical ($_na frames)" ;;
    1) echo "RESULT $1: DIFFERENT ($_na and $_nb frames)"
       if [ "$1" != "$NOISE" ] && [ "$STATUS" -eq 0 ]; then STATUS=1; fi ;;
    *) echo "RESULT $1: ERROR, the bundles could not be read"; STATUS=2 ;;
  esac
  PYTHONPATH="$WS/adapters/capture" "$PY" -B -m gtdebug_capture.compare_bundles "$2" "$3" || true
}

STATUS=0
NOISE="noise (old against old)"
loaded_from "$OLD"
loaded_from "$WS"
for c in $CASES; do
  run "$OLD" "ab_${STAMP}_old_$c" "$c"
  run "$WS" "ab_${STAMP}_new_$c" "$c"
done
run "$OLD" "ab_${STAMP}_noise" std
o="$OLD/artifacts/runs/ab_${STAMP}"
n="$WS/artifacts/runs/ab_${STAMP}"
case " $CASES " in *" std "*) compare "$NOISE" "${o}_old_std" "${o}_noise" ;; esac
for c in $CASES; do compare "$c" "${o}_old_$c" "${n}_new_$c"; done
exit "$STATUS"
