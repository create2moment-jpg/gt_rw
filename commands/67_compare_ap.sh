#!/usr/bin/env sh
# GPU, WITH checkpoint, a few recordings: is OUR AP the project's mAP? It evaluates some recordings once, lets the project calculate its own metrics, calculates
# ours from the same boxes, and prints both per class and distance. 15 to 30 minutes for 24 recordings (longer when the scene facts are not there yet).
#   sh commands/67_compare_ap.sh
# Result: the table at the end of the log, also in <NIGHT_STORE>_ap_check_rehearsal/night_ap_check/ap_check.txt and .json. Nothing of a night is touched.
# Settings: those of 63_overnight.sh for data, model and labels (NIGHT_DATA, NIGHT_STORE, NIGHT_CHECKPOINT, NIGHT_CONFIG, NIGHT_DATASET_NAME, NIGHT_DATASET_VERSION,
# NIGHT_SPLIT, NIGHT_LABELS, RUN_LOG_LEVEL), and
#   NIGHT_COUNT   how many recordings (default 24)
#   NIGHT_BASE    the store with the scene facts, only read. Empty: NIGHT_STORE/scene_facts when it is there, else they are computed for these recordings
# Fixed here: one recording at a time (with more the evaluator drops the ends of some), and every box is stored down to the project's own lowest score.
. "$(dirname "$0")/_common.sh"
case "$0" in /*|?:*) ;; *) exec sh "$WS/commands/$(basename "$0")" "$@" ;; esac   # 63_overnight.sh is read from here and looks beside $0
need NIGHT_DATA
need NIGHT_STORE
NIGHT_STORE="${NIGHT_STORE%/}"
if [ -z "${NIGHT_BASE:-}" ] && [ -d "$NIGHT_STORE/scene_facts" ]; then NIGHT_BASE="$NIGHT_STORE/scene_facts"; fi
NIGHT_BASE="${NIGHT_BASE:-}"
NIGHT_COUNT="${NIGHT_COUNT:-24}"
case "$NIGHT_COUNT" in *[!0-9]*|0) echo "$(basename "$0"): NIGHT_COUNT must be a number from 1" >&2; exit 2 ;; esac
case "$NIGHT_STORE" in *_ap_check) ;; *) NIGHT_STORE="${NIGHT_STORE}_ap_check" ;; esac   # (a detached session starts this script once more)
NIGHT_RUN_NAME=ap_check; NIGHT_AP_CHECK=1; NIGHT_PROJECT_METRICS=1; NIGHT_BATCH=1; NIGHT_CHUNK="$NIGHT_COUNT"; NIGHT_SCORE_MIN=0.00005
NIGHT_RUNS=""; NIGHT_WORK=""; NIGHT_CHECKPOINTS=""; NIGHT_READ_AHEAD=0; RUN_PROFILER=basic
_fixed="NIGHT_STORE NIGHT_BASE NIGHT_COUNT NIGHT_RUN_NAME NIGHT_AP_CHECK NIGHT_PROJECT_METRICS NIGHT_BATCH NIGHT_CHUNK NIGHT_SCORE_MIN NIGHT_RUNS NIGHT_WORK NIGHT_CHECKPOINTS NIGHT_READ_AHEAD RUN_PROFILER"
export $_fixed   # one name per word
GTWB_LAUNCH_VARS="${GTWB_LAUNCH_VARS:-} $_fixed"   # as chosen in a form: env.local.sh, which is read once more, does not replace them
export GTWB_LAUNCH_VARS
set -- --rehearse
. "$WS/commands/63_overnight.sh"
