#!/usr/bin/env sh
# NO checkpoint, NO torch, NO GPU: the SCENE FACTS of a local Loomy dataset (road type, motion, path, radar, lidar, camera facts of
# every object and frame) into a sensor state store. Scene facts depend on the data only (docs/architecture/STORAGE.md section 2).
# Which sensors a model has is chosen when asking (docs/architecture/SENSOR_SETS.md). NIGHT_CAMERAS (default
# fc1) only says which cameras the as-built totals count; it is the value the night uses too, so both give the same facts.
# Calling it again continues and computes only what is missing; Ctrl-C is safe. Never writes into the dataset; sends nothing.
# A later night (63_overnight.sh) with the same data, store, split, name and version finds these facts and computes none again.
#   FACTS_MODE=check sh commands/64_scene_facts.sh   only the checks, the plan and what is already there (writes nothing)
#   FACTS_MODE=try   sh commands/64_scene_facts.sh   a few sequences into <FACTS_STORE>_rehearsal, with the numbers and an estimate
#   FACTS_MODE=build sh commands/64_scene_facts.sh   the real build (--check, --try, --build do the same; without a mode: check)
# Settings (commands/env.local.sh, the environment or the Run Control form; the first two have no default):
#   FACTS_DATA            the local Loomy folder (the one with the usage folders, or the usage folder itself)
#   FACTS_STORE           the results store folder (new, or an earlier one: the build continues)
#   FACTS_SPLIT           TEST (default) | VAL | TRAIN | TINY_VAL | TINY_TEST
#   FACTS_DATASET_NAME    default dyo_ground_truth        FACTS_DATASET_VERSION  a number, default 14
#   FACTS_LABELS          auto (default: what the dataset has) | label_dyo | label_dyo_ground_truth: the labels that count as the truth
#   FACTS_SEQUENCES       build only the first N sequences (empty = all)
#   FACTS_GROUPS          fact groups, comma separated (empty = all; a group's prerequisites are added by themselves).
#                         A store without all groups must be completed later: run again with the groups empty.
#   RUN_LOG_LEVEL         debug (default): the output of the build is in the log too, as DEBUG lines. info: without them
#   RUN_PROFILER          1: also measure where the time of the build goes (features/profiling.md). 0 (default): off
#   FACTS_WORKERS         auto (default) or a number: processes that compute sequences in parallel
. "$(dirname "$0")/_common.sh"
use_workspace_python
_mode="${FACTS_MODE:-check}"
if [ $# -gt 0 ]; then
  case "$1" in
    --check) _mode=check; shift ;;
    --try) _mode=try; shift ;;
    --build) _mode=build; shift ;;
  esac
fi
case "$_mode" in check|try|build) ;; *) echo "$(basename "$0"): FACTS_MODE must be check, try or build" >&2; exit 2 ;; esac
need FACTS_DATA
need FACTS_STORE
HEARTBEAT_S=0   # the driver prints its own progress lines
if [ "${RUN_PROFILER:-0}" = 1 ]; then   # the build is a program of its own: the driver puts the profiler in front of it
  export RUN_PROFILER
  PROFILER_OWN="looks at the build of the facts and its workers 50 times a second; report: report/facts/profile.txt"
fi
start_run
echo "+ python tools/sensor_state/scene_facts.py --mode $_mode" | tee -a "$LOG"
logged "$GTVAL_PYTHON" -I -B "$WS/tools/sensor_state/scene_facts.py" --mode "$_mode" \
  --data "$FACTS_DATA" --store "$FACTS_STORE" --split "${FACTS_SPLIT:-TEST}" \
  --dataset-name "${FACTS_DATASET_NAME:-dyo_ground_truth}" --dataset-version "${FACTS_DATASET_VERSION:-14}" \
  --labels "${FACTS_LABELS:-auto}" \
  --sequences "${FACTS_SEQUENCES:-}" --groups "${FACTS_GROUPS:-}" \
  --workers "${FACTS_WORKERS:-auto}" --python "$GTVAL_PYTHON"
