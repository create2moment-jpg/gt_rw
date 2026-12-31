#!/usr/bin/env sh
# GPU, WITH checkpoint, local Loomy test set: ONE command for the night. Facts of every recording (CPU), the model's
# predictions (evaluate.py of the project, chunk by chunk), matching, a compact store and tables for analysis.
# Result: NIGHT_STORE (the sensor state store: Query & Cohorts tab, 62_metrics.sh) and NIGHT_STORE/export/ (Parquet + metrics.csv).
# Guide: docs/runbooks/OVERNIGHT_A6000.md. Never writes into the dataset or the project; nothing is sent anywhere.
#   sh commands/63_overnight.sh --rehearse    first, 10-15 minutes, a few recordings, into <NIGHT_STORE>_rehearsal
#   sh commands/63_overnight.sh               the night (calling it again continues; finished chunks are not repeated)
#   sh commands/63_overnight.sh --tune        which speed settings are the fastest on this machine (40-90 minutes); needs no NIGHT_STORE. It saves the best number of
#                                             loader processes, and a night with NIGHT_WORKERS=auto uses it. Speed only, never the model or its thresholds
#   sh commands/63_overnight.sh --check       only the checks and the estimate        --status  the status line
#   sh commands/63_overnight.sh --export      redo compact and export
# Settings (commands/env.local.sh or the environment; the first two have no default):
#   NIGHT_DATA            the local Loomy folder (the one with the usage folders, or the usage folder itself)
#   NIGHT_STORE           NEW result folder (state and chunks: <NIGHT_STORE>.night)
#   NIGHT_BASE            optional: the store with the finished scene facts (64_scene_facts.sh). It is only read; NIGHT_STORE is then the
#                         results folder of this one model (its name is the run name) and holds everything of it, also the work files
#   NIGHT_RUNS            optional: every run gets a folder of its own below NIGHT_STORE, named by date and time; the scene facts are shared (NIGHT_BASE, or
#                         NIGHT_STORE/scene_facts, computed once). resume: goes on with the newest unfinished run of the same settings. new: from the beginning.
#                         Empty (default here; Run Control sends resume): NIGHT_STORE is the folder of the run itself
#   NIGHT_CHECKPOINT      default TRIFOCAL_CHECKPOINT_PATH / GT_CHECKPOINT_PATH by NIGHT_CONFIG (as 25_eval_capture.sh)
#   NIGHT_TRAINING_RUN    optional: the id of the training run NIGHT_CHECKPOINT is from. It is noted with the results (id and file name)
#   NIGHT_CHECKPOINTS     several models one after another: "name=path;name=path" (replaces NIGHT_CHECKPOINT)
#   NIGHT_CONFIG          default sparse_detection_temporal_1v5r_loomy_trifocal
#   NIGHT_DATASET_NAME    default dyo_ground_truth        NIGHT_DATASET_VERSION  a number, default 14   NIGHT_SPLIT  default TEST
#   NIGHT_LABELS          auto (default) | label_dyo | label_dyo_ground_truth: the labels that count as the truth (as in the scene facts)
#   NIGHT_BATCH           recordings per forward (auto: as --tune found, else 8)   NIGHT_CHUNK  recordings per evaluator run (auto: 100, rounded to a multiple of the batch).
#                         On auto a run that goes on keeps the numbers it began with
#   NIGHT_WORKERS         auto (default) or a number: data loader workers of the evaluator (auto: as --tune found, else half of the processor threads, at most 12)
#                         and processes of the facts
#   NIGHT_LEAN            1 (default): boxes copied from the GPU at once, no unused metrics per batch | 0: the evaluator as the project has it. Speed only
#   NIGHT_READ_AHEAD      auto (default: when --tune found that the disk is the limit) | 1: the files of the next part are read into free memory | 0: never. Speed only
#   NIGHT_COPY_AHEAD      auto (default: as the project does it) | 1: the next batch is copied to the GPU while the one before is worked on | 0: never. Speed only
#   NIGHT_TUNE_MINUTES    --tune: the longest time for all trials together (default 90; 40 is enough for the most important ones)
#   NIGHT_TUNE_LOOK       --tune: 1 (default): the last step looks inside the evaluator with the profiler, for the page Performance. 0: without it
#   NIGHT_PARALLEL        0 (default): facts first, then the GPU. 1: facts run beside the GPU (nice; reads the same disk)
#   NIGHT_PROGRESS_S      default 60: seconds between the progress lines while the scene facts are built
#   NIGHT_PROJECT_METRICS 0 (default): the evaluator is ended when its predictions are written. 1: it also calculates the project's own metrics, 10 minutes
#                         and more on the CPU for every part; nothing here reads them, they stay in the folder of the part
#   RUN_LOG_LEVEL         debug (default): the evaluator's own output is in the log too, as DEBUG lines. info: without them
#   NIGHT_CHUNK_TIMEOUT_S default 7200: a chunk that runs longer is stopped, retried once at the end
#   NIGHT_EVAL_RANGE      how far away labels and boxes count, in m: 100, or 100 Pedestrian=60. Default: as the evaluator's own settings say.
#                         For a finished night: set it and start the same night again; only the matching is done again, without the GPU
#   NIGHT_CAMERAS         cameras the as-built totals count (default fc1; "all" = every camera). The results use the sensor set of each
#                         model instead: python -m sensor_state sets list / assign
#   NIGHT_RUN_NAME        name of the run (default night). A second model: a new name, the same NIGHT_STORE
#   RUN_PROFILER          how much the performance report holds (features/performance.md). basic (default, = 0): speed, GPU use, start-ups. short: also which code takes
#                         the time, 2 minutes of the first part of this start. full (= 1): the whole first part and the build of the facts. --tune has NIGHT_TUNE_LOOK instead
#   NIGHT_MODE            rehearse | night | tune | check (the Run Control form; the flags above do the same)
. "$(dirname "$0")/_common.sh"
_model="${GTVAL_PYTHON:-}"   # the chosen Model Python ("" = none): the evaluator keeps it (_common.sh dropped an auto-picked one)
use_workspace_python
SS_PY="$GTVAL_PYTHON"
# facts, matching and tables run in the workbench's own environment, also when a Model Python is chosen (that one may lack duckdb)
if [ -x "$WS/.venv/bin/python" ] || [ -x "$WS/.venv/Scripts/python.exe" ]; then SS_PY="$(workspace_python)"; fi

_flag=""
if [ $# -gt 0 ]; then
  case "$1" in
    --rehearse|--tune|--check|--export|--status) _flag="$1"; shift ;;
  esac
fi
if [ -z "$_flag" ] && [ -n "${GTWB_LAUNCH_JOB:-}" ]; then   # started from Run Control: the form's choice (default: the rehearsal)
  case "${NIGHT_MODE:-rehearse}" in
    rehearse) _flag="--rehearse" ;;
    night) _flag="" ;;
    tune) _flag="--tune" ;;
    check) _flag="--check" ;;
    *) echo "$(basename "$0"): NIGHT_MODE must be rehearse, night, tune or check" >&2; exit 2 ;;
  esac
fi
need NIGHT_DATA
if [ "$_flag" != "--tune" ]; then need NIGHT_STORE; fi   # the tuning works in a temporary folder
NIGHT_CONFIG="${NIGHT_CONFIG:-sparse_detection_temporal_1v5r_loomy_trifocal}"
case "$NIGHT_CONFIG" in
  *ground_truth*) _ck="${NIGHT_CHECKPOINT:-${GT_CHECKPOINT_PATH:-}}" ;;
  *) _ck="${NIGHT_CHECKPOINT:-${TRIFOCAL_CHECKPOINT_PATH:-}}" ;;
esac
if [ -z "${NIGHT_CHECKPOINTS:-}" ] && [ -z "$_ck" ]; then
  echo "$(basename "$0"): set NIGHT_CHECKPOINT (or TRIFOCAL_CHECKPOINT_PATH / GT_CHECKPOINT_PATH) in commands/env.local.sh" >&2
  exit 2
fi
if [ -n "${NIGHT_TRAINING_RUN:-}" ] && [ -z "${NIGHT_CHECKPOINT:-}" ]; then   # never the default checkpoint under the name of a training
  echo "$(basename "$0"): choose the checkpoint of training run $NIGHT_TRAINING_RUN (Checkpoint / NIGHT_CHECKPOINT), or empty Training run id" >&2
  exit 2
fi
export NIGHT_CHECKPOINT="$_ck" NIGHT_CONFIG

if [ -n "${NIGHT_EVALUATOR:-}" ]; then   # test hook: a script that stands in for evaluate.py (no torch needed)
  _evpy="$SS_PY"
  _pp=""
  _ref=""
else
  if [ "$_flag" != "--status" ] && [ "$_flag" != "--export" ]; then
    GTVAL_PYTHON="$_model"
    use_model_python
    _evpy="$GTVAL_PYTHON"
  else
    _evpy="$SS_PY"
  fi
  _ref="$(reference_path)"
  [ -n "$_ref" ] || { echo "$(basename "$0"): set the reference path in Settings > Paths & variables > Model project (or GTDEBUG_REFERENCE_PATH)" >&2; exit 2; }
  _pp="$(capture_pythonpath "$_ref")"
fi
export NIGHT_SS_PYTHON="$SS_PY" NIGHT_EVAL_PYTHON="$_evpy" NIGHT_EVAL_PYTHONPATH="$_pp" NIGHT_REFERENCE="$_ref"
HEARTBEAT_S=0   # the driver prints its own status lines
case "${RUN_PROFILER:-basic}" in 1|short|full)   # the driver measures its evaluator itself
  export RUN_PROFILER
  PROFILER_OWN="the evaluator's own (stages and blocks of the model); report in the folder report/"
  if [ "$_flag" = "--tune" ]; then PROFILER_OWN="none, the tuning measures itself"; fi ;;
esac
start_run
# what this run works on, for Run Control: a run started in a terminal has no saved options (RUN_FACTS_LINE of the command table reads these lines)
case "$_flag" in "") _what=night ;; *) _what="${_flag#--}" ;; esac
{
  printf '# NIGHT_MODE=%s\n# NIGHT_STORE=%s\n# NIGHT_DATA=%s\n# NIGHT_SPLIT=%s\n' "$_what" "${NIGHT_STORE:-}" "$NIGHT_DATA" "${NIGHT_SPLIT:-TEST}"
  printf '# NIGHT_DATASET_NAME=%s\n# NIGHT_DATASET_VERSION=%s\n# NIGHT_LABELS=%s\n# NIGHT_RUN_NAME=%s\n# NIGHT_BASE=%s\n# NIGHT_RUNS=%s\n# NIGHT_CONFIG=%s\n' \
    "${NIGHT_DATASET_NAME:-dyo_ground_truth}" "${NIGHT_DATASET_VERSION:-14}" "${NIGHT_LABELS:-auto}" "${NIGHT_RUN_NAME:-night}" "${NIGHT_BASE:-}" "${NIGHT_RUNS:-}" "${NIGHT_CONFIG:-}"
} >> "$RUN_DIR/command.txt"
if [ "$_flag" = "--tune" ]; then
  echo "+ python tools/sensor_state/tune.py" | tee -a "$LOG"
  logged "$SS_PY" -I -B "$WS/tools/sensor_state/tune.py"
  exit $?
fi
echo "+ python tools/sensor_state/overnight.py $_flag" | tee -a "$LOG"
logged "$SS_PY" -I -B "$WS/tools/sensor_state/overnight.py" $_flag
