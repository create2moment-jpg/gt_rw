# Shared setup for the scripts in commands/ (POSIX sh; sourced by them, not run directly).
# - finds the workspace root from the calling script's folder and cd's there
# - loads commands/env.local.sh (git-ignored; copy env.example.sh) if present
# - helpers:
#     need VAR                 fail with a clear message if VAR is unset
#     use_workspace_python     validator / tools that need no torch (dry runs, stdlib export, workbench)
#     use_model_python         GPU / capture commands: the model environment (torch + reference requirements)
#     run_validation ARGS...   tools/validate/run_validation.sh with the chosen python
#     capture ARGS...          adapters/capture run_capture in the model environment (reference on PYTHONPATH)
set -eu
# every script gets its own run folder: never inherit one from the process that started it (e.g. the workbench run
# by 60_workbench.sh starting a command from Run Control, or a terminal inside a run)
unset RUN_DIR LOG BUNDLE_DIR EXPORT_RUN_ID PROFILER_OWN PROFILER_OUT 2>/dev/null || true
# The same for a python that use_workspace_python picked by itself: the workbench hands its environment to the commands
# of Run Control, and its own .venv (no torch) must not replace the model environment there. A python the user set stays.
case " ${GTWB_LAUNCH_VARS:-} " in
  *" GTVAL_PYTHON "*) ;;   # chosen in the form (Model Python)
  *) if [ -n "${GTWB_AUTO_PYTHON:-}" ] && [ "${GTVAL_PYTHON:-}" = "$GTWB_AUTO_PYTHON" ]; then unset GTVAL_PYTHON; fi ;;
esac
unset GTWB_AUTO_PYTHON 2>/dev/null || true
WS="$(cd "$(dirname "$0")/.." && pwd)"
if [ "$(basename "$(cd "$(dirname "$0")" && pwd)")" = debug ]; then WS="$(dirname "$WS")"; fi   # commands/debug/*.sh lie one folder deeper
cd "$WS"
# Values chosen in the workbench's Run Control tab (names in GTWB_LAUNCH_VARS) win over env.local.sh.
for _n in ${GTWB_LAUNCH_VARS:-}; do
  case "$_n" in *[!A-Z0-9_]*|'') continue ;; esac
  eval "_gtwb_saved_$_n=\${$_n-}"
done
if [ -f "$WS/commands/env.local.sh" ]; then
  # shellcheck disable=SC1091
  . "$WS/commands/env.local.sh"
fi
for _n in ${GTWB_LAUNCH_VARS:-}; do
  case "$_n" in *[!A-Z0-9_]*|'') continue ;; esac
  eval "$_n=\${_gtwb_saved_$_n-}"
  export "$_n"
done

need() {
  eval "_v=\${$1:-}"
  if [ -z "$_v" ]; then
    echo "$(basename "$0"): set $1 in commands/env.local.sh (copy commands/env.example.sh) or export it" >&2
    exit 2
  fi
}

workspace_python() {
  if [ -x "$WS/.venv/bin/python" ]; then echo "$WS/.venv/bin/python"
  elif [ -x "$WS/.venv/Scripts/python.exe" ]; then echo "$WS/.venv/Scripts/python.exe"
  else command -v python3 || command -v python
  fi
}

use_workspace_python() {
  if [ -z "${GTVAL_PYTHON:-}" ]; then
    GTVAL_PYTHON="$(workspace_python)"
    GTWB_AUTO_PYTHON="$GTVAL_PYTHON"      # picked here, not by the user: a command started from this process picks again
    export GTWB_AUTO_PYTHON
  fi
  export GTVAL_PYTHON
}

use_model_python() {
  if [ -z "${GTVAL_PYTHON:-}" ]; then
    if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
      GTVAL_PYTHON="$VIRTUAL_ENV/bin/python"
    else
      echo "$(basename "$0"): needs the model environment (torch + the reference's requirements):" \
           "choose it in Settings > Paths & variables > Model Python (or set GTVAL_PYTHON in commands/env.local.sh)" >&2
      exit 2
    fi
  fi
  if ! "$GTVAL_PYTHON" -c "import torch" >/dev/null 2>&1; then
    echo "$(basename "$0"): $GTVAL_PYTHON cannot import torch; choose the model environment in" \
         "Settings > Paths & variables > Model Python (or GTVAL_PYTHON)" >&2
    exit 2
  fi
  export GTVAL_PYTHON
}

run_validation() {
  start_run
  case " $* " in
    *" --out "*|*" --out="*|*" --list "*) ;;
    *) set -- "$@" --out "$RUN_DIR/report" ;;     # the report lands in the run folder
  esac
  # commands/ are self-contained: only commands/env.local.sh applies, never config/validation*.toml (whose
  # overrides would otherwise be ADDED, e.g. turning a "local" command into a remote one)
  set -- "$@" --no-defaults-file
  # W33: DataLoader workers for every capture of the validation (default 0); 0 vs 8 must give identical bundles
  if [ -n "${VAL_WORKERS:-}" ] && [ "$VAL_WORKERS" != "0" ]; then set -- "$@" --num-workers "$VAL_WORKERS"; fi
  if [ "${RUN_PROFILER:-}" = 1 ]; then   # run_validation.sh picks the python, so it also puts the profiler in front
    case " $* " in
      *" --dry-run "*|*" --list "*) PROFILER_OWN="none, nothing is measured in a dry run or a list" ;;
      *) PROFILER_OWN="$_SAMPLER_SAYS"; PROFILER_OUT="$RUN_DIR/report"; export PROFILER_OUT ;;
    esac
  fi
  echo "+ sh tools/validate/run_validation.sh $*" | tee -a "$LOG"
  logged sh "$WS/tools/validate/run_validation.sh" "$@"
}

# reference checkout of this machine: $GTDEBUG_REFERENCE_PATH, else config/reference_project.local.toml
reference_path() {
  if [ -n "${GTDEBUG_REFERENCE_PATH:-}" ]; then
    echo "$GTDEBUG_REFERENCE_PATH"
    return
  fi
  if [ -f "$WS/config/reference_project.local.toml" ]; then
    grep -E '^[[:space:]]*path[[:space:]]*=' "$WS/config/reference_project.local.toml" | head -1 \
      | sed -e 's/^[^=]*=[[:space:]]*//' -e "s/^[\"']//" -e "s/[\"'][[:space:]]*\$//"
  fi
}

# ---------------------------------------------------------------- run folders and logging
# Every command gets  $COMMAND_RUNS_ROOT/<YYYY_mm_dd_HHMMSS>_<script>/  with
#   log.txt (all output, timestamped)  command.txt  env.txt  exit_code   and  $COMMAND_RUNS_ROOT/latest -> it.
# COMMAND_RUNS_ROOT: env.local.sh or environment; default <workspace>/artifacts/command_runs (git-ignored).
# A heartbeat line (elapsed time, frames written) is added every HEARTBEAT_S seconds (default 30; 0 = off).
start_run() {
  [ -n "${RUN_DIR:-}" ] && return 0
  COMMAND_RUNS_ROOT="${COMMAND_RUNS_ROOT:-$WS/artifacts/command_runs}"
  RUN_NAME="$(date +%Y_%m_%d_%H%M%S)_$(basename "$0" .sh)"
  RUN_DIR="$COMMAND_RUNS_ROOT/$RUN_NAME"
  mkdir -p "$RUN_DIR"
  LOG="$RUN_DIR/log.txt"
  {
    echo "date:        $(date '+%Y-%m-%d %H:%M:%S %z')"
    echo "host:        $(hostname 2>/dev/null || echo ?)"
    echo "script:      $0"
    echo "workspace:   $WS ($(git -C "$WS" rev-parse --short HEAD 2>/dev/null || echo no-git))"
    echo "python:      ${GTVAL_PYTHON:-?}"
    if [ -n "${GTWB_LAUNCH_JOB:-}" ]; then echo "launch_job:  $GTWB_LAUNCH_JOB"; fi
    echo "reference:   $(reference_path)"
    for _k in SENSOR_CONFIG REMOTE_SPLIT LOCAL_SPLIT LOCAL_DATA_ROOT TRIFOCAL_CHECKPOINT_PATH GT_CHECKPOINT_PATH; do
      eval "_v=\${$_k:-}"
      [ -n "$_v" ] && echo "$_k=$_v"
    done
  } > "$RUN_DIR/env.txt"
  ln -sfn "$RUN_DIR" "$COMMAND_RUNS_ROOT/latest" 2>/dev/null || true
  export RUN_DIR LOG PYTHONUNBUFFERED=1
  echo "run folder: $RUN_DIR   (log: $LOG)"
}

# ---------------------------------------------------------------- run time profiler (features/profiling.md)
# RUN_PROFILER=1: where does the time go? One switch for every command; logged() uses the profiler that fits the program:
#   PROFILER_OWN="<which>" set by the script: the program measures itself (captures: level L0; 63_overnight.sh), nothing is added
#   any other Python command: tools/profiling/sampler.py runs the same script or module and writes report/profile.txt
_SAMPLER_SAYS="looks at the running program 50 times a second; report: report/profile.txt"

# _python_program_at CMD ARGS...: the position of the script or of -m in a Python call, 0 = not a Python call (or python -c)
_python_program_at() {
  case "${1##*/}" in python|python[0-9]*|python.exe) ;; *) if [ "$1" != "${GTVAL_PYTHON:-}" ]; then echo 0; return; fi ;; esac
  _at=2
  shift
  while [ $# -gt 0 ]; do
    case "$1" in
      -m) echo "$_at"; return ;;
      -X|-W) if [ $# -lt 2 ]; then break; fi; _at=$((_at + 1)); shift ;;
      -[XW]?*) ;;
      -|-*[!IBEPOSbdqsuv]*) break ;;   # -c, standard input, an option not known here: left alone
      -*) ;;
      *) echo "$_at"; return ;;
    esac
    _at=$((_at + 1))
    shift
  done
  echo 0
}

# A capture measures itself (L0) unless a profile was chosen (GTDEBUG_PROFILE, --profile). A sensor export (--no-model) cannot: sampler.
_capture_profiler() {
  PROFILER_OWN=""
  if [ "${RUN_PROFILER:-}" != 1 ]; then return 0; fi
  _mode="${GTDEBUG_PROFILE:-}"
  _prev=""
  for _a in "$@"; do
    case "$_a" in
      --no-model|--no_model) return 0 ;;
      --profile=*) _mode="${_a#*=}" ;;
    esac
    if [ "$_prev" = --profile ]; then _mode="$_a"; fi
    _prev="$_a"
  done
  if [ "$_mode" = off ]; then PROFILER_OWN="none, the profile of the capture is set to off (GTDEBUG_PROFILE or --profile)"; return 0; fi
  if [ -z "$_mode" ]; then GTDEBUG_PROFILE=L0; export GTDEBUG_PROFILE; fi
  PROFILER_OWN="the capture's own (stages of every forward); report: report/report.html"
}

# the profile of a capture lies in its bundle: a copy in the run folder is listed with the run's report files. Only one of this run.
_keep_capture_profile() {
  if [ "${RUN_PROFILER:-}" != 1 ] || [ ! -d "${BUNDLE_DIR:-}/profile" ]; then return 0; fi
  for _f in report.md report.html; do
    if [ -n "$(find "$BUNDLE_DIR/profile/$_f" -newer "$RUN_DIR/pid" 2>/dev/null)" ]; then
      mkdir -p "$RUN_DIR/report" && cp "$BUNDLE_DIR/profile/$_f" "$RUN_DIR/report/$_f" || true
    fi
  done
}

# The heartbeat is a background job; a non-interactive sh starts those with Ctrl-C (SIGINT) ignored, so it is
# stopped explicitly by logged() (normal end and the INT/TERM trap) and, as a safety net, stops by itself as
# soon as its parent script is gone.
_heartbeat() {
  _t0="$1"
  _parent="$2"
  while [ ! -f "$RUN_DIR/.done" ] && kill -0 "$_parent" 2>/dev/null; do
    sleep "${HEARTBEAT_S:-30}"
    [ -f "$RUN_DIR/.done" ] && break
    kill -0 "$_parent" 2>/dev/null || break
    _fr=""
    if [ -n "${BUNDLE_DIR:-}" ]; then   # the bundle, or the parts <bundle>_p<i> of a parallel capture
      _n=$(cat "$BUNDLE_DIR/frames.jsonl" "$BUNDLE_DIR"_p*/frames.jsonl 2>/dev/null | wc -l | tr -d ' ')
      if [ "${_n:-0}" -gt 0 ] 2>/dev/null; then _fr=", frames written: $_n"; fi
    fi
    printf '%s [heartbeat] still running: %ss elapsed%s  (group %s)\n' "$(date +%H:%M:%S)" \
      "$(( $(date +%s) - _t0 ))" "$_fr" "${_pg:-?}" | tee -a "$LOG"
  done
}

# stop the heartbeat and its sleep (which ignores Ctrl-C and would otherwise linger up to HEARTBEAT_S seconds)
_stop_heartbeat() {
  [ -n "${_hb:-}" ] || return 0
  if command -v pkill >/dev/null 2>&1; then pkill -P "$_hb" 2>/dev/null || true; fi
  kill "$_hb" 2>/dev/null || true
}

_logged_abort() {
  trap - INT TERM
  touch "$RUN_DIR/.done"
  _stop_heartbeat
  rm -f "$RUN_DIR/.rc"
  _keep_capture_profile
  echo "$1" > "$RUN_DIR/exit_code"
  _msg="$(printf '%s %s: exit %s after %ss; run folder %s' "$(date +%H:%M:%S)" "$2" "$1" \
    "$(( $(date +%s) - _start ))" "$RUN_DIR")"
  echo "$_msg" >> "$LOG"
  echo "$_msg" >&2
  exit "$1"
}

# logged CMD ARGS...: run with output to the console and log.txt (each line timestamped), heartbeat, exit code
logged() {
  start_run
  printf '%s\n' "$*" >> "$RUN_DIR/command.txt"
  rm -f "$RUN_DIR/.done" "$RUN_DIR/.rc"
  # "<script pid> <process group>": lets commands/95_processes.sh show and stop the run by its folder
  _pg="$(COLUMNS=8192 LINES=1000 ps -o pgid= -p $$ 2>/dev/null | tr -d ' ')"
  echo "$$ $_pg" > "$RUN_DIR/pid" || true
  if [ -n "$_pg" ]; then
    printf '%s process group %s   (to stop it from another terminal: sh commands/95_processes.sh stop %s)\n' \
      "$(date +%H:%M:%S)" "$_pg" "$_pg" | tee -a "$LOG"
  fi
  if [ "${RUN_PROFILER:-}" = 1 ]; then
    _which="${PROFILER_OWN:-}"
    if [ -z "$_which" ]; then
      _at="$(_python_program_at "$@")"
      _which="none, this is not a Python program"
      if [ "$_at" -gt 0 ]; then   # python FLAGS script ARGS -> python FLAGS sampler.py --out DIR -- script ARGS
        _which="$_SAMPLER_SAYS"
        _i=0
        _n=$#
        while [ "$_i" -lt "$_n" ]; do
          _i=$((_i + 1))
          if [ "$_i" = "$_at" ]; then set -- "$@" "$WS/tools/profiling/sampler.py" --out "$RUN_DIR/report" --; fi
          set -- "$@" "$1"
          shift
        done
      fi
    fi
    printf '%s run time profiler: %s\n' "$(date +%H:%M:%S)" "$_which" | tee -a "$LOG"
  fi
  _start="$(date +%s)"
  _hb=""
  if [ "${HEARTBEAT_S:-30}" != "0" ]; then
    _heartbeat "$_start" "$$" &
    _hb=$!
  fi
  # Ctrl-C / kill: the command gets the signal too (same process group); here we stop the heartbeat, record
  # the exit code (130 = Ctrl-C, 143 = TERM) and leave instead of running the rest of the script.
  trap '_logged_abort 130 interrupted' INT
  trap '_logged_abort 143 terminated' TERM
  # every line: timestamped into log.txt (plain) and to the terminal, coloured by kind when it is one (NO_COLOR=1: off)
  _color=0
  # a detached command (tools/session/gtsession.py) writes to a file the terminal follows: GTWB_COLOR=1 keeps the colours
  if { [ -t 1 ] || [ "${GTWB_COLOR:-}" = 1 ]; } && [ -z "${NO_COLOR:-}" ]; then _color=1; fi
  { _x=0; "$@" 2>&1 || _x=$?; echo "$_x" > "$RUN_DIR/.rc"; } \
    | while IFS= read -r _l || [ -n "$_l" ]; do
        _ts="$(date +%H:%M:%S)"
        printf '%s %s\n' "$_ts" "$_l" >> "$LOG"
        if [ "$_color" = 1 ]; then
          case "$_l" in
            *"▶ step"*|*"=== S"*) _c='1;36' ;;                                   # step / stage banners: bold cyan
            *Traceback*|*" FAIL"*|*BLOCKED*|*Error:*|*ERROR*|*"exit 1"*) _c='31' ;;  # problems: red
            *WARN*|*interrupted*|*terminated*) _c='33' ;;                         # warnings: yellow
            *" PASS"*|*"READY"*|*"finished: exit 0"*) _c='32' ;;                  # good: green
            *"[heartbeat]"*) _c='2' ;;                                            # heartbeat: dim
            *"split-filter"*|*"plan:"*|*"data filter"*|*"timing"*|*"data setup"*) _c='36' ;;   # data / timing: cyan
            *) _c='' ;;
          esac
          if [ -n "$_c" ]; then printf '\033[%sm%s %s\033[0m\n' "$_c" "$_ts" "$_l"; else printf '%s %s\n' "$_ts" "$_l"; fi
        else
          printf '%s %s\n' "$_ts" "$_l"
        fi
      done
  trap - INT TERM
  touch "$RUN_DIR/.done"
  _stop_heartbeat
  _rc="$(cat "$RUN_DIR/.rc" 2>/dev/null || echo 1)"
  rm -f "$RUN_DIR/.rc"
  _keep_capture_profile
  echo "$_rc" > "$RUN_DIR/exit_code"
  printf '%s finished: exit %s after %ss; run folder %s\n' "$(date +%H:%M:%S)" "$_rc" \
    "$(( $(date +%s) - _start ))" "$RUN_DIR" | tee -a "$LOG"
  return "$_rc"
}

# ---------------------------------------------------------------- export reuse (no download when nothing changed)
# An export records its key in artifacts/runs/<run id>/.export_key; the same key later reuses that bundle.
# The key holds everything that changes the data: config, split, data source, sequences, frames, extra arguments
# and the capture code version (a capture change, e.g. camera export, forces a new export). FORCE_EXPORT=1 skips reuse.
capture_version() {
  sed -n 's/^CAPTURE_CODE_VERSION = "\(.*\)"/\1/p' "$WS/adapters/capture/gtdebug_capture/__init__.py" | head -1
}

find_export() {
  [ -n "${FORCE_EXPORT:-}" ] && return 1
  for _k in $(ls -t "$WS"/artifacts/runs/*/.export_key 2>/dev/null); do
    [ "$(cat "$_k")" = "$1" ] || continue
    _d="$(dirname "$_k")"
    [ -f "$_d/manifest.json" ] || continue
    if [ -f "$_d/progress.json" ] && grep -Eq '"state": *"(running|failed)"' "$_d/progress.json"; then continue; fi
    basename "$_d"
    return 0
  done
  return 1
}

# export_or_reuse KEY RUN_ID CAPTURE_ARGS...: reuse a finished export with KEY, else capture and record KEY
export_or_reuse() {
  _key="$1"
  _new="$2"
  shift 2
  if _old="$(find_export "$_key")"; then
    echo "reusing export $_old (same config, split, data source, sequences, frames, capture version): no download."
    echo "  force a fresh export with: FORCE_EXPORT=1 sh $0"
    EXPORT_RUN_ID="$_old"
    return 0
  fi
  EXPORT_RUN_ID=""
  if capture "$@"; then _crc=0; else _crc=$?; fi   # set -e: a failed capture must still be reported below
  if [ ! -f "$WS/artifacts/runs/$_new/manifest.json" ]; then
    echo "EXPORT FAILED (exit $_crc): no run artifacts/runs/$_new was written; the lines above say why." | tee -a "$LOG"
    return "$(( _crc == 0 ? 1 : _crc ))"
  fi
  printf '%s\n' "$_key" > "$WS/artifacts/runs/$_new/.export_key"
  EXPORT_RUN_ID="$_new"
  if [ "$_crc" != "0" ]; then
    echo "EXPORT INCOMPLETE (exit $_crc): artifacts/runs/$_new has what was exported; the lines above say what failed." | tee -a "$LOG"
    return "$_crc"
  fi
}

# capture_pythonpath REF: PYTHONPATH of a capture: the environment's, the reference's source folders and the adapters
# (used by capture() and by the commands that start captures themselves, e.g. 28_capture_bench.sh)
capture_pythonpath() {
  _cp="${PYTHONPATH:-}"
  for _s in xtorch_usecases/src xtorch/src xtorch_common/src xtorch_extensions/src xcontract/src xusecases/src \
            loomy/src loomy_usecases/src evil/src; do
    if [ -d "$1/$_s" ]; then _cp="${_cp:+$_cp:}$1/$_s"; fi
  done
  printf '%s\n' "$_cp:$WS/adapters/capture:$WS/adapters/live:$WS/adapters/perfkit"
}

# same PYTHONPATH the validator gives its children: the reference */src packages + the workspace adapters
capture() {
  _ref="$(reference_path)"
  if [ -z "$_ref" ]; then
    echo "$(basename "$0"): set the reference path in Settings > Paths & variables > Model project (or GTDEBUG_REFERENCE_PATH)" >&2
    exit 2
  fi
  _pp="$(capture_pythonpath "$_ref")"
  start_run
  # the bundle stays in artifacts/runs/<run id> (the workbench lists it there); the run folder links to it
  _rid=""
  _prev=""
  for _a in "$@"; do
    if [ "$_prev" = "--run_id" ] || [ "$_prev" = "--run-id" ]; then _rid="$_a"; fi
    _prev="$_a"
  done
  if [ -n "$_rid" ]; then
    BUNDLE_DIR="$WS/artifacts/runs/$_rid"
    export BUNDLE_DIR
    echo "$BUNDLE_DIR" > "$RUN_DIR/bundle_path.txt"
    ln -sfn "$BUNDLE_DIR" "$RUN_DIR/bundle" 2>/dev/null || true
  fi
  _capture_profiler "$@"
  # CAPTURE_PARALLEL=N (> 1) or auto: N captures at once, each on its own shard of the recordings, merged into
  # one bundle at the end (run_parallel, W33; auto = the config's eval batch_size_val within free VRAM / RAM)
  if [ "${CAPTURE_PARALLEL:-1}" = "auto" ] || [ "${CAPTURE_PARALLEL:-1}" -gt 1 ] 2>/dev/null; then
    _pargs="--parallel $CAPTURE_PARALLEL"
    if [ -n "${CAPTURE_VRAM_PER_MB:-}" ]; then _pargs="$_pargs --vram-per-capture-mb $CAPTURE_VRAM_PER_MB"; fi
    if [ -n "${CAPTURE_RAM_PER_MB:-}" ]; then _pargs="$_pargs --ram-per-capture-mb $CAPTURE_RAM_PER_MB"; fi
    # CAPTURE_BATCH_MODE: auto (the model batch when the level allows it, else processes) | model | processes
    case "${CAPTURE_BATCH_MODE:-auto}" in
      auto|model|processes) _pargs="$_pargs --mode ${CAPTURE_BATCH_MODE:-auto}" ;;
      *) echo "CAPTURE_BATCH_MODE must be auto, model or processes" >&2; return 2 ;;
    esac
    echo "+ python -B -m gtdebug_capture.run_parallel $_pargs -- $* --live-progress" | tee -a "$LOG"
    # shellcheck disable=SC2086
    PYTHONPATH="$_pp" GTDEBUG_REFERENCE_PATH="$_ref" PYTHONDONTWRITEBYTECODE=1 \
      logged "$GTVAL_PYTHON" -B -m gtdebug_capture.run_parallel $_pargs -- "$@" --live-progress
    return
  fi
  echo "+ python -B -m gtdebug_capture.run_capture $* --live-progress" | tee -a "$LOG"
  PYTHONPATH="$_pp" GTDEBUG_REFERENCE_PATH="$_ref" PYTHONDONTWRITEBYTECODE=1 \
    logged "$GTVAL_PYTHON" -B -m gtdebug_capture.run_capture "$@" --live-progress
}

# ---------------------------------------------------------------- survive SSH disconnects
# Long commands started from an SSH terminal run detached: their own session with no terminal (tools/session/gtsession.py,
# stdlib python, nothing needed on the host), so a dropped connection does not stop them. The terminal follows the
# output as before and ends with the command's exit code; Ctrl-C there only stops watching (it asks whether to stop
# the command too). Later: sh commands/70_session.sh (list | attach <name> | stop <name>); the run folder and the
# workbench's Run Control show them as before.
#   GTWB_DETACH=auto (default): long commands, over SSH, from a terminal, not already in tmux / screen
#   GTWB_DETACH=1: long commands from a terminal, also locally      GTWB_DETACH=0: never (run in the terminal)
#   GTWB_DETACH=force: any command, also without a terminal          GTWB_FOLLOW=0: start it and return at once
# If it cannot detach (no POSIX python, state folder not writable, ...) the command runs in the terminal with a note.
# Never for runs started by the workbench (own process session already) or inside a detached command.
_gt_long_command() {
  case "$(basename "$0")" in
    16_mirror_split.sh|2[0-9]_*.sh|63_overnight.sh|64_scene_facts.sh|65_take_run.sh|67_compare_ap.sh|72_record_training.sh|73_head_choices.sh|74_check_checkpoints.sh|31_full_gt_remote.sh|40_stage_rerun.sh|52_sensors_remote_config.sh|\
    53_data_checks_remote.sh|58_aeb_overnight.sh|60_workbench.sh|61_workbench_validation.sh) return 0 ;;
  esac
  return 1
}

_gt_maybe_detach() {
  [ -z "${GTWB_DETACHED:-}" ] || return 0
  [ -z "${GTWB_LAUNCHED_BY:-}" ] || return 0
  case "${GTWB_DETACH:-auto}" in
    0|no|off) return 0 ;;
    force) ;;
    1|yes|on) _gt_long_command || return 0
       [ -t 1 ] || return 0 ;;
    *) _gt_long_command || return 0
       [ -n "${SSH_CONNECTION:-}${SSH_CLIENT:-}${SSH_TTY:-}" ] || return 0
       { [ -t 0 ] && [ -t 1 ]; } || return 0
       [ -z "${TMUX:-}${STY:-}" ] || return 0 ;;
  esac
  _gs_py="$(workspace_python 2>/dev/null)" || _gs_py=""
  _gs="$WS/tools/session/gtsession.py"
  if [ -z "$_gs_py" ] || ! "$_gs_py" -I -B "$_gs" supported >/dev/null 2>&1; then
    echo "note: cannot detach here (needs a POSIX python); runs in this terminal, an SSH drop stops it" >&2
    return 0
  fi
  _gs_base="$(basename "$0" .sh)"
  if [ "$_gs_base" = 60_workbench ]; then _gs_name=workbench; else _gs_name="${_gs_base}_$(date +%m%d_%H%M%S)"; fi
  _gs_col=""
  if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then _gs_col=1; fi
  if [ "$_gs_name" = workbench ] && "$_gs_py" -I -B "$_gs" status workbench >/dev/null 2>&1; then
    echo "the workbench already runs detached (stop it: sh commands/70_session.sh stop workbench); following it"
    if [ $# -gt 0 ]; then echo "note: your arguments ($*) were not used: restart it with them after the stop" >&2; fi
  else
    _gs_rc=0
    GTWB_COLOR="$_gs_col" "$_gs_py" -I -B "$_gs" start "$_gs_name" --cwd "$WS" -- sh "$WS/commands/$(basename "$0")" "$@" \
      || _gs_rc=$?
    # 3: the same one runs / is being started; 6: its start was not confirmed in time but it may run: never twice
    case "$_gs_rc" in 3|6) exit "$_gs_rc" ;; esac
    if [ "$_gs_rc" != 0 ]; then
      echo "note: could not detach (see above); runs in this terminal, an SSH drop stops it" >&2
      return 0
    fi
    echo "▶ runs detached as '$_gs_name': an SSH drop does not stop it. Ctrl-C here only stops watching." \
         "Later: sh commands/70_session.sh attach $_gs_name | stop $_gs_name"
  fi
  [ "${GTWB_FOLLOW:-1}" = 1 ] || exit 0
  exec "$_gs_py" -I -B "$_gs" follow "$_gs_name"
}
_gt_maybe_detach "$@"
