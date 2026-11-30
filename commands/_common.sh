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
WS="$(cd "$(dirname "$0")/.." && pwd)"
cd "$WS"
if [ -f "$WS/commands/env.local.sh" ]; then
  # shellcheck disable=SC1091
  . "$WS/commands/env.local.sh"
fi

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
  GTVAL_PYTHON="${GTVAL_PYTHON:-$(workspace_python)}"
  export GTVAL_PYTHON
}

use_model_python() {
  if [ -z "${GTVAL_PYTHON:-}" ]; then
    if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
      GTVAL_PYTHON="$VIRTUAL_ENV/bin/python"
    else
      echo "$(basename "$0"): needs the model environment (torch + the reference's requirements):" \
           "activate it or set GTVAL_PYTHON in commands/env.local.sh" >&2
      exit 2
    fi
  fi
  if ! "$GTVAL_PYTHON" -c "import torch" >/dev/null 2>&1; then
    echo "$(basename "$0"): $GTVAL_PYTHON cannot import torch; point GTVAL_PYTHON at the model environment" >&2
    exit 2
  fi
  export GTVAL_PYTHON
}

run_validation() {
  echo "+ sh tools/validate/run_validation.sh $*"
  sh "$WS/tools/validate/run_validation.sh" "$@"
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

# same PYTHONPATH the validator gives its children: the reference */src packages + the workspace adapters
capture() {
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
  _pp="$_pp:$WS/adapters/capture:$WS/adapters/live"
  echo "+ python -B -m gtdebug_capture.run_capture $*"
  PYTHONPATH="$_pp" GTDEBUG_REFERENCE_PATH="$_ref" PYTHONDONTWRITEBYTECODE=1 \
    "$GTVAL_PYTHON" -B -m gtdebug_capture.run_capture "$@"
}
