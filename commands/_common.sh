# Shared setup for the scripts in commands/ (POSIX sh; sourced by them, not run directly).
# - finds the workspace root from the calling script's folder
# - loads commands/env.local.sh (git-ignored; copy env.example.sh) if present
# - helpers: need VAR (fail with a clear message if unset), run_validation ARGS...
set -eu
WS="$(cd "$(dirname "$0")/.." && pwd)"
cd "$WS"
if [ -f "$WS/commands/env.local.sh" ]; then
  # shellcheck disable=SC1091
  . "$WS/commands/env.local.sh"
fi
# the validator's python: GTVAL_PYTHON (model environment) > active virtualenv > the workspace .venv > python
if [ -z "${GTVAL_PYTHON:-}" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
  if [ -x "$WS/.venv/bin/python" ]; then
    GTVAL_PYTHON="$WS/.venv/bin/python"
  elif [ -x "$WS/.venv/Scripts/python.exe" ]; then
    GTVAL_PYTHON="$WS/.venv/Scripts/python.exe"
  fi
fi
if [ -n "${GTVAL_PYTHON:-}" ]; then
  export GTVAL_PYTHON
fi

need() {
  eval "_v=\${$1:-}"
  if [ -z "$_v" ]; then
    echo "$(basename "$0"): set $1 in commands/env.local.sh (copy commands/env.example.sh) or export it" >&2
    exit 2
  fi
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
