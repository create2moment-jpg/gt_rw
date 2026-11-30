#!/usr/bin/env sh
# Works anywhere: list the validation stages, their checks and time estimates.
. "$(dirname "$0")/_common.sh"
use_workspace_python
run_validation --list "$@"
