#!/usr/bin/env sh
# Works anywhere (no GPU, no torch): checks the environment and prints what every stage would run (~2 min).
. "$(dirname "$0")/_common.sh"
use_workspace_python
run_validation --dry-run "$@"
