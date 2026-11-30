#!/usr/bin/env sh
# Start the workbench (no GPU needed). Binds 127.0.0.1; a busy port moves to the next free one; prints the URL
# and the ssh -L command for viewing from a laptop. Optional: WORKBENCH_PORT in env.local.sh.
. "$(dirname "$0")/_common.sh"
use_workspace_python
set -- --host 127.0.0.1 "$@"
if [ -n "${WORKBENCH_PORT:-}" ]; then set -- "$@" --port "$WORKBENCH_PORT"; fi
HEARTBEAT_S=0   # a server runs until stopped; no heartbeat
echo "+ python -I -B backend/run_backend.py $*"
logged "$GTVAL_PYTHON" -I -B backend/run_backend.py "$@"
