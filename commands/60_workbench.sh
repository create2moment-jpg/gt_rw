#!/usr/bin/env sh
# Start the workbench (no GPU needed). Binds 127.0.0.1; a busy port moves to the next free one; prints the URL
# and the ssh -L command for viewing from a laptop. Optional: WORKBENCH_PORT in env.local.sh.
# Over SSH it runs detached as "workbench" and survives a dropped connection (commands/_common.sh, GTWB_DETACH);
# the terminal follows it, Ctrl-C only stops watching. sh commands/70_session.sh lists / attaches / stops / restarts it.
. "$(dirname "$0")/_common.sh"
use_workspace_python
set -- --host 127.0.0.1 "$@"
case " $* " in *" --port "*|*" --port="*) ;;   # an explicit --port wins over WORKBENCH_PORT
  *) if [ -n "${WORKBENCH_PORT:-}" ]; then set -- "$@" --port "$WORKBENCH_PORT"; fi ;;
esac
HEARTBEAT_S=0   # a server runs until stopped; no heartbeat
RUN_PROFILER=0  # a server that runs for days is not a run to measure
echo "+ python -I -B backend/run_backend.py $*"
logged "$GTVAL_PYTHON" -I -B backend/run_backend.py "$@"
