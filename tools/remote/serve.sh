#!/usr/bin/env sh
# Start the workbench on a LAN / GPU machine for use from a laptop browser through SSH port forwarding.
# The server binds 127.0.0.1 only (nothing is exposed on the LAN); the SSH tunnel is the only way in.
#   usage: tools/remote/serve.sh [port] [extra backend args]   (run inside tmux/screen to survive logout)
# Port: argument > env GTWB_PORT > config/server.toml > 8765. If it is busy the next free port is used; the backend
# prints the port it actually bound and the matching `ssh -L` command (also written to
# $XDG_RUNTIME_DIR/gt_workbench/server-<pid>.json). Use --no-port-auto to fail instead.
set -eu
cd "$(dirname "$0")/../.."
PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"
if [ "$#" -gt 0 ] && [ "${1#-}" = "$1" ]; then PORT_ARGS="--port $1"; shift; else PORT_ARGS=""; fi
# shellcheck disable=SC2086
exec "$PY" -I -B backend/run_backend.py --host 127.0.0.1 $PORT_ARGS "$@"
