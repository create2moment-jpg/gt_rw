#!/usr/bin/env sh
# Start the workbench on a LAN / GPU machine for use from a laptop browser through SSH port forwarding.
# The server binds 127.0.0.1 only (nothing is exposed on the LAN); the SSH tunnel is the only way in.
#   usage: tools/remote/serve.sh [port]        (default 8765; run inside tmux/screen to survive logout)
set -eu
PORT="${1:-8765}"
cd "$(dirname "$0")/../.."
PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"
HOST="$(hostname -f 2>/dev/null || hostname)"
echo "Workbench on 127.0.0.1:${PORT} of ${HOST}."
echo "On your laptop:  ssh -N -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -L ${PORT}:127.0.0.1:${PORT} ${USER:-you}@${HOST}"
echo "Then open:       http://localhost:${PORT}/   (any free local port works: -L 9000:127.0.0.1:${PORT} -> http://localhost:9000/)"
exec "$PY" -I -B backend/run_backend.py --host 127.0.0.1 --port "$PORT"
