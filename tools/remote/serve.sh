#!/usr/bin/env sh
# Old name of `sh commands/60_workbench.sh`, the one way to start the workbench (kept so existing notes still work).
# The server binds 127.0.0.1 only (nothing is exposed on the LAN); the SSH tunnel is the only way in. Over SSH it runs
# detached and survives a dropped connection (commands/README.md, "Keep running when SSH drops").
#   usage: tools/remote/serve.sh [port] [extra backend args]
# Port: argument > env GTWB_PORT / WORKBENCH_PORT > config/server.toml > 8765; a busy port moves to the next free one.
set -eu
cd "$(dirname "$0")/../.."
if [ "$#" -gt 0 ] && [ "${1#-}" = "$1" ]; then   # a port argument wins over the environment
  _p="$1"; shift; set -- --port "$_p" "$@"; unset WORKBENCH_PORT GTWB_PORT
elif [ -n "${GTWB_PORT:-}" ] && [ -z "${WORKBENCH_PORT:-}" ]; then
  WORKBENCH_PORT="$GTWB_PORT"; export WORKBENCH_PORT
fi
exec sh commands/60_workbench.sh "$@"
