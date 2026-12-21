# Remote access: run on a LAN / GPU machine, view on your laptop

## What it answers
How do I run the workbench next to the data and the GPU (Linux, Ubuntu) and use it from my laptop's browser,
like the reference dataset browser?

## How to use
On the remote machine (one way to start it; no tmux or screen needed):
```sh
sh commands/60_workbench.sh          # or with a port: WORKBENCH_PORT=8800 sh commands/60_workbench.sh
```
Over SSH it runs detached and keeps running when the connection drops; the terminal follows its output and Ctrl-C
there only stops watching. `sh commands/70_session.sh` lists it, `attach workbench` follows it again, `stop workbench`
stops it (commands/README.md, "Keep running when SSH drops"). `tools/remote/serve.sh [port]` is the old name of the same.
It prints the port it actually bound and the matching tunnel command, e.g.
`ssh -N -L 8766:127.0.0.1:8766 you@gpu-box`.
On the laptop (Linux, macOS or Windows 10+ with the built-in OpenSSH client):
```sh
ssh -N -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -L 8765:127.0.0.1:8765 user@gpu-box
```
Open `http://localhost:8765/`. Any free local port works (`-L 9000:127.0.0.1:8765` → `http://localhost:9000/`).

## Ports
- **Configurable:** `--port` > env `GTWB_PORT` > `config/server.toml` `[server] port` > 8765.
- **Busy port:** the next free port is used automatically (up to `--port-tries`, default 20) and printed;
  `--no-port-auto` fails instead; `--port 0` lets the OS pick any free port.
- **Find the port later:** `$XDG_RUNTIME_DIR/gt_workbench/server-<pid>.json` (Windows: `%LOCALAPPDATA%\gt_workbench`).
- **Laptop side:** if your local port is taken too, forward any free one: `-L 9000:127.0.0.1:<remote port>`.
- **Windows dev box:** the server binds with SO_EXCLUSIVEADDRUSE, so it can never share a busy port by accident.

## Design
- **One tunnel is enough.** The page, the API, images, point clouds and live-follow all use the same origin. The
  What-if model server (`adapters/live`, 127.0.0.1:8790 on the same machine) is reached through the backend's proxy,
  so it needs no second tunnel.
- **Nothing is exposed on the LAN.** Both servers bind 127.0.0.1 only; `--host 0.0.0.0` is possible but not
  recommended (there is no authentication). SSH provides authentication and encryption.
- **No silent fallback.** A page served by the backend never switches to synthetic MOCK data or to another local
  backend when the first `/api/health` answer is slow over the tunnel; it retries with backoff and then reports the
  backend as unreachable (tested in `tests/frontend/test_data.js`).
- **Latency.** Frames are prefetched (±N) and point clouds are sent as compact binary, so a LAN/VPN round trip is
  paid once per frame, not per request. Measure with the frame-switch probes in the integration's tests.

## Limits
- If the tunnel drops, requests fail until `ssh` is restarted; reload the page after reconnecting.
- Several users on one machine: start one workbench per user on different ports.
