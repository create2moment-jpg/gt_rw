"""Server start-up: port selection and the remote-access hint.

Port precedence: ``--port`` > env ``GTWB_PORT`` > the W25 user settings file ``server.port`` (Settings tab) >
``config/server.toml`` ``[server] port`` > 8765.
If the chosen port is busy, the next free port up to ``port + port_tries - 1`` is used (``--no-port-auto`` turns
that off and fails instead; ``--port 0`` lets the OS pick any free port). The port actually bound is printed with
the matching ``ssh -L`` command and written to ``<runtime dir>/server-<pid>.json`` so scripts can find it.

Windows note: the stdlib HTTP server sets SO_REUSEADDR, which on Windows lets a second server bind a port that is
already listening (no error, two servers on one port). The workbench server therefore uses SO_EXCLUSIVEADDRUSE on
Windows and keeps SO_REUSEADDR on POSIX (where it only skips TIME_WAIT and still refuses an active listener).
"""
from __future__ import annotations

import contextlib
import errno
import getpass
import json
import os
import socket
import sys
import tomllib
from collections.abc import Callable, Mapping
from typing import Any

from . import workspace

DEFAULT_PORT = 8765
DEFAULT_TRIES = 20
ADDR_IN_USE = {errno.EADDRINUSE, 10048, 10013}  # POSIX; WSAEADDRINUSE; WSAEACCES (port reserved / excluded)
# Settings registry (W25): server.port is shown with the port actually bound; a change applies on restart.
SETTINGS: list[dict] = [
    {"key": "server.port", "type": "int", "default": DEFAULT_PORT, "min": 0, "max": 65535, "apply": "restart",
     "label": "Port", "description": "Port of the backend (0 = any free port). --port wins; if busy the next free "
     "port is used (--no-port-auto fails instead).", "repo": ("server.toml", "server.port"), "env": ("GTWB_PORT",),
     "owner": "backend/gtdebug_backend/startup.py"},
    {"key": "server.workers", "type": "int", "default": 4, "min": 1, "max": 256, "unit": "threads", "apply": "restart",
     "label": "Worker threads", "description": "Background worker threads for heavy request work (point clouds, "
     "statistics, read-ahead); the hardware layer scales it with the CPU count.",
     "owner": "backend/gtdebug_backend/startup.py"},
]


def configured_port(cli_port: int | None, workspace_root: str,
                    env: Mapping[str, str] | None = None) -> tuple[int, str]:
    """The requested port and where it came from (cli | env | user | config | default)."""
    environ: Mapping[str, str] = os.environ if env is None else env
    if cli_port is not None:
        return cli_port, "cli"
    raw = environ.get("GTWB_PORT", "").strip() or environ.get("GTWB_SERVER_PORT", "").strip()
    if raw:
        try:
            return int(raw), "env"
        except ValueError:
            raise SystemExit(f"GTWB_PORT={raw!r} is not a port number") from None
    from .settings import userfile as U
    user = U.value("server.port", env)
    if isinstance(user, int) and not isinstance(user, bool) and 0 <= user <= 65535:
        return user, "user"
    path = str(workspace.data_path("config", "server.toml", root=workspace_root))
    if os.path.isfile(path):
        with open(path, "rb") as fh:
            port = (tomllib.load(fh).get("server") or {}).get("port")
        if port is not None:
            return int(port), "config"
    return DEFAULT_PORT, "default"


def is_addr_in_use(err: OSError) -> bool:
    return err.errno in ADDR_IN_USE or getattr(err, "winerror", None) in ADDR_IN_USE


def bind_first_free(factory: Callable[[int], Any], port: int, *, auto: bool = True, tries: int = DEFAULT_TRIES):
    """``factory(port)`` creates and binds the server; on "address in use" try the following ports.

    Returns ``(server, bound_port, skipped_ports)``. Other OS errors propagate unchanged."""
    if not 0 <= port <= 65535:
        raise SystemExit(f"port {port} out of range")
    candidates = [port] if (port == 0 or not auto) else list(range(port, min(port + max(1, tries), 65536)))
    skipped: list[int] = []
    for p in candidates:
        try:
            srv = factory(p)
        except OSError as err:
            if not is_addr_in_use(err):
                raise
            skipped.append(p)
            continue
        return srv, srv.server_address[1], skipped
    hint = "" if auto else " (automatic port selection is off: --no-port-auto)"
    raise SystemExit(f"no free port in {candidates[0]}..{candidates[-1]}{hint}; choose one with --port or GTWB_PORT")


def runtime_dir() -> str:
    """Per-user runtime directory for the port file (XDG_RUNTIME_DIR on Linux)."""
    base = os.environ.get("XDG_RUNTIME_DIR") or (
        os.environ.get("LOCALAPPDATA") if os.name == "nt" else os.path.join(os.path.expanduser("~"), ".cache"))
    return os.path.join(base or os.path.expanduser("~"), "gt_workbench")


def write_port_file(host: str, port: int, directory: str | None = None) -> str | None:
    """Best effort: ``server-<pid>.json`` with host/port/pid; returns its path or None."""
    d = directory or runtime_dir()
    try:
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"server-{os.getpid()}.json")
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"host": host, "port": port, "pid": os.getpid(), "url": f"http://{host}:{port}/"}, fh)
        os.replace(tmp, path)
        return path
    except OSError:
        return None


def remove_port_file(path: str | None) -> None:
    if path:
        with contextlib.suppress(OSError):
            os.remove(path)


def access_hint(host: str, port: int) -> str:
    """How to open the workbench, including the SSH tunnel command for remote use."""
    if host in ("127.0.0.1", "localhost", "::1"):
        try:
            user = getpass.getuser()
        except Exception:  # only cosmetic: never fail start-up over the user name
            user = "you"
        machine = socket.getfqdn() or socket.gethostname()
        return (f"open http://localhost:{port}/  |  from another machine: "
                f"ssh -N -L {port}:127.0.0.1:{port} {user}@{machine}  then http://localhost:{port}/")
    return f"open http://{host}:{port}/ (bound to {host}: reachable from the network, no authentication)"


def set_exclusive_bind(sock: socket.socket) -> None:
    """Refuse to share a listening port (see the module docstring)."""
    if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
