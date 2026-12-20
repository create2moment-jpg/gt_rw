"""Workspace / reference / environment helpers for the validator (stdlib only).

Read-only towards the reference: the reference path is only resolved (config/reference_project.toml,
config/reference_project.local.toml, $GTDEBUG_REFERENCE_PATH - the same rule as tools/integrity and the capture
adapter's safety layer) and its ``*/src`` dirs are put on the children's PYTHONPATH.
"""
from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

WS = Path(__file__).resolve().parents[3]
TOOLS = WS / "tools" / "validate"
PROBES = TOOLS / "gpuval" / "probes"
# the reference's source roots (adapters/capture/README.md "Setup on the GPU machine", step 3)
REFERENCE_SRC = ("xtorch_usecases/src", "xtorch/src", "xtorch_common/src", "xtorch_extensions/src", "xcontract/src",
                 "xusecases/src", "loomy/src", "loomy_usecases/src", "evil/src")


def reference_config(ws: Path = WS, env: dict[str, str] | None = None) -> dict:
    """{path, source, exists, problems}: which file / variable named the reference checkout."""
    env = dict(os.environ if env is None else env)
    cfg_file = ws / "config" / "reference_project.toml"
    out: dict[str, Any] = {"path": "", "source": None, "exists": False, "problems": []}
    try:
        with open(cfg_file, "rb") as fh:
            cfg = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError) as e:
        out["problems"].append(f"{cfg_file}: {e}")
        cfg = {}
    path = str((cfg.get("reference") or {}).get("path") or "")
    source = "config/reference_project.toml" if path else None
    local = ws / "config" / "reference_project.local.toml"
    if local.is_file():
        try:
            with open(local, "rb") as fh:
                lp = str((tomllib.load(fh).get("reference") or {}).get("path") or "")
            if lp:
                path, source = lp, "config/reference_project.local.toml"
        except (OSError, tomllib.TOMLDecodeError) as e:
            out["problems"].append(f"{local}: {e}")
    ov = env.get("GTDEBUG_REFERENCE_PATH")
    if ov and (not path or not Path(path).exists()) and Path(ov).exists():
        path, source = ov, "GTDEBUG_REFERENCE_PATH"
    out.update(path=path, source=source, exists=bool(path) and Path(path).is_dir())
    if not path:
        out["problems"].append("reference path not configured (config/reference_project.local.toml or "
                               "$GTDEBUG_REFERENCE_PATH)")
    elif not out["exists"]:
        out["problems"].append(f"reference path {path} does not exist on this machine")
    return out


def is_inside(path: str | os.PathLike, root: str | os.PathLike) -> bool:
    p, r = os.path.normcase(os.path.realpath(path)), os.path.normcase(os.path.realpath(root))
    return p == r or p.startswith(r.rstrip(os.sep) + os.sep)


def child_pythonpath(reference: str | None, existing: str | None, ws: Path = WS) -> str:
    """PYTHONPATH for model-environment children: what the user exported, then the reference ``*/src`` dirs that
    exist, then the workspace adapters (capture, live) - each once."""
    parts: list[str] = [p for p in (existing or "").split(os.pathsep) if p]
    add = []
    if reference:
        add += [str(Path(reference) / s) for s in REFERENCE_SRC if (Path(reference) / s).is_dir()]
    add += [str(ws / "adapters" / "capture"), str(ws / "adapters" / "live"), str(ws / "adapters" / "perfkit")]
    seen = {os.path.normcase(os.path.abspath(p)) for p in parts}
    for p in add:
        k = os.path.normcase(os.path.abspath(p))
        if k not in seen:
            parts.append(p)
            seen.add(k)
    return os.pathsep.join(parts)


def child_env(reference: str | None, extra: dict[str, str] | None = None, base: dict[str, str] | None = None) -> dict:
    env = dict(os.environ if base is None else base)
    env["PYTHONPATH"] = child_pythonpath(reference, env.get("PYTHONPATH"))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    if reference and not env.get("GTDEBUG_REFERENCE_PATH"):
        env["GTDEBUG_REFERENCE_PATH"] = str(reference)
    env.update(extra or {})
    return env


def git_commit(ws: Path = WS) -> dict:
    """{commit, dirty, branch} of the workspace (read-only git; never run against the reference)."""
    def g(*a: str) -> str | None:
        try:
            r = subprocess.run(["git", "-C", str(ws), *a], capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout.strip() if r.returncode == 0 else None

    st = g("status", "--porcelain", "--untracked-files=no")
    return {"commit": g("rev-parse", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": None if st is None else bool(st), "dirty_files": (st or "").splitlines()[:30]}


def free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def http(method: str, url: str, body: Any = None, *, headers: dict[str, str] | None = None,
         timeout: float = 120.0) -> tuple[int, dict[str, str], Any, float]:
    """(status, headers, parsed JSON or text, ms). Never raises for HTTP errors; connection errors -> status 0."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json",
                                                                         **(headers or {})})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw, status, hdrs = r.read(), r.status, dict(r.headers.items())
    except urllib.error.HTTPError as e:
        raw, status, hdrs = e.read(), e.code, dict(e.headers.items()) if e.headers else {}
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        return 0, {}, f"{type(e).__name__}: {e}", (time.perf_counter() - t0) * 1000
    ms = (time.perf_counter() - t0) * 1000
    try:
        return status, hdrs, json.loads(raw.decode("utf-8")), ms
    except (UnicodeDecodeError, json.JSONDecodeError):
        return status, hdrs, raw.decode("utf-8", "replace")[:2000], ms


def wait_http(url: str, *, timeout_s: float, alive: Any = None, interval_s: float = 2.0,
              cancelled: Any = None) -> tuple[bool, float]:
    """Poll ``url`` until 200, the child died (``alive()`` False), cancel or time-out -> (ok, seconds)."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        st, _h, _b, _ms = http("GET", url, timeout=5)
        if st == 200:
            return True, time.monotonic() - t0
        if alive is not None and not alive():
            return False, time.monotonic() - t0
        if cancelled is not None and cancelled():
            return False, time.monotonic() - t0
        time.sleep(interval_s)
    return False, time.monotonic() - t0


def parse_server_timing(value: str | None) -> dict[str, float]:
    """``Server-Timing: compute;dur=12.3;desc="x", nvme_read;dur=4`` -> {stage: ms} (summed per name)."""
    out: dict[str, float] = {}
    for part in (value or "").split(","):
        bits = [b.strip() for b in part.split(";") if b.strip()]
        if not bits:
            continue
        name, dur = bits[0], 0.0
        for b in bits[1:]:
            if b.startswith("dur="):
                with contextlib.suppress(ValueError):
                    dur = float(b[4:])
        out[name] = round(out.get(name, 0.0) + dur, 3)
    return out


def header(headers: dict[str, str], name: str) -> str | None:
    for k, v in headers.items():
        if k.lower() == name.lower():
            return v
    return None


def listening_addresses(port: int) -> list[str] | None:
    """Local addresses listening on ``port`` (Linux /proc/net/tcp{,6}); None when not readable (not Linux)."""
    if not sys.platform.startswith("linux"):
        return None
    out: list[str] = []
    for fn, v6 in (("/proc/net/tcp", False), ("/proc/net/tcp6", True)):
        lines: list[str] = []
        try:
            lines = Path(fn).read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            f = line.split()
            if len(f) < 4 or f[3] != "0A":  # 0A = LISTEN
                continue
            addr, p = f[1].rsplit(":", 1)
            if int(p, 16) != port:
                continue
            out.append(_hex_addr(addr, v6))
    return out


def _hex_addr(h: str, v6: bool) -> str:
    if not v6:
        b = bytes.fromhex(h)[::-1]
        return ".".join(str(x) for x in b)
    words = [bytes.fromhex(h[i:i + 8])[::-1].hex() for i in range(0, 32, 8)]
    full = "".join(words)
    if full == "0" * 32:
        return "::"
    if full == "0" * 31 + "1":
        return "::1"
    if full.startswith("0" * 20 + "ffff"):
        b = bytes.fromhex(full[24:])
        return "::ffff:" + ".".join(str(x) for x in b)
    return ":".join(full[i:i + 4] for i in range(0, 32, 4))


def pid_on_port(port: int) -> int | None:
    """Windows: the PID listening on 127.0.0.1:<port> (a venv python.exe is a launcher whose child is the server)."""
    if os.name != "nt":
        return None
    try:
        out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        f = line.split()
        if len(f) >= 5 and f[1].endswith(f":{port}") and f[3].upper() == "LISTENING":
            with contextlib.suppress(ValueError):
                return int(f[4])
    return None


def sha256_file(path: str | os.PathLike, chunk: int = 4 << 20) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def backend_python(ws: Path = WS) -> str:
    """The workbench's own interpreter: the uv .venv when present (numpy), else this interpreter."""
    for cand in (ws / ".venv" / "bin" / "python", ws / ".venv" / "Scripts" / "python.exe"):
        if cand.is_file():
            return str(cand)
    return sys.executable
