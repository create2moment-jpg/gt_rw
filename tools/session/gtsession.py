#!/usr/bin/env python3
"""Detached commands that survive a lost SSH connection, with nothing extra on the host (stdlib only, POSIX).

    python3 -I -B tools/session/gtsession.py start NAME [--cwd DIR] [--replace] -- CMD [ARGS...]
    python3 -I -B tools/session/gtsession.py follow [NAME] [--tail N] [--no-ask]
    python3 -I -B tools/session/gtsession.py list [--json]
    python3 -I -B tools/session/gtsession.py status NAME          exit 0 = running, 1 = not running
    python3 -I -B tools/session/gtsession.py stop NAME|--all [--timeout S]
    python3 -I -B tools/session/gtsession.py restart NAME
    python3 -I -B tools/session/gtsession.py supported            exit 0 when detaching works here

The scripts in commands/ call it (``_common.sh``: long commands started from an SSH terminal run detached and the
terminal follows them); people use it through ``sh commands/70_session.sh``.

How it works
    ``start`` forks, calls ``setsid`` and forks again: the command lives in its own session with no controlling
    terminal, so the hang-up of the SSH terminal (SIGHUP to the terminal's session) never reaches it, and nothing
    on the host is needed (no tmux, screen, nohup or setsid program). The second child is a small supervisor: it
    runs the command with stdin from /dev/null and stdout + stderr appended to ``<dir>/<name>.out``, waits for it
    and writes the exit code to ``<dir>/<name>.json``. The supervisor ignores SIGINT, SIGTERM and SIGHUP so the end is
    always recorded; the command gets the default handlers. ``stop`` sends SIGINT to the session's process group
    (what Ctrl-C did in the terminal), then SIGTERM, then SIGKILL, each after ``--timeout`` seconds.

    ``follow`` prints the output of the current start and then new lines as they come, and ends with the command's
    exit code when it ends. Ctrl-C only stops following; in a terminal it asks whether to stop the command too.

State directory: ``$GTWB_SESSION_DIR``, else ``$COMMAND_RUNS_ROOT/_detached``, else
``<workspace>/artifacts/command_runs/_detached``. ``<name>.json`` holds the command line, working directory,
host, process ids, start / end times and the exit code. The environment of the start goes to ``<name>.env``
(owner-only, 0600; it may hold secrets), only so ``restart`` runs the command exactly as before (same port,
same python). Ended entries older than ``KEEP_DAYS`` days are removed at the next start (the newest ``KEEP_ENDED``
are kept); ``.out`` files are rotated at ``OUT_ROTATE_BYTES``, also while the command runs. An entry of another
host (a shared state directory) is shown, never stopped or removed here.

Exit codes: 0 ok; 1 not running / not found / could not start; 2 usage error; 3 a running command of that name
exists or is being started (start); 4 detaching is not supported here (no os.fork / os.setsid, e.g. Windows);
5 a file system error (state directory not writable, ...); 6 the start was not confirmed in time (it may be
running: never start it again blindly).
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCHEMA = "gtwb.session/1"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
KEEP_DAYS = 14
KEEP_ENDED = 50
OUT_ROTATE_BYTES = 64 * 1024 * 1024
POLL_S = 0.3
START_WAIT_S = 15.0
ENV_MARK = "GTWB_DETACHED"          # set in the command's environment: "already detached" (no second detach)
WS = Path(__file__).resolve().parents[2]
# POSIX-only calls, looked up once (the module imports on Windows too: ``supported()`` is then False)
_fork = getattr(os, "fork", None)
_setsid = getattr(os, "setsid", None)
_killpg = getattr(os, "killpg", None)
_getpgid = getattr(os, "getpgid", None)
_SIGHUP = getattr(signal, "SIGHUP", signal.SIGTERM)
_SIGQUIT = getattr(signal, "SIGQUIT", signal.SIGTERM)
_SIGKILL = getattr(signal, "SIGKILL", signal.SIGTERM)
_SIGCHLD = getattr(signal, "SIGCHLD", None)
HOST = socket.gethostname()
RESTART_GRACE_S = 4.0                # follow: an end followed by a new start within this time is a restart


class SessionError(Exception):
    """A user-facing failure (message printed, exit code ``code``)."""

    def __init__(self, msg: str, code: int = 2) -> None:
        super().__init__(msg)
        self.code = code


# ---------------------------------------------------------------- state files
def state_dir() -> Path:
    d = os.environ.get("GTWB_SESSION_DIR") or ""
    if d:
        return Path(d)
    root = os.environ.get("COMMAND_RUNS_ROOT") or ""
    return (Path(root) if root else WS / "artifacts" / "command_runs") / "_detached"


def check_name(name: str) -> str:
    if not NAME_RE.match(name or ""):
        raise SessionError(f"not a session name: {name!r} (letters, digits, _ . -; at most 64)")
    return name


def _paths(name: str) -> tuple[Path, Path]:
    d = state_dir()
    return d / f"{name}.json", d / f"{name}.out"


def _env_path(name: str) -> Path:
    return state_dir() / f"{name}.env"


def _restart_marker(name: str) -> Path:
    """Present while ``restart`` runs: a follower then waits for the new start instead of ending."""
    return state_dir() / f".{name}.restarting"


def save_env(name: str, env: dict[str, str]) -> None:
    """The start environment, owner-only (0600), for restart."""
    p = _env_path(name)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(env, fh)
    os.replace(tmp, p)


def load_env(name: str) -> dict[str, str] | None:
    try:
        env = json.loads(_env_path(name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return {str(k): str(v) for k, v in env.items()} if isinstance(env, dict) else None


def read_state(name: str) -> dict[str, Any] | None:
    p, _o = _paths(name)
    try:
        st = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return st if isinstance(st, dict) and st.get("schema") == SCHEMA else None


def write_state(st: dict[str, Any]) -> None:
    p, _o = _paths(st["name"])
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except PermissionError:   # alive, another user's
        return True
    except OSError:           # ProcessLookupError; on Windows any OSError (no such pid)
        return False
    return True


def proc_start(pid: int) -> str:
    """The process start time from /proc/<pid>/stat (clock ticks since boot; '' without /proc): with the pid it
    names one process, so a pid reused after a reboot or a crash is not taken for the supervisor."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    fields = raw[raw.rfind(")") + 2:].split()
    return fields[19] if len(fields) > 19 else ""


def _is_our_supervisor(st: dict[str, Any]) -> bool:
    pid = int(st.get("pid") or 0)
    if not _pid_alive(pid):
        return False
    want = str(st.get("pid_start") or "")
    if not want or not Path("/proc").is_dir():   # no /proc (macOS): the pid alone
        return True
    return proc_start(pid) == want


def other_host(st: dict[str, Any] | None) -> bool:
    """Started on another machine (a shared state directory): its pids mean nothing here."""
    return bool(st) and bool(st.get("host")) and st.get("host") != HOST


def is_running(st: dict[str, Any] | None) -> bool:
    return bool(st) and not other_host(st) and st.get("state") == "running" and _is_our_supervisor(st)


def child_alive(st: dict[str, Any] | None) -> bool:
    """The command itself still runs (also when its supervisor is gone: a 'lost' entry)."""
    if not st or other_host(st) or st.get("state") != "running":
        return False
    pid = int(st.get("child_pid") or 0)
    if not _pid_alive(pid):
        return False
    want = str(st.get("child_start") or "")
    return not want or not Path("/proc").is_dir() or proc_start(pid) == want


def describe(st: dict[str, Any]) -> str:
    """running | exit <rc> | on <host> | lost (the supervisor died without recording the end, e.g. SIGKILL or a reboot;
    'lost, still running' when the command itself lives on)."""
    if other_host(st):
        return f"on {st.get('host')}"
    if is_running(st):
        return "running"
    if st.get("state") == "ended":
        return f"exit {st.get('rc')}"
    return "lost, still running" if child_alive(st) else "lost"


def all_states() -> list[dict[str, Any]]:
    out = []
    d = state_dir()
    with contextlib.suppress(OSError):
        for p in d.glob("*.json"):
            st = read_state(p.stem)
            if st:
                out.append(st)
    out.sort(key=lambda s: float(s.get("started") or 0), reverse=True)
    return out


def gc(now: float | None = None) -> None:
    """Remove ended / lost entries older than KEEP_DAYS (the newest KEEP_ENDED stay); never a running one."""
    now = time.time() if now is None else now
    ended = [s for s in all_states() if not other_host(s) and not is_running(s) and not child_alive(s)]
    for i, st in enumerate(ended):
        if i < KEEP_ENDED and now - float(st.get("ended") or st.get("started") or 0) < KEEP_DAYS * 86400:
            continue
        p, o = _paths(st["name"])
        for f in (p, o, o.with_name(o.name + ".1"), _env_path(st["name"])):
            with contextlib.suppress(OSError):
                f.unlink()


# ---------------------------------------------------------------- start (double fork + setsid + supervisor)
def supported() -> bool:
    return None not in (_fork, _setsid, _killpg, _getpgid)


def _rotate(out: Path) -> None:
    with contextlib.suppress(OSError):
        if out.stat().st_size > OUT_ROTATE_BYTES:
            os.replace(out, out.with_name(out.name + ".1"))


def _child_signals() -> None:   # the command: default handlers (the supervisor ignores them)
    for s in (signal.SIGINT, signal.SIGTERM, _SIGHUP, _SIGQUIT):
        signal.signal(s, signal.SIG_DFL)


def _report(fd: int, msg: str) -> None:
    """Tell the starter; it may be gone already (Ctrl-C, the SSH drop): never let that stop the supervisor."""
    with contextlib.suppress(OSError):
        os.write(fd, msg.encode())
    with contextlib.suppress(OSError):
        os.close(fd)


def _rotate_live(out: Path) -> None:
    """Rotation while the command writes: copy, then truncate (the writers append, so they go on at the new end; a
    line written between the copy and the truncate can be lost, the run folder's log.txt still has it)."""
    import shutil

    with contextlib.suppress(OSError):
        if out.stat().st_size > OUT_ROTATE_BYTES:
            shutil.copyfile(out, out.with_name(out.name + ".1"))
            os.truncate(out, 0)


def _supervise(name: str, argv: list[str], cwd: str, out: Path, offset: int, color: bool, report_fd: int,
               run_env: dict[str, str] | None = None) -> int:
    """Runs in the detached grandchild: start the command, report, wait, record the end. Returns the exit status."""
    for s in (signal.SIGINT, signal.SIGTERM, _SIGHUP):
        signal.signal(s, signal.SIG_IGN)
    started = time.time()
    st: dict[str, Any] = {
        "schema": SCHEMA, "name": name, "argv": argv, "cwd": cwd, "pid": os.getpid(), "pid_start": proc_start(os.getpid()), "pgid": _getpgid(0) if _getpgid else 0,
        "child_pid": None, "host": socket.gethostname(), "started": started,
        "started_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(started)),
        "out": str(out), "out_offset": offset, "color": color, "state": "running", "rc": None, "ended": None,
    }
    env = dict(os.environ if run_env is None else run_env)
    env[ENV_MARK] = name
    env["GTWB_COLOR"] = "1" if color else ""
    try:
        with open(out, "ab", buffering=0) as fh:
            fh.write(f"=== {st['started_iso']} {name}: {' '.join(argv)}\n".encode())
            proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
                                    close_fds=True, preexec_fn=_child_signals)
    except OSError as e:
        _report(report_fd, f"err {type(e).__name__}: {e}\n")
        return 127
    st["child_pid"] = proc.pid
    st["child_start"] = proc_start(proc.pid)
    write_state(st)
    _report(report_fd, f"ok {os.getpid()}\n")
    import threading

    def rotate_loop() -> None:   # a blocking wait below; the size check sleeps here (no busy polling)
        while True:
            time.sleep(30)
            _rotate_live(out)

    threading.Thread(target=rotate_loop, name="gtsession-rotate", daemon=True).start()
    rc = proc.wait()
    st.update(state="ended", rc=rc if rc >= 0 else 128 - rc, ended=time.time())
    with contextlib.suppress(OSError), open(out, "ab", buffering=0) as fh:
        fh.write(f"=== {time.strftime('%Y-%m-%dT%H:%M:%S%z')} {name} finished: exit {st['rc']}\n".encode())
    write_state(st)
    return 0


def start(name: str, argv: list[str], cwd: str | None = None, *, replace: bool = False, color: bool = False,
          env: dict[str, str] | None = None) -> int:
    """Start ``argv`` detached as ``name`` with ``env`` (default: this process's environment); returns the supervisor
    pid once the command runs."""
    check_name(name)
    if not argv:
        raise SessionError("start: no command after --")
    if not supported():
        raise SessionError("detaching needs os.fork / os.setsid (Linux, macOS); run the command in the terminal", 4)
    cwd = str(Path(cwd or os.getcwd()).resolve())
    if not Path(cwd).is_dir():
        raise SessionError(f"start: no folder {cwd}")
    fcntl: Any = importlib.import_module("fcntl")   # POSIX (supported() above); dynamic: the Windows stub lacks flock

    if _SIGCHLD is not None:   # an inherited SIG_IGN would break waitpid here and the exit code in the supervisor
        signal.signal(_SIGCHLD, signal.SIG_DFL)
    run_env = dict(os.environ if env is None else env)
    d = state_dir()
    d.mkdir(parents=True, exist_ok=True)
    lfd = os.open(d / f".{name}.lock", os.O_CREAT | os.O_WRONLY, 0o600)
    try:   # one start per name at a time (two terminals starting the workbench at once); the kernel frees it on exit
        fcntl.flock(lfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(lfd)
        raise SessionError(f"'{name}' is being started by another call; try again in a moment", 3) from None
    try:
        old = read_state(name)
        if old is not None and (is_running(old) or child_alive(old)):
            if not replace:
                raise SessionError(f"'{name}' is already running (pid {old.get('pid')}): sh commands/70_session.sh attach {name}", 3)
            stop(name)
        gc()
        save_env(name, run_env)
        _st, out = _paths(name)
        _rotate(out)
        offset = out.stat().st_size if out.exists() else 0
        r, w = os.pipe()
        assert _fork is not None and _setsid is not None   # supported() above
        pid = _fork()
        if pid == 0:   # first child: new session, fork the supervisor, leave
            try:
                for sig in (signal.SIGINT, _SIGHUP):   # the starter's terminal may go away right now
                    signal.signal(sig, signal.SIG_IGN)
                os.close(r)
                _setsid()
                if _fork() != 0:
                    os._exit(0)
                os.chdir(cwd)
                devnull = os.open(os.devnull, os.O_RDWR)
                logfd = os.open(out, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
                os.dup2(devnull, 0)
                os.dup2(logfd, 1)
                os.dup2(logfd, 2)
                for fd in (devnull, logfd):
                    if fd > 2:
                        os.close(fd)
                os.closerange(3, w)
                os.closerange(w + 1, 256)
                rc = _supervise(name, argv, cwd, out, offset, color, w, run_env)
            except BaseException as e:   # never return into the caller's code in a forked child
                with contextlib.suppress(OSError):
                    os.write(w, f"err {type(e).__name__}: {e}\n".encode())
                os._exit(70)
            os._exit(rc)
        os.close(w)
        os.waitpid(pid, 0)   # the first child exits at once (the supervisor is re-parented to init)
        msg = _read_report(r, START_WAIT_S)
        if msg.startswith("timed out"):   # slow disk / busy host: it may be running anyway; never start it twice
            cur = read_state(name)
            if cur is not None and cur.get("started") != (old or {}).get("started") and is_running(cur):
                return int(cur["pid"])
            raise SessionError(f"'{name}' did not confirm its start within {START_WAIT_S:g} s; it may still be "
                               "starting: check sh commands/70_session.sh before starting it again", 6)
        if not msg.startswith("ok "):
            raise SessionError(f"could not start '{name}': {msg[4:] if msg.startswith('err ') else msg or 'no answer'}", 1)
        return int(msg.split()[1])
    finally:
        os.close(lfd)   # releases the lock (the file stays: removing it would race with the next starter)


def _read_report(fd: int, timeout_s: float) -> str:
    import select

    buf = b""
    end = time.monotonic() + timeout_s
    try:
        while b"\n" not in buf:
            left = end - time.monotonic()
            if left <= 0:
                return "timed out waiting for the supervisor"
            ready, _w, _x = select.select([fd], [], [], left)
            if not ready:
                continue
            chunk = os.read(fd, 4096)
            if not chunk:
                break
            buf += chunk
    finally:
        os.close(fd)
    return buf.decode("utf-8", "replace").strip()


# ---------------------------------------------------------------- stop / restart
def stop(name: str, timeout_s: float = 20.0) -> bool:
    """SIGINT to the process group, then SIGTERM, then SIGKILL. True when something was running."""
    st = read_state(check_name(name))
    if st is not None and other_host(st):
        raise SessionError(f"'{name}' runs on {st.get('host')}, not here ({HOST}): stop it there", 1)
    if st is None or not (is_running(st) or child_alive(st)):   # a lost entry whose command lives on is stopped too
        return False

    def alive() -> bool:
        cur = read_state(name)
        return is_running(cur) or child_alive(cur if cur and cur.get("started") == st.get("started") else st)

    pgid = int(st.get("pgid") or 0)
    for sig in (signal.SIGINT, signal.SIGTERM, _SIGKILL):
        try:
            if pgid > 1 and _killpg is not None:
                _killpg(pgid, sig)
        except ProcessLookupError:
            pass
        except PermissionError:
            raise SessionError(f"'{name}': no permission to signal its processes (another user's?)", 1) from None
        end = time.monotonic() + (timeout_s if sig != _SIGKILL else 5.0)
        while time.monotonic() < end:
            if not alive():
                _mark_killed(name, st)
                return True
            time.sleep(POLL_S)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.kill(int(st["pid"]), _SIGKILL)
    _mark_killed(name, st)
    return True


def _mark_killed(name: str, st: dict[str, Any]) -> None:
    """After SIGKILL the supervisor could not record the end: exit 137 (128 + SIGKILL), as a shell reports it."""
    cur = read_state(name) or st
    if cur.get("state") == "running" and cur.get("started") == st.get("started"):
        cur.update(state="ended", rc=137, ended=time.time())
        write_state(cur)


def restart(name: str) -> int:
    st = read_state(check_name(name))
    if not st:
        raise SessionError(f"nothing named '{name}' was started here (sh commands/70_session.sh)", 1)
    marker = _restart_marker(name)
    marker.write_text(str(os.getpid()), encoding="utf-8")
    try:
        stop(name)
        # the environment of the first start (same port, same python), else this one's
        return start(name, list(st["argv"]), st.get("cwd"), color=bool(st.get("color")), env=load_env(name))
    finally:
        marker.unlink(missing_ok=True)


# ---------------------------------------------------------------- follow
def newest(running_only: bool = False) -> dict[str, Any] | None:
    for st in all_states():
        if not running_only or is_running(st) or child_alive(st):
            return st
    return None


def _tail_offset(out: Path, lines: int) -> int:
    try:
        size = out.stat().st_size
        with open(out, "rb") as fh:
            back = min(size, 256 * 1024)
            fh.seek(size - back)
            data = fh.read()
    except OSError:
        return 0
    idx = len(data)
    for _ in range(lines + 1):
        idx = data.rfind(b"\n", 0, idx)
        if idx < 0:
            return size - back
    return size - back + idx + 1


def follow(name: str | None, tail: int | None = None, ask: bool = True, out_stream: Any = None) -> int:
    """Print the command's output until it ends; returns its exit code (130 when only the watching was stopped)."""
    stream = out_stream or sys.stdout.buffer
    st = read_state(check_name(name)) if name else (newest(running_only=True) or newest())
    if not st:
        raise SessionError(f"nothing named '{name}' here (sh commands/70_session.sh lists them)" if name
                           else "nothing was started detached here yet", 1)
    sname: str = st["name"]
    out = Path(st["out"])
    pos = _tail_offset(out, tail) if tail is not None else int(st.get("out_offset") or 0)
    try:
        while True:
            pos = _copy_new(out, pos, stream)
            cur = read_state(sname) or st
            if not (is_running(cur) or child_alive(cur)):
                pos = _copy_new(out, pos, stream)
                if cur.get("started") != st.get("started"):   # restarted meanwhile: keep following the new start
                    st = cur
                    continue
                # a restart (marker): the old start ended, the new one comes now; an ordinary end returns at once
                grace = time.monotonic() + (START_WAIT_S + RESTART_GRACE_S if _restart_marker(sname).exists() else 0)
                while time.monotonic() < grace:
                    time.sleep(POLL_S)
                    nxt = read_state(sname)
                    if nxt and nxt.get("started") != st.get("started"):
                        break
                else:
                    nxt = None
                if nxt:
                    st = nxt
                    continue
                if cur.get("state") == "ended":
                    return int(cur.get("rc") or 0)
                stream.write(f"[{sname}: the supervisor is gone without an exit code (killed or rebooted)]\n".encode())
                stream.flush()
                return 1
            time.sleep(POLL_S)
    except KeyboardInterrupt:
        with contextlib.suppress(Exception):
            stream.write(b"\n")
            stream.flush()
        if ask and sys.stdin.isatty() and is_running(read_state(sname)):
            try:
                a = input(f"stopped watching. Stop '{sname}' as well? [y/N] ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                a = ""
            if a in ("y", "yes"):
                stop(sname)
                print(f"'{sname}' stopped")
                return 130
        print(f"'{sname}' keeps running. Back to it: sh commands/70_session.sh attach {sname}   "
              f"stop it: sh commands/70_session.sh stop {sname}")
        return 130
    except BrokenPipeError:   # the terminal went away (SSH drop): the command is unaffected
        return 0


def _copy_new(out: Path, pos: int, stream: Any) -> int:
    try:
        size = out.stat().st_size
    except OSError:
        return pos
    if size < pos:   # rotated / truncated: start again from the top
        pos = 0
    if size == pos:
        return pos
    with open(out, "rb") as fh:
        fh.seek(pos)
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            stream.write(chunk)
            pos += len(chunk)
    stream.flush()
    return pos


# ---------------------------------------------------------------- list
def _age(seconds: float) -> str:
    s = int(max(0, seconds))
    if s < 120:
        return f"{s}s"
    if s < 7200:
        return f"{s // 60}m"
    if s < 172800:
        return f"{s // 3600}h{(s % 3600) // 60:02d}m"
    return f"{s // 86400}d"


def list_rows() -> list[dict[str, Any]]:
    now = time.time()
    rows = []
    for st in all_states():
        state = describe(st)
        end = float(st.get("ended") or now) if state != "running" else now
        rows.append({"name": st["name"], "state": state, "pid": st.get("pid"), "started": st.get("started_iso"),
                     "duration": _age(end - float(st.get("started") or now)), "command": " ".join(st.get("argv") or []),
                     "out": st.get("out")})
    rows.sort(key=lambda r: (r["state"] != "running",))
    return rows


def print_list(as_json: bool) -> None:
    rows = list_rows()
    if as_json:
        print(json.dumps(rows, indent=1))
        return
    if not rows:
        print("nothing was started detached here yet")
        return
    w = max(len(r["name"]) for r in rows)
    for r in rows:
        cmd = r["command"]
        print(f"{r['name']:<{w}}  {r['state']:<8}  {r['duration']:>7}  {cmd if len(cmd) < 90 else cmd[:87] + '...'}")


def logind_kills_at_logout() -> bool:
    """systemd-logind with KillUserProcesses=yes and no linger for this user: the SSH session's processes are killed
    at logout whatever their session (cgroup). Ubuntu's default is no."""
    import getpass
    import glob

    kill = False
    for f in ["/etc/systemd/logind.conf", *sorted(glob.glob("/etc/systemd/logind.conf.d/*.conf"))]:
        try:
            for line in Path(f).read_text(encoding="utf-8", errors="replace").splitlines():
                k, sep, v = line.strip().partition("=")
                if sep and k.strip() == "KillUserProcesses":
                    kill = v.strip().lower() in ("yes", "true", "1", "on")
        except OSError:
            continue
    with contextlib.suppress(Exception):
        if kill and Path(f"/var/lib/systemd/linger/{getpass.getuser()}").exists():
            return False
    return kill


# ---------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    command: list[str] = []
    if argv[:1] == ["start"] and "--" in argv:   # the command goes after "--", untouched by the option parser
        i = argv.index("--")
        argv, command = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(prog="gtsession", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("name")
    s.add_argument("--cwd")
    s.add_argument("--replace", action="store_true", help="stop a running one of that name first")
    f = sub.add_parser("follow")
    f.add_argument("name", nargs="?")
    f.add_argument("--tail", type=int)
    f.add_argument("--no-ask", action="store_true")
    ls = sub.add_parser("list")
    ls.add_argument("--json", action="store_true")
    stt = sub.add_parser("status")
    stt.add_argument("name")
    sp = sub.add_parser("stop")
    sp.add_argument("name", nargs="?")
    sp.add_argument("--all", action="store_true")
    sp.add_argument("--timeout", type=float, default=20.0)
    rs = sub.add_parser("restart")
    rs.add_argument("name")
    sub.add_parser("supported")
    a = p.parse_args(argv)
    try:
        if a.cmd == "supported":
            return 0 if supported() else 4
        if a.cmd == "start":
            pid = start(a.name, command, a.cwd, replace=a.replace, color=os.environ.get("GTWB_COLOR") == "1")
            print(f"'{a.name}' runs detached (pid {pid}); output: {_paths(a.name)[1]}")
            if logind_kills_at_logout():
                print("warning: this host stops your processes at logout (systemd KillUserProcesses=yes), detached or "
                      "not. Once: loginctl enable-linger $USER", file=sys.stderr)
            return 0
        if a.cmd == "follow":
            return follow(a.name, a.tail, ask=not a.no_ask)
        if a.cmd == "list":
            print_list(a.json)
            return 0
        if a.cmd == "status":
            st = read_state(check_name(a.name))
            print(describe(st) if st else "unknown")
            return 0 if is_running(st) or child_alive(st) else 1   # "lost, still running" counts: it holds its port
        if a.cmd == "stop":
            names = [s["name"] for s in all_states() if is_running(s) or child_alive(s)] if a.all else (
                [a.name] if a.name else [])
            if not names:
                print("nothing to stop" if a.all else "stop: name a session or --all")
                return 0 if a.all else 2
            failed = 0
            for n in names:
                try:
                    print(f"'{n}' stopped" if stop(n, a.timeout) else f"'{n}' was not running")
                except SessionError as e:   # the others are still stopped
                    print(f"gtsession: {e}", file=sys.stderr)
                    failed = e.code
            return failed
        if a.cmd == "restart":
            pid = restart(a.name)
            print(f"'{a.name}' restarted (pid {pid})")
            return 0
    except SessionError as e:
        print(f"gtsession: {e}", file=sys.stderr)
        return e.code
    except OSError as e:
        print(f"gtsession: {type(e).__name__}: {e}", file=sys.stderr)
        return 5
    return 2


if __name__ == "__main__":
    sys.exit(main())
