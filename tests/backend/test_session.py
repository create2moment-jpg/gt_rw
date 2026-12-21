"""Detached commands that survive a lost SSH connection (tools/session/gtsession.py, commands/_common.sh GTWB_DETACH,
commands/70_session.sh): start / follow / exit code, a hang-up of the starting terminal's session, stop (Ctrl-C, then
TERM, then KILL), restart with the same arguments, duplicate names, pid reuse, clean-up, and which commands detach
(long ones over SSH; never from the workbench, never twice). The real starts need POSIX (fork / setsid); on Windows
only the platform-independent parts run."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
from helpers import WS

GS_PATH = Path(WS) / "tools" / "session" / "gtsession.py"
_spec = importlib.util.spec_from_file_location("gtsession_under_test", GS_PATH)
assert _spec is not None and _spec.loader is not None
GS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(GS)

POSIX = os.name == "posix" and shutil.which("sh") is not None and GS.supported()
posix_only = pytest.mark.skipif(not POSIX, reason="detaching needs POSIX fork / setsid and sh")


def _env(sdir: Path, **extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GTWB_", "SSH_")) and k not in ("TMUX", "STY", "COMMAND_RUNS_ROOT")}
    env["GTWB_SESSION_DIR"] = str(sdir)
    env.update(extra)
    return env


def gs(sdir: Path, *args: str, timeout: float = 60, **extra: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-I", "-B", str(GS_PATH), *args], env=_env(sdir, **extra),
                          capture_output=True, text=True, timeout=timeout)


def state(sdir: Path, name: str) -> dict:
    return json.loads((sdir / f"{name}.json").read_text(encoding="utf-8"))


def wait_ended(sdir: Path, name: str, timeout: float = 20) -> dict:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        p = sdir / f"{name}.json"
        if p.exists():
            st = state(sdir, name)
            if st.get("state") == "ended":
                return st
        time.sleep(0.1)
    raise AssertionError(f"{name} did not end")


# ---------------------------------------------------------------- platform independent
def test_names_are_checked():
    for bad in ("", "a/b", "../x", "-x", "a b", "x" * 65):
        with pytest.raises(GS.SessionError):
            GS.check_name(bad)
    assert GS.check_name("25_eval_capture_1221_010203") == "25_eval_capture_1221_010203"


def test_no_fork_is_a_clear_error_not_a_crash(monkeypatch, tmp_path):
    monkeypatch.setenv("GTWB_SESSION_DIR", str(tmp_path))
    monkeypatch.setattr(GS, "_fork", None)
    assert GS.supported() is False
    with pytest.raises(GS.SessionError) as e:
        GS.start("x", ["true"])
    assert e.value.code == 4
    assert GS.main(["supported"]) == 4


def test_state_dir_defaults(monkeypatch, tmp_path):
    monkeypatch.delenv("GTWB_SESSION_DIR", raising=False)
    monkeypatch.setenv("COMMAND_RUNS_ROOT", str(tmp_path))
    assert GS.state_dir() == tmp_path / "_detached"
    monkeypatch.delenv("COMMAND_RUNS_ROOT")
    assert GS.state_dir() == Path(WS) / "artifacts" / "command_runs" / "_detached"


def test_lost_and_reused_pids_are_not_running(monkeypatch, tmp_path):
    """A 'running' entry whose supervisor is gone (SIGKILL, reboot), or whose pid now names another process, is not running."""
    monkeypatch.setenv("GTWB_SESSION_DIR", str(tmp_path))
    base = {"schema": GS.SCHEMA, "name": "w", "argv": ["x"], "started": 1.0, "state": "running", "out": str(tmp_path / "w.out")}
    GS.write_state({**base, "pid": 2 ** 22 + 12345})                 # no such pid
    assert GS.describe(GS.read_state("w")) == "lost"
    if Path(f"/proc/{os.getpid()}/stat").exists():                  # alive pid, other start time: a reused pid
        GS.write_state({**base, "pid": os.getpid(), "pid_start": "1"})
        assert not GS.is_running(GS.read_state("w"))
        GS.write_state({**base, "pid": os.getpid(), "pid_start": GS.proc_start(os.getpid())})
        assert GS.is_running(GS.read_state("w"))


def test_gc_keeps_recent_and_running(monkeypatch, tmp_path):
    monkeypatch.setenv("GTWB_SESSION_DIR", str(tmp_path))
    now = time.time()
    old = {"schema": GS.SCHEMA, "argv": ["x"], "state": "ended", "rc": 0, "pid": 1}
    GS.write_state({**old, "name": "old", "started": now - 30 * 86400, "ended": now - 30 * 86400})
    (tmp_path / "old.out").write_text("x")
    GS.write_state({**old, "name": "new", "started": now - 60, "ended": now - 50})
    GS.gc(now)
    assert not (tmp_path / "old.json").exists() and not (tmp_path / "old.out").exists()
    assert (tmp_path / "new.json").exists()


# ---------------------------------------------------------------- real starts (POSIX)
@posix_only
def test_start_follow_exit_code_and_duplicate(tmp_path):
    r = gs(tmp_path, "start", "job", "--", "sh", "-c", "echo one; sleep 1; echo two; exit 7")
    assert r.returncode == 0, r.stderr
    dup = gs(tmp_path, "start", "job", "--", "true")
    assert dup.returncode == 3 and "already running" in dup.stderr
    f = gs(tmp_path, "follow", "job", "--no-ask")
    assert f.returncode == 7                                          # the terminal gets the command's exit code
    assert "one\ntwo\n" in f.stdout and "finished: exit 7" in f.stdout
    st = state(tmp_path, "job")
    assert st["state"] == "ended" and st["rc"] == 7 and "env" not in st   # never the environment (secrets)
    assert gs(tmp_path, "status", "job").returncode == 1
    lst = json.loads(gs(tmp_path, "list", "--json").stdout)
    assert lst[0]["name"] == "job" and lst[0]["state"] == "exit 7"


@posix_only
def test_survives_the_hangup_of_the_starting_terminal_session(tmp_path):
    """The SSH drop: SIGHUP to the session that started it (and its death) must not reach the command."""
    starter = subprocess.Popen(
        ["sh", "-c", f"'{sys.executable}' -I -B '{GS_PATH}' start hup -- sh -c 'sleep 2; echo survived; exit 0'; sleep 60"],
        env=_env(tmp_path), start_new_session=True)
    end = time.monotonic() + 15
    while not (tmp_path / "hup.json").exists() and time.monotonic() < end:
        time.sleep(0.1)
    GS._killpg(starter.pid, GS._SIGHUP)   # the module's POSIX handles (the test is skipped elsewhere)
    starter.wait(10)
    st = wait_ended(tmp_path, "hup")
    assert st["rc"] == 0
    assert "survived" in (tmp_path / "hup.out").read_text()
    assert st["pgid"] != starter.pid                                  # its own session, not the terminal's


@posix_only
def test_stop_sends_ctrl_c_first_then_kills_a_stubborn_one(tmp_path):
    gs(tmp_path, "start", "polite", "--", "sh", "-c", 'trap "echo got INT; exit 3" INT; while :; do sleep 0.1; done')
    gs(tmp_path, "start", "stubborn", "--", "sh", "-c", 'trap "" INT TERM; while :; do sleep 0.1; done')
    time.sleep(0.5)
    assert gs(tmp_path, "stop", "polite", "--timeout", "5").returncode == 0
    st = state(tmp_path, "polite")
    assert st["rc"] == 3 and "got INT" in (tmp_path / "polite.out").read_text()
    assert gs(tmp_path, "stop", "stubborn", "--timeout", "0.5").returncode == 0
    assert state(tmp_path, "stubborn")["rc"] == 137                 # KILL, recorded as a shell would (128 + 9)
    assert gs(tmp_path, "stop", "--all").stdout.strip() == "nothing to stop"


@posix_only
def test_restart_runs_the_same_command_again(tmp_path):
    gs(tmp_path, "start", "wb", "--cwd", str(tmp_path), "--", "sh", "-c", 'echo "pwd=$(pwd) det=$GTWB_DETACHED"; sleep 30')
    first = state(tmp_path, "wb")
    r = gs(tmp_path, "restart", "wb")
    assert r.returncode == 0, r.stderr
    second = state(tmp_path, "wb")
    assert second["started"] > first["started"] and second["argv"] == first["argv"] and second["pid"] != first["pid"]
    gs(tmp_path, "stop", "wb", "--timeout", "3")
    out = (tmp_path / "wb.out").read_text()
    assert out.count(f"pwd={tmp_path.resolve()} det=wb") == 2       # same folder; the command knows it is detached


@posix_only
def test_a_command_that_cannot_start_is_reported(tmp_path):
    r = gs(tmp_path, "start", "bad", "--", "/no/such/program")
    assert r.returncode == 1 and "could not start" in r.stderr


# ---------------------------------------------------------------- the commands (POSIX)
def _workspace(tmp_path: Path) -> Path:
    """The real _common.sh, 70_session.sh and gtsession.py with stand-in commands."""
    root = tmp_path / "ws"
    (root / "commands").mkdir(parents=True)
    (root / "tools" / "session").mkdir(parents=True)
    for f in ("_common.sh", "70_session.sh"):
        shutil.copy(Path(WS) / "commands" / f, root / "commands" / f)
    shutil.copy(GS_PATH, root / "tools" / "session" / "gtsession.py")
    body = '. "$(dirname "$0")/_common.sh"\necho "args:$* detached:${GTWB_DETACHED:-no}"\nsleep "${SLEEP_S:-0}"\nexit 5\n'
    for name in ("25_eval_capture.sh", "60_workbench.sh", "90_list_stages.sh"):
        (root / "commands" / name).write_text("#!/usr/bin/env sh\n" + body, newline="\n")
    return root


def sh(root: Path, sdir: Path, *args: str, **extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(["sh", *args], cwd=root, env=_env(sdir, **extra), capture_output=True, text=True, timeout=60,
                          stdin=subprocess.DEVNULL)


@posix_only
def test_long_command_detaches_and_the_terminal_follows_it(tmp_path):
    root, sdir = _workspace(tmp_path), tmp_path / "s"
    r = sh(root, sdir, "commands/25_eval_capture.sh", "a b", "c", GTWB_DETACH="force")
    assert r.returncode == 5, r.stdout + r.stderr                     # the exit code still reaches the caller
    assert "runs detached as '25_eval_capture_" in r.stdout
    assert "args:a b c detached:25_eval_capture_" in r.stdout          # arguments kept, run inside the detached command
    (st,) = [json.loads(p.read_text()) for p in sdir.glob("25_eval_capture_*.json")]
    assert st["argv"][-2:] == ["a b", "c"] and st["cwd"] == str(root.resolve())


@posix_only
def test_when_commands_do_not_detach(tmp_path):
    root, sdir = _workspace(tmp_path), tmp_path / "s"
    cases = [
        ("25_eval_capture.sh", {}),                                                  # auto, no SSH, no terminal
        ("25_eval_capture.sh", {"SSH_CONNECTION": "1 2 3 4"}),                       # auto over SSH, but no terminal
        ("25_eval_capture.sh", {"GTWB_DETACH": "1"}),                                 # 1 still needs a terminal
        ("25_eval_capture.sh", {"GTWB_DETACH": "force", "GTWB_LAUNCHED_BY": "workbench"}),  # Run Control: own session
        ("25_eval_capture.sh", {"GTWB_DETACH": "force", "GTWB_DETACHED": "outer"}),         # never twice
        ("25_eval_capture.sh", {"GTWB_DETACH": "0", "SSH_CONNECTION": "1 2 3 4"}),
        ("90_list_stages.sh", {"GTWB_DETACH": "1"}),                                  # a short command
    ]
    for script, extra in cases:
        r = sh(root, sdir, f"commands/{script}", "x", **extra)
        assert r.returncode == 5 and "detached:" in r.stdout and "runs detached" not in r.stdout, (script, extra, r.stdout)
    assert not list(sdir.glob("*.json")) if sdir.exists() else True


@posix_only
def test_workbench_is_one_instance_and_70_session_manages_it(tmp_path):
    root, sdir = _workspace(tmp_path), tmp_path / "s"
    r = sh(root, sdir, "commands/60_workbench.sh", "--port", "9", GTWB_DETACH="force", GTWB_FOLLOW="0", SLEEP_S="60")
    assert r.returncode == 0 and "runs detached as 'workbench'" in r.stdout, r.stdout + r.stderr
    again = sh(root, sdir, "commands/70_session.sh", "workbench")
    assert "already runs detached" in again.stdout
    lst = sh(root, sdir, "commands/70_session.sh", "list")
    assert lst.stdout.startswith("workbench") and "running" in lst.stdout
    run = sh(root, sdir, "commands/70_session.sh", "run", "90_list_stages.sh", "q", SLEEP_S="60")
    assert run.returncode == 0 and "follow it: sh commands/70_session.sh attach 90_list_stages_" in run.stdout
    bad = sh(root, sdir, "commands/70_session.sh", "run", "../x.sh")
    assert bad.returncode == 2
    stop = sh(root, sdir, "commands/70_session.sh", "stop", "all", "-y")
    assert stop.stdout.count("stopped") == 2, stop.stdout
    assert all(json.loads(p.read_text())["state"] == "ended" for p in sdir.glob("*.json"))


# ---------------------------------------------------------------- review findings (2026-12-21)
@posix_only
def test_restart_keeps_the_environment_of_the_first_start(tmp_path):
    """05_update.sh restarts from another shell: the workbench must come back on the same port / python."""
    gs(tmp_path, "start", "wb", "--", "sh", "-c", 'echo "port=${WORKBENCH_PORT:-none}"; sleep 30', WORKBENCH_PORT="8800")
    assert oct((tmp_path / "wb.env").stat().st_mode & 0o777) == "0o600"   # it may hold secrets: owner only
    assert "8800" not in (tmp_path / "wb.json").read_text()               # the environment stays out of the state
    assert gs(tmp_path, "restart", "wb").returncode == 0                  # this shell has no WORKBENCH_PORT
    gs(tmp_path, "stop", "wb", "--timeout", "3")
    assert (tmp_path / "wb.out").read_text().count("port=8800") == 2


@posix_only
def test_the_supervisor_survives_a_starter_that_is_gone(tmp_path):
    """The starter died (Ctrl-C / SSH drop) before the supervisor reported: it must still wait and record the end."""
    code = (f"import importlib.util, os, sys, pathlib; spec = importlib.util.spec_from_file_location('g', {str(GS_PATH)!r}); "
            "g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g); r, w = os.pipe(); os.close(r); "
            f"sys.exit(g._supervise('gone', ['sh', '-c', 'sleep 0.5; exit 4'], {str(tmp_path)!r}, "
            f"pathlib.Path({str(tmp_path / 'gone.out')!r}), 0, False, w))")
    r = subprocess.run([sys.executable, "-I", "-B", "-c", code], env=_env(tmp_path), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    st = state(tmp_path, "gone")
    assert st["state"] == "ended" and st["rc"] == 4


@posix_only
def test_stop_also_stops_a_lost_entry_whose_command_still_runs(tmp_path):
    gs(tmp_path, "start", "orphan", "--", "sh", "-c", "sleep 60")
    st = state(tmp_path, "orphan")
    os.kill(st["pid"], 9)                                                 # the supervisor alone is killed
    time.sleep(0.3)
    assert gs(tmp_path, "status", "orphan").stdout.strip() == "lost, still running"
    assert "orphan" in gs(tmp_path, "start", "orphan", "--", "true").stderr   # no second one next to it
    r = gs(tmp_path, "stop", "orphan", "--timeout", "3")
    assert "'orphan' stopped" in r.stdout
    assert not GS._pid_alive(st["child_pid"]) or GS.proc_start(st["child_pid"]) != st["child_start"]
    assert state(tmp_path, "orphan")["rc"] == 137


@posix_only
def test_a_concurrent_start_is_refused_cleanly(tmp_path):
    fcntl = importlib.import_module("fcntl")                              # POSIX (the Windows stub lacks flock)
    tmp_path.mkdir(exist_ok=True)
    fd = os.open(tmp_path / ".busy.lock", os.O_CREAT | os.O_WRONLY, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)                                        # another starter holds it
    try:
        r = gs(tmp_path, "start", "busy", "--", "true")
        assert r.returncode == 3 and "being started" in r.stderr and "Traceback" not in r.stderr
    finally:
        os.close(fd)
    assert gs(tmp_path, "start", "busy", "--", "true").returncode == 0    # freed with the holder


@posix_only
def test_follow_goes_on_across_a_restart(tmp_path):
    gs(tmp_path, "start", "wb", "--", "sh", "-c", "echo up; sleep 60")
    f = subprocess.Popen([sys.executable, "-I", "-B", str(GS_PATH), "follow", "wb", "--no-ask"], env=_env(tmp_path),
                         stdout=subprocess.PIPE, text=True)
    time.sleep(1)
    assert gs(tmp_path, "restart", "wb").returncode == 0
    time.sleep(1.5)
    assert f.poll() is None                                               # still following the new start
    gs(tmp_path, "stop", "wb", "--timeout", "3")
    out, _err = f.communicate(timeout=15)
    assert out.count("up\n") == 2


def test_an_entry_of_another_host_is_shown_never_stopped(monkeypatch, tmp_path):
    monkeypatch.setenv("GTWB_SESSION_DIR", str(tmp_path))
    GS.write_state({"schema": GS.SCHEMA, "name": "far", "argv": ["x"], "started": 1.0, "state": "running",
                    "host": "elsewhere", "pid": os.getpid(), "pgid": os.getpid(), "out": str(tmp_path / "far.out")})
    assert GS.describe(GS.read_state("far")) == "on elsewhere"
    with pytest.raises(GS.SessionError):
        GS.stop("far")
    GS.gc(time.time() + 365 * 86400)
    assert (tmp_path / "far.json").exists()


@posix_only
def test_a_state_folder_that_cannot_be_written_runs_the_command_in_the_terminal(tmp_path):
    root = _workspace(tmp_path)
    blocker = tmp_path / "file"
    blocker.write_text("x")                                               # the state "folder" is a file
    r = sh(root, blocker / "sub", "commands/25_eval_capture.sh", "z", GTWB_DETACH="force")
    assert r.returncode == 5 and "args:z detached:no" in r.stdout and "could not detach" in r.stderr


@posix_only
def test_an_ordinary_end_returns_at_once(tmp_path):
    """The restart grace applies only while a restart runs (marker); a normal end does not keep the terminal waiting."""
    gs(tmp_path, "start", "quick", "--", "sh", "-c", "sleep 0.5; exit 2")
    t0 = time.monotonic()
    assert gs(tmp_path, "follow", "quick", "--no-ask").returncode == 2
    assert time.monotonic() - t0 < 3.0
    assert not (tmp_path / ".quick.restarting").exists()
