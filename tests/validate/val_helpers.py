"""Fakes for the validation suite: settings, a fake child runner, stage builders."""
from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

from gpuval import proc  # pyrefly: ignore[missing-import]
from gpuval.core import Runner, Stage  # pyrefly: ignore[missing-import]


def settings(**kw: Any) -> SimpleNamespace:
    base = {"dry_run": False, "quick": False, "budget_minutes": 0.0, "frames": 4, "checkpoint": None,
            "config_name": "cfg", "split": "TINY_VAL", "data_root": None, "dataset_name": None, "overrides": [],
            "allow_data_read_from_reference": False, "python": None}
    base.update(kw)
    return SimpleNamespace(**base)


class FakeChildren:
    """Records every child command; returns a ProcResult with the given rc (and writes a small log)."""

    def __init__(self, rc: int = 0, sleep_s: float = 0.0) -> None:
        self.calls: list[dict] = []
        self.rc = rc
        self.sleep_s = sleep_s

    def __call__(self, cmd: list[str], *, log_path: str, timeout_s: float, cwd: Any = None, env: Any = None,
                 registry: Any = None, watch: Any = None, cancelled: Any = None) -> proc.ProcResult:
        self.calls.append({"cmd": cmd, "timeout_s": timeout_s, "cwd": cwd})
        if self.sleep_s:
            time.sleep(self.sleep_s)
        import os

        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write("fake child\nline 2\n")
        return proc.ProcResult(list(cmd), self.rc, 0.01, log_path)


def runner(tmp_path: Any, *, caps: dict | None = None, children: Any = None, **kw: Any) -> Runner:
    progress: list[int] = []
    r = Runner(settings(**kw), out_dir=str(tmp_path / "out"), caps=caps or {}, runner_fn=children or FakeChildren(),
               child_env=lambda: {}, on_progress=lambda rr: progress.append(len(rr.results)), echo=None)
    r.shared["work_dir"] = str(tmp_path / "work")
    r.shared["progress"] = progress
    return r


def stage(sid: str, fn: Any, **kw: Any) -> Stage:
    kw.setdefault("budget_min", 1.0)
    return Stage(sid, f"stage {sid}", fn, **kw)
